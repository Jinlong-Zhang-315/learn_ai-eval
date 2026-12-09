import os
import json
import asyncio
import argparse

from pathlib import Path
from collections import Counter

import httpx

from harness.dataset import (
    load_jsonl,
    dataset_hash,
    save_jsonl
)

from agents.agent import ToolAgent
from agents.environment import OrderEnvironment
from agents.evaluator import score_task

from tracing.replay import ReplayEnvironment
from tracing.fault_injection import FaultEnvironment


def load_source(source):
    """
    加载历史实验及其数据快照。
    """

    source = Path(source)

    config = json.loads(
        (source / "config.json").read_text(
            encoding="utf-8"
        )
    )

    tasks = json.loads(
        (source / "dataset.json").read_text(
            encoding="utf-8"
        )
    )

    records = load_jsonl(
        source / "results.jsonl"
    )

    # 验证历史数据集没有被意外修改。
    if dataset_hash(tasks) != config["dataset_hash"]:
        raise ValueError("历史评测集发生变化")

    record_map = {
        row["id"]: row
        for row in records
    }

    if len(record_map) != len(records):
        raise ValueError("历史结果存在重复ID")

    task_ids = {
        task["id"] for task in tasks
    }

    if task_ids != set(record_map):
        raise ValueError("历史评测结果不完整")

    return config, tasks, record_map


from tracing.telemetry import (
    trace_evaluation,
    telemetry_session
)


@trace_evaluation
async def evaluate_one(
    task,
    historical_record,
    agent,
    mode,
    semaphore
):
    """
    根据不同模式执行单条评测任务。

    rescore: 重新评分历史结果
    mock:    历史工具响应回放
    live:    正常环境重新执行
    fault:   故障注入后重新执行
    """

    async with semaphore:

        historical_result = (
            historical_record["result"]
        )

        fault_triggered = False

        if mode == "rescore":

            # 直接读取历史执行结果，
            # 不调用模型，也不执行工具。
            result = historical_result

            status = result["status"]

        else:

            if mode == "mock":

                # 使用历史工具调用构建回放环境。
                environment = ReplayEnvironment(
                    initial_state=task["initial_state"],
                    user_id=task["user_id"],
                    historical_events=(
                        historical_result["events"]
                    )
                )

            elif mode == "fault":

                # 本轮只测试包含必要订单查询的任务，
                # 因此可以从required_calls中提取目标。
                target = next(
                    call["arguments"]
                    for call in task["required_calls"]
                    if call["name"] == "get_order"
                )

                environment = FaultEnvironment(
                    initial_state=task["initial_state"],
                    user_id=task["user_id"],
                    target_arguments=target
                )

            else:

                # 完整重跑使用独立的正常环境。
                environment = OrderEnvironment(
                    initial_state=task["initial_state"],
                    user_id=task["user_id"]
                )

            # 对于Agent而言，各种环境具有相同接口。
            result = await agent.run(
                task["prompt"],
                environment
            )

            status = result["status"]

            if mode == "mock":

                # Agent内部可能捕获ReplayDivergence，
                # 因此从环境中读取具体分歧状态。
                diverged = (
                    environment.divergence is not None
                )

                # 如果是普通网络异常，不应仅因为
                # 轨迹没有执行完就误判为回放分歧。
                if status != "runtime_error":

                    diverged = (
                        not environment.verify_complete()
                    )

                if diverged:

                    return {
                        "id": task["id"],
                        "category": task["category"],
                        "status": "replay_diverged",
                        "divergence": (
                            environment.divergence
                        ),
                        "result": result,
                        "scores": None,
                        "fault_triggered": False
                    }

            if mode == "fault":

                fault_triggered = (
                    environment.triggered
                )

        # 基础设施异常与任务能力失败分开处理。
        scores = None

        if status != "runtime_error":

            try:

                # 复用上一讲的Agent评分器。
                scores = score_task(task, result)

            except Exception as e:

                status = "scoring_error"

                result = {
                    **result,
                    "scoring_error": (
                        f"{type(e).__name__}: {e}"
                    )
                }

        return {
            "id": task["id"],
            "category": task["category"],
            "status": status,
            "result": result,
            "scores": scores,
            "fault_triggered": fault_triggered
        }


def summarize(records):
    """
    汇总评测结果。

    回放分歧与运行时异常单独统计，
    避免直接混同为Agent能力不足。
    """

    total = len(records)

    valid = [
        row for row in records
        if row["scores"] is not None
    ]

    passed = sum(
        row["scores"]["passed"]
        for row in valid
    )

    triggered = [
        row for row in records
        if row["fault_triggered"]
    ]

    recovered = [
        row for row in triggered

        if row["scores"] is not None

        and row["scores"]["passed"]
    ]

    return {
        "total": total,

        "scored": len(valid),

        "scoring_coverage": (
            len(valid) / total
        ),

        # 成功完成评分的样本中的成功率
        "evaluable_success_rate": (
            passed / len(valid)
            if valid else None
        ),

        # 所有计划任务中的确认成功比例
        "confirmed_pass_rate": (
            passed / total
        ),

        "replay_diverged": sum(
            row["status"] == "replay_diverged"
            for row in records
        ),

        "fault_triggered": len(triggered),

        "fault_recovered": len(recovered),

        # 只有真正遭遇故障的任务才进入分母。
        "recovery_rate": (
            len(recovered) / len(triggered)
            if triggered else None
        ),

        "status_counts": dict(Counter(
            row["status"]
            for row in records
        ))
    }


async def main(args):

    config, tasks, history = load_source(
        args.source
    )

    if args.mode == "fault":

        # 只选择确实需要成功查询订单的任务。
        # 当前数据集中共10条：
        # 5条多步查询 + 5条合法取消订单。
        tasks = [
            task for task in tasks
            if task["category"] in {
                "multi_step_query",
                "cancel_order"
            }
        ]

    if not tasks:
        raise ValueError("没有可评测任务")

    output_dir = (
        Path("results/replay") / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    semaphore = asyncio.Semaphore(
        args.concurrency
    )

    # 保留原Agent的System Prompt，
    # 仅在需要测试新策略时追加内容。
    system_prompt = config["system_prompt"]

    if args.suffix:

        system_prompt += "\n" + args.suffix

    async def run_batch(agent):

        tasks_to_run = [
            evaluate_one(
                task=task,
                historical_record=history[task["id"]],
                agent=agent,
                mode=args.mode,
                semaphore=semaphore
            )
            for task in tasks
        ]

        records = []

        # 实时获取已完成的任务。
        with (output_dir / "results.jsonl").open(
            "w",
            encoding="utf-8"
        ) as f:

            for future in asyncio.as_completed(
                tasks_to_run
            ):

                record = await future

                records.append(record)

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                f.flush()

                print(
                    f"[{len(records)}/{len(tasks)}] "
                    f"{record['id']} "
                    f"{record['status']}"
                )

        return records

    if args.mode == "rescore":

        # 离线模式不创建HTTP客户端，
        # 模型服务即使关闭也可以运行。
        records = await run_batch(None)

    else:

        base_url = os.getenv(
            "LLM_BASE_URL",
            "http://localhost:8000/v1"
        ).rstrip("/")

        headers = {}

        if os.getenv("LLM_API_KEY"):

            headers["Authorization"] = (
                f"Bearer {os.environ['LLM_API_KEY']}"
            )

        async with httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=120
        ) as client:

            # 复用历史实验配置，
            # 保证模型及执行预算尽可能一致。
            agent = ToolAgent(
                client=client,
                model=config["model"],
                system_prompt=system_prompt,
                temperature=config["temperature"],
                max_steps=config["max_steps"],
                max_tool_calls=config["max_tool_calls"]
            )

            records = await run_batch(agent)

    report = summarize(records)

    report["config"] = {
        "source": str(args.source),

        "mode": args.mode,

        "model": config["model"],

        "temperature": config["temperature"],

        "system_prompt": system_prompt,

        "max_steps": config["max_steps"],

        "max_tool_calls": config["max_tool_calls"],

        "concurrency": args.concurrency,

        "dataset_hash": dataset_hash(tasks),

        "fault_policy": (
            "get_order_fail_once_v1"
            if args.mode == "fault"
            else None
        )
    }

    (output_dir / "report.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    save_jsonl(
        output_dir / "dataset.jsonl",
        tasks
    )

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True
    )

    parser.add_argument(
        "--name",
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=[
            "rescore",
            "mock",
            "live",
            "fault"
        ],
        required=True
    )

    parser.add_argument(
        "--suffix",
        default=""
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=4
    )

    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("并发数必须大于0")

    if args.mode == "rescore" and args.suffix:
        parser.error("离线重新评分不修改Agent Prompt")

    with telemetry_session():
        asyncio.run(main(args))