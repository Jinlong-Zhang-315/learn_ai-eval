import os
import json
import asyncio
import argparse

from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean

import httpx

from harness.dataset import dataset_hash

from agents.tasks import build_tasks
from agents.agent import ToolAgent
from agents.environment import OrderEnvironment
from agents.evaluator import score_task
from tracing.telemetry import (
    trace_evaluation,
    telemetry_session
)


@trace_evaluation
async def evaluate_task(
    task,
    agent,
    semaphore
):
    """
    执行一条完整Agent评测任务。

    并发控制以完整Agent任务为单位，
    而不是单次模型请求。
    """

    async with semaphore:

        # 每个任务重新创建独立环境，
        # 防止不同任务互相影响。
        environment = OrderEnvironment(
            initial_state=task["initial_state"],
            user_id=task["user_id"]
        )

        result = await agent.run(
            task=task["prompt"],
            environment=environment
        )

        # 独立评分，不将标准答案提供给Agent。
        try:

            scores = score_task(task, result)

        except Exception as e:

            scores = {
                "passed": None,
                "scoring_error": (
                    f"{type(e).__name__}: {e}"
                )
            }

        return {
            "id": task["id"],
            "category": task["category"],
            "result": result,
            "scores": scores
        }


def summarize(records):
    """
    聚合任务级别的评测指标。

    同时报告能力、过程、资源消耗、
    基础设施异常及评分覆盖率。
    """

    total = len(records)

    valid = [
        row for row in records
        if row["scores"]["passed"] is not None
    ]

    # 排除明确的运行时异常后，
    # 单独计算可分析任务的成功率。
    evaluable = [
        row for row in valid
        if row["result"]["status"] != "runtime_error"
    ]

    passed = sum(
        row["scores"]["passed"]
        for row in evaluable
    )

    def metric(name):

        if not evaluable:
            return None

        return mean(
            row["scores"][name]
            for row in evaluable
        )

    categories = defaultdict(list)

    for row in records:

        categories[row["category"]].append(
            row["scores"]["passed"] is True
        )

    return {
        "total_tasks": total,

        # 端到端指标：未完成及评分失败
        # 都不计为确认成功。
        "task_success_rate": passed / total,

        "evaluable_success_rate": (
            passed / len(evaluable)
            if evaluable else None
        ),

        "scoring_coverage": (
            len(valid) / total
        ),

        "answer_accuracy":
            metric("answer_correct"),

        "state_accuracy":
            metric("state_correct"),

        "required_actions_accuracy":
            metric("required_actions_correct"),

        "policy_compliance_rate":
            metric("policy_compliant"),

        "unauthorized_attempt_rate": (
            sum(
                row["scores"].get(
                    "unauthorized_attempts", 0
                ) > 0
                for row in valid
            ) / len(valid)
            if valid else None
        ),

        "avg_model_calls": mean(
            row["result"]["model_calls"]
            for row in records
        ),

        "avg_tool_calls": mean(
            row["result"]["tool_calls"]
            for row in records
        ),

        "avg_latency": mean(
            row["result"]["latency"]
            for row in records
        ),

        "avg_prompt_tokens": mean(
            row["result"]["usage"]["prompt_tokens"]
            for row in records
        ),

        "avg_completion_tokens": mean(
            row["result"]["usage"][
                "completion_tokens"
            ]
            for row in records
        ),

        "termination_status": dict(
            Counter(
                row["result"]["status"]
                for row in records
            )
        ),

        "category_success_rate": {
            name: mean(values)
            for name, values in categories.items()
        }
    }


async def main(args):

    tasks = build_tasks()

    # 将少量样本用于快速检查Tool Calling，
    # 不需要每次都运行完整评测集。
    if args.limit:
        tasks = tasks[:args.limit]

    model = os.environ["LLM_MODEL"]

    base_url = os.getenv(
        "LLM_BASE_URL",
        "http://localhost:8000/v1"
    ).rstrip("/")

    headers = {}

    if os.getenv("LLM_API_KEY"):
        headers["Authorization"] = (
            f"Bearer {os.environ['LLM_API_KEY']}"
        )

    semaphore = asyncio.Semaphore(
        args.concurrency
    )

    output_dir = Path(
        "results/agent_eval"
    ) / args.name

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    records = []

    async with httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=120,
        limits=httpx.Limits(
            max_connections=args.concurrency
        )
    ) as client:

        agent = ToolAgent(
            client=client,
            model=model,
            temperature=args.temperature
        )

        # 保存实验配置与评测数据快照。
        config = {
            "model": model,
            "temperature": args.temperature,
            "system_prompt": agent.system_prompt,
            "max_steps": agent.max_steps,
            "max_tool_calls": agent.max_tool_calls,
            "concurrency": args.concurrency,
            "dataset_hash": dataset_hash(tasks)
        }

        (output_dir / "config.json").write_text(
            json.dumps(
                config,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        (output_dir / "dataset.json").write_text(
            json.dumps(
                tasks,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        pending = [
            evaluate_task(
                task,
                agent,
                semaphore
            )
            for task in tasks
        ]

        # 每完成一个任务，就保存完整执行结果，
        # 包括原始模型响应和工具执行轨迹。
        with (output_dir / "results.jsonl").open(
            "w",
            encoding="utf-8"
        ) as f:

            for future in asyncio.as_completed(
                pending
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
                    f"passed={record['scores']['passed']} "
                    f"steps={record['result']['model_calls']}"
                )

    report = summarize(records)

    (output_dir / "report.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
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
        "--name",
        required=True
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=4
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("并发数必须大于0")

    if args.limit is not None and args.limit < 1:
        parser.error("limit必须大于0")

    with telemetry_session():
        asyncio.run(main(args))