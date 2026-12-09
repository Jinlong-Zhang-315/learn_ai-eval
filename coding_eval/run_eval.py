import os
import json
import asyncio
import argparse

from pathlib import Path
from statistics import mean

import httpx

from agents.agent import ToolAgent

from harness.dataset import (
    dataset_hash,
    save_jsonl
)

from tracing.telemetry import (
    telemetry_session,
    trace_evaluation
)

from coding_eval.tasks import build_tasks

from coding_eval.environment import (
    CodingEnvironment,
    CODING_TOOLS
)

from coding_eval.evaluator import (
    evaluate_patch,
    validate_task
)


CODING_SYSTEM_PROMPT = """
你是一名软件工程Agent。

你的任务是根据Issue修复代码仓库中的缺陷。

工作要求：
1. 首先查看仓库结构并读取相关代码。
2. 分析缺陷原因，尽量进行最小必要修改。
3. 使用write_file修改源代码。
4. 使用run_tests验证修复结果。
5. 如果测试失败，根据反馈继续修复。
6. 保留原有正确功能，不改变公开接口。
7. 完成后简要总结修改内容。
"""


@trace_evaluation
async def evaluate_task(task, agent):
    """
    执行一个完整的软件工程评测任务。
    """

    # Agent环境只能访问源代码和公开测试。
    environment = CodingEnvironment(
        files=task["files"],
        public_tests=task["public"]
    )

    # 只将Issue描述提供给Agent，
    # 不传入完整task对象。
    result = await agent.run(
        task["issue"],
        environment
    )

    # Agent执行结束，提取候选代码。
    candidate = environment.snapshot()

    try:

        # 独立验证，不使用Agent自报的测试结果。
        scores = evaluate_patch(
            task,
            candidate
        )

        status = (
            "resolved"
            if scores["passed"]
            else "unresolved"
        )

    except Exception as e:

        scores = {
            "passed": None,
            "scoring_error": (
                f"{type(e).__name__}: {e}"
            )
        }

        status = "scoring_error"

    return {
        "id": task["id"],
        "category": task["category"],
        "status": status,

        # 保留原始Agent轨迹及资源消耗。
        "result": result,

        "scores": scores
    }


def summarize(records):

    valid = [
        row for row in records
        if row["scores"]["passed"] is not None
    ]

    resolved = sum(
        row["scores"]["passed"]
        for row in valid
    )

    return {
        "total_tasks": len(records),

        "resolved": resolved,

        # 所有计划任务中的确认成功率。
        "resolved_rate": (
            resolved / len(records)
        ),

        # 排除评分基础设施异常后的结果。
        "evaluable_resolved_rate": (
            resolved / len(valid)
            if valid else None
        ),

        "scoring_coverage": (
            len(valid) / len(records)
        ),

        "f2p_pass_rate": (
            mean(
                row["scores"].get(
                    "f2p_passed", False
                )
                for row in valid
            )
            if valid else None
        ),

        "p2p_pass_rate": (
            mean(
                row["scores"].get(
                    "p2p_passed", False
                )
                for row in valid
            )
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

        "avg_agent_latency": mean(
            row["result"]["latency"]
            for row in records
        ),

        "avg_total_tokens": mean(
            sum(row["result"]["usage"].values())
            for row in records
        )
    }


async def main(args):

    tasks = build_tasks()

    if args.limit is not None:

        tasks = tasks[:args.limit]

    # 验证评测集本身，不调用模型。
    if args.validate_only:

        for task in tasks:

            checks = validate_task(task)

            print(task["id"], checks)

        return

    model = os.environ["LLM_MODEL"]

    base_url = os.getenv(
        "LLM_BASE_URL",
        "http://localhost:8000/v1"
    )

    headers = {}

    if os.getenv("LLM_API_KEY"):

        headers["Authorization"] = (
            f"Bearer {os.environ['LLM_API_KEY']}"
        )

    output_dir = (
        Path("results/coding_eval") / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    config = {
        "model": model,
        "dataset_hash": dataset_hash(tasks),
        "system_prompt": CODING_SYSTEM_PROMPT,
        "temperature": 0,
        "max_steps": 12,
        "max_tool_calls": 20,
        "tools": CODING_TOOLS,
        "sandbox_image": "python:3.12-slim"
    }

    (output_dir / "config.json").write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # 保存评测数据快照。
    # 文件只允许可信评测人员访问，
    # 不挂载到Agent执行容器中。
    save_jsonl(
        output_dir / "dataset.jsonl",
        tasks
    )

    records = []

    async with httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=120
    ) as client:

        agent = ToolAgent(
            client=client,
            model=model,
            tools=CODING_TOOLS,
            agent_name="coding_agent",
            system_prompt=CODING_SYSTEM_PROMPT,
            max_steps=12,
            max_tool_calls=20
        )

        # 当前Docker执行接口是同步阻塞的。
        # 先采用顺序执行，保证实验简单可靠。
        with (output_dir / "results.jsonl").open(
            "w",
            encoding="utf-8"
        ) as f:

            for task in tasks:

                record = await evaluate_task(
                    task,
                    agent
                )

                records.append(record)

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                f.flush()

                patch = record["scores"].get(
                    "patch", ""
                )

                # 每条任务单独保存代码补丁。
                (
                    output_dir /
                    f"{task['id']}.patch"
                ).write_text(
                    patch,
                    encoding="utf-8"
                )

                print(
                    task["id"],
                    record["status"]
                )

    report = summarize(records)

    (output_dir / "report.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--name",
        default="coding_baseline"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--validate-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("limit必须大于0")

    with telemetry_session():

        asyncio.run(main(args))