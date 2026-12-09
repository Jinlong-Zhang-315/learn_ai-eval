import json
import sys

from pathlib import Path

from harness.dataset import load_jsonl


def load_run(directory):

    directory = Path(directory)

    report = json.loads(
        (directory / "report.json").read_text(
            encoding="utf-8"
        )
    )

    rows = load_jsonl(
        directory / "results.jsonl"
    )

    records = {
        row["id"]: row
        for row in rows
    }

    if len(records) != len(rows):
        raise ValueError("存在重复样本ID")

    return report["config"], records


def compare(a_dir, b_dir):

    a_config, a = load_run(a_dir)
    b_config, b = load_run(b_dir)

    # 确保任务数据、故障条件、模型及运行预算一致。
    # 本次实验只允许改变System Prompt。
    controlled_fields = [
        "dataset_hash",
        "mode",
        "fault_policy",
        "model",
        "temperature",
        "concurrency",
        "max_steps",
        "max_tool_calls"
    ]

    for field in controlled_fields:

        if a_config[field] != b_config[field]:

            raise ValueError(
                f"控制变量不一致: {field}"
            )

    if a.keys() != b.keys():
        raise ValueError("样本ID不一致")

    improved = []
    regressed = []
    unchanged = []
    uncomparable = []

    for task_id in a:

        old = a[task_id]
        new = b[task_id]

        # 比较故障恢复能力时，要求两个版本
        # 确实遭遇了相同的故障注入。
        if a_config["mode"] == "fault":

            if not (
                old["fault_triggered"]
                and new["fault_triggered"]
            ):

                uncomparable.append(task_id)
                continue

        if (
            old["scores"] is None
            or new["scores"] is None
        ):

            uncomparable.append(task_id)
            continue

        old_passed = old["scores"]["passed"]
        new_passed = new["scores"]["passed"]

        if not old_passed and new_passed:

            improved.append(task_id)

        elif old_passed and not new_passed:

            regressed.append(task_id)

        else:

            unchanged.append(task_id)

    paired = len(a) - len(uncomparable)

    report = {
        "total": len(a),
        "paired": paired,

        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,

        "uncomparable": uncomparable,

        # 只统计成功配对的任务，
        # 同时保留不可比较样本数量。
        "success_delta_pp": (
            100 * (
                len(improved) - len(regressed)
            ) / paired
            if paired else None
        )
    }

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":

    compare(
        sys.argv[1],
        sys.argv[2]
    )