import json
import argparse
from pathlib import Path

from harness.dataset import load_jsonl


def compare_runs(
    baseline_dir,
    candidate_dir,
    scorer_version="v1"
):
    """
    基于样本ID进行新旧版本配对比较。

    不直接比较两份汇总准确率，
    而是检查每条样本的状态变化。
    """

    baseline_dir = Path(baseline_dir)
    candidate_dir = Path(candidate_dir)

    def read_config(directory):
        return json.loads(
            (directory / "config.json").read_text(
                encoding="utf-8"
            )
        )

    baseline_config = read_config(baseline_dir)

    candidate_config = read_config(candidate_dir)

    # 首先保证两个实验使用同一份评测数据
    if (
        baseline_config["dataset_hash"]
        != candidate_config["dataset_hash"]
    ):
        raise ValueError(
            "数据集不一致，不能直接配对比较"
        )

    filename = f"scored_{scorer_version}.jsonl"

    old_rows = load_jsonl(
        baseline_dir / filename
    )

    new_rows = load_jsonl(
        candidate_dir / filename
    )

    old = {row["id"]: row for row in old_rows}

    new = {row["id"]: row for row in new_rows}

    if (
        len(old) != len(old_rows)
        or len(new) != len(new_rows)
    ):
        raise ValueError("评分结果存在重复ID")

    if old.keys() != new.keys():
        raise ValueError("两个实验的样本ID不一致")

    changes = {
        "improved": [],
        "regressed": [],
        "both_passed": [],
        "both_failed": [],
        "uncomparable": []
    }

    for sample_id, a in old.items():

        b = new[sample_id]

        # 推理异常和评分异常不能直接当成
        # 模型能力正确或错误。
        if (
            a["status"] != "ok"
            or b["status"] != "ok"
        ):

            group = "uncomparable"

        elif not a["passed"] and b["passed"]:

            group = "improved"

        elif a["passed"] and not b["passed"]:

            group = "regressed"

        elif a["passed"] and b["passed"]:

            group = "both_passed"

        else:

            group = "both_failed"

        # 保存新旧版本的具体输出，
        # 方便后续人工分析Bad Case。
        changes[group].append({
            "id": sample_id,
            "category": a["category"],
            "baseline": a,
            "candidate": b
        })

    counts = {
        name: len(rows)
        for name, rows in changes.items()
    }

    paired = len(old) - counts["uncomparable"]

    improved = counts["improved"]
    regressed = counts["regressed"]

    report = {
        "total": len(old),
        "paired": paired,
        "counts": counts,

        # 仅针对两个版本均成功评分的样本
        "baseline_accuracy": (
            (counts["both_passed"] + regressed)
            / paired
            if paired else None
        ),

        "candidate_accuracy": (
            (counts["both_passed"] + improved)
            / paired
            if paired else None
        ),

        "accuracy_delta_pp": (
            100 * (improved - regressed) / paired
            if paired else None
        ),

        "regression_rate": (
            regressed / paired
            if paired else None
        ),

        # 输出实际变更的实验配置，
        # 方便检查是否满足控制变量原则。
        "config_changes": {
            key: {
                "baseline": baseline_config.get(key),
                "candidate": candidate_config.get(key)
            }
            for key in baseline_config
            if baseline_config.get(key)
            != candidate_config.get(key)
        }
    }

    output = {
        "summary": report,
        "details": changes
    }

    path = candidate_dir / (
        f"comparison_{baseline_dir.name}"
        f"_{scorer_version}.json"
    )

    path.write_text(
        json.dumps(
            output,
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

    parser.add_argument("baseline")
    parser.add_argument("candidate")

    parser.add_argument(
        "--scorer-version",
        default="v1"
    )

    args = parser.parse_args()

    compare_runs(
        args.baseline,
        args.candidate,
        args.scorer_version
    )