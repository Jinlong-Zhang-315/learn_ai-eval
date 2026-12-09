from collections import Counter, defaultdict
from statistics import mean


def summarize(results):
    """
    聚合单样本结果，生成完整评测指标。
    """

    total = len(results)

    if total == 0:
        raise ValueError("没有评测结果")

    # 成功完成评分的样本
    valid = [
        row for row in results
        if row["status"] == "ok"
    ]

    correct = sum(
        row["passed"]
        for row in valid
    )

    status_counts = Counter(
        row["status"]
        for row in results
    )

    groups = defaultdict(list)

    for row in results:
        groups[row["category"]].append(row)

    category_metrics = {}

    for category, rows in groups.items():

        scored = [
            row for row in rows
            if row["status"] == "ok"
        ]

        passed = sum(
            row["passed"]
            for row in scored
        )

        category_metrics[category] = {
            "total": len(rows),
            "scored": len(scored),
            "correct": passed,
            "accuracy": (
                passed / len(scored)
                if scored else None
            ),
            "confirmed_pass_rate": (
                passed / len(rows)
            )
        }

    # 推理成功但评分失败的样本，
    # 仍然产生了Token消耗和推理延迟。
    generated = [
        row for row in results
        if "latency" in row
    ]

    latencies = [
        row["latency"]
        for row in generated
    ]

    output_tokens = [
        row["usage"]["completion_tokens"]
        for row in generated
        if isinstance(
            row.get("usage", {}).get(
                "completion_tokens"
            ),
            int
        )
    ]

    return {
        "total": total,
        "scored": len(valid),
        "correct": correct,

        "accuracy": (
            correct / len(valid)
            if valid else None
        ),

        "scoring_coverage": len(valid) / total,

        "confirmed_pass_rate": correct / total,

        "status_counts": dict(status_counts),

        "avg_latency": (
            mean(latencies)
            if latencies else None
        ),

        "avg_completion_tokens": (
            mean(output_tokens)
            if output_tokens else None
        ),

        "token_usage_coverage": (
            len(output_tokens) / total
        ),

        "truncated": sum(
            row.get("finish_reason") == "length"
            for row in results
        ),

        "categories": category_metrics
    }