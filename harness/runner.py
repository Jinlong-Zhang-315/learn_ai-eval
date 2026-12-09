import json
import asyncio
from pathlib import Path

from harness.dataset import (
    load_jsonl,
    save_jsonl
)

from harness.scorers import score_answer


async def infer_dataset(
    samples,
    model,
    system_prompt,
    concurrency,
    output_path
):
    """
    第一阶段：并发执行模型推理。

    每完成一个样本，立即追加到结果文件，
    避免等待整个评测结束后才保存结果。
    """

    semaphore = asyncio.Semaphore(concurrency)

    async def infer_one(sample):

        async with semaphore:

            messages = []

            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })

            messages.append({
                "role": "user",
                "content": sample["prompt"]
            })

            try:

                prediction = await model.generate(
                    messages
                )

            except Exception as e:

                # 防止单个样本的意外异常
                # 导致整批评测任务终止。
                prediction = {
                    "status": "error",
                    "error": (
                        f"{type(e).__name__}: {e}"
                    )
                }

            return {
                "id": sample["id"],
                "messages": messages,
                **prediction
            }

    tasks = [
        asyncio.create_task(infer_one(sample))
        for sample in samples
    ]

    try:

        with Path(output_path).open(
            "w", encoding="utf-8"
        ) as f:

            # as_completed与gather不同：
            # 谁先完成就先处理谁的结果。
            for completed, task in enumerate(
                asyncio.as_completed(tasks),
                1
            ):

                result = await task

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                # flush将Python缓冲区中的内容写出。
                # 这不是数据库级别的持久化保证，
                # 但能够减少程序异常退出时的数据丢失。
                f.flush()

                print(
                    f"[{completed}/{len(samples)}] "
                    f"{result['id']} "
                    f"{result['status']}"
                )

    finally:

        # 如果评测被中断，
        # 取消尚未完成的客户端任务。
        for task in tasks:
            if not task.done():
                task.cancel()

        await asyncio.gather(
            *tasks,
            return_exceptions=True
        )


async def score_dataset(
    run_dir,
    judge=None,
    scorer_version="v1"
):
    """
    第二阶段：读取原始推理结果并执行评分。

    不依赖被测模型服务，因此规则评分器
    可以在没有GPU的环境中独立执行。
    """

    run_dir = Path(run_dir)

    samples = load_jsonl(
        run_dir / "dataset.jsonl"
    )

    raw_records = load_jsonl(
        run_dir / "raw.jsonl"
    )

    # as_completed导致结果保存顺序不固定，
    # 因此通过样本ID建立映射。
    raw_map = {
        row["id"]: row
        for row in raw_records
    }

    if len(raw_map) != len(raw_records):
        raise ValueError("原始结果存在重复ID")

    results = []

    for sample in samples:

        sample_id = sample["id"]

        raw = raw_map.get(sample_id)

        result = {
            "id": sample_id,
            "category": sample["category"],
            "scorer": sample["scorer"],
            "status": "inference_error",
            "passed": None
        }

        if raw is None:

            result["error"] = "Missing inference"

        elif raw["status"] != "ok":

            result["error"] = raw["error"]

        else:

            result["content"] = raw["content"]

            result["usage"] = raw.get("usage", {})
            result["latency"] = raw["latency"]

            result["finish_reason"] = raw.get(
                "finish_reason"
            )

            try:

                if sample["scorer"] == "llm_judge":

                    if judge is None:
                        raise ValueError(
                            "未配置Judge模型"
                        )

                    scores = await judge.score(
                        sample,
                        raw["content"]
                    )

                else:

                    scores = score_answer(
                        raw["content"],
                        sample
                    )

                result.update(scores)
                result["status"] = "ok"

            except Exception as e:

                # 评分器自身故障不能简单算作模型答错。
                result["status"] = "scoring_error"

                result["error"] = (
                    f"{type(e).__name__}: {e}"
                )

        results.append(result)

    # 不同评分器版本的结果分别保存，
    # 便于对同一批模型输出重新评分。
    save_jsonl(
        run_dir / f"scored_{scorer_version}.jsonl",
        results
    )

    return results