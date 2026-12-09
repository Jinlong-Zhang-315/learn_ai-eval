import os
import json
import asyncio
import argparse

from pathlib import Path
from datetime import datetime, timezone

import httpx

from harness.dataset import (
    load_dataset,
    dataset_hash,
    save_jsonl
)

from harness.model import OpenAIModel
from harness.judge import LLMJudge
from harness.scorers import validate_sample

from harness.runner import (
    infer_dataset,
    score_dataset
)

from harness.report import summarize


RESULT_ROOT = Path("results/harness")


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def create_headers(api_key):

    if api_key:
        return {
            "Authorization": f"Bearer {api_key}"
        }

    return {}


async def run_inference(args):
    """
    创建新的评测实验并执行推理。

    每个实验保存独立的数据快照、配置和响应，
    不覆盖历史实验。
    """

    samples = load_dataset(args.dataset)

    # 在调用模型之前检查所有评分规则。
    for sample in samples:
        validate_sample(sample)

    model_name = os.environ["LLM_MODEL"]

    base_url = os.getenv(
        "LLM_BASE_URL",
        "http://localhost:8000/v1"
    ).rstrip("/")

    run_dir = RESULT_ROOT / args.name

    # 禁止直接覆盖已有实验目录。
    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    config = {
        "experiment": args.name,
        "model": model_name,
        "base_url": base_url,
        "system_prompt": args.system_prompt,
        "temperature": 0,
        "max_tokens": 2048,
        "max_retries": 2,
        "concurrency": args.concurrency,
        "dataset_hash": dataset_hash(samples),
        "sample_count": len(samples),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    # 保存数据快照，防止原始数据文件
    # 后续修改影响历史实验重新评分。
    save_jsonl(
        run_dir / "dataset.jsonl",
        samples
    )

    save_json(
        run_dir / "config.json",
        config
    )

    # API Key只用于请求鉴权，
    # 不写入实验配置文件。
    async with httpx.AsyncClient(
        base_url=base_url,
        headers=create_headers(
            os.getenv("LLM_API_KEY", "")
        ),
        timeout=httpx.Timeout(
            120.0,
            connect=10.0
        ),
        limits=httpx.Limits(
            max_connections=args.concurrency,
            max_keepalive_connections=args.concurrency
        )
    ) as client:

        model = OpenAIModel(
            client=client,
            model=model_name,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            max_retries=config["max_retries"]
        )

        await infer_dataset(
            samples=samples,
            model=model,
            system_prompt=args.system_prompt,
            concurrency=args.concurrency,
            output_path=run_dir / "raw.jsonl"
        )


async def run_scoring(args):
    """
    对已经存在的实验执行评分。

    规则评分无需启动模型服务。
    如果使用LLM Judge，则配置独立裁判模型。
    """

    run_dir = RESULT_ROOT / args.name

    samples = load_dataset(
        run_dir / "dataset.jsonl"
    )

    config = json.loads(
        (run_dir / "config.json").read_text(
            encoding="utf-8"
        )
    )

    if dataset_hash(samples) != config["dataset_hash"]:
        raise ValueError("实验数据快照已发生变化")

    needs_judge = any(
        sample["scorer"] == "llm_judge"
        for sample in samples
    )

    judge_config = None

    if needs_judge:

        judge_name = os.environ["JUDGE_MODEL"]

        judge_url = os.getenv(
            "JUDGE_BASE_URL",
            "http://localhost:8000/v1"
        )

        judge_config = {
            "model": judge_name,
            "base_url": judge_url,
            "temperature": 0,
            "max_tokens": 1024
        }

        async with httpx.AsyncClient(
            base_url=judge_url,
            headers=create_headers(
                os.getenv("JUDGE_API_KEY", "")
            ),
            timeout=120
        ) as client:

            judge = LLMJudge(
                OpenAIModel(
                    client=client,
                    model=judge_name,
                    temperature=0,
                    max_tokens=1024
                )
            )

            results = await score_dataset(
                run_dir,
                judge=judge,
                scorer_version=args.scorer_version
            )

    else:

        # 纯规则评分不需要访问模型服务
        results = await score_dataset(
            run_dir,
            scorer_version=args.scorer_version
        )

    report = summarize(results)

    report["scorer_version"] = args.scorer_version

    report["judge_config"] = judge_config

    save_json(
        run_dir / f"report_{args.scorer_version}.json",
        report
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        )
    )


def main():

    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # infer子命令：执行模型推理
    infer_parser = subparsers.add_parser("infer")

    infer_parser.add_argument(
        "--name",
        required=True
    )

    infer_parser.add_argument(
        "--dataset",
        default="datasets/business_eval.jsonl"
    )

    infer_parser.add_argument(
        "--system-prompt",
        default=""
    )

    infer_parser.add_argument(
        "--concurrency",
        type=int,
        default=8
    )

    # score子命令：独立执行评分
    score_parser = subparsers.add_parser("score")

    score_parser.add_argument(
        "--name",
        required=True
    )

    score_parser.add_argument(
        "--scorer-version",
        default="v1"
    )

    args = parser.parse_args()

    if args.command == "infer":

        if args.concurrency < 1:
            parser.error("并发数必须大于0")

        asyncio.run(run_inference(args))

    else:

        asyncio.run(run_scoring(args))


if __name__ == "__main__":
    main()