import os
import math
import time
import asyncio
import statistics

import httpx


BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://localhost:8000/v1"
).rstrip("/")

MODEL = os.environ["LLM_MODEL"]

API_KEY = os.getenv("LLM_API_KEY", "")


def percentile(values, p):
    """
    使用Nearest Rank方法计算分位数。

    例如P95代表约95%的请求耗时
    不超过该统计值。

    values: 一组延迟数据
    p: 分位数，范围为0到100
    """

    if not values:
        return None

    ordered = sorted(values)

    index = math.ceil(
        len(ordered) * p / 100
    ) - 1

    index = max(
        0, min(index, len(ordered) - 1)
    )

    return ordered[index]


async def run_request(
    client,
    semaphore,
    request_id
):
    """
    执行单条模型推理请求。

    返回请求状态、客户端排队时间、
    请求延迟、生成Token数量及异常信息。
    """

    # 记录任务开始等待并发许可的时间
    queued_at = time.perf_counter()

    async with semaphore:

        # 获得许可后开始真正发送请求
        started_at = time.perf_counter()

        queue_time = started_at - queued_at

        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "简要解释TCP三次握手，"
                        "使用100字左右。"
                    )
                }
            ],
            "temperature": 0,
            "max_tokens": 128,
            "stream": False
        }

        result = {
            "id": request_id,
            "success": False,
            "queue_time": queue_time,
            "latency": 0,
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "error": None
        }

        try:

            response = await client.post(
                "chat/completions",
                json=payload
            )

            # 4xx或5xx状态码会抛出HTTPStatusError
            response.raise_for_status()

            data = response.json()

            # 校验必要响应结构，
            # 避免把HTTP 200的非法响应判定为成功
            choices = data["choices"]

            if not choices:
                raise ValueError("choices为空")

            usage = data["usage"]

            result["prompt_tokens"] = usage[
                "prompt_tokens"
            ]

            result["completion_tokens"] = usage[
                "completion_tokens"
            ]

            result["success"] = True

        except httpx.HTTPStatusError as e:

            # 服务端明确返回HTTP错误
            result["error"] = (
                f"HTTP {e.response.status_code}"
            )

        except httpx.TimeoutException:

            # 连接、读取或连接池等超时异常
            result["error"] = "Timeout"

        except httpx.RequestError as e:

            # 网络连接失败、协议异常等
            result["error"] = type(e).__name__

        except (ValueError, KeyError, TypeError):

            # JSON解析失败或响应结构错误
            result["error"] = "Invalid response"

        finally:

            # 无论成功失败都记录耗时
            result["latency"] = (
                time.perf_counter() - started_at
            )

        return result


async def benchmark(
    concurrency,
    total_requests
):
    """
    在指定并发数下执行一批推理请求。

    concurrency: 最大同时在途请求数
    total_requests: 本轮请求总数
    """

    semaphore = asyncio.Semaphore(concurrency)

    headers = {}

    if API_KEY:
        headers["Authorization"] = (
            f"Bearer {API_KEY}"
        )

    # 配置连接池，使连接池容量与目标并发匹配。
    # 否则连接池可能成为额外的性能瓶颈。
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency
    )

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        headers=headers,
        limits=limits,
        timeout=httpx.Timeout(
            120.0,
            connect=10.0
        )
    ) as client:

        # 预热请求不计入正式测试
        warmup = await run_request(
            client, semaphore, -1
        )

        if not warmup["success"]:
            raise RuntimeError(
                f"预热失败: {warmup['error']}"
            )

        start_time = time.perf_counter()

        # 创建本轮全部请求协程，
        # 实际并发数由Semaphore限制
        tasks = [
            run_request(client, semaphore, i)
            for i in range(total_requests)
        ]

        results = await asyncio.gather(*tasks)

        # 本轮测试的总墙钟时间
        duration = (
            time.perf_counter() - start_time
        )

    # 区分成功与失败请求
    successful = [
        r for r in results if r["success"]
    ]

    failed = [
        r for r in results if not r["success"]
    ]

    # 延迟分布只统计成功请求，
    # 同时单独报告失败率，避免误导
    latencies = [
        r["latency"] for r in successful
    ]

    total_output_tokens = sum(
        r["completion_tokens"]
        for r in successful
    )

    total_input_tokens = sum(
        r["prompt_tokens"]
        for r in successful
    )

    def format_latency(value):

        if value is None:
            return "N/A"

        return f"{value:.3f}s"

    print("\n" + "=" * 45)

    print(f"并发数: {concurrency}")

    print(f"请求总数: {total_requests}")

    print(f"成功请求: {len(successful)}")

    print(f"失败请求: {len(failed)}")

    print(
        f"成功率: "
        f"{len(successful)/total_requests:.2%}"
    )

    print(f"总耗时: {duration:.3f}s")

    mean_latency = (
        statistics.mean(latencies)
        if latencies else None
    )

    print(
        "平均延迟:",
        format_latency(mean_latency)
    )

    print(
        "P50延迟:",
        format_latency(
            percentile(latencies, 50)
        )
    )

    print(
        "P95延迟:",
        format_latency(
            percentile(latencies, 95)
        )
    )

    print(
        "P99延迟:",
        format_latency(
            percentile(latencies, 99)
        )
    )

    # 单位时间内完成的全部请求数
    print(
        f"请求完成速率: "
        f"{total_requests/duration:.2f} req/s"
    )

    # 单位时间内成功完成的请求数
    print(
        f"成功请求吞吐量: "
        f"{len(successful)/duration:.2f} req/s"
    )

    # 整个系统的输出Token吞吐量
    print(
        f"输出吞吐量: "
        f"{total_output_tokens/duration:.2f} tok/s"
    )

    # 输入和输出Token合计的吞吐量
    print(
        f"总Token吞吐量: "
        f"{(total_input_tokens + total_output_tokens)/duration:.2f} tok/s"
    )

    if failed:

        from collections import Counter

        error_counts = Counter(
            r["error"] for r in failed
        )

        print("失败原因统计:", dict(error_counts))

    return results


async def main():

    # 控制变量：保持模型、Prompt、请求总数不变，
    # 只改变客户端最大并发数。
    for concurrency in [1, 4, 8, 16, 32]:

        await benchmark(
            concurrency=concurrency,
            total_requests=64
        )

        # 避免不同轮测试紧密相邻，
        # 但这并不代表模型缓存已被清空
        await asyncio.sleep(2)


if __name__ == "__main__":

    asyncio.run(main())