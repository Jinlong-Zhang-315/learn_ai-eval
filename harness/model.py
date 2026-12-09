import asyncio
import time

import httpx


class OpenAIModel:

    def __init__(
        self,
        client,
        model,
        temperature=0,
        max_tokens=2048,
        max_retries=2
    ):
        """
        client: 共享的HTTPX异步客户端
        model: 模型服务中的模型ID
        max_retries: 首次失败后允许的重试次数
        """

        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    async def generate(self, messages):
        """
        调用OpenAI兼容接口。

        返回统一格式的模型响应，
        不负责判断模型答案是否正确。
        """

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False
        }

        start = time.perf_counter()

        errors = []

        # max_retries=2意味着最多调用3次，
        # 包含首次请求和两次重试。
        for attempt in range(
            self.max_retries + 1
        ):

            retryable = False

            try:

                response = await self.client.post(
                    "chat/completions",
                    json=payload
                )

                response.raise_for_status()

                data = response.json()

                choice = data["choices"][0]

                message = choice["message"]

                content = message.get("content")

                # 当前Harness针对纯文本任务，
                # 工具调用响应将在明天扩展。
                if not isinstance(content, str):
                    raise ValueError(
                        "模型未返回有效文本"
                    )

                return {
                    "status": "ok",
                    "content": content,

                    # 保存模型返回的原始JSON，
                    # 便于后续重新解析和评分。
                    "raw_response": data,

                    "finish_reason": choice.get(
                        "finish_reason"
                    ),

                    "usage": data.get("usage") or {},

                    # 记录所有尝试及退避带来的总耗时
                    "latency": (
                        time.perf_counter() - start
                    ),

                    "attempts": attempt + 1,

                    "previous_errors": errors
                }

            except httpx.HTTPStatusError as e:

                code = e.response.status_code

                errors.append(f"HTTP {code}")

                # 只对可能恢复的服务端异常重试。
                # 非法参数、鉴权错误等不应盲目重试。
                retryable = code in {
                    429, 500, 502, 503, 504
                }

            except httpx.RequestError as e:

                # 连接异常、网络超时等
                errors.append(type(e).__name__)

                retryable = isinstance(
                    e,
                    (
                        httpx.TimeoutException,
                        httpx.NetworkError,
                        httpx.RemoteProtocolError
                    )
                )

            except (
                ValueError, KeyError,
                IndexError, TypeError
            ) as e:

                # 非法JSON或响应结构错误，
                # 单独记录，不无条件重试。
                errors.append(
                    f"InvalidResponse: {e}"
                )

            if (
                not retryable
                or attempt == self.max_retries
            ):

                break

            # 指数退避：0.5秒、1秒……
            # 避免服务异常时立即重复施加负载。
            await asyncio.sleep(
                0.5 * (2 ** attempt)
            )

        return {
            "status": "error",
            "error": errors[-1],
            "previous_errors": errors,
            "attempts": attempt + 1,
            "latency": (
                time.perf_counter() - start
            )
        }