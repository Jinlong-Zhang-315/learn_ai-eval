import json
import time
import pytest


pytestmark = pytest.mark.live


def test_stream_response(api_client, payload):
    """
    验证流式响应的协议正确性和完整性。

    测试目标：
    1. HTTP状态码正确
    2. 响应类型为SSE
    3. 每个数据事件可以解析为JSON
    4. 存在有效的生成内容
    5. 存在结束原因
    6. 收到[DONE]结束标记
    """

    payload["stream"] = True

    # 保存模型逐步生成的文本
    content_parts = []

    # 记录推理模型可能产生的独立推理内容
    reasoning_parts = []

    finish_reason = None
    received_done = False

    # 记录收到的JSON事件数量
    chunk_count = 0

    start_time = time.perf_counter()

    first_content_time = None

    # 使用stream而非普通post，
    # 避免客户端等待所有数据接收完毕才返回
    with api_client.stream(
        "POST",
        "chat/completions",
        json=payload
    ) as response:

        assert response.status_code == 200

        assert "text/event-stream" in response.headers[
            "content-type"
        ]

        # 按行读取响应，而不是一次读取整个响应体
        for line in response.iter_lines():

            # 跳过空行、注释等非数据行
            if not line.startswith("data:"):
                continue

            # 去掉SSE协议中的data:前缀
            raw_data = line[5:].strip()

            # [DONE]是Chat Completions流式结束标记，
            # 它不是JSON，因此必须先单独处理
            if raw_data == "[DONE]":
                received_done = True
                break

            # 将当前数据事件解析为JSON对象
            chunk = json.loads(raw_data)

            chunk_count += 1

            # HTTP 200之后仍可能收到流式错误事件
            assert "error" not in chunk, chunk

            assert chunk["object"] == (
                "chat.completion.chunk"
            )

            # 某些usage事件的choices可能为空，
            # 所以不能直接访问choices[0]
            for choice in chunk["choices"]:

                assert choice["index"] == 0

                delta = choice.get("delta", {})

                text = delta.get("content")

                # 兼容部分vLLM推理模型的独立推理字段
                reasoning = (
                    delta.get("reasoning_content")
                    or delta.get("reasoning")
                )

                if reasoning:
                    reasoning_parts.append(reasoning)

                # 第一个SSE事件可能只有role字段，
                # 并不代表已经收到正文内容
                if text:

                    if first_content_time is None:
                        first_content_time = (
                            time.perf_counter()
                        )

                    content_parts.append(text)

                # finish_reason通常只在生成结束时出现
                reason = choice.get("finish_reason")

                if reason is not None:
                    finish_reason = reason

    end_time = time.perf_counter()

    # 拼接增量内容，得到最终回答
    full_text = "".join(content_parts)

    # 检查响应是否正常结束
    assert received_done, "未收到[DONE]结束标记"

    assert chunk_count > 0

    assert finish_reason in {
        "stop",
        "length",
        "content_filter"
    }

    assert full_text or reasoning_parts, (
        "未收到任何正文或推理内容"
    )

    print(f"\n生成内容: {full_text}")
    print(f"Chunk数量: {chunk_count}")
    print(f"结束原因: {finish_reason}")

    if first_content_time is not None:

        # 这里统计的是首个非空正文片段到达时间，
        # 不一定等于推理模型真正的首Token延迟
        first_text_latency = (
            first_content_time - start_time
        )

        print(
            f"首正文延迟: "
            f"{first_text_latency:.3f}s"
        )

    print(
        f"端到端延迟: "
        f"{end_time - start_time:.3f}s"
    )