import pytest


pytestmark = pytest.mark.live


@pytest.mark.parametrize(
    "max_tokens",
    [1, 8, 16, 32, 64]
)
def test_max_output_tokens(
    api_client,
    payload,
    max_tokens
):
    """
    验证模型生成长度不会超过请求规定的Token预算。
    """

    payload["messages"] = [
        {
            "role": "user",
            "content": (
                "详细介绍操作系统的发展历史，"
                "至少写1000字。"
            )
        }
    ]

    # 使用明显需要长答案的Prompt，
    # 增加触发长度限制的可能性
    payload["max_tokens"] = max_tokens

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    assert response.status_code == 200, response.text

    data = response.json()

    actual_tokens = data["usage"][
        "completion_tokens"
    ]

    finish_reason = data["choices"][0][
        "finish_reason"
    ]

    # 核心断言：实际生成长度不能超过预算
    assert actual_tokens <= max_tokens

    if finish_reason == "length":

        # 在普通文本生成场景下，
        # 因长度限制停止通常意味着预算已经用尽。
        # 此断言需结合具体模型的Token统计规则。
        assert actual_tokens == max_tokens

    print(
        f"\n预算={max_tokens}, "
        f"实际={actual_tokens}, "
        f"结束原因={finish_reason}"
    )