import pytest


# 当前文件中的所有测试都需要访问真实模型服务
pytestmark = pytest.mark.live


def test_response_schema(api_client, payload):
    """
    验证非流式响应是否符合基本协议约定。

    这里不关心模型回答得是否正确，
    只关心接口是否正常、响应结构是否合法。
    """

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    # 第一层：验证HTTP状态码
    assert response.status_code == 200, response.text

    # 第二层：验证响应内容类型
    assert "application/json" in response.headers[
        "content-type"
    ]

    data = response.json()

    # 第三层：检查必需字段是否存在
    required_fields = {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage"
    }

    assert required_fields.issubset(data.keys())

    # 第四层：检查字段类型及基本语义
    assert isinstance(data["id"], str)
    assert data["id"]
    assert data["object"] == "chat.completion"
    assert isinstance(data["created"], int)

    # 默认情况下只生成一个候选结果
    assert isinstance(data["choices"], list)
    assert len(data["choices"]) == 1

    choice = data["choices"][0]

    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"

    # 本用例是普通文本请求，不涉及工具调用
    assert isinstance(
        choice["message"]["content"],
        str
    )

    assert choice["finish_reason"] in {
        "stop",
        "length",
        "content_filter"
    }


def test_token_usage(api_client, payload):
    """
    验证Token统计字段的类型与内部一致性。

    Token统计关系到计费、资源评估和性能分析，
    因此不能只检查usage字段是否存在。
    """

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    assert response.status_code == 200, response.text

    usage = response.json()["usage"]

    prompt_tokens = usage["prompt_tokens"]
    completion_tokens = usage["completion_tokens"]
    total_tokens = usage["total_tokens"]

    # Token数量必须为非负整数
    assert type(prompt_tokens) is int
    assert type(completion_tokens) is int
    assert type(total_tokens) is int

    assert prompt_tokens > 0
    assert completion_tokens >= 0

    # 总Token数应当等于输入与输出Token数之和
    assert total_tokens == (
        prompt_tokens + completion_tokens
    )


@pytest.mark.parametrize(
    "temperature, n, expected_status",
    [
        # 贪心采样：只允许生成一个候选结果
        (0, 1, 200),
        (0, 2, 400),
        (0, 3, 400),

        # 随机采样：允许生成多个候选结果
        (0.7, 1, 200),
        (0.7, 2, 200),
        (0.7, 3, 200),
    ]
)
def test_multiple_choices(
    api_client,
    payload,
    temperature,
    n,
    expected_status
):
    """
    验证temperature与n之间的组合约束。

    不仅测试合法的参数组合，
    还验证非法组合是否被服务端正确拒绝。
    """

    payload["temperature"] = temperature
    payload["n"] = n

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    # 检查服务端行为是否符合预期
    assert response.status_code == expected_status, (
        response.text
    )

    data = response.json()

    if expected_status == 200:

        # 合法请求：验证候选结果数量
        choices = data["choices"]

        assert len(choices) == n

        # 验证候选结果索引完整且不重复
        indexes = {
            choice["index"]
            for choice in choices
        }

        assert indexes == set(range(n))

    else:

        # 非法请求：验证错误原因确实是
        # 贪心采样与n之间的参数约束，
        # 而不是其他无关的参数错误
        assert "error" in data

        message = data["error"]["message"]

        assert "greedy sampling" in message.lower()
        assert "n must be 1" in message.lower()

@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {"model": "nonexistent-model"},
            id="invalid-model"
        ),
        pytest.param(
            {"temperature": -0.01},
            id="negative-temperature"
        ),
        pytest.param(
            {"temperature": 2.01},
            id="temperature-overflow"
        ),
        pytest.param(
            {"top_p": -0.1},
            id="negative-top-p"
        ),
        pytest.param(
            {"top_p": 1.1},
            id="top-p-overflow"
        ),
        pytest.param(
            {"max_tokens": -1},
            id="negative-max-tokens"
        ),
        pytest.param(
            {"messages": 123},
            id="invalid-messages-type"
        ),
        pytest.param(
            {"n": 0},
            id="zero-choices"
        )
    ]
)
def test_invalid_parameters(
    api_client,
    payload,
    overrides
):
    """
    使用参数化测试验证非法输入。

    每个overrides都会产生一个独立的测试用例，
    并覆盖默认请求中的对应参数。
    """

    payload.update(overrides)

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    # 首先验证非法输入不会导致服务端崩溃
    assert response.status_code in {
        400, 404, 422
    }, response.text

    # 验证错误响应可被客户端解析
    error_data = response.json()

    assert isinstance(error_data, dict)

    # 不同兼容服务可能采用不同的错误封装格式
    assert (
        "error" in error_data
        or "detail" in error_data
        or "message" in error_data
    )


def test_missing_required_field(
    api_client,
    payload
):
    """
    验证缺少必需字段messages时，
    服务端能够正确拒绝非法请求。
    """

    payload.pop("messages")

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    assert response.status_code in {
        400, 422
    }, response.text


@pytest.mark.parametrize(
    "temperature",
    [0, 0.01, 1.99, 2]
)
def test_valid_temperature(
    api_client,
    payload,
    temperature
):
    """
    边界值测试：验证合法边界不会被错误拒绝。
    """

    payload["temperature"] = temperature

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    assert response.status_code == 200, response.text

def test_default_model(
    api_client,
    api_config,
    payload
):
    """
    验证省略model字段时的默认模型选择行为。

    当前测试环境只部署了一个目标模型，
    因此预期服务端自动选择该模型。
    """

    # 删除模型名称，测试默认路由逻辑
    payload.pop("model")

    response = api_client.post(
        "chat/completions",
        json=payload
    )

    # 当前vLLM服务支持省略model
    assert response.status_code == 200, (
        response.text
    )

    data = response.json()

    # 验证服务端实际选择了预期的默认模型
    assert data["model"] == api_config["model"]

    # 验证模型正常完成了推理请求
    assert len(data["choices"]) == 1

    assert isinstance(
        data["choices"][0]["message"]["content"],
        str
    )