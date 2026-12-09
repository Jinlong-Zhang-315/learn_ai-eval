import os
import pytest
import httpx


@pytest.fixture(scope="session")
def api_config():
    """
    管理真实模型服务的测试配置。

    session作用域意味着整个测试过程中只读取一次配置。
    使用环境变量避免将服务器地址和API Key硬编码到代码中。
    """

    model = os.getenv("LLM_MODEL")

    if not model:
        pytest.skip("未设置 LLM_MODEL")

    return {
        "base_url": os.getenv(
            "LLM_BASE_URL",
            "http://localhost:8000/v1"
        ).rstrip("/"),

        "model": model,

        # 本地vLLM如果未开启鉴权，可以不设置API Key
        "api_key": os.getenv("LLM_API_KEY", "")
    }


@pytest.fixture(scope="session")
def api_client(api_config):
    """
    创建整个测试会话共享的HTTP客户端。

    HTTPX Client内部维护连接池，可以复用TCP连接，
    避免每次请求都重新建立连接。
    """

    headers = {}

    if api_config["api_key"]:
        headers["Authorization"] = (
            f"Bearer {api_config['api_key']}"
        )

    with httpx.Client(
        base_url=api_config["base_url"],
        headers=headers,
        timeout=httpx.Timeout(
            120.0,
            connect=10.0
        )
    ) as client:

        # 将客户端提供给测试函数使用
        yield client

    # 退出with后自动关闭连接池


@pytest.fixture
def payload(api_config):
    """
    每个测试函数获得独立的请求数据。

    必须使用function作用域，避免一个测试修改payload后，
    影响其他测试用例，造成测试状态污染。
    """

    return {
        "model": api_config["model"],
        "messages": [
            {
                "role": "user",
                "content": "计算1+1，只输出数字。"
            }
        ],
        "temperature": 0,
        "max_tokens": 128,
        "stream": False
    }