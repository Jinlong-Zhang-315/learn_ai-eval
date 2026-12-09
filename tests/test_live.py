
import pytest
from scorer import exact_match


@pytest.mark.live
@pytest.mark.smoke
def test_model_available(live_client):
    answer = live_client.chat("你好")
    assert isinstance(answer, str)
    assert len(answer.strip()) > 0


@pytest.mark.live
@pytest.mark.parametrize(
    "question, expected",
    [
        ("1+1等于几？", "2"),
        ("3乘以5等于几？", "15"),
        ("100减去37等于几？", "63"),
        ("144除以12等于几？", "12"),
        ("2的8次方等于几？", "256"),
    ]
)
def test_model_math(live_client, question, expected):

    prompt = f"{question} 只输出最终数字，不要解释。"

    answer = live_client.chat(prompt)

    assert exact_match(answer, expected) == 1, (
        f"question={question}, "
        f"expected={expected}, "
        f"actual={answer}"
    )
