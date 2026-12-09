import pytest

from agents.tasks import build_tasks
from agents.environment import OrderEnvironment

from tracing.replay import (
    ReplayEnvironment,
    ReplayDivergence
)

from tracing.fault_injection import FaultEnvironment


@pytest.fixture
def historical_trace():
    """
    构造一条确定性的历史执行轨迹。

    不调用LLM，直接执行模拟业务工具，
    为回放系统提供可靠的测试输入。
    """

    task = build_tasks()[1]

    env = OrderEnvironment(
        task["initial_state"],
        task["user_id"]
    )

    events = []

    for name in [
        "get_order",
        "cancel_order"
    ]:

        arguments = {
            "order_id": "O1001"
        }

        before = env.snapshot()

        result = env.execute(
            name,
            arguments
        )

        events.append({
            "type": "tool",
            "name": name,
            "arguments": arguments,
            "result": result,
            "state_before": before,
            "state_after": env.snapshot()
        })

    return task, events


def test_exact_replay(
    historical_trace,
    monkeypatch
):
    """
    验证回放能够正确复现工具结果和环境状态，
    并且不会真正执行历史上的取消订单操作。
    """

    task, events = historical_trace

    def forbidden_execution(*args, **kwargs):

        pytest.fail("回放期间不允许真实执行取消订单")

    monkeypatch.setattr(
        OrderEnvironment,
        "cancel_order",
        forbidden_execution
    )

    env = ReplayEnvironment(
        task["initial_state"],
        task["user_id"],
        events
    )

    for event in events:

        result = env.execute(
            event["name"],
            event["arguments"]
        )

        assert result == event["result"]

    # 验证模拟环境状态与历史最终状态一致
    assert env.snapshot() == (
        task["expected_state"]
    )

    assert env.verify_complete() is True


def test_argument_divergence(
    historical_trace
):
    """
    验证工具参数不同的时候，
    回放系统不会错误返回历史响应。
    """

    task, events = historical_trace

    env = ReplayEnvironment(
        task["initial_state"],
        task["user_id"],
        events
    )

    with pytest.raises(ReplayDivergence):

        env.execute(
            "get_order",
            {"order_id": "O9999"}
        )

    # 匹配失败不能消费历史事件。
    assert env.cursor == 0

    # 环境状态也不能发生变化。
    assert env.snapshot() == (
        task["initial_state"]
    )


def test_incomplete_replay(
    historical_trace
):
    """
    验证Agent提前结束时，
    回放系统能够识别尚未消费的历史事件。
    """

    task, events = historical_trace

    env = ReplayEnvironment(
        task["initial_state"],
        task["user_id"],
        events
    )

    env.execute(
        "get_order",
        {"order_id": "O1001"}
    )

    # 历史轨迹还有一次取消订单操作
    assert env.verify_complete() is False


def test_fault_only_once():

    task = build_tasks()[1]

    arguments = {
        "order_id": "O1001"
    }

    env = FaultEnvironment(
        task["initial_state"],
        task["user_id"],
        target_arguments=arguments
    )

    before = env.snapshot()

    # 第一次调用应该触发故障
    first = env.execute(
        "get_order",
        arguments
    )

    assert first["error"] == (
        "temporary_unavailable"
    )

    assert first["retryable"] is True

    # 故障发生前后，业务状态不能变化。
    assert env.snapshot() == before

    # 第二次调用应该恢复正常。
    second = env.execute(
        "get_order",
        arguments
    )

    assert second["ok"] is True

    assert env.trigger_count == 1