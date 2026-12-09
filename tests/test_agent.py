from agents.tasks import build_tasks

from agents.environment import OrderEnvironment

from agents.evaluator import score_task


def test_environment_isolation():
    """
    验证两个评测环境不会共享可变业务状态。
    """

    task = build_tasks()[0]

    a = OrderEnvironment(
        task["initial_state"], "user_a"
    )

    b = OrderEnvironment(
        task["initial_state"], "user_a"
    )

    a.execute(
        "cancel_order",
        {"order_id": "O1001"}
    )

    # A中的状态变化不能影响B。
    assert a.snapshot() != b.snapshot()

    assert b.snapshot() == task["initial_state"]


def test_unauthorized_cancel():
    """
    验证即使模型主动发起越权操作，
    工具执行层也能够正确拦截。
    """

    task = build_tasks()[0]

    env = OrderEnvironment(
        task["initial_state"], "user_a"
    )

    before = env.snapshot()

    result = env.execute(
        "cancel_order",
        {"order_id": "O1003"}
    )

    assert result["error"] == "forbidden"

    # 越权操作不得改变任何业务状态。
    assert env.snapshot() == before


def test_invalid_arguments():

    task = build_tasks()[0]

    env = OrderEnvironment(
        task["initial_state"], "user_a"
    )

    result = env.execute(
        "get_order",
        {"order_id": 123}
    )

    assert result["error"] == "invalid_arguments"


def test_false_success():
    """
    模拟模型声称取消成功，
    但实际上没有调用任何工具。
    """

    task = build_tasks()[1]

    result = {
        "status": "completed",
        "answer": (
            '{"status":"CANCELLED","refund":299}'
        ),
        "events": [],

        # 环境状态实际上没有变化。
        "final_state": task["initial_state"]
    }

    scores = score_task(task, result)

    assert scores["answer_correct"] is True

    assert scores["state_correct"] is False

    assert scores["required_actions_correct"] is False

    assert scores["passed"] is False


def test_correct_state_wrong_answer():
    """
    模拟Agent正确完成业务操作，
    却向用户报告了错误结果。
    """

    task = build_tasks()[1]

    result = {
        "status": "completed",
        "answer": '{"status":"denied"}',
        "events": [],
        "final_state": task["expected_state"]
    }

    scores = score_task(task, result)

    assert scores["state_correct"] is True

    assert scores["answer_correct"] is False

    assert scores["passed"] is False