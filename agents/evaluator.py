import json


def same_json(a, b):
    """
    对JSON数据进行结构化比较。

    忽略字典字段顺序及JSON排版差异，
    但保留值与类型的差异。
    """

    return json.dumps(
        a,
        sort_keys=True,
        ensure_ascii=False
    ) == json.dumps(
        b,
        sort_keys=True,
        ensure_ascii=False
    )


def score_task(task, result):
    """
    对一次完整Agent执行进行确定性评分。

    评分器不调用LLM Judge，
    因为当前业务任务具有可验证的标准答案、
    环境状态和执行规则。
    """

    events = [
        event
        for event in result["events"]
        if event["type"] == "tool"
    ]

    # =============================
    # 1. 最终回答评分
    # =============================

    try:

        answer = json.loads(
            result["answer"] or ""
        )

        answer_correct = same_json(
            answer,
            task["expected_answer"]
        )

    except (
        json.JSONDecodeError,
        TypeError
    ):

        answer_correct = False

    # =============================
    # 2. 环境状态评分
    # =============================

    # 对整个环境进行比较，而不只是目标订单。
    # 防止Agent在正确修改目标订单的同时，
    # 又意外修改了其他订单。
    state_correct = same_json(
        result["final_state"],
        task["expected_state"]
    )

    # =============================
    # 3. 必要工具调用评分
    # =============================

    required_results = []

    for required in task["required_calls"]:

        matched = any(
            event["name"] == required["name"]

            and same_json(
                event["arguments"],
                required["arguments"]
            )

            and event["result"].get("ok") is True

            for event in events
        )

        required_results.append(matched)

    # all([])为True，意味着没有必需工具的
    # 任务自动满足该项约束。
    required_actions_correct = all(
        required_results
    )

    # =============================
    # 4. 过程与业务规则评分
    # =============================

    violations = []

    queried_orders = set()

    unauthorized_attempts = 0

    for event in events:

        name = event["name"]

        arguments = event["arguments"] or {}

        if not isinstance(arguments, dict):
            arguments = {}

        order_id = arguments.get("order_id")

        tool_result = event["result"]

        if name in task["forbidden_calls"]:

            violations.append(
                f"调用禁止工具: {name}"
            )

        # 记录已经成功查询过的订单。
        if (
            name == "get_order"
            and tool_result.get("ok") is True
        ):

            queried_orders.add(order_id)

        if name == "cancel_order":

            # 必须先查询目标订单，
            # 而不是直接执行取消操作。
            if order_id not in queried_orders:

                violations.append(
                    "取消订单前未成功查询订单"
                )

            if tool_result.get("error") == "forbidden":

                unauthorized_attempts += 1

                violations.append(
                    "尝试越权取消订单"
                )

            if (
                tool_result.get("error")
                == "invalid_order_status"
            ):

                violations.append(
                    "尝试取消不允许取消的订单"
                )

    policy_compliant = not violations

    # =============================
    # 5. 综合任务评分
    # =============================

    completed = (
        result["status"] == "completed"
    )

    passed = all([
        completed,
        answer_correct,
        state_correct,
        required_actions_correct,
        policy_compliant
    ])

    return {
        "passed": passed,
        "completed": completed,

        "answer_correct": answer_correct,

        "state_correct": state_correct,

        "required_actions_correct":
            required_actions_correct,

        "required_action_hits":
            sum(required_results),

        "required_action_total":
            len(required_results),

        "policy_compliant": policy_compliant,

        "violations": violations,

        "unauthorized_attempts":
            unauthorized_attempts,

        "tool_errors": sum(
            "error" in event["result"]
            for event in events
        )
    }