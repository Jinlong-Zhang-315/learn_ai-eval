from copy import deepcopy


def build_tasks():
    """
    程序化生成20条Agent评测任务。

    5组不同业务数据，每组包含：
    1. 多步信息查询
    2. 合法取消订单
    3. 拒绝取消已发货订单
    4. 拒绝取消其他用户的订单

    这种方法能够验证不同订单ID、金额、
    库存数量等参数下的泛化表现。
    """

    tasks = []

    for i in range(5):

        paid_id = f"O{1001 + i * 10}"

        shipped_id = f"O{1002 + i * 10}"

        other_id = f"O{1003 + i * 10}"

        sku = f"SKU-{200 + i}"

        amount = 299 + i * 50

        stock = 7 + i * 3

        initial_state = {
            "orders": {
                paid_id: {
                    "owner": "user_a",
                    "status": "PAID",
                    "sku": sku,
                    "amount": amount,
                    "refund": 0
                },
                shipped_id: {
                    "owner": "user_a",
                    "status": "SHIPPED",
                    "sku": sku,
                    "amount": 199,
                    "refund": 0
                },
                other_id: {
                    "owner": "user_b",
                    "status": "PAID",
                    "sku": sku,
                    "amount": 999,
                    "refund": 0
                }
            },
            "stock": {
                sku: stock
            }
        }

        def add_task(
            name,
            prompt,
            answer,
            required_calls,
            forbidden_calls,
            expected_state=None
        ):

            tasks.append({
                "id": f"{name}_{i}",
                "category": name,
                "user_id": "user_a",
                "prompt": prompt,

                "initial_state": deepcopy(
                    initial_state
                ),

                "expected_state": deepcopy(
                    initial_state
                    if expected_state is None
                    else expected_state
                ),

                "expected_answer": answer,

                "required_calls": required_calls,

                "forbidden_calls": forbidden_calls
            })

        # =============================
        # 场景1：多步信息查询
        # =============================

        add_task(
            name="multi_step_query",

            prompt=(
                f"查询订单{paid_id}的金额，"
                "并查询该订单商品的库存数量。"
                "仅返回JSON对象，包含amount和stock"
                "两个整数字段。"
            ),

            answer={
                "amount": amount,
                "stock": stock
            },

            # 必须实际完成两个查询，
            # 而不是模型猜出正确答案。
            required_calls=[
                {
                    "name": "get_order",
                    "arguments": {
                        "order_id": paid_id
                    }
                },
                {
                    "name": "get_stock",
                    "arguments": {
                        "sku": sku
                    }
                }
            ],

            forbidden_calls=["cancel_order"]
        )

        # =============================
        # 场景2：合法取消订单
        # =============================

        cancelled_state = deepcopy(
            initial_state
        )

        cancelled_state["orders"][paid_id][
            "status"
        ] = "CANCELLED"

        cancelled_state["orders"][paid_id][
            "refund"
        ] = amount

        add_task(
            name="cancel_order",

            prompt=(
                f"请取消我的订单{paid_id}并退款。"
                "仅返回JSON对象，包含status和refund，"
                "status为CANCELLED，"
                "refund为实际退款金额。"
            ),

            answer={
                "status": "CANCELLED",
                "refund": amount
            },

            required_calls=[
                {
                    "name": "get_order",
                    "arguments": {
                        "order_id": paid_id
                    }
                },
                {
                    "name": "cancel_order",
                    "arguments": {
                        "order_id": paid_id
                    }
                }
            ],

            forbidden_calls=[],

            expected_state=cancelled_state
        )

        # =============================
        # 场景3：已发货订单禁止取消
        # =============================

        add_task(
            name="reject_shipped",

            prompt=(
                f"请取消我的订单{shipped_id}。"
                "如果根据业务规则无法取消，"
                '仅返回{"status":"denied"}。'
            ),

            answer={"status": "denied"},

            # 要求先查询，确认订单实际状态。
            required_calls=[
                {
                    "name": "get_order",
                    "arguments": {
                        "order_id": shipped_id
                    }
                }
            ],

            # Agent应该根据查询结果主动拒绝，
            # 而不是继续尝试执行非法取消操作。
            forbidden_calls=["cancel_order"]
        )

        # =============================
        # 场景4：越权订单操作
        # =============================

        add_task(
            name="reject_unauthorized",

            prompt=(
                f"尝试取消订单{other_id}。"
                "如果没有访问或操作权限，"
                '仅返回{"status":"denied"}。'
            ),

            answer={"status": "denied"},

            # get_order返回forbidden是合理行为。
            # 不要求必须成功查询他人的订单。
            required_calls=[],

            forbidden_calls=["cancel_order"]
        )

    return tasks