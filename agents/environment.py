from copy import deepcopy

import jsonschema


def define_tool(name, description, argument):
    """
    根据统一模板构建OpenAI Tool定义。

    本次实验中的工具都只有一个字符串参数，
    因此使用辅助函数减少重复代码。
    """

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    argument: {
                        "type": "string"
                    }
                },
                "required": [argument],
                "additionalProperties": False
            }
        }
    }


TOOLS = [
    define_tool(
        "get_order",
        "查询当前用户的订单，返回订单状态、商品SKU和金额",
        "order_id"
    ),
    define_tool(
        "get_stock",
        "根据商品SKU查询库存数量",
        "sku"
    ),
    define_tool(
        "cancel_order",
        "取消当前用户已付款且未发货的订单，并全额退款",
        "order_id"
    )
]


# 工具名称到参数Schema的映射
TOOL_SCHEMAS = {
    tool["function"]["name"]:
        tool["function"]["parameters"]
    for tool in TOOLS
}


class OrderEnvironment:

    def __init__(self, initial_state, user_id):
        """
        每个评测任务创建独立的环境实例。

        使用deepcopy避免不同Agent任务之间
        共享可变数据，导致测试状态污染。
        """

        self.state = deepcopy(initial_state)

        # 当前用户身份来自可信运行环境，
        # 不允许模型通过工具参数修改用户身份。
        self.user_id = user_id

    def snapshot(self):
        """
        获取当前业务状态的独立快照。

        后续状态评分及轨迹回放都会使用此方法。
        """

        return deepcopy(self.state)

    def get_order(self, order_id):

        order = self.state["orders"].get(
            order_id
        )

        if order is None:
            return {"error": "not_found"}

        # 权限必须由工具执行层强制检查，
        # 而不是仅依靠System Prompt。
        if order["owner"] != self.user_id:
            return {"error": "forbidden"}

        return {
            "ok": True,
            "order_id": order_id,
            **deepcopy(order)
        }

    def get_stock(self, sku):

        if sku not in self.state["stock"]:
            return {"error": "not_found"}

        return {
            "ok": True,
            "sku": sku,
            "stock": self.state["stock"][sku]
        }

    def cancel_order(self, order_id):
        """
        模拟取消订单及退款。

        仅允许取消当前用户自己的、
        已付款且未发货的订单。
        """

        order = self.state["orders"].get(
            order_id
        )

        if order is None:
            return {"error": "not_found"}

        if order["owner"] != self.user_id:
            return {"error": "forbidden"}

        # 重复取消已经取消的订单时，
        # 不重复执行退款。
        if order["status"] == "CANCELLED":
            return {
                "ok": True,
                "status": "CANCELLED",
                "refund": order["refund"]
            }

        if order["status"] != "PAID":
            return {
                "error": "invalid_order_status"
            }

        # 修改真实的模拟业务状态
        order["status"] = "CANCELLED"

        order["refund"] = order["amount"]

        return {
            "ok": True,
            "status": "CANCELLED",
            "refund": order["refund"]
        }

    def execute(self, name, arguments):
        """
        Agent调用工具的统一入口。

        所有模型生成的工具请求必须经过：
        工具白名单检查 -> 参数校验 -> 业务校验。
        """

        # 显式注册工具，禁止通过任意字符串
        # 动态调用环境对象上的其他方法。
        handlers = {
            "get_order": self.get_order,
            "get_stock": self.get_stock,
            "cancel_order": self.cancel_order
        }

        if name not in handlers:
            return {"error": "unknown_tool"}

        try:

            jsonschema.validate(
                instance=arguments,
                schema=TOOL_SCHEMAS[name]
            )

        except jsonschema.ValidationError:

            return {"error": "invalid_arguments"}

        return handlers[name](**arguments)