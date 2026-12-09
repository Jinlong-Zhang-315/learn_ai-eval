from agents.environment import OrderEnvironment
from agents.evaluator import same_json


class FaultEnvironment(OrderEnvironment):

    def __init__(
        self,
        initial_state,
        user_id,
        target_arguments
    ):

        super().__init__(
            initial_state,
            user_id
        )

        # 明确指定需要注入故障的工具参数，
        # 避免无关查询触发本次实验的故障。
        self.target_arguments = target_arguments

        # 记录故障是否已经发生，
        # 保证每个任务只注入一次。
        self.triggered = False

        self.trigger_count = 0

    def execute(self, name, arguments):
        """
        对目标get_order调用注入一次临时错误。

        故障发生在真实工具执行之前，
        因此不会产生业务状态变化。
        """

        should_inject = (
            name == "get_order"

            and same_json(
                arguments,
                self.target_arguments
            )

            and not self.triggered
        )

        if should_inject:

            self.triggered = True
            self.trigger_count += 1

            # 模拟外部服务暂时不可用。
            # 返回结构化错误，使Agent能够
            # 区分临时错误与永久性错误。
            return {
                "error": "temporary_unavailable",
                "retryable": True,
                "message": (
                    "订单查询服务暂时不可用，"
                    "可以重新尝试查询。"
                )
            }

        # 后续调用恢复正常，
        # 继续执行原有的业务逻辑。
        return super().execute(
            name,
            arguments
        )