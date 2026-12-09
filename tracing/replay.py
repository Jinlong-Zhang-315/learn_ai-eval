from copy import deepcopy

from agents.environment import OrderEnvironment
from agents.evaluator import same_json


class ReplayDivergence(Exception):
    """
    当前工具调用与历史轨迹不匹配。

    这是回放协议的限制，
    不一定代表Agent自身存在能力缺陷。
    """
    pass


class ReplayEnvironment(OrderEnvironment):

    def __init__(
        self,
        initial_state,
        user_id,
        historical_events
    ):

        super().__init__(
            initial_state,
            user_id
        )

        # 只保留历史轨迹中的工具执行事件。
        # LLM事件不进行回放，因为我们需要
        # 让当前版本的模型重新进行决策。
        self.history = deepcopy([
            event
            for event in historical_events
            if event["type"] == "tool"
        ])

        # 游标指向下一条需要匹配的历史工具调用。
        self.cursor = 0

        # 保存回放分歧原因，避免被Agent内部的
        # 通用异常处理误分类为普通运行时错误。
        self.divergence = None

    def fail(self, reason):

        self.divergence = reason

        raise ReplayDivergence(reason)

    def execute(self, name, arguments):
        """
        Strict Replay：

        不真正执行工具，而是按照历史顺序，
        严格匹配工具名称、参数及执行前状态。
        """

        # 当前Agent发起了历史记录中不存在的调用
        if self.cursor >= len(self.history):

            self.fail(
                f"历史轨迹已结束，但收到工具调用: {name}"
            )

        expected = self.history[self.cursor]

        # 第一层：验证工具名称
        if name != expected["name"]:

            self.fail(
                f"工具不匹配: "
                f"expected={expected['name']}, "
                f"actual={name}"
            )

        # 第二层：验证结构化参数。
        # 不比较原始JSON字符串，避免字段顺序、
        # 空格等无关格式差异影响判断。
        if not same_json(
            arguments,
            expected["arguments"]
        ):

            self.fail(
                f"工具参数不匹配: "
                f"expected={expected['arguments']}, "
                f"actual={arguments}"
            )

        # 第三层：验证执行前环境状态。
        # 相同参数在不同状态下可能产生不同结果，
        # 因此不能只根据工具名称和参数匹配。
        if not same_json(
            self.snapshot(),
            expected["state_before"]
        ):

            self.fail(
                f"工具{name}执行前状态不一致"
            )

        # 匹配成功，移动回放游标
        self.cursor += 1

        # 模拟历史工具造成的状态变化，
        # 而不是实际执行取消订单等副作用操作。
        self.state = deepcopy(
            expected["state_after"]
        )

        # 返回当时真实记录的工具响应。
        return deepcopy(expected["result"])

    def verify_complete(self):
        """
        检查是否完整消费了历史工具轨迹。

        如果新版Agent提前结束，
        也可能意味着执行路径发生了变化。
        """

        if self.divergence:
            return False

        if self.cursor != len(self.history):

            self.divergence = (
                f"Agent提前结束或跳过工具调用，"
                f"仅匹配{self.cursor}/"
                f"{len(self.history)}个历史事件"
            )

            return False

        return True