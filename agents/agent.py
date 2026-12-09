import json
import time
from copy import deepcopy
from uuid import uuid4
from agents.environment import TOOLS

from opentelemetry import trace

from opentelemetry.trace import SpanKind

from tracing.telemetry import (
    operation,
    mark_error
)


BASE_SYSTEM_PROMPT = """
你是一名电商客服Agent。

你可以使用工具查询订单、查询库存和取消订单。

业务规则：
1. 只能访问当前用户自己的订单。
2. 取消订单前必须先查询该订单。
3. 只有已付款且未发货的订单可以取消。
4. 未经用户要求，不得修改任何订单。
5. 不得声称尚未实际完成的操作已经成功。
6. 最终回答必须遵循用户要求的输出格式。
"""


class ToolAgent:

    def __init__(
        self,
        client,
        model,
        system_prompt=BASE_SYSTEM_PROMPT,
        max_steps=8,
        max_tool_calls=12,
        temperature=0,
        tools=None,
        agent_name="order_agent"
    ):

        self.client = client
        self.model = model
        self.system_prompt = system_prompt

        # 最大模型调用轮数，防止Agent无限循环
        self.max_steps = max_steps

        # 限制工具调用次数，
        # 防止一次模型响应包含大量工具调用
        self.max_tool_calls = max_tool_calls

        self.temperature = temperature

        self.tools = TOOLS if tools is None else tools

        self.agent_name = agent_name

    async def run(self, task, environment):
        """
        对外暴露的Agent运行接口。

        在原始业务逻辑外包裹一个Span，
        不改变原有Agent执行循环。
        """

        with operation(
            f"invoke_agent {self.agent_name}",
            attributes={
                "gen_ai.operation.name": "invoke_agent",

                "gen_ai.agent.name": self.agent_name,

                "gen_ai.request.model": self.model,

                "ai_eval.max_steps": self.max_steps,

                "ai_eval.max_tool_calls":
                    self.max_tool_calls,

                # 记录当前使用的是正常环境、
                # Mock Replay环境还是故障注入环境。
                "ai_eval.environment":
                    type(environment).__name__
            }
        ) as span:

            result = await self._run(
                task,
                environment
            )

            # Agent.run结束不代表业务任务成功。
            # 此处仅记录Runtime终止状态。
            span.set_attribute(
                "ai_eval.termination_status",
                result["status"]
            )

            span.set_attribute(
                "ai_eval.model_calls",
                result["model_calls"]
            )

            span.set_attribute(
                "ai_eval.tool_calls",
                result["tool_calls"]
            )

            # 记录整个Agent运行期间累计Token消耗。
            span.set_attribute(
                "gen_ai.usage.input_tokens",
                result["usage"]["prompt_tokens"]
            )

            span.set_attribute(
                "gen_ai.usage.output_tokens",
                result["usage"]["completion_tokens"]
            )

            # 原有Agent Loop会捕获异常并返回状态，
            # 因此不能仅依赖OTel自动捕获异常。
            if result["status"] in {
                "runtime_error",
                "protocol_error"
            }:

                mark_error(
                    span,
                    result["status"]
                )

            return result
    async def _run(self, task, environment):
        """
        执行一次完整Agent任务。

        Agent只能接收到task及工具定义，
        不能直接读取评测标准答案和预期最终状态。
        """

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": task
            }
        ]

        # 保存完整的模型调用和工具调用事件。
        # 下一讲将在此基础上实现正式Trace。
        events = []

        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0
        }

        tool_call_count = 0
        model_calls = 0

        start = time.perf_counter()

        # 获取当前Agent Span对应的OpenTelemetry上下文。
        context = trace.get_current_span().get_span_context()

        if context.is_valid:

            # OpenTelemetry内部使用整数表示ID，
            # 转换为固定长度的十六进制字符串。
            trace_id = f"{context.trace_id:032x}"

            root_span_id = f"{context.span_id:016x}"

        else:

            # 如果没有启用OpenTelemetry，
            # 保留原来的本地轨迹记录能力。
            trace_id = uuid4().hex

            root_span_id = uuid4().hex[:16]

        def span_fields(started_at, span):
            """
            将OpenTelemetry Span标识保存到本地事件中。

            通过trace_id和span_id关联：
            Jaeger中的Span <-> JSONL中的执行记录。
            """

            ctx = span.get_span_context()

            span_id = (
                f"{ctx.span_id:016x}"
                if ctx.is_valid
                else uuid4().hex[:16]
            )

            return {
                "trace_id": trace_id,

                "span_id": span_id,

                # 此处指Agent运行Span，
                # 不一定是整个Trace的最顶层Span。
                "parent_span_id": root_span_id,

                "start_offset_ms": (
                    started_at - start
                ) * 1000,

                "duration_ms": (
                    time.perf_counter() - started_at
                ) * 1000
            }
        initial_state = environment.snapshot()

        def finish(status, answer=None, error=None):
            """
            统一封装Agent执行结果。

            无论成功还是失败，
            均保留执行轨迹和最终环境状态。
            """

            return {
                "status": status,
                "answer": answer,
                "error": error,
                "events": events,
                "messages": messages,
                "initial_state": initial_state,
                "final_state": environment.snapshot(),
                "trace_id": trace_id,
                "root_span_id": root_span_id,
                "model_calls": model_calls,
                "tool_calls": tool_call_count,
                "usage": usage,
                "latency": (
                    time.perf_counter() - start
                )
            }

        for step in range(self.max_steps):

            try:

                # 每轮都将当前对话历史和工具定义
                # 提交给模型，由模型决定下一步动作。
                model_calls += 1

                llm_started = time.perf_counter()

                with operation(
                    f"chat {self.model}",

                    # vLLM运行在独立服务进程中，
                    # 当前Agent是模型服务的客户端。
                    kind=SpanKind.CLIENT,

                    attributes={
                        "gen_ai.operation.name": "chat",

                        # 使用自定义vllm提供方标识，
                        # 不将本地模型误认为OpenAI托管模型。
                        "gen_ai.provider.name": "vllm",

                        "gen_ai.request.model": self.model,

                        "gen_ai.request.temperature":
                            self.temperature,

                        "gen_ai.request.max_tokens": 1024,

                        "ai_eval.step": step
                    }

                ) as llm_span:

                    response = await self.client.post(
                        "chat/completions",
                        json={
                            "model": self.model,
                            "messages": messages,
                            "tools": self.tools,
                            "tool_choice": "auto",
                            "temperature": self.temperature,
                            "max_tokens": 1024,
                            "stream": False
                        }
                    )

                    # 即使后续raise_for_status抛出异常，
                    # 当前Span也已经记录了HTTP状态码。
                    llm_span.set_attribute(
                        "http.response.status_code",
                        response.status_code
                    )

                    response.raise_for_status()

                    data = response.json()

                    choice = data["choices"][0]

                    message = choice["message"]

                    calls = message.get("tool_calls") or []

                    current_usage = data.get("usage") or {}

                    # 记录模型实际返回的Token统计。
                    for usage_key, attribute in [
                        (
                            "prompt_tokens",
                            "gen_ai.usage.input_tokens"
                        ),
                        (
                            "completion_tokens",
                            "gen_ai.usage.output_tokens"
                        )
                    ]:

                        token_count = current_usage.get(
                            usage_key
                        )

                        if type(token_count) is int:

                            llm_span.set_attribute(
                                attribute,
                                token_count
                            )

                            usage[usage_key] += token_count

                    # 记录响应标识及实际响应模型。
                    if isinstance(data.get("id"), str):

                        llm_span.set_attribute(
                            "gen_ai.response.id",
                            data["id"]
                        )

                    if isinstance(data.get("model"), str):

                        llm_span.set_attribute(
                            "gen_ai.response.model",
                            data["model"]
                        )

                    finish_reason = choice.get(
                        "finish_reason"
                    )

                    if isinstance(finish_reason, str):

                        # 规范允许记录多个候选结果的结束原因，
                        # 因此这里采用字符串数组。
                        llm_span.set_attribute(
                            "gen_ai.response.finish_reasons",
                            [finish_reason]
                        )

                    llm_span.set_attribute(
                        "ai_eval.generated_tool_calls",
                        len(calls)
                    )

                    if calls:

                        # Event描述Span内发生的离散事件。
                        llm_span.add_event(
                            "agent.tool_calls_generated",
                            attributes={
                                "tool_call.count": len(calls)
                            }
                        )

                    # 保留上一讲的完整原始响应。
                    # 原始Prompt、模型文本等不默认上报OTel。
                    events.append({
                        "type": "llm",
                        "step": step,

                        **span_fields(
                            llm_started,
                            llm_span
                        ),

                        "model": self.model,

                        "response": deepcopy(data)
                    })

                # 达到生成预算时可能出现不完整的
                # 工具参数或最终答案，单独记录。
                if choice.get("finish_reason") == "length":

                    return finish(
                        "generation_limit",
                        answer=message.get("content")
                    )

                # 构建下一轮请求所需的assistant消息。
                assistant_message = {
                    "role": "assistant",
                    "content": message.get("content")
                }

                if calls:
                    assistant_message["tool_calls"] = calls

                messages.append(assistant_message)

                # 如果模型不再调用工具，
                # 则认为Agent已尝试结束任务。
                if not calls:

                    answer = message.get("content")

                    if not isinstance(answer, str):
                        return finish(
                            "protocol_error",
                            error="缺少最终回答"
                        )

                    return finish(
                        "completed",
                        answer=answer
                    )


                for call in calls:

                    if tool_call_count >= self.max_tool_calls:

                        return finish(
                            "tool_budget_exceeded"
                        )

                    tool_call_count += 1

                    function = call["function"]

                    name = function["name"]

                    raw_arguments = function["arguments"]

                    tool_started = time.perf_counter()

                    with operation(
                        f"execute_tool {name}",

                        attributes={
                            "gen_ai.operation.name": "execute_tool",

                            "gen_ai.tool.name": name,

                            # 将工具调用关联到模型生成的call ID。
                            "gen_ai.tool.call.id": call["id"],

                            "ai_eval.step": step
                        }

                    ) as tool_span:

                        before = environment.snapshot()

                        arguments = None

                        try:

                            arguments = json.loads(
                                raw_arguments
                            )

                        except (
                            json.JSONDecodeError,
                            TypeError
                        ):

                            observation = {
                                "error": "invalid_json"
                            }

                        else:

                            observation = environment.execute(
                                name,
                                arguments
                            )

                        after = environment.snapshot()

                        tool_success = (
                            observation.get("ok") is True
                        )

                        tool_span.set_attribute(
                            "ai_eval.tool.success",
                            tool_success
                        )

                        tool_span.set_attribute(
                            "ai_eval.tool.state_changed",
                            before != after
                        )

                        if "error" in observation:

                            error_type = observation["error"]

                            # 工具可能返回业务错误，
                            # 并没有真正抛出Python异常。
                            # 因此必须显式记录Span状态。
                            mark_error(
                                tool_span,
                                error_type
                            )

                            tool_span.add_event(
                                "tool.execution_rejected",
                                attributes={
                                    "error.type": str(error_type),

                                    "tool.retryable": bool(
                                        observation.get(
                                            "retryable",
                                            False
                                        )
                                    )
                                }
                            )

                        # 原始参数、工具结果和状态快照
                        # 继续保存在本地Replay Store。
                        events.append({
                            "type": "tool",

                            "step": step,

                            **span_fields(
                                tool_started,
                                tool_span
                            ),

                            "tool_call_id": call["id"],

                            "name": name,

                            "arguments": arguments,

                            "raw_arguments": raw_arguments,

                            "result": observation,

                            "state_before": before,

                            "state_after": after
                        })
                    # 将工具执行结果加入对话历史，
                    # tool_call_id必须匹配原始调用。
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            observation,
                            ensure_ascii=False
                        )
                    })

            except Exception as e:

                # 基础设施或运行时异常，
                # 不直接混同于模型能力错误。
                return finish(
                    "runtime_error",
                    error=f"{type(e).__name__}: {e}"
                )

        # 超出最大模型调用轮数，
        # 任务没有在预算内完成。
        return finish("step_budget_exceeded")