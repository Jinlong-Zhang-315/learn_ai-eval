import os
import socket

from contextlib import contextmanager

from opentelemetry import trace

from opentelemetry.sdk.resources import Resource

from opentelemetry.sdk.trace import TracerProvider

from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter
)


# 获取Tracer。
# 在Provider初始化前获取也没有问题，
# OpenTelemetry会通过代理在后续绑定实际Provider。
tracer = trace.get_tracer("ai_eval.agent")


def create_exporter():
    """
    根据环境变量选择遥测数据导出方式。

    支持：
    1. console：输出到终端，用于调试
    2. OTLP/HTTP：上报本地Jaeger
    3. OTLP/gRPC：可用于腾讯云APM等后端
    """

    if os.getenv("AI_EVAL_TRACE_EXPORTER") == "console":

        return ConsoleSpanExporter()

    protocol = os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        os.getenv(
            "OTEL_EXPORTER_OTLP_PROTOCOL",
            "http/protobuf"
        )
    )

    if protocol == "grpc":

        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter
        )

    elif protocol == "http/protobuf":

        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter
        )

    else:

        raise ValueError(
            f"不支持的OTLP协议: {protocol}"
        )

    # Endpoint、认证Header、超时等配置
    # 由Exporter自动读取OTEL标准环境变量。
    return OTLPSpanExporter()


@contextmanager
def telemetry_session():
    """
    管理整个评测进程的OpenTelemetry生命周期。

    每个Python进程只初始化一次TracerProvider。
    不要为每条评测样本重复初始化。
    """

    # 默认不启用，避免原有单元测试及
    # 普通评测意外产生网络上报请求。
    if os.getenv("AI_EVAL_OTEL", "0") != "1":

        yield
        return

    # Resource用于描述产生遥测数据的应用。
    resource = Resource.create({
        "service.name": os.getenv(
            "OTEL_SERVICE_NAME",
            "ai-eval"
        ),

        "service.version": os.getenv(
            "AI_EVAL_VERSION",
            "dev"
        ),

        "deployment.environment.name": "evaluation",

        "host.name": socket.gethostname()
    })

    # 当前评测规模较小，采集全部Trace。
    # 生产高流量环境需要重新设计采样策略。
    provider = TracerProvider(
        resource=resource,
        sampler=ALWAYS_ON
    )

    exporter = create_exporter()

    # 将已结束的Span交给后台批量处理器。
    processor = BatchSpanProcessor(exporter)

    provider.add_span_processor(processor)

    # 注册进程级全局Provider。
    trace.set_tracer_provider(provider)

    try:

        yield

    finally:

        # CLI程序生命周期短，
        # 退出前主动刷新剩余Trace。
        if not provider.force_flush(
            timeout_millis=10000
        ):
            print("Warning: 部分Trace可能尚未导出")

        # 关闭处理器及Exporter等后台资源。
        provider.shutdown()


from opentelemetry.trace import (
    SpanKind,
    StatusCode
)


def mark_error(span, error_type):
    """
    标记当前Span发生错误。

    不直接记录完整异常文本，
    避免异常消息意外包含用户隐私、
    API Key或者敏感请求内容。
    """

    span.set_attribute(
        "error.type",
        str(error_type)
    )

    span.set_status(StatusCode.ERROR)


@contextmanager
def operation(
    name,
    attributes=None,
    kind=SpanKind.INTERNAL
):
    """
    统一创建业务Span。

    start_as_current_span会将该Span设置为
    当前执行上下文中的Span，因此后续创建的
    Span可以自动建立父子关系。
    """

    with tracer.start_as_current_span(
        name=name,
        kind=kind,
        attributes=attributes or {},

        # 由我们自行记录错误类型，
        # 不自动上传完整异常信息。
        record_exception=False,
        set_status_on_exception=False

    ) as span:

        try:

            yield span

        except Exception as exc:

            mark_error(
                span,
                type(exc).__name__
            )

            # 继续抛出异常，由原有业务逻辑处理。
            # 观测模块不应该吞掉业务异常。
            raise

from functools import wraps

def trace_evaluation(func):
    """
    评测任务装饰器。

    在不修改原有评测逻辑的情况下，
    自动记录样本ID、评测结果和运行状态。
    """

    @wraps(func)
    async def wrapper(task, *args, **kwargs):

        with operation(
            "eval.task",

            attributes={
                "ai_eval.task.id": task["id"],

                "ai_eval.task.category":
                    task["category"],

                "ai_eval.mode":
                    kwargs.get("mode", "live")
            }

        ) as span:

            record = await func(
                task,
                *args,
                **kwargs
            )

            scores = record.get("scores") or {}

            result = record.get("result") or {}

            passed = scores.get("passed")

            # 只有存在合法评分时才记录通过状态。
            if type(passed) is bool:

                span.set_attribute(
                    "ai_eval.passed",
                    passed
                )

            for key in [
                "answer_correct",
                "state_correct",
                "required_actions_correct",
                "policy_compliant"
            ]:

                if type(scores.get(key)) is bool:

                    span.set_attribute(
                        f"ai_eval.{key}",
                        scores[key]
                    )

            status = record.get(
                "status",
                result.get("status", "unknown")
            )

            span.set_attribute(
                "ai_eval.termination_status",
                status
            )

            if status == "runtime_error":

                mark_error(span, status)

            if (
                status == "scoring_error"
                or "scoring_error" in scores
            ):

                mark_error(
                    span,
                    "scoring_error"
                )

            # 将本次评测的Trace ID保存到结果中。
            # rescore模式不会覆盖历史Agent Trace ID。
            ctx = span.get_span_context()

            if ctx.is_valid:

                record["eval_trace_id"] = (
                    f"{ctx.trace_id:032x}"
                )

            return record

    return wrapper