import re
import json

import jsonschema


def exact_match(answer, reference):
    """
    严格匹配模型输出与参考答案。

    这里只去除首尾空白，
    不进行其他可能影响评分的归一化。
    """

    return answer.strip() == reference.strip()


def regex_match(answer, reference):
    """
    验证整个回答是否满足正则表达式。

    fullmatch要求整个字符串都匹配，
    避免只匹配到回答中的某个局部片段。
    """

    return re.fullmatch(
        reference,
        answer.strip()
    ) is not None


def json_schema_match(answer, reference):
    """
    验证模型输出是否为合法JSON，
    并且满足指定的JSON Schema。
    """

    try:

        def reject_constant(value):
            # Python默认可能接受NaN、Infinity，
            # 但它们不属于标准JSON。
            raise ValueError(value)

        obj = json.loads(
            answer,
            parse_constant=reject_constant
        )

        jsonschema.validate(
            instance=obj,
            schema=reference
        )

        return True

    except (
        ValueError,
        jsonschema.ValidationError
    ):

        # 模型生成非法JSON或不满足Schema，
        # 属于模型回答失败，而不是评分器故障。
        return False


# 注册表：名称 -> 评分函数
SCORERS = {
    "exact_match": exact_match,
    "regex": regex_match,
    "json_schema": json_schema_match
}


def validate_sample(sample):
    """
    提前检查评测数据中的评分规则。

    如果正则表达式或JSON Schema本身错误，
    应判定为评测配置缺陷，而不是模型能力不足。
    """

    name = sample["scorer"]
    reference = sample["reference"]

    if name == "llm_judge":

        if (
            not isinstance(reference, str)
            or not reference.strip()
        ):
            raise ValueError("Judge评分细则无效")

        return

    if name not in SCORERS:
        raise ValueError(
            f"未知评分器: {name}"
        )

    if name == "exact_match":

        if not isinstance(reference, str):
            raise ValueError("参考答案必须为字符串")

    elif name == "regex":

        re.compile(reference)

    elif name == "json_schema":

        jsonschema.Draft202012Validator.check_schema(
            reference
        )


def score_answer(answer, sample):
    """
    根据样本指定的评分器完成评分。

    对外提供统一的评分接口。
    """

    scorer_name = sample["scorer"]

    scorer = SCORERS[scorer_name]

    passed = scorer(
        answer,
        sample["reference"]
    )

    return {
        "passed": bool(passed),
        "score": int(passed),
        "scorer": scorer_name
    }