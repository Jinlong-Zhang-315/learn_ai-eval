import json
import hashlib
from pathlib import Path


def load_jsonl(path):
    """
    通用JSONL读取函数。

    每一行对应一个独立JSON对象。
    跳过空行，但不忽略非法JSON。
    """

    records = []

    with Path(path).open(encoding="utf-8") as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as e:

                # 数据错误应尽早暴露，
                # 而不是等到模型推理阶段才发现。
                raise ValueError(
                    f"{path}:{line_number}: 非法JSON"
                ) from e

    return records


def load_dataset(path):
    """
    加载并校验评测数据集。

    在消耗GPU资源之前检查：
    1. 样本字段是否完整
    2. 样本ID是否唯一
    3. 数据类型是否正确
    """

    samples = load_jsonl(path)

    if not samples:
        raise ValueError("评测集不能为空")

    required = {
        "id", "category", "prompt",
        "scorer", "reference"
    }

    ids = set()

    for sample in samples:

        if not isinstance(sample, dict):
            raise ValueError("样本必须是JSON对象")

        if not required.issubset(sample):
            raise ValueError(
                f"样本缺少字段: {sample}"
            )

        for field in (
            "id", "category", "prompt", "scorer"
        ):
            if (
                not isinstance(sample[field], str)
                or not sample[field].strip()
            ):
                raise ValueError(
                    f"字段{field}必须是非空字符串"
                )

        if sample["id"] in ids:
            raise ValueError(
                f"重复样本ID: {sample['id']}"
            )

        ids.add(sample["id"])

    return samples


def dataset_hash(samples):
    """
    计算评测集内容的SHA-256指纹。

    即使数据文件名称相同，只要Prompt、
    标准答案或者评分规则发生变化，
    哈希值就会变化。
    """

    # sort_keys保证字典字段排列顺序
    # 不会影响最终哈希值。
    content = json.dumps(
        samples,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def save_jsonl(path, records):
    """保存逐样本结果。"""

    with Path(path).open(
        "w", encoding="utf-8"
    ) as f:

        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )