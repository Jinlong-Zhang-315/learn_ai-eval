def exact_match(prediction: str, reference: str) -> int:
    return int(prediction.strip() == reference.strip())


def accuracy(scores: list[int]) -> float:
    if not scores:
        raise ValueError("scores cannot be empty")

    if any(score not in (0, 1) for score in scores):
        raise ValueError("invalid score")

    return sum(scores) / len(scores)
