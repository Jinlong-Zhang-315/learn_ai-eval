
import pytest
from scorer import exact_match, accuracy


@pytest.mark.parametrize(
    "prediction, reference, expected",
    [
        ("2", "2", 1),
        (" 2 ", "2", 1),
        ("3", "2", 0),
        ("", "2", 0),
        ("Hello", "hello", 0),
        ("北京", "北京", 1),
    ]
)
def test_exact_match(prediction, reference, expected):
    assert exact_match(prediction, reference) == expected


@pytest.mark.parametrize(
    "scores, expected",
    [
        ([1, 1, 1], 1.0),
        ([0, 0], 0.0),
        ([1, 0], 0.5),
        ([1, 1, 0], 2 / 3),
    ]
)
def test_accuracy(scores, expected):
    assert accuracy(scores) == pytest.approx(expected)


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [1, 2],
        [-1, 0],
    ]
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        accuracy(scores)
