import pytest

from harness.scorers import (
    exact_match,
    regex_match,
    json_schema_match
)


@pytest.mark.parametrize(
    "answer, reference, expected",
    [
        ("42", "42", True),
        (" 42 ", "42", True),
        ("答案是42", "42", False),
        ("43", "42", False)
    ]
)
def test_exact_match(
    answer, reference, expected
):
    assert exact_match(
        answer, reference
    ) == expected


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("ABCDEF", True),
        ("ABCDE", False),
        ("abcdef", False),
        ("答案：ABCDEF", False)
    ]
)
def test_regex(answer, expected):

    assert regex_match(
        answer, r"[A-Z]{6}"
    ) == expected


@pytest.mark.parametrize(
    "answer, expected",
    [
        ('{"age": 18}', True),
        ('{"age": 17}', False),
        ('{"age": "18"}', False),
        ('{"age": 18, "name": "Tom"}', False),
        ('{"age": NaN}', False),
        ("invalid json", False)
    ]
)
def test_json_schema(answer, expected):

    schema = {
        "type": "object",
        "required": ["age"],
        "additionalProperties": False,
        "properties": {
            "age": {
                "type": "integer",
                "minimum": 18
            }
        }
    }

    assert json_schema_match(
        answer, schema
    ) == expected