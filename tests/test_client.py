
import pytest
import requests

from unittest.mock import Mock


def test_chat_success(client, monkeypatch):

    response = Mock(spec=requests.Response)

    response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "2"
                }
            }
        ]
    }

    mock_post = Mock(return_value=response)

    monkeypatch.setattr(
        requests, "post", mock_post
    )

    result = client.chat("1+1等于几？")

    assert result == "2"

    mock_post.assert_called_once()

    payload = mock_post.call_args.kwargs["json"]

    assert payload["model"] == "qwen3-vl-8b"
    assert payload["temperature"] == 0
    assert payload["messages"][0]["content"] == "1+1等于几？"

    response.raise_for_status.assert_called_once()


def test_chat_timeout(client, monkeypatch):

    mock_post = Mock(
        side_effect=requests.Timeout("timeout")
    )

    monkeypatch.setattr(
        requests, "post", mock_post
    )

    with pytest.raises(requests.Timeout):
        client.chat("hello")


def test_chat_server_error(client, monkeypatch):

    response = Mock(spec=requests.Response)

    response.raise_for_status.side_effect = (
        requests.HTTPError("500 Server Error")
    )

    monkeypatch.setattr(
        requests,
        "post",
        Mock(return_value=response)
    )

    with pytest.raises(requests.HTTPError):
        client.chat("hello")

    response.json.assert_not_called()


def test_chat_invalid_response(client, monkeypatch):

    response = Mock(spec=requests.Response)

    response.json.return_value = {
        "unexpected_field": "value"
    }

    monkeypatch.setattr(
        requests,
        "post",
        Mock(return_value=response)
    )

    with pytest.raises(KeyError):
        client.chat("hello")
