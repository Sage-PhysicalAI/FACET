from tests.support.vlm_config import configure_vlm
import io
import json
from urllib.error import HTTPError, URLError

import pytest

from dfp.utils.vlm import VLMClient, VLMError, image_data_url


@pytest.fixture
def client(monkeypatch, tmp_path):
    configure_vlm(tmp_path, monkeypatch)
    return VLMClient()


def response(content="aligned", finish="stop"):
    return io.BytesIO(
        json.dumps(
            {
                "id": "test-id",
                "choices": [{"message": {"content": content}, "finish_reason": finish}],
            }
        ).encode()
    )


@pytest.mark.parametrize("model", ["", "  ", "has space", None])
def test_invalid_model_name_rejected(client, model):
    with pytest.raises(ValueError, match="model"):
        client.chat("hello", model=model)


@pytest.mark.parametrize("model", ["model-a", "model-b"])
def test_multimodal_request(client, monkeypatch, model):
    frame = image_data_url(b"jpeg-frame")

    def send(req, timeout):
        assert req.full_url == "https://vlm.example.com/v1/chat/completions"
        assert req.get_method() == "POST"
        assert req.get_header("Authorization") == "Bearer test-secret"
        payload = json.loads(req.data)
        assert payload["model"] == model
        assert payload["stream"] is False
        assert payload["messages"][0]["content"] == [
            {"type": "text", "text": "检查指令"},
            {"type": "image_url", "image_url": {"url": frame}},
        ]
        assert timeout == 120
        return response()

    monkeypatch.setattr(client._opener, "open", send)
    result = client.chat("检查指令", model=model, image_urls=[frame])
    assert result.content == "aligned"
    assert result.model == model
    assert "test-secret" not in repr(client)


def test_text_request(client, monkeypatch):
    def send(req, timeout):
        assert json.loads(req.data)["messages"][0]["content"] == "你好"
        return response()

    monkeypatch.setattr(client._opener, "open", send)
    client.chat("你好", model="model-a")


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/", "/v1/chat/completions"])
def test_endpoint_normalization(monkeypatch, client, suffix, tmp_path):
    configure_vlm(tmp_path, monkeypatch, host="https://vlm.example.com" + suffix)
    assert VLMClient().endpoint.endswith("/v1/chat/completions")
    assert VLMClient().endpoint.count("/v1") == 1


@pytest.mark.parametrize("body", [b"not-json", b"{}", b"null", b'{"choices":[]}'])
def test_malformed_response(client, monkeypatch, body):
    monkeypatch.setattr(client._opener, "open", lambda *a, **k: io.BytesIO(body))
    with pytest.raises(VLMError):
        client.chat("hello", model="model-a")


@pytest.mark.parametrize(
    "text,finish",
    [("", "stop"), (None, "stop"), ("partial", "length"), ("", "content_filter")],
)
def test_incomplete_response(client, monkeypatch, text, finish):
    monkeypatch.setattr(client._opener, "open", lambda *a, **k: response(text, finish))
    with pytest.raises(VLMError):
        client.chat("hello", model="model-a")


@pytest.mark.parametrize("http", [True, False])
def test_failure_does_not_expose_credentials(client, monkeypatch, http):
    def send(*a, **k):
        if http:
            raise HTTPError(
                client.endpoint, 401, "test-secret", {}, io.BytesIO(b"test-secret")
            )
        raise URLError("test-secret")

    monkeypatch.setattr(client._opener, "open", send)
    with pytest.raises(VLMError) as caught:
        client.chat("hello", model="model-a")
    assert "test-secret" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_missing_key(monkeypatch, tmp_path):
    configure_vlm(tmp_path, monkeypatch, key="")
    with pytest.raises(ValueError, match="must both be set"):
        VLMClient()


def test_redirect_is_disabled(client):
    from dfp.utils.vlm import _NoRedirect

    handler = next(h for h in client._opener.handlers if isinstance(h, _NoRedirect))
    assert (
        handler.redirect_request(None, None, 302, "", {}, "https://other.example")
        is None
    )


def test_file_credentials_override_ignored_environment(tmp_path, monkeypatch):
    configure_vlm(tmp_path, monkeypatch, key="file-key%literal")
    monkeypatch.setenv("deep_infer_api_key", "ignored-env-key")
    monkeypatch.setenv("deep_infer_host", "https://ignored.example")
    client = VLMClient()
    assert client._key == "file-key%literal"
    assert client.endpoint == "https://vlm.example.com/v1/chat/completions"


@pytest.mark.parametrize(
    "contents",
    [
        "[mys3]\naccess_key=x\n",
        "[vlm]\ndeep_infer_api_key=secret-value\n",
        "[vlm]\nsecret-value-invalid-line\n",
    ],
)
def test_invalid_credential_file_has_safe_error(tmp_path, monkeypatch, contents):
    path = tmp_path / "conf"
    path.write_text(contents)
    monkeypatch.setenv("PETRELOSS_CONF", str(path))
    with pytest.raises(ValueError) as error:
        VLMClient()
    assert "secret-value" not in str(error.value)


def test_default_home_credential_file(tmp_path, monkeypatch):
    from pathlib import Path

    path = configure_vlm(tmp_path, monkeypatch)
    path.rename(tmp_path / ".petreloss.conf")
    monkeypatch.delenv("PETRELOSS_CONF")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert VLMClient().endpoint == "https://vlm.example.com/v1/chat/completions"
