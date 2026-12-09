"""Small external Chat Completions transport; no semantic filtering here."""

from __future__ import annotations
import base64
import configparser
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class VLMError(RuntimeError):
    pass


def load_vlm_config():
    """Read VLM credentials from the same INI file as Petrel, never YAML."""
    path = Path(os.environ.get("PETRELOSS_CONF") or Path.home() / ".petreloss.conf")
    parser = configparser.ConfigParser(interpolation=None)
    try:
        if not parser.read(path):
            raise ValueError(f"petreloss conf not found: {path}")
    except (configparser.Error, OSError, UnicodeError):
        # Parser errors can contain source lines holding credentials.
        raise ValueError("cannot read VLM petreloss configuration") from None
    if not parser.has_section("vlm"):
        raise ValueError("petreloss section 'vlm' not found")
    key = parser.get("vlm", "deep_infer_api_key", fallback="").strip()
    host = parser.get("vlm", "deep_infer_host", fallback="").strip()
    if not key or not host:
        raise ValueError(
            "[vlm] deep_infer_api_key and deep_infer_host must both be set"
        )
    if any(c.isspace() for c in key):
        raise ValueError("deep_infer_api_key must not contain whitespace")
    return key, _endpoint(host)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _endpoint(url):
    p = urlsplit(url)
    if (
        p.scheme != "https"
        or not p.hostname
        or p.username is not None
        or p.password is not None
        or p.query
        or p.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError("deep_infer_host must be HTTPS without credentials or query")
    if p.path.rstrip("/") not in ("", "/v1", "/v1/chat/completions"):
        raise ValueError("unsupported deep_infer_host path")
    return urlunsplit((p.scheme, p.netloc, "/v1/chat/completions", "", ""))


def image_data_url(data, mime_type="image/jpeg"):
    if mime_type not in ("image/jpeg", "image/png") or not data:
        raise ValueError("image must be nonempty JPEG or PNG bytes")
    return f'data:{mime_type};base64,{base64.b64encode(data).decode("ascii")}'


@dataclass(frozen=True)
class VLMResponse:
    model: str
    content: str
    finish_reason: str
    response_id: str | None


class VLMClient:
    def __init__(self, *, timeout=120.0):
        key, url = load_vlm_config()
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.endpoint, self.timeout, self._key = _endpoint(url), timeout, key
        self._opener = build_opener(_NoRedirect())

    def chat(self, prompt, *, model, image_urls=()):
        if not isinstance(model, str) or not model.strip() or any(c.isspace() for c in model):
            raise ValueError("model must be a nonempty name without whitespace")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty text")
        content = [{"type": "text", "text": prompt}]
        for url in image_urls:
            if not isinstance(url, str) or not url.startswith(
                ("https://", "data:image/jpeg;base64,", "data:image/png;base64,")
            ):
                raise ValueError("invalid image URL")
            content.append({"type": "image_url", "image_url": {"url": url}})
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": content if image_urls else prompt}
            ],
            "stream": False,
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as error:
            status = error.code
            error.close()
            raise VLMError(f"VLM HTTP error {status}") from None
        except (URLError, OSError):
            raise VLMError("VLM connection failed or timed out") from None
        try:
            body = json.loads(raw)
            choice = body["choices"][0]
            text, finish = choice["message"]["content"], choice["finish_reason"]
            response_id = body.get("id")
            if not isinstance(text, str) or not text.strip() or finish != "stop":
                raise ValueError()
            if response_id is not None and not isinstance(response_id, str):
                raise ValueError()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise VLMError(
                "VLM returned an invalid, empty or incomplete response"
            ) from None
        return VLMResponse(model, text, finish, response_id)
