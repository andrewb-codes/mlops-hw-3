import json
from contextlib import asynccontextmanager

import httpx
import pytest

from nimbus import model
from nimbus.common import encode, limits
from tools.bench import auth, isolated


@pytest.fixture(autouse=True)
def provider(monkeypatch):
    replies = []
    monkeypatch.setattr(model, "api_key", "offline")
    monkeypatch.setattr(model, "api_url", "http://offline")
    monkeypatch.setattr(model, "model_name", "simulator")
    monkeypatch.setitem(limits, "backoff", 0)

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        assert url == "http://offline/chat/completions"
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            yield httpx.Response(reply)
            return
        if not isinstance(reply, str):
            reply = encode(reply)
        data = {"choices": [{"delta": {"content": reply}}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        text = f"data: {json.dumps(data)}\n\n"
        if reply != "оборвано":
            text += f"data: {encode(usage)}\n\ndata: [DONE]\n\n"
        yield httpx.Response(200, text=text)

    monkeypatch.setattr(httpx.AsyncClient, "stream", stream)
    return replies


@pytest.fixture
async def desk():
    async with isolated("baseline") as (app, client):
        client.headers.update(auth("alice"))
        yield app, client
