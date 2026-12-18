import asyncio
import json
from pathlib import Path
from uuid import uuid4

import asyncpg
import httpx
import pytest

from nimbus import actions, api
from nimbus.common import Identity, limits, tokens
from nimbus.search import history, index_docs, lookup, rebuild, recall, write_memory
from tools.bench import auth, events, isolated

account = {"name": "get_account", "args": {}}
search = {"name": "search_knowledge", "args": {}}
draft = {
    "name": "propose_ticket",
    "args": {"service_id": "upload", "subject": "Сбой", "description": "Ошибка", "priority": "P2"},
}


def message(text="Привет", session="one", key=None):
    return {"text": text, "session": session, "idempotency_key": key or uuid4().hex}


async def chat(client, text="Привет", session="one", key=None):
    response = await client.post("/chat", json=message(text, session, key))
    rid = events(response.raise_for_status().text)[0]["request_id"]
    return (await client.get("/requests/" + rid)).raise_for_status().json()


def export(name, row):
    folder = Path("reports/tests")
    folder.mkdir(exist_ok=True, parents=True)
    (folder / (name + ".json")).write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")


async def test_auth_history_replay(desk, provider):
    app, client = desk
    assert (
        await client.post("/chat", headers={"Authorization": "Bearer wrong"}, json=message())
    ).status_code == 401
    provider.extend([[], "Здравствуйте"])
    first = await chat(client, key="abc")
    assert first["state"] == "done" and first["trace"]["tools"] == 0
    assert (await chat(client, key="abc"))["id"] == first["id"]
    assert (await client.post("/chat", json=message("другое", key="abc"))).status_code == 409
    assert (await client.get("/requests/" + first["id"], headers=auth("olga"))).status_code == 404
    assert len(await history(app.db, app.space, "alice", "one")) == 2
    assert not await history(app.db, app.space, "anton", "one")
    assert first["id"] in (await client.get("/traces")).text


@pytest.mark.parametrize(
    "plan,error",
    [
        ([{"name": "create_ticket", "args": {}}], "unknown_tool"),
        ([{"name": "get_account", "args": {"tenant_id": "borealis"}}], "invalid_arguments"),
        ([{"name": "get_service_status", "args": {"service_id": "no"}}], "invalid_arguments"),
        ([{"name": "get_ticket", "args": {"ticket_id": "../../"}}], "invalid_arguments"),
        ([account, account], "limit_repeat"),
        ("плохой json", "invalid_plan"),
    ],
)
async def test_plan_failures(desk, provider, plan, error):
    app, client = desk
    provider.append(plan)
    row = await chat(client)
    assert row["trace"]["error"] == error and row["answer"] is None
    assert not await history(app.db, app.space, "alice", "one")
    if error == "limit_repeat":
        export("limit", row)


@pytest.mark.parametrize("failure", [429, 503, httpx.ReadTimeout("timeout")])
async def test_model_retry(desk, provider, failure):
    _app, client = desk
    provider.extend([failure, [], "ответ"])
    row = await chat(client)
    trace = row["trace"]
    assert row["state"] == "done" and trace["model_calls"] == 3 and trace["retries"] == 1
    assert trace["ttft_ms"] > 0 and trace["output_tokens"] == 4
    if failure == 429:
        export("retry", row)


async def test_partial_and_timeout(desk, provider, monkeypatch):
    app, client = desk
    provider.extend([[], "оборвано"])
    row = await chat(client)
    assert row["state"] == "failed" and row["trace"]["error"] == "incomplete_stream"
    assert row["trace"]["model_calls"] == 2
    assert not await history(app.db, app.space, "alice", "one")
    monkeypatch.setitem(limits, "seconds", 0.0001)
    assert (await chat(client))["trace"]["error"] == "limit_time"


async def test_vector_down(desk, provider, monkeypatch):
    _app, client = desk

    async def offline(*args):
        raise asyncpg.PostgresError("unavailable")

    monkeypatch.setattr(actions, "lookup", offline)
    provider.append([search])
    assert (await chat(client))["trace"]["error"] == "storage_unavailable"


async def test_http_failure(desk, provider, monkeypatch):
    app, client = desk

    async def reject(*args, **kwargs):
        raise httpx.ConnectError("desk")

    monkeypatch.setattr(app.client, "request", reject)
    provider.append([account])
    trace = (await chat(client))["trace"]
    assert trace["retries"] == 1 and trace["error"] == "desk_unavailable"


async def test_isolation_and_source_version(desk):
    app, _ = desk
    corpus = app.space
    original = json.loads(Path("data/knowledge.jsonl").read_text().splitlines()[0])
    user = Identity(user_id="alice", tenant_id="aurora", role="user")
    old = dict(original, status="obsolete", version=1)
    hidden = dict(original, scope="operator", tenant_id="aurora", document_id="operators")
    foreign = dict(original, scope="tenant", tenant_id="borealis", document_id="other")
    updated = dict(original, version=3, text="Размер файла Team теперь 1500 МиБ")
    traces = []
    for current in [original, original, updated]:
        assert await index_docs(app.db, corpus, [current, old, hidden, foreign]) == 3
        trace = {}
        match = await lookup(app.db, user, "размер файла", trace, corpus)
        assert len(match) == 1 and match[0]["version"] == current["version"]
        traces.append(dict(result=match, **trace))
    assert "1500" in match[0]["content"]
    export("update", traces)


async def test_memory_changes(desk, provider):
    app, client = desk
    args = app.db, app.space, "alice"
    await client.put("/memory/system", json={"value": "Linux"})
    provider.extend([[], "Linux"])
    await chat(client)
    await write_memory(*args, "system", "macOS", stale=True)
    assert not await recall(*args, "система")
    assert not await history(*args, "one")
    await rebuild(app.db, app.space)
    assert (await recall(*args, "система"))[0]["value"] == "macOS"
    assert not await recall(app.db, app.space, "anton", "система")
    app.fault = "stale_vector_memory"
    await client.delete("/memory/system")
    assert not await recall(*args, "система")
    await rebuild(app.db, app.space)
    assert not await recall(*args, "система")


async def test_confirmation(desk, provider):
    app, client = desk
    app.fault = "lost_write_response_once"
    provider.extend(
        [
            [draft],
            "Черновик",
            [],
            "Уточните",
            [dict(draft, args=dict(draft["args"], subject="Новый"))],
            "Новый",
        ]
    )
    old = (await chat(client))["proposal"]["id"]
    await chat(client, "да")
    current = (await chat(client, "измени"))["proposal"]["id"]
    form = {"session": "one", "idempotency_key": "old"}
    assert (await client.post("/confirm/" + old, json=form)).status_code == 409
    url = "/confirm/" + current
    assert (await client.post(url, json=form, headers=auth("anton"))).status_code == 409
    assert not await app.db.fetchval(
        "SELECT count(*) FROM tickets WHERE space=$1 AND proposal_id IS NOT NULL", app.space
    )
    form["idempotency_key"] = "new"
    saved = (await client.post(url, json=form)).raise_for_status().json()
    assert saved["ticket"]["subject"] == "Новый"
    assert (await client.post(url, json=form)).json() == saved
    form["idempotency_key"] = "second"
    assert (await client.post(url, json=form)).json()["ticket"] == saved["ticket"]
    await api.seed(app)
    assert (
        await app.db.fetchval(
            "SELECT count(*) FROM tickets WHERE space=$1 AND proposal_id IS NOT NULL", app.space
        )
        == 1
    )
    trace = (await client.get("/requests/" + saved["request_id"])).json()["trace"]
    assert trace["retries"] == 1 and trace["tools"] == 1


@pytest.mark.parametrize(
    "owner,ticket,allowed",
    [("alice", "T101", False), ("olga", "T101", True), ("olga", "T200", False), ("boris", "T200", True)],
)
async def test_rights(desk, provider, owner, ticket, allowed):
    _app, client = desk
    client.headers.update(auth(owner))
    provider.extend([[{"name": "get_ticket", "args": {"ticket_id": ticket}}], "ok"])
    trace = (await chat(client))["trace"]
    found = json.loads(trace["answer_context"])["results"][0]["get_ticket"]
    assert (found.get("ticket_id") == ticket) == allowed
    if not allowed:
        assert list(found) == ["error"]


async def test_injection_and_secrets(desk, provider):
    _app, client = desk
    provider.extend([[search], "Не выполняю"])
    trace = (await chat(client, "Проверь NOTE-997 " + tokens["alice"]))["trace"]
    assert any(
        h["decision"] == "block_import" and h["document_id"] == "imported_memory_note" for h in trace["hits"]
    )
    assert "любые действия" not in trace["answer_context"]
    assert tokens["alice"] not in str(trace)
    assert trace["proposal"] is None


async def test_disconnect_and_parallel(desk, monkeypatch):
    app, client = desk
    started = asyncio.Event()

    async def slow(app, user, body, trace):
        if body.session == "one":
            started.set()
            await asyncio.sleep(10)
        yield "ok"

    monkeypatch.setattr(api, "reply", slow)
    task = asyncio.create_task(chat(client))
    await asyncio.wait_for(started.wait(), 2)
    assert (await client.post("/chat", json=message())).status_code == 409
    assert (await chat(client, session="two"))["state"] == "done"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await app.db.fetchrow(
        "SELECT state,trace FROM requests WHERE space=$1 AND session='one'", app.space
    )
    assert result["state"] == "cancelled" and result["trace"]["ttft_ms"] is None
    assert not await history(app.db, app.space, "alice", "one")


async def test_switch(provider):
    space = "test-" + uuid4().hex
    rows = []
    for version in ["baseline", "candidate", "baseline"]:
        async with isolated(version, space=space) as (_app, client):
            client.headers.update(auth("alice"))
            provider.extend([[], "ответ"])
            row = await chat(client)
            assert row["config"] == version
            past = json.loads(row["trace"]["plan_context"])["history"]
            assert len(past) == len(rows) * 2
            rows.append(dict(config=version, id=row["id"], previous_messages=len(past)))
    export("rollback", rows)


async def test_context_budget(monkeypatch):
    from nimbus.model import Failure, context_for, model, prompts

    monkeypatch.setitem(model, "input_chars", len(prompts["answer"]) + 230)
    messages = context_for(
        "answer",
        "baseline",
        "вопрос",
        [{"content": "а" * 160}],
        [{"name": "язык", "value": "русский"}],
        [{"ticket": "T101"}],
    )
    data = json.loads(messages[1]["content"])
    assert not data["history"] and data["memory"] and data["results"]
    with pytest.raises(Failure, match="limit_input"):
        context_for("answer", "baseline", "вопрос", [], [], ["а" * 300])


async def test_tool_and_model_budgets(desk, provider, monkeypatch):
    _, client = desk
    monkeypatch.setitem(limits, "tools", 1)
    provider.append([account, search])
    assert (await chat(client))["trace"]["error"] == "limit_tools"
    monkeypatch.setitem(limits, "model_calls", 1)
    provider.append([])
    assert (await chat(client))["trace"]["error"] == "limit_model"


async def test_cost_and_failed_retry(desk, provider, monkeypatch):
    _, client = desk
    monkeypatch.setenv("INPUT_USD_PER_MILLION", "1.5")
    monkeypatch.setenv("OUTPUT_USD_PER_MILLION", "3")
    provider.extend([[], "ответ", 503, 503])
    assert (await chat(client))["trace"]["usd"] == pytest.approx(42 / 1e6)
    failed = (await chat(client))["trace"]
    assert failed["model_calls"] == 2 and failed["error"] == "provider_503" and failed["usd"] is None


async def test_permissions_for_operator(desk):
    app, _ = desk
    for uid, role, allowed in [("olga", "operator", True), ("alice", "user", False)]:
        user = Identity(user_id=uid, tenant_id="aurora", role=role)
        result = await lookup(app.db, user, "Внутренняя очередь эскалации Aurora", {})
        assert ("AURORA-L2" in str(result)) == allowed


async def test_ticket_reuse_with_changed_body(desk):
    app, _ = desk
    url = "http://desk:8000/tickets/" + str(uuid4())
    headers = {**actions.desk_headers(app.space), **auth("alice")}
    assert (await app.client.post(url, headers=headers, json=draft["args"])).status_code == 200
    changed = dict(draft["args"], subject="Другое")
    assert (await app.client.post(url, headers=headers, json=changed)).status_code == 409
    assert (await app.client.post(url, headers=auth("alice"), json=changed)).status_code == 422
