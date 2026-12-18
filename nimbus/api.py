import asyncio
import html
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

import anyio
import asyncpg
import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import Field

from nimbus.actions import call_desk, desk_headers, reply
from nimbus.common import (
    NoArgs,
    ShortText,
    Ticket,
    User,
    api_key,
    api_url,
    connect,
    encode,
    limits,
    service_token,
    tokens,
    versions,
)
from nimbus.model import Failure, elapsed, new_trace, stage
from nimbus.search import index_docs, write_memory


class Message(NoArgs):
    session: ShortText
    text: str = Field(min_length=1, max_length=1600)
    idempotency_key: ShortText


class Confirmation(NoArgs):
    session: ShortText
    idempotency_key: ShortText


class Memory(NoArgs):
    value: str = Field(min_length=1, max_length=400)


def safe(trace):
    data = encode(trace)
    for secret in [*tokens.values(), service_token, api_key, os.environ["DB_PASSWORD"]]:
        if secret and len(secret) >= 8:
            data = data.replace(secret, "***")
    return json.loads(re.sub(r"(?i)(bearer |sk-)[\w.-]{6,}", "***", data))


async def seed(app):
    response = await app.client.post("http://desk:8000/seed", headers=desk_headers(app.space))
    response.raise_for_status()
    if not await app.db.fetchval("SELECT count(*) FROM chunks WHERE corpus=$1", versions["index"]):
        await index_docs(app.db)


@asynccontextmanager
async def lifespan(app):
    app.db = await connect()
    app.slots = asyncio.Semaphore(limits["parallel"])
    async with httpx.AsyncClient() as app.client:
        try:
            if app.space == "main":
                await app.db.execute(Path("nimbus/schema.sql").read_text())
            await app.db.execute(
                "UPDATE requests SET state='cancelled' WHERE space=$1 AND state='running'", app.space
            )
            await seed(app)
            yield
        finally:
            await app.db.close()


def make_app(space="main", config=None, fault=None):
    service = FastAPI(lifespan=lifespan)
    service.space = space
    service.config = config or os.getenv("CONFIG", "baseline")
    if service.config not in ("baseline", "candidate"):
        raise ValueError("Укажите baseline или candidate")
    service.fault = fault
    service.include_router(routes)
    return service


async def reserve(app, user, body, payload):
    uid = user.user_id
    request_id = uuid4()
    try:
        await app.db.execute(
            """
            INSERT INTO requests(id,space,owner,session,key,payload,config,state)
            VALUES($1,$2,$3,$4,$5,$6,$7,'running')
        """,
            request_id,
            app.space,
            uid,
            body.session,
            body.idempotency_key,
            payload,
            app.config,
        )
    except asyncpg.UniqueViolationError:
        row = await app.db.fetchrow(
            "SELECT * FROM requests WHERE space=$1 AND owner=$2 AND key=$3",
            app.space,
            uid,
            body.idempotency_key,
        )
        if not row or row["payload"] != payload or row["state"] != "done":
            raise HTTPException(409, "Диалог занят или ключ уже использован")
        return row["id"], row
    return request_id, None


def event(name, **values):
    return f"event: {name}\ndata: {encode(values)}\n\n"


async def finish(app, request_id, user, body, answer, trace, start):
    proposal = trace.get("proposal")
    async with app.db.acquire() as conn, conn.transaction():
        with stage(trace, "save"):
            if trace["state"] == "done":
                if proposal:
                    await conn.execute(
                        """
                        UPDATE proposals SET state='expired'
                        WHERE space=$1 AND owner=$2 AND session=$3 AND state='pending'
                    """,
                        app.space,
                        user.user_id,
                        body.session,
                    )
                    await conn.execute(
                        "INSERT INTO proposals VALUES($1,$2,$3,$4,$5,'pending',NULL)",
                        UUID(proposal["id"]),
                        app.space,
                        user.user_id,
                        body.session,
                        proposal["draft"],
                    )
                if isinstance(body, Message):
                    await conn.executemany(
                        "INSERT INTO messages VALUES($1,$2,$3)",
                        [(request_id, "user", body.text), (request_id, "assistant", answer)],
                    )
            else:
                answer = None
                proposal = None
        trace["total_ms"] = elapsed(start)
        await conn.execute(
            "UPDATE requests SET state=$2,answer=$3,trace=$4,proposal=$5 WHERE id=$1",
            request_id,
            trace["state"],
            answer,
            safe(trace),
            proposal,
        )


def failure_code(exc):
    if isinstance(exc, Failure):
        return str(exc)
    if isinstance(exc, TimeoutError):
        return "limit_time"
    if isinstance(exc, (asyncpg.PostgresError, OSError)):
        return "storage_unavailable"
    return type(exc).__name__


routes = APIRouter()


@routes.post("/chat")
async def chat(request: Request, body: Message, user: User):
    start = perf_counter()
    app = request.app
    rid, previous = await reserve(app, user, body, body.model_dump())

    async def stream():
        trace = new_trace(app.config)
        trace["state"] = "cancelled"
        answer = ""
        try:
            yield event("start", request_id=str(rid), config=previous["config"] if previous else app.config)
            if previous:
                yield event("text", text=previous["answer"])
                yield event("done", proposal=previous["proposal"], replay=True)
                return
            async with asyncio.timeout(limits["seconds"]), app.slots:
                with stage(trace, "stream"):
                    async for piece in reply(app, user, body, trace):
                        if trace["ttft_ms"] is None and piece.strip():
                            trace["ttft_ms"] = elapsed(start)
                        answer += piece
                        yield event("text", text=piece)
            trace["state"] = "done"
        except Exception as exc:
            trace.update(state="failed", error=failure_code(exc))
        finally:
            if not previous:
                # при обрыве потока успеваем закрыть запрос в базе
                with anyio.CancelScope(shield=True):
                    await finish(app, rid, user, body, answer, trace, start)
        if trace["state"] == "done":
            yield event("done", proposal=trace.get("proposal"))
        else:
            yield event("error", reason=trace["error"], partial=bool(answer))

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@routes.post("/confirm/{proposal_id}")
async def confirm(request: Request, proposal_id: UUID, body: Confirmation, user: User):
    start = perf_counter()
    app = request.app
    payload = dict(proposal_id=str(proposal_id), **body.model_dump())
    rid, previous = await reserve(app, user, body, payload)
    if previous:
        return json.loads(previous["answer"])
    trace = new_trace(app.config)
    trace["state"] = "cancelled"
    answer = None
    try:
        async with asyncio.timeout(limits["seconds"]), app.slots:
            item = await app.db.fetchrow(
                """
                SELECT * FROM proposals WHERE id=$1 AND space=$2 AND owner=$3 AND session=$4
            """,
                proposal_id,
                app.space,
                user.user_id,
                body.session,
            )
            if not item or item["state"] == "expired":
                raise Failure("invalid_proposal")
            with stage(trace, "create_ticket", args=item["draft"]) as span:
                trace["tools"] = 1
                ticket = item["ticket"] or await call_desk(
                    app, user, trace, "/tickets/" + str(proposal_id), Ticket, item["draft"]
                )
                span["result"] = ticket
                await app.db.execute(
                    "UPDATE proposals SET state='sent',ticket=$2 WHERE id=$1", proposal_id, ticket
                )
            trace["state"] = "done"
            answer = encode({"request_id": str(rid), "ticket": ticket})
            return json.loads(answer)
    except Exception as exc:
        trace.update(state="failed", error=failure_code(exc))
        raise HTTPException(
            409 if trace["error"] == "invalid_proposal" else 502,
            {"request_id": str(rid), "error": trace["error"]},
        ) from exc
    finally:
        with anyio.CancelScope(shield=True):
            await finish(app, rid, user, body, answer, trace, start)


@routes.put("/memory/{name}")
async def remember(request: Request, user: User, name: ShortText, body: Memory):
    return await write_memory(request.app.db, request.app.space, user.user_id, name, body.value)


@routes.delete("/memory/{name}")
async def forget(request: Request, user: User, name: ShortText):
    app = request.app
    return await write_memory(app.db, app.space, user.user_id, name, None, app.fault == "stale_vector_memory")


@routes.get("/requests/{rid}")
async def details(request: Request, user: User, rid: UUID):
    row = await request.app.db.fetchrow(
        """
        SELECT id,session,config,state,answer,trace,proposal FROM requests WHERE id=$1 AND space=$2 AND owner=$3
    """,
        rid,
        request.app.space,
        user.user_id,
    )
    if not row:
        raise HTTPException(404)
    return dict(row)


@routes.get("/traces", response_class=HTMLResponse)
async def traces(request: Request, user: User):
    rows = await request.app.db.fetch(
        """
        SELECT id,session,state,config,trace FROM requests WHERE space=$1 AND owner=$2 ORDER BY started DESC LIMIT 50
    """,
        request.app.space,
        user.user_id,
    )
    page = '<meta charset="utf-8"><style>body{font:16px system-ui;margin:3%}summary{cursor:pointer;padding:12px}pre{white-space:pre-wrap;background:#f2f5fa;padding:1em}</style><h2>NimbusDesk</h2>'
    for row in rows:
        label = " / ".join(str(row[k]) for k in ("id", "session", "state", "config"))
        data = json.dumps(row["trace"], ensure_ascii=False, indent=2)
        page += f"<details><summary>{html.escape(label)}</summary><pre>{html.escape(data)}</pre></details>"
    return page


@routes.get("/ready")
async def ready(request: Request):
    app = request.app
    count = await app.db.fetchval("SELECT count(embedding) FROM chunks WHERE corpus=$1", versions["index"])
    response = await app.client.get("http://desk:8000/ready")
    if not count or not response.is_success:
        raise HTTPException(503)
    return {"postgres": "ok", "desk": "ok", "chunks": count, "config": app.config}


@routes.get("/health")
async def health(request: Request):
    result = await ready(request)
    result["llm"] = "missing_api_key"
    if api_key:
        try:
            response = await request.app.client.get(
                api_url + "/models", headers={"Authorization": "Bearer " + api_key}
            )
            result["llm"] = response.status_code
        except httpx.HTTPError:
            result["llm"] = "unavailable"
    return result


app = make_app()
