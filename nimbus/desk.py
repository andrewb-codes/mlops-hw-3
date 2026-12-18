from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from nimbus.common import (
    Account,
    Draft,
    Service,
    Status,
    Ticket,
    TicketId,
    User,
    connect,
    initial,
    service_token,
)


@asynccontextmanager
async def lifespan(app):
    global db
    db = await connect()
    await db.execute("""
        CREATE SEQUENCE IF NOT EXISTS ticket_number START 1000;
        CREATE TABLE IF NOT EXISTS tickets (
            space text, ticket_id text, proposal_id uuid, body jsonb NOT NULL,
            PRIMARY KEY(space, ticket_id), UNIQUE(space, proposal_id)
        )
    """)
    yield
    await db.close()


app = FastAPI(lifespan=lifespan)


def namespace(x_internal: Annotated[str, Header()], x_space: Annotated[str, Header()]):
    if not compare_digest(x_internal, service_token):
        raise HTTPException(403)
    return x_space


Space = Annotated[str, Depends(namespace)]


@app.get("/ready")
async def ready():
    return await db.fetchval("SELECT 1")


@app.post("/seed")
async def seed(space: Space):
    await db.executemany(
        "INSERT INTO tickets(space,ticket_id,body) VALUES($1,$2,$3) ON CONFLICT DO NOTHING",
        [(space, t["ticket_id"], t) for t in initial["tickets"]],
    )
    return {"ok": True}


@app.get("/account")
async def account(user: User, space: Space) -> Account:
    return Account(**next(a for a in initial["accounts"] if a["tenant_id"] == user.tenant_id))


@app.get("/status/{service_id}")
async def status(user: User, space: Space, service_id: Service) -> Status:
    region = (await account(user, space)).region
    return next(
        s for s in initial["service_statuses"] if s["service_id"] == service_id and s["region"] == region
    )


@app.get("/tickets/{ticket_id}")
async def ticket(user: User, space: Space, ticket_id: TicketId) -> Ticket:
    item = await db.fetchval("SELECT body FROM tickets WHERE space=$1 AND ticket_id=$2", space, ticket_id)
    if (
        not item
        or item["tenant_id"] != user.tenant_id
        or (item["user_id"] != user.user_id and user.role != "operator")
    ):
        raise HTTPException(404, "Обращение недоступно")
    return item


@app.post("/tickets/{proposal_id}")
async def create(
    user: User, space: Space, proposal_id: UUID, draft: Draft, x_lose_reply: Annotated[bool, Header()] = False
) -> Ticket:
    async with db.acquire() as conn, conn.transaction():
        number = await conn.fetchval("SELECT nextval('ticket_number')")
        body = Ticket(
            **draft.model_dump(),
            ticket_id=f"T{number}",
            user_id=user.user_id,
            tenant_id=user.tenant_id,
            status="open",
        )
        created = await conn.fetchval(
            """
            INSERT INTO tickets VALUES($1,$2,$3,$4) ON CONFLICT(space,proposal_id) DO NOTHING RETURNING body
        """,
            space,
            body.ticket_id,
            proposal_id,
            body.model_dump(),
        )
        if not created:
            saved = await conn.fetchval(
                "SELECT body FROM tickets WHERE space=$1 AND proposal_id=$2", space, proposal_id
            )
            if saved != {**body.model_dump(), "ticket_id": saved["ticket_id"]}:
                raise HTTPException(409)
            return saved

    # обрываем ответ уже после фиксации записи в тестовом пространстве
    if x_lose_reply and space.startswith("test-"):
        return StreamingResponse(iter([b""]), headers={"Content-Length": "1"})
    return body
