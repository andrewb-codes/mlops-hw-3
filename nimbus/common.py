import json
import os
import secrets
import tomllib
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import asyncpg
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

settings = tomllib.loads(Path("settings.toml").read_text())
limits = settings["limits"]
model = settings["model"]
search = settings["search"]
prompts = {p.stem: p.read_text() for p in Path("prompts").glob("*.txt")}
initial = json.loads(Path("data/service_state.json").read_text())
api_url = os.environ["OPENAI_BASE_URL"].rstrip("/") if "OPENAI_BASE_URL" in os.environ else ""
api_key = os.getenv("OPENAI_API_KEY", "")
model_name = os.getenv("OPENAI_MODEL", "")
service_token = os.environ["SERVICE_TOKEN"]
tokens = {u["user_id"]: os.environ[u["user_id"].upper() + "_TOKEN"] for u in initial["identities"]}
if len(set(tokens.values())) != len(tokens) or not all(tokens.values()) or not service_token:
    raise ValueError("Нужны разные непустые токены")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(*patterns):
    files = sorted(p for pattern in patterns for p in Path(".").glob(pattern))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]


versions = {
    "code": digest("nimbus/*.py", "nimbus/*.sql", "requirements.txt"),
    "prompts": digest("prompts/*.txt"),
    "config": digest("settings.toml"),
    "index": digest("data/knowledge.jsonl", "nimbus/search.py", "settings.toml"),
    "data": digest("data/*"),
    "schema": digest("nimbus/common.py", "nimbus/actions.py"),
}


async def connect():
    async def codecs(conn):
        await conn.set_type_codec("jsonb", encoder=encode, decoder=json.loads, schema="pg_catalog")

    return await asyncpg.create_pool(
        host="db",
        database="nimbus",
        user="postgres",
        password=os.environ["DB_PASSWORD"],
        min_size=1,
        max_size=12,
        command_timeout=5,
        init=codecs,
    )


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal["operator", "user"]


def authenticate(auth: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    for row in initial["identities"]:
        if secrets.compare_digest(auth.credentials.encode(), tokens[row["user_id"]].encode()):
            return Identity(**row)
    raise HTTPException(401, "Неизвестный токен")


User = Annotated[Identity, Depends(authenticate)]
Service = Literal["upload", "search", "auth"]
ShortText = Annotated[str, Field(min_length=1, max_length=120)]
TicketId = Annotated[str, Field(pattern=r"^T[0-9]{1,15}$")]


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class StatusQuery(NoArgs):
    service_id: Service


class TicketQuery(NoArgs):
    ticket_id: TicketId


class Draft(StatusQuery):
    subject: ShortText
    description: str = Field(min_length=1, max_length=600)
    priority: Literal["P1", "P2", "P3"]


class Ticket(Draft, TicketQuery):
    status: str
    user_id: str
    tenant_id: str


class Account(NoArgs):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Status(StatusQuery):
    region: str
    status: str
    incident_id: str | None
    description: str
