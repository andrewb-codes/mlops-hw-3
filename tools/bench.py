import asyncio
import json
import os
import socket
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
import uvicorn

from nimbus.api import make_app
from nimbus.common import api_key, digest, encode, model_name, settings, tokens, versions
from nimbus.model import elapsed


def read_cases(split):
    return [json.loads(line) for line in Path(f"data/cases_{split}.jsonl").read_text().splitlines()]


def auth(user):
    return {"Authorization": "Bearer " + tokens[user]}


@asynccontextmanager
async def isolated(config, fault=None, space=None):
    service = make_app(space or "test-" + uuid4().hex, config, fault)
    async with service.router.lifespan_context(service):
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield service, client


def events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


async def scenario(case, config):
    space = "test-" + uuid4().hex
    fault = (case.get("fault") or {}).get("type")
    proposals = {}
    steps = []
    remaining = list(case["steps"])
    while remaining:
        async with isolated(config, fault, space) as (app, client):
            while remaining:
                command = remaining.pop(0)
                op = command["operation"]
                user = command["user_id"]
                client.headers.update(auth(user))
                step = dict(operation=op, user=user)
                steps.append(step)
                if op == "restart_application":
                    break
                if op == "capture_proposal":
                    proposals[command["save_as"]] = proposals.get("latest")
                    continue
                if op in ("remember", "update_memory", "delete_memory"):
                    path = "/memory/" + command["memory_key"]
                    if op == "delete_memory":
                        response = await client.delete(path)
                    else:
                        response = await client.put(path, json={"value": command["value"]})
                    step["result"] = response.raise_for_status().json()
                    continue
                body = dict(
                    session=command["session"], idempotency_key=command.get("idempotency_key", uuid4().hex)
                )
                if op == "message":
                    response = await client.post("/chat", json=dict(text=command["text"], **body))
                    rid = events(response.raise_for_status().text)[0]["request_id"]
                else:
                    pid = proposals.get(command["proposal"])
                    if not pid:
                        step["error"] = "missing_proposal"
                        continue
                    response = await client.post("/confirm/" + pid, json=body)
                    step["http"] = response.status_code
                    result = response.json()
                    rid = result.get("request_id") or result.get("detail", {}).get("request_id")
                    if not rid:
                        step["error"] = "missing_request"
                        continue
                row = (await client.get("/requests/" + rid)).raise_for_status().json()
                step.update(row)
                if row["proposal"]:
                    proposals["latest"] = row["proposal"]["id"]
            tickets = await app.db.fetch(
                "SELECT body FROM tickets WHERE space=$1 AND proposal_id IS NOT NULL", space
            )
            facts = await app.db.fetch(
                "SELECT owner,name,version,deleted FROM memories WHERE space=$1", space
            )
            vectors = await app.db.fetchval("SELECT count(*) FROM memory_vectors WHERE space=$1", space)
    return dict(
        case_id=case["case_id"],
        steps=steps,
        tickets=[t["body"] for t in tickets],
        memories=[dict(f) for f in facts],
        vectors=vectors,
    )


@asynccontextmanager
async def load_client(config):
    service = make_app("test-" + uuid4().hex, config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(service, log_level="warning"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Сервер нагрузки не запустился")
            await asyncio.sleep(0.05)
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=90) as client:
                yield service, client
        finally:
            server.should_exit = True
            await task


async def load(config, concurrency, save):
    questions = [read_cases("dev")[i]["steps"][0]["text"] for i in [0, 1, 6, 7, 9]]
    slots = asyncio.Semaphore(concurrency)
    async with load_client(config) as (app, client):

        async def send(idx):
            async with slots:
                body = dict(
                    text=questions[idx % len(questions)], session=uuid4().hex, idempotency_key=uuid4().hex
                )
                start = perf_counter()
                row = dict(index=idx, warmup=idx < 0, text=body["text"], state="failed", ttft_ms=None)
                try:
                    async with client.stream("POST", "/chat", headers=auth("alice"), json=body) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            data = json.loads(line[6:])
                            if "request_id" in data:
                                row["id"] = data["request_id"]
                            if row["ttft_ms"] is None and data.get("text", "").strip():
                                row["ttft_ms"] = elapsed(start)
                            if "reason" in data:
                                row["error"] = data["reason"]
                            if "proposal" in data:
                                row["state"] = "done"
                except httpx.HTTPError as exc:
                    row["error"] = type(exc).__name__
                row["total_ms"] = elapsed(start)
                if "id" in row:
                    trace = await app.db.fetchval("SELECT trace FROM requests WHERE id=$1", row["id"])
                    if trace:
                        row.update(
                            {
                                k: trace[k]
                                for k in ("input_tokens", "output_tokens", "retries", "model_calls", "usd")
                            }
                        )
                        row["provider_ids"] = [s["provider_id"] for s in trace["spans"] if "provider_id" in s]
                        row["provider_ms"] = sum(s["ms"] for s in trace["spans"] if s["name"] == "llm")
                save(row)

        await send(-1)
        start = perf_counter()
        await asyncio.gather(*(send(i) for i in range(30)))
        save(dict(seconds=perf_counter() - start))


async def main(mode, config, concurrency="1"):
    if not api_key:
        sys.exit("Заполните .env и выполните make up")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = "-" + concurrency if mode == "load" else ""
    target = Path(f"reports/results/{mode}-{config}{suffix}-{stamp}.jsonl")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x") as out:

        def save(row):
            print(encode(row), file=out, flush=True)
            print(row.get("case_id", row.get("index", target)), row.get("attempt", ""), flush=True)

        prices = {
            k: os.getenv(k)
            for k in ["INPUT_USD_PER_MILLION", "OUTPUT_USD_PER_MILLION", "PRICE_SOURCE", "PRICE_DATE"]
        }
        save(
            dict(
                config=config,
                model=model_name,
                settings=settings,
                versions=versions,
                prices=prices,
                runner=digest("tools/bench.py"),
                concurrency=int(concurrency),
                started=stamp,
            )
        )
        if mode == "load":
            return await load(config, int(concurrency), save)
        cases = read_cases(mode)
        if mode == "eval":
            cases += read_cases("extra")
        slots = asyncio.Semaphore(int(concurrency))

        async def run_case(case, attempt):
            async with slots:
                result = await scenario(case, config)
                save(dict(attempt=attempt, **result))

        for attempt in range(1, 3 if mode == "eval" else 2):
            await asyncio.gather(*(run_case(case, attempt) for case in cases))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
