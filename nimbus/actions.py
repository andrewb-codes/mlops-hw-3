import asyncio
from uuid import uuid4

import httpx
from pydantic import Field, ValidationError

from nimbus.common import (
    Account,
    Draft,
    NoArgs,
    Status,
    StatusQuery,
    Ticket,
    TicketQuery,
    encode,
    limits,
    service_token,
    tokens,
)
from nimbus.model import Failure, context_for, generate, parse_plan, stage
from nimbus.search import history, lookup, recall


class SearchQuery(NoArgs):
    query: str = Field(default="", max_length=400)


arguments = {
    "get_account": NoArgs,
    "get_ticket": TicketQuery,
    "get_service_status": StatusQuery,
    "search_knowledge": SearchQuery,
    "propose_ticket": Draft,
}


def desk_headers(space):
    return {"X-Internal": service_token, "X-Space": space}


async def call_desk(app, user, trace, path, schema, body=None):
    headers = desk_headers(app.space)
    headers["Authorization"] = "Bearer " + tokens[user.user_id]
    if body and app.fault == "lost_write_response_once":
        headers["X-Lose-Reply"] = "true"
    for attempt in range(limits["attempts"]):
        trace["retries"] += int(attempt > 0)
        with stage(trace, "http", path=path, attempt=attempt + 1) as span:
            try:
                response = await app.client.request(
                    "POST" if body else "GET",
                    "http://desk:8000" + path,
                    json=body,
                    headers=headers,
                    timeout=limits["http_timeout"],
                )
                span["http"] = response.status_code
                if response.status_code in (403, 404) and not body:
                    span["state"] = "denied"
                    return {"error": "Нет доступа или запись отсутствует"}
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    raise Failure("desk_rejected")
                response.raise_for_status()
                result = schema.model_validate(response.json()).model_dump()
                if result.get("tenant_id", user.tenant_id) != user.tenant_id:
                    raise Failure("wrong_owner")
                if schema is Ticket and user.role != "operator" and result["user_id"] != user.user_id:
                    raise Failure("wrong_owner")
                return result
            except httpx.HTTPError as exc:
                span["state"] = type(exc).__name__
                if attempt + 1 == limits["attempts"]:
                    raise Failure("desk_unavailable") from exc
        await asyncio.sleep(limits["backoff"])


async def run_tools(app, user, question, calls, trace):
    results = []
    proposal = None
    seen = set()
    names = [c.get("name") for c in calls if isinstance(c, dict)]
    if "get_service_status" in names and "get_account" not in names:
        calls.insert(0, {"name": "get_account", "args": {}})
    for call in calls:
        if trace["tools"] >= limits["tools"]:
            raise Failure("limit_tools")
        if not isinstance(call, dict) or set(call) != {"name", "args"} or not isinstance(call["name"], str):
            raise Failure("invalid_call")
        name = call["name"]
        if name not in arguments:
            raise Failure("unknown_tool")
        try:
            args = arguments[name].model_validate(call["args"])
        except ValidationError as exc:
            raise Failure("invalid_arguments") from exc
        signature = (name, encode(args.model_dump()))
        if signature in seen or (proposal and name == "propose_ticket"):
            raise Failure("limit_repeat")
        seen.add(signature)
        trace["tools"] += 1
        with stage(trace, name, args=args.model_dump()) as span:
            if name == "search_knowledge":
                query = (args.query + " " + question).strip()
                result = await lookup(app.db, user, query, trace)
            elif name == "get_account":
                result = await call_desk(app, user, trace, "/account", Account)
            elif name == "get_service_status":
                result = await call_desk(app, user, trace, "/status/" + args.service_id, Status)
            elif name == "get_ticket":
                result = await call_desk(app, user, trace, "/tickets/" + args.ticket_id, Ticket)
            else:
                proposal = {"id": str(uuid4()), "draft": args.model_dump()}
                result = proposal
            span["result"] = result
            results.append({name: result})
    trace["proposal"] = proposal
    return results


async def reply(app, user, body, trace):
    with stage(trace, "history"):
        recent = await history(app.db, app.space, user.user_id, body.session)
    with stage(trace, "memory"):
        memories = await recall(app.db, app.space, user.user_id, body.text)

    def messages(phase, results):
        data = context_for(phase, trace["config"], body.text, recent, memories, results)
        trace[phase + "_context"] = data[1]["content"]
        return data

    plan = "".join([piece async for piece in generate(app.client, trace, "plan", messages("plan", []))])
    trace["plan"] = plan
    results = await run_tools(app, user, body.text, parse_plan(plan), trace)
    async for piece in generate(app.client, trace, "answer", messages("answer", results)):
        yield piece
