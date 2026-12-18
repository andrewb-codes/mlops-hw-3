import asyncio
import json
import os
import re
from contextlib import contextmanager
from time import perf_counter

import httpx

from nimbus.common import api_key, api_url, encode, limits, model, model_name, prompts, settings, versions


class Failure(Exception):
    pass


def elapsed(start):
    return round(1000 * (perf_counter() - start), 2)


@contextmanager
def stage(trace, name, **details):
    span = dict(name=name, **details, state="ok")
    trace["spans"].append(span)
    start = perf_counter()
    try:
        yield span
    except BaseException as exc:
        span["state"] = str(exc) if isinstance(exc, Failure) else type(exc).__name__
        raise
    finally:
        span["ms"] = elapsed(start)


def new_trace(config):
    return dict(
        config=config,
        versions=versions,
        spans=[],
        ttft_ms=None,
        model_calls=0,
        tools=0,
        input_tokens=0,
        output_tokens=0,
        reserved=0,
        retries=0,
        usd=0.0,
    )


def account_usage(trace, span, usage):
    rates = [os.getenv(field) for field in ("INPUT_USD_PER_MILLION", "OUTPUT_USD_PER_MILLION")]
    span["usage"] = usage
    if usage:
        trace["input_tokens"] += usage["prompt_tokens"]
        trace["output_tokens"] += usage["completion_tokens"]
    if usage and all(rates):
        span["usd"] = (
            float(rates[0]) * usage["prompt_tokens"] + float(rates[1]) * usage["completion_tokens"]
        ) / 1e6
        if trace["usd"] is not None:
            trace["usd"] += span["usd"]
    else:
        span["cost_unavailable"] = "missing_usage" if not usage else "no_rate"
        trace["usd"] = None


def fit(items, chars):
    kept = []
    for item in items:
        chars -= len(encode(item)) + 1
        if chars < 0:
            break
        kept.append(item)
    return kept


def context_for(phase, config, question, history, memories, results):
    prompt = prompts[phase]
    if phase == "answer" and settings[config]["answer_prompt"] == "checked":
        prompt += prompts["checked"]
    context = dict(
        question=question,
        results=results,
        memory=fit(memories, model["memory_chars"]),
        history=fit(history, model["history_chars"])[::-1],
    )
    for key in ("history", "memory"):
        while context[key] and len(encode(context)) + len(prompt) > model["input_chars"]:
            context[key].pop(0 if key == "history" else -1)
    if len(encode(context)) + len(prompt) > model["input_chars"]:
        raise Failure("limit_input")
    return [{"role": "system", "content": prompt}, {"role": "user", "content": encode(context)}]


async def generate(client, trace, phase, messages):
    if not api_key:
        raise Failure("missing_api_key")
    cap = model["plan_tokens" if phase == "plan" else "reply_tokens"]
    payload = dict(
        model=model_name, messages=messages, temperature=model["temperature"], stream=True, max_tokens=cap
    )
    if model["include_usage"]:
        payload["stream_options"] = {"include_usage": True}
    for attempt in range(limits["attempts"]):
        if trace["model_calls"] >= limits["model_calls"] or trace["reserved"] + cap > limits["output_tokens"]:
            raise Failure("limit_model")
        trace["reserved"] += cap
        trace["model_calls"] += 1
        trace["retries"] += int(attempt > 0)
        delay = limits["backoff"]
        with stage(
            trace,
            "llm",
            phase=phase,
            model=model_name,
            prompt=versions["prompts"],
            temperature=model["temperature"],
            max_tokens=cap,
            attempt=attempt + 1,
            first_ms=None,
        ) as span:
            start = perf_counter()
            usage = None
            try:
                async with client.stream(
                    "POST",
                    api_url + "/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer " + api_key},
                    timeout=model["timeout"],
                ) as response:
                    span["http"] = response.status_code
                    if "x-request-id" in response.headers:
                        span["provider_id"] = response.headers["x-request-id"]
                    if response.status_code == 429 or response.status_code >= 500:
                        retry_after = response.headers.get("retry-after", "")
                        if retry_after.isdigit():
                            delay = max(delay, int(retry_after))
                        raise Failure("provider_" + str(response.status_code))
                    if response.status_code != 200:
                        raise Failure("rejected_" + str(response.status_code))
                    finished = False
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            finished = True
                            break
                        part = json.loads(data)
                        usage = part.get("usage") or usage
                        if not part.get("choices"):
                            continue
                        choice = part["choices"][0]
                        if choice.get("finish_reason") == "length":
                            raise Failure("limit_output")
                        piece = choice.get("delta", {}).get("content")
                        if piece:
                            if span["first_ms"] is None:
                                span["first_ms"] = elapsed(start)
                            yield piece
                    if not finished or span["first_ms"] is None:
                        raise Failure("incomplete_stream")
                    return
            except (httpx.HTTPError, Failure) as exc:
                reason = str(exc) if isinstance(exc, Failure) else type(exc).__name__
                span["state"] = reason
                # новую генерацию после первого фрагмента уже не начинаем
                if (
                    span["first_ms"] is not None
                    or attempt + 1 == limits["attempts"]
                    or reason.startswith(("rejected", "limit"))
                ):
                    raise Failure(reason) from exc
            finally:
                account_usage(trace, span, usage)
        await asyncio.sleep(delay)


def parse_plan(text):
    text = re.sub(r"^\s*```(?:json)?|\s*```\s*$", "", text)
    try:
        calls = json.loads(text)
    except ValueError as exc:
        raise Failure("invalid_plan") from exc
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        raise Failure("invalid_plan")
    return calls
