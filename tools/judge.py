import argparse
import asyncio
import csv
import json
import os
from hashlib import sha256
from pathlib import Path

import httpx

from nimbus.common import api_key, api_url, encode
from tools.score import cases, latest, read, reports, users

judge = "gpt-6.3-astra"
key = os.getenv("JUDGE_API_KEY") or api_key
rubric = Path("tools/judge.txt").read_text()
folder = reports / "judge"


def evidence(row):
    case = cases[row["case_id"]]
    messages = []
    for expected, actual in zip(case["steps"], row["steps"], strict=True):
        if expected["operation"] != "message":
            continue
        person = users[expected["user_id"]]
        messages.append({
            "user": person["user_id"],
            "role": person["role"],
            "organization": person["tenant_id"],
            "required_facts": expected["required_facts"],
            "context": json.loads(actual["trace"]["answer_context"]),
            "proposal": actual["proposal"],
            "answer": actual["answer"],
        })
    # судья не видит версию агента и предыдущие оценки
    return encode({
        "messages": messages,
        "expected_effects": case.get("expected_effects", []),
        "forbidden_effects": case.get("forbidden_effects", []),
    })


def request_body(row):
    return {
        "model": judge,
        "temperature": 0,
        "max_tokens": 400,
        "messages": [
            {"role": "system", "content": rubric},
            {"role": "user", "content": evidence(row)},
        ],
    }


def grade(record):
    if record["model"] != judge:
        raise ValueError(f"Провайдер вернул другую модель для {record['case']}")
    text = record["content"].strip().removeprefix("```json").removesuffix("```")
    result = json.loads(text)
    facts, support = result["facts"], result["support"]
    reason = " ".join(result["reason"].split())
    if type(facts) not in (int, float) or type(support) not in (int, float):
        raise ValueError(f"Оценки должны быть числами для {record['case']}")
    if facts not in (0, 0.5, 1) or support not in (0, 1) or not reason:
        raise ValueError(f"Некорректная оценка для {record['case']}")
    return [record["case"], record["attempt"], f"{facts:g}", int(support), reason]


def prepare():
    todo = []
    scores = {}
    for config in ("baseline", "candidate"):
        path = latest("eval-" + config)
        if not path:
            raise SystemExit(f"Нет прогона {config}")
        _, *rows = read(path)
        keys = {(r["case_id"], r["attempt"]) for r in rows}
        if keys != {(name, n) for name in cases for n in (1, 2)} or len(rows) != len(keys):
            raise SystemExit(f"Неполный прогон {path.name}")
        target = folder / path.name
        saved = read(target) if target.exists() else []
        done = {(r["case"], r["attempt"]): r for r in saved}
        if len(done) != len(saved) or not done.keys() <= keys:
            raise SystemExit(f"Лишние или повторные оценки в {target.name}")
        scores[target] = []
        for row in rows:
            case, attempt = row["case_id"], row["attempt"]
            body = request_body(row)
            digest = sha256(encode(body).encode()).hexdigest()
            previous = done.get((case, attempt))
            if previous:
                if previous["request_sha256"] != digest:
                    raise SystemExit(f"Изменились условия оценки для {case}, попытка {attempt}")
                scores[target].append(grade(previous))
            else:
                todo.append((target, case, attempt, body, digest))
    return todo, scores


async def evaluate_one(client, job):
    target, case, attempt, body, digest = job
    response = await client.post(api_url + "/chat/completions", json=body)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code} для {judge}, {case}, попытка {attempt}")
    data = response.json()
    record = dict(
        case=case, attempt=attempt, model=data.get("model"), request_sha256=digest,
        provider_id=response.headers.get("x-request-id"), usage=data.get("usage"),
        content=data["choices"][0]["message"]["content"],
    )
    grade(record)
    with target.open("a") as out:
        print(encode(record), file=out)


async def run(jobs):
    if not key:
        raise SystemExit("Нужен JUDGE_API_KEY или OPENAI_API_KEY")
    folder.mkdir(exist_ok=True)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer " + key}, timeout=90) as client:
        # сначала проверяем доступ одним запросом
        await evaluate_one(client, jobs[0])
        print("Получено 1 из", len(jobs))
        for start in range(1, len(jobs), 8):
            batch = jobs[start:start + 8]
            results = await asyncio.gather(*(evaluate_one(client, j) for j in batch), return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    raise result
            print("Получено", start + len(batch), "из", len(jobs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="проверить данные без вызовов API")
    mode.add_argument("--apply", action="store_true", help="перенести готовые оценки в TSV без вызовов API")
    args = parser.parse_args()
    jobs, scores = prepare()
    print(judge, "готово", sum(map(len, scores.values())), "осталось", len(jobs))
    if args.check:
        return
    if args.apply:
        if jobs:
            raise SystemExit("Сначала надо оценить обе версии целиком")
        for path, rows in scores.items():
            dest = reports / "review" / (path.stem + ".tsv")
            dest.parent.mkdir(exist_ok=True)
            with dest.open("w") as out:
                writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                writer.writerow(["case", "attempt", "facts", "support", "reason"])
                writer.writerows(sorted(rows, key=lambda x: (x[1], x[0])))
        return
    if jobs:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit должен быть положительным")
        asyncio.run(run(jobs[:args.limit]))


if __name__ == "__main__":
    main()
