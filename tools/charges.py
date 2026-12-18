import json
import sys
from pathlib import Path

import httpx

from nimbus.common import api_key, api_url, model_name

if api_url not in {
    "https://ru.router-cheap.com/v1",
    "https://router.cheap/v1",
    "https://direct.router-cheap.com/v1",
}:
    raise SystemExit("Выгрузка списаний доступна для router.cheap")

is_judge = "--judge" in sys.argv
if is_judge:
    from tools.judge import judge, key

    model_name = judge
    api_key = key
    directory = Path("reports/judge")
    target = directory / "charges.json"
else:
    directory = Path("reports/results")
    target = Path("reports/charges.json")
charges = json.loads(target.read_text()) if target.exists() else {}
requested = {}
for path in directory.glob("*.jsonl"):
    lines = path.read_text().splitlines()
    if not lines or json.loads(lines[0])["model"] != model_name:
        continue
    for line in (lines if is_judge else lines[1:]):
        item = json.loads(line)
        if is_judge and item.get("provider_id"):
            requested[item["provider_id"]] = path.name
        for step in item.get("steps", []):
            for span in step.get("trace", {}).get("spans", []):
                if span.get("provider_id"):
                    requested[span["provider_id"]] = path.name
        for pid in item.get("provider_ids", []):
            requested[pid] = path.name

if not requested:
    raise SystemExit("Нет идентификаторов для сверки")

response = httpx.get(
    api_url.removesuffix("/v1") + "/api/log/token", headers={"Authorization": "Bearer " + api_key}, timeout=25
)
response.raise_for_status()
for row in response.json()["data"]:
    # оставляем только списания, связанные с вызовами эксперимента
    pid = row.get("request_id")
    if row.get("model_name") != model_name or pid not in requested or not isinstance(row.get("quota"), int):
        continue
    other = json.loads(row.get("other") or "{}")
    charges[pid] = {
        "file": requested[pid],
        "model_units": row["quota"],
        "paid_units": other.get("wallet_quota_deducted"),
        "wallet": other.get("credit_wallet_type"),
        "cached": other.get("cache_tokens", 0),
    }
target.write_text(json.dumps(charges, indent=2, sort_keys=True) + "\n")
print("Сопоставлено", len(requested.keys() & charges.keys()), "из", len(requested))
