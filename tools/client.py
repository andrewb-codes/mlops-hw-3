import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

import httpx

from nimbus.actions import desk_headers
from nimbus.common import connect, tokens
from nimbus.search import index_docs, rebuild
from tools.bench import auth, events


async def refresh(command):
    db = await connect()
    try:
        if command == "seed":
            async with httpx.AsyncClient() as client:
                response = await client.post("http://desk:8000/seed", headers=desk_headers("main"))
                response.raise_for_status()
            print("Фрагментов", await index_docs(db))
        else:
            await rebuild(db, "main")
            print("Индекс памяти обновлен")
    finally:
        await db.close()


def talk(user, session):
    print("Команды /session имя, /save ключ текст, /forget ключ, /confirm id, /trace id, /traces, /exit")
    with httpx.Client(base_url="http://localhost:8000", headers=auth(user), timeout=90) as client:
        while True:
            try:
                line = input(f"{user}/{session}> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line == "/exit":
                break
            if not line:
                continue
            command, _, arg = line.partition(" ")
            body = {"session": session, "idempotency_key": uuid4().hex}
            try:
                if command == "/session" and arg:
                    session = arg
                    continue
                if command == "/save":
                    name, _, value = arg.partition(" ")
                    response = client.put("/memory/" + name, json={"value": value})
                elif command == "/forget":
                    response = client.delete("/memory/" + arg)
                elif command == "/confirm":
                    response = client.post("/confirm/" + arg, json=body)
                elif command == "/trace":
                    response = client.get("/requests/" + arg)
                elif command == "/traces":
                    path = Path(f"reports/{user}-traces.html")
                    path.write_text(client.get("/traces").raise_for_status().text)
                    print(path)
                    continue
                elif line.startswith("/"):
                    print("Неизвестная команда")
                    continue
                else:
                    with client.stream("POST", "/chat", json=dict(text=line, **body)) as response:
                        response.raise_for_status()
                        for part in response.iter_lines():
                            for data in events(part):
                                if "text" in data:
                                    print(data["text"], end="", flush=True)
                                elif data.get("proposal"):
                                    item = data["proposal"]
                                    print("\n", item["draft"], "\n/confirm", item["id"])
                                elif "reason" in data:
                                    print("\nЗапрос прерван", data["reason"])
                                elif "request_id" in data:
                                    print(data["config"], "/trace", data["request_id"])
                        print()
                    continue
                print(json.dumps(response.json(), ensure_ascii=False, indent=2))
            except httpx.HTTPError as error:
                print("Ошибка запроса", error)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "chat":
        user = sys.argv[2] if len(sys.argv) > 2 else "alice"
        if user not in tokens:
            sys.exit("Неизвестный пользователь")
        talk(user, sys.argv[3] if len(sys.argv) > 3 else "demo")
    else:
        asyncio.run(refresh(action))
