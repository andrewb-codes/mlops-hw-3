from pathlib import Path
from secrets import token_urlsafe

path = Path(".env")
settings = path.read_text() if path.exists() else ""
if not settings.strip():
    settings = Path(".env.example").read_text()
names = {line.partition("=")[0] for line in settings.splitlines()}
for name in ("DB_PASSWORD", "SERVICE_TOKEN", "ALICE_TOKEN", "ANTON_TOKEN", "OLGA_TOKEN", "BORIS_TOKEN"):
    if name not in names:
        settings = settings.rstrip("\n") + f"\n{name}={token_urlsafe(32)}\n"
if not path.exists() or path.read_text() != settings:
    path.write_text(settings)
path.chmod(0o600)
