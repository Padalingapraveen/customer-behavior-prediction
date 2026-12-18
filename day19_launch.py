"""Run from the project root. Default mode validates only. No automatic deletion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parent
PROJECT = "customer-behavior-day19"
VOLUME = PROJECT + "_rehearsal_data"
DEFAULT_BACKUP = ROOT.parent / "CustomerBehavior_Backups" / "pre_docker_migration_20261216_232718.dump"
BACKUP = Path(os.environ.get("DAY19_BACKUP", str(DEFAULT_BACKUP))).expanduser()
SHA = "831ed6ed8914ff9fffcf5d81d696f88763e4d63f6558a4d12096593aff99c36e"
EXPECTED = "5942|1033036|5224|5224"
COMPOSE = ["compose", "-p", PROJECT, "-f", "compose.day19.yaml"]
DB = ["exec", "-T", "postgres"]
LOGIN = ["-U", "day19", "-d", "customer_behavior"]


def require(value, message):
    if not value:
        raise SystemExit(message)


def docker(*args, capture=False, stream=None):
    result = subprocess.run(
        ["docker", *args], cwd=ROOT, check=True, stdin=stream,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.decode().strip() if capture else None


def compose(*args, **kwargs):
    return docker(*COMPOSE, *args, **kwargs)


def sql(query):
    return compose(*DB, "psql", *LOGIN, "-XAt", "-v", "ON_ERROR_STOP=1",
                   "-c", query, capture=True)


def verify_counts():
    query = "SELECT " + ",".join(
        f"(SELECT count(*) FROM public.{table})"
        for table in ("customers", "transactions", "segments", "predictions")
    )
    counts = sql(query)
    print("Customers | transactions | segments | predictions", counts)
    require(counts == EXPECTED, "Historical counts differ. No overwrite attempted.")


def restore():
    cid = compose("ps", "-q", "postgres", capture=True)
    require(bool(cid), "No rehearsal container found.")
    info = json.loads(docker("inspect", cid, capture=True))[0]
    labels = info["Config"]["Labels"]
    mounts = [m for m in info["Mounts"] if m["Destination"] == "/var/lib/postgresql/data"]
    require(labels.get("com.docker.compose.project") == PROJECT
            and labels.get("com.docker.compose.service") == "postgres"
            and len(mounts) == 1 and mounts[0].get("Name") == VOLUME,
            "Unexpected target. Restore blocked.")
    tables = sql("SELECT count(*) FROM pg_tables WHERE schemaname='public'")
    if tables == "0":
        with BACKUP.open("rb") as data:
            require(hashlib.sha256(data.read()).hexdigest() == SHA, "Backup hash mismatch.")
            data.seek(0)
            compose(*DB, "pg_restore", *LOGIN, "--no-owner", "--no-privileges",
                    "--single-transaction", "--exit-on-error", stream=data)
    else:
        print("Existing public tables detected. Skipping restore.")
    verify_counts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check",
                        choices=["check", "start", "status", "stop", "logs"])
    action = parser.parse_args().action
    key = Path.home() / ".customer-behavior-day19-password"
    if action == "start" and not key.exists():
        with key.open("x", encoding="ascii") as out:
            out.write(secrets.token_hex(24))
    if action not in ("start", "check"):
        require(key.exists(), "Missing rehearsal password file.")
    os.environ["DAY19_PASSWORD"] = key.read_text().strip() if key.exists() else "validation-only"
    if action == "stop":
        compose("stop")
        return
    if action == "logs":
        compose("logs", "--tail", "60")
        return
    if action == "status":
        compose("ps", "-a")
        return
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8-sig"))
    api = config["api"]
    require(api["host"] in ("127.0.0.1", "localhost") and api["port"] == 8000,
            "Check the frontend API address before proceeding.")
    for folder in ("data", "models_artifacts"):
        require((ROOT / folder).is_dir(), f"Missing {folder}")
    require(BACKUP.is_file(), "Missing rehearsal dump. Set DAY19_BACKUP to the verified file.")
    require(hashlib.sha256(BACKUP.read_bytes()).hexdigest() == SHA, "Backup hash mismatch.")
    docker("image", "inspect", "customer-behavior-app:day19", "--format", "{{.Id}}")
    compose("config", "--quiet")
    print("Compose validation and backup hash passed.")
    if action == "check":
        return
    compose("up", "-d", "--wait", "--wait-timeout", "120", "postgres")
    restore()
    compose("up", "-d", "--wait", "--wait-timeout", "300")
    compose("ps")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in ("http://127.0.0.1:8001/health", "http://127.0.0.1:8502/_stcore/health"):
        with opener.open(url, timeout=10) as response:
            require(response.status == 200, "Health check failed.")
            print(url, response.status)
    print("Open http://127.0.0.1:8502")


if __name__ == "__main__":
    main()
