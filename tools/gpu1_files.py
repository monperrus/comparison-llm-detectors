#!/usr/bin/env python3
"""Upload/download files to/from the gpu1 Jupyter server via the contents API (from ASSERT-KTH/emotions-experiments, MIT).

Usage:
  gpu1_files.py put LOCAL REMOTE_PATH
  gpu1_files.py get REMOTE_PATH LOCAL
  gpu1_files.py rm REMOTE_PATH

The contents-API base URL comes from env GPU1_CONTENTS_URL, else the file ~/.config/gpu1/url,
else DEFAULT_URL. Copied from emotions-coding-agent/tools/gpu1_files.py.
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import keyring
import requests


DEFAULT_URL = "https://gpu1.eecs.kth.se/user/monp/api/contents"


def base_url() -> str:
    url = os.environ.get("GPU1_CONTENTS_URL")
    cfg = os.path.expanduser("~/.config/gpu1/url")
    if not url and os.path.exists(cfg):
        url = Path(cfg).read_text().strip()
    return (url or DEFAULT_URL).rstrip("/")


BASE = base_url()


def token() -> str:
    bus = f"/run/user/{os.getuid()}/bus"  # non-interactive shells may lack the D-Bus address
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS") and os.path.exists(bus):
        os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    t = (os.environ.get("JUPYTERHUB_API_TOKEN") or keyring.get_password("login2", "JUPYTERHUB_API_TOKEN")
         or keyring.get_password("login2", "jupyterhub_api_token"))  # the keyring entry was re-created lowercase
    if not t:
        sys.exit("no JUPYTERHUB_API_TOKEN")
    return t


def hdr(tok: str) -> dict:
    return {"Authorization": f"token {tok}"}


def put(local: str, remote: str) -> None:
    data = Path(local).read_bytes()
    r = requests.put(
        f"{BASE}/{remote}",
        headers=hdr(token()),
        json={
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode(),
        },
        timeout=300,
    )
    r.raise_for_status()
    print(f"put {local} -> {remote} ({len(data)} bytes)")


def get(remote: str, local: str) -> None:
    # force base64: without it, text files (.json, .py) come back as plain text
    r = requests.get(f"{BASE}/{remote}", params={"type": "file", "format": "base64"}, headers=hdr(token()), timeout=300)
    r.raise_for_status()
    body = base64.b64decode(r.json()["content"])
    Path(local).write_bytes(body)
    print(f"got {remote} -> {local} ({len(body)} bytes)")


def rm(remote: str) -> None:
    r = requests.delete(f"{BASE}/{remote}", headers=hdr(token()), timeout=60)
    r.raise_for_status()
    print(f"rm {remote} ({r.status_code})")


def mkdir(remote: str) -> None:
    r = requests.put(
        f"{BASE}/{remote}",
        headers=hdr(token()),
        json={"type": "directory"},
        timeout=60,
    )
    print(f"mkdir {remote} ({r.status_code})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "put":
        put(sys.argv[2], sys.argv[3])
    elif cmd == "get":
        get(sys.argv[2], sys.argv[3])
    elif cmd == "rm":
        rm(sys.argv[2])
    elif cmd == "mkdir":
        mkdir(sys.argv[2])
    else:
        sys.exit(__doc__)
