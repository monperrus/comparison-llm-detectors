#!/usr/bin/env python3
"""Upload/download files to/from the gpu1 Jupyter server via the contents API (from ASSERT-KTH/emotions-experiments, MIT).

Usage:
  gpu1_files.py put LOCAL REMOTE_PATH     creates the missing parent directories of REMOTE_PATH
  gpu1_files.py get REMOTE_PATH LOCAL
  gpu1_files.py rm REMOTE_PATH
  gpu1_files.py mkdir REMOTE_PATH         with its missing parents; succeeds if it exists

A failed request exits 1 with the HTTP status and the server's message on stderr.

The contents-API base URL comes from env GPU1_CONTENTS_URL, else the file ~/.config/gpu1/url,
else DEFAULT_URL. Copied from emotions-coding-agent/tools/gpu1_files.py.
"""

from __future__ import annotations

import base64
import os
import sys
from collections.abc import Callable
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


class Gpu1Error(Exception):
    pass


def _check(r: requests.Response, what: str) -> None:
    """Raise Gpu1Error with the server's own message (the contents API puts it in JSON "message")."""
    if r.ok:
        return
    try:
        msg = r.json().get("message") or r.text
    except ValueError:
        msg = r.text
    raise Gpu1Error(f"{what}: HTTP {r.status_code}: {msg.strip()[:300]}")


def _kind(remote: str, tok: str) -> str | None:
    """'directory', 'file', 'notebook', or None if the path does not exist."""
    r = requests.get(f"{BASE}/{remote}", params={"content": 0}, headers=hdr(tok), timeout=60)
    if r.status_code == 404:
        return None
    _check(r, f"stat {remote}")
    return r.json()["type"]


def _ensure_dir(remote: str, tok: str) -> None:
    """mkdir -p: the contents API refuses (HTTP 500) to create a file or directory in a missing directory."""
    parts = [p for p in remote.strip("/").split("/") if p]
    for i in range(1, len(parts) + 1):
        path = "/".join(parts[:i])
        kind = _kind(path, tok)
        if kind == "directory":
            continue
        if kind is not None:
            raise Gpu1Error(f"mkdir {remote}: {path} exists and is a {kind}")
        _check(requests.put(f"{BASE}/{path}", headers=hdr(tok), json={"type": "directory"}, timeout=60),
               f"mkdir {path}")


def put(local: str, remote: str) -> None:
    data = Path(local).read_bytes()
    tok = token()
    parent = remote.strip("/").rpartition("/")[0]
    if parent:
        _ensure_dir(parent, tok)
    r = requests.put(
        f"{BASE}/{remote}",
        headers=hdr(tok),
        json={
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode(),
        },
        timeout=300,
    )
    _check(r, f"put {remote}")
    print(f"put {local} -> {remote} ({len(data)} bytes)")


def get(remote: str, local: str) -> None:
    # force base64: without it, text files (.json, .py) come back as plain text
    r = requests.get(f"{BASE}/{remote}", params={"type": "file", "format": "base64"}, headers=hdr(token()), timeout=300)
    _check(r, f"get {remote}")
    body = base64.b64decode(r.json()["content"])
    Path(local).write_bytes(body)
    print(f"got {remote} -> {local} ({len(body)} bytes)")


def rm(remote: str) -> None:
    r = requests.delete(f"{BASE}/{remote}", headers=hdr(token()), timeout=60)
    _check(r, f"rm {remote}")
    print(f"rm {remote} ({r.status_code})")


def mkdir(remote: str) -> None:
    _ensure_dir(remote, token())


def main(argv: list[str]) -> int:
    cmds: dict[str, tuple[Callable[..., None], int]] = {"put": (put, 2), "get": (get, 2), "rm": (rm, 1),
                                                        "mkdir": (mkdir, 1)}
    if not argv or argv[0] not in cmds or len(argv) - 1 != cmds[argv[0]][1]:
        print(__doc__, file=sys.stderr)
        return 2
    fn, _ = cmds[argv[0]]
    try:
        fn(*argv[1:])
    except Gpu1Error as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
