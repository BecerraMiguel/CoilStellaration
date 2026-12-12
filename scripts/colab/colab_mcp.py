#!/usr/bin/env python3
"""Minimal stdlib-only client for Google's hosted Colab MCP endpoint.

Endpoint: https://colaboratory.googleapis.com/mcp  (JSON-RPC over HTTPS, stateless).
Reference: https://developers.google.com/colab/api/reference/mcp

Why this exists
---------------
* `headers`: prints the auth headers that Claude Code's `headersHelper` needs (a fresh OAuth access
  token every time, so nothing has to be renewed by hand every hour).
* `register`: registers the endpoint in Claude Code (user scope) with that helper.
* Everything else (`create`, `exec`, `put`, `get`, `job ...`) drives the same endpoint from a
  shell, so it works in sessions where the MCP tools are not loaded and it moves files without
  passing their bytes (or runtime tokens) through the model context.

Credentials are Google Application Default Credentials (ADC) created once with
`gcloud auth application-default login --scopes=...,colaboratory`; see `login`. The refresh token
stays in the ADC file (mode 0600, outside the repo). This script never prints a token.

Usage:
    python3 scripts/colab/colab_mcp.py login --project PROJECT_ID   # once (opens a browser)
    python3 scripts/colab/colab_mcp.py status                       # credentials and API checks
    python3 scripts/colab/colab_mcp.py register                     # add the MCP to Claude Code
    python3 scripts/colab/colab_mcp.py specs                        # accelerators you may use
    python3 scripts/colab/colab_mcp.py create --gpu T4
    python3 scripts/colab/colab_mcp.py exec -c 'print(1+1)'
    python3 scripts/colab/colab_mcp.py job start train -- 'python train.py --epochs 3'
    python3 scripts/colab/colab_mcp.py job wait train --timeout 300   # short remote cells
    python3 scripts/colab/colab_mcp.py delete               # only runtimes created by this script

Every command runs under a hard wall-clock deadline (global `--deadline SECONDS`, with a default
per command) enforced by a watchdog thread: the process exits with code 124 instead of hanging
(socket timeouts use a monotonic clock that stops while the machine is suspended). Commands that
act on a runtime first check that it still exists and fail fast, with a clear message, if Colab
recycled it. Measured limits and the standard workflow are in docs/COLAB.md.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

MCP_URL = "https://colaboratory.googleapis.com/mcp"
TOKEN_URL = "https://oauth2.googleapis.com/token"
TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
SERVICE_USAGE_URL = "https://serviceusage.googleapis.com/v1"
COLAB_API = "colaboratory.googleapis.com"
COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
# The scopes the official Colab CLI documents for `gcloud auth application-default login`
# (gcloud itself insists on cloud-platform; colab needs colaboratory + userinfo.email).
LOGIN_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    COLAB_SCOPE,
)
USER_AGENT = "coilgen-colab/0.1"
SESSION_ID = "coilgen"  # name of the kernel session this script uses on each runtime
JOBS_DIR = "/content/jobs"
STATE_PATH = Path(
    os.environ.get("COILGEN_COLAB_STATE", str(Path.home() / ".config" / "coilgen" / "colab.json"))
)
KNOWN_CODES = (
    "DEADLINE_EXCEEDED",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "INVALID_ARGUMENT",
)
PHRASE_CODES = (
    ("precondition check failed", "FAILED_PRECONDITION"),
    ("requested entity was not found", "NOT_FOUND"),
    ("resource has been exhausted", "RESOURCE_EXHAUSTED"),
    ("quota exceeded", "RESOURCE_EXHAUSTED"),
)
# Network-level failures are treated like UNAVAILABLE (the docs say: repeat the identical call).
TRANSPORT_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    ConnectionError,
    TimeoutError,
    OSError,
)


class AuthError(RuntimeError):
    """Credentials are missing, revoked or lack the Colab scope."""


class McpError(RuntimeError):
    """The endpoint answered with an error (HTTP status and, if recognisable, a gRPC code)."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


# --------------------------------------------------------------------------- HTTP primitives


# -------------------------------------------------------------------- wall-clock deadline
# urllib timeouts are per socket operation and use a monotonic clock that stops while the
# machine is suspended, so a blocked read can outlive the command by hours. Every command
# therefore runs under a hard wall-clock deadline (time.time()) enforced by a watchdog thread.

_DEADLINE: dict[str, float | None] = {"ts": None}


def remaining() -> float | None:
    """Seconds left before the hard deadline (None = no deadline set)."""
    ts = _DEADLINE["ts"]
    return None if ts is None else ts - time.time()


def clamp_timeout(timeout: float) -> float:
    """A socket timeout that never extends past the hard deadline."""
    left = remaining()
    if left is None:
        return timeout
    if left <= 0:
        raise TimeoutError("wall-clock deadline exceeded")
    return max(1.0, min(timeout, left))


def start_watchdog(seconds: float) -> None:
    """Abort the process with exit code 124 once `seconds` of wall-clock time have passed."""
    _DEADLINE["ts"] = time.time() + seconds

    def watch() -> None:
        while True:
            time.sleep(1)
            if time.time() >= (_DEADLINE["ts"] or 0):
                sys.stdout.flush()
                print(
                    f"error: wall-clock deadline of {seconds:.0f} s exceeded "
                    "(stalled network or suspended machine); aborting",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(124)

    threading.Thread(target=watch, daemon=True).start()


def http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], bytes]:
    """Send one request; HTTP error statuses are returned, not raised."""
    hdrs = {"user-agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=clamp_timeout(timeout)) as resp:  # noqa: S310
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


# ------------------------------------------------------------------------------ credentials


def adc_file() -> Path:
    env = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env:
        return Path(env)
    base = os.environ.get("CLOUDSDK_CONFIG") or str(Path.home() / ".config" / "gcloud")
    return Path(base) / "application_default_credentials.json"


def load_adc() -> dict[str, Any]:
    path = adc_file()
    if not path.exists():
        raise AuthError(
            f"no Application Default Credentials at {path}. Run once:\n"
            "  python3 scripts/colab/colab_mcp.py login --project YOUR_PROJECT_ID"
        )
    data = json.loads(path.read_text())
    if data.get("type") != "authorized_user":
        raise AuthError(f"{path} is not an authorized_user credential (type={data.get('type')})")
    return data


_TOKEN_CACHE: dict[str, Any] = {"token": None, "expires": 0.0, "scope": ""}


def access_token() -> str:
    """Return a valid access token (refreshing from the ADC refresh token when needed)."""
    if _TOKEN_CACHE["token"] and _TOKEN_CACHE["expires"] - 120 > time.time():
        return _TOKEN_CACHE["token"]
    adc = load_adc()
    body = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": adc["client_id"],
            "client_secret": adc["client_secret"],
            "refresh_token": adc["refresh_token"],
        }
    ).encode()
    status, _, raw = http_request(
        "POST",
        TOKEN_URL,
        headers={"content-type": "application/x-www-form-urlencoded"},
        data=body,
        timeout=20,
    )
    payload = json.loads(raw or b"{}")
    if status != 200 or "access_token" not in payload:
        err = payload.get("error", f"HTTP {status}")
        hint = ""
        if err == "invalid_grant":
            hint = " (refresh token revoked or expired: run `login` again)"
        raise AuthError(f"token refresh failed: {err}{hint}")
    _TOKEN_CACHE.update(
        token=payload["access_token"],
        expires=time.time() + float(payload.get("expires_in", 3600)),
        scope=payload.get("scope", ""),
    )
    return payload["access_token"]


def quota_project() -> str | None:
    """Project billed for API quota (`x-goog-user-project`): env, then ADC file, then gcloud env."""
    env = os.environ.get("COLAB_QUOTA_PROJECT")
    if env:
        return env
    try:
        adc_project = load_adc().get("quota_project_id")
    except (AuthError, ValueError):
        adc_project = None
    return adc_project or os.environ.get("GOOGLE_CLOUD_PROJECT")


def auth_headers() -> dict[str, str]:
    headers = {"Authorization": f"Bearer {access_token()}"}
    project = quota_project()
    if project:
        headers["x-goog-user-project"] = project
    return headers


# ------------------------------------------------------------------------------ MCP protocol


def _parse_rpc(content_type: str, body: bytes) -> list[dict[str, Any]]:
    text = body.decode("utf-8", "replace")
    if "text/event-stream" not in content_type:
        return [json.loads(text)]
    messages = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")
        )
        if data:
            try:
                messages.append(json.loads(data))
            except ValueError:
                continue
    return messages


def _code_from(text: str) -> str | None:
    code = next((code for code in KNOWN_CODES if code in text), None)
    if code:
        return code
    # Measured: the endpoint often sends only a plain message, without the gRPC code name.
    lowered = text.lower()
    for phrase, name in PHRASE_CODES:
        if phrase in lowered:
            return name
    return None


def rpc(
    method: str, params: dict[str, Any] | None = None, *, auth: bool = True, timeout: float = 120
) -> tuple[dict[str, Any], int]:
    """One JSON-RPC request to the endpoint; returns (result, http_status)."""
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    ).encode()
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    if auth:
        headers.update(auth_headers())
    status, resp_headers, body = http_request(
        "POST", MCP_URL, headers=headers, data=payload, timeout=timeout
    )
    content_type = next((v for k, v in resp_headers.items() if k.lower() == "content-type"), "")
    try:
        messages = _parse_rpc(content_type, body)
    except ValueError as err:
        # Measured: Google's front end cuts a request at ~300 s with an HTML "502 Server Error"
        # page; the docs say to treat it like UNAVAILABLE (repeat the identical call).
        code = "UNAVAILABLE" if status in (502, 503, 504) else None
        raise McpError(f"HTTP {status}: non-JSON response ({body[:120]!r})", status, code) from err
    final = next((m for m in reversed(messages) if "result" in m or "error" in m), None)
    if final is None:
        raise McpError(f"HTTP {status}: no JSON-RPC result in the response", status)
    if "error" in final:
        message = str(final["error"].get("message", final["error"]))
        raise McpError(message, status, _code_from(message))
    return final["result"], status


def call_tool(name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 120) -> Any:
    """Call an MCP tool; returns its structured content (or parsed text)."""
    result, status = rpc(
        "tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout
    )
    text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
    if result.get("isError") or status >= 400:
        raise McpError(text or f"HTTP {status}", status, _code_from(text))
    if result.get("structuredContent") is not None:
        return result["structuredContent"]
    try:
        return json.loads(text) if text else {}
    except ValueError:
        return {"text": text}


def call_with_backoff(name: str, arguments: dict[str, Any], *, timeout: float = 120) -> Any:
    """call_tool, retrying RESOURCE_EXHAUSTED (rate limit; nothing ran) with exponential backoff."""
    for attempt in range(6):
        try:
            return call_tool(name, arguments, timeout=timeout)
        except McpError as err:
            if err.code != "RESOURCE_EXHAUSTED" or attempt == 5:
                raise
            time.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------- local state


def load_state() -> dict[str, Any]:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return {"created": {}, "last": None}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))
    STATE_PATH.chmod(0o600)


def normalize_runtime(value: str) -> str:
    return value if value.startswith("runtimes/") else f"runtimes/{value}"


def forget_runtime(runtime: str) -> None:
    state = load_state()
    state["created"].pop(runtime, None)
    if state.get("last") == runtime:
        state["last"] = None
    save_state(state)


def gone(runtime: str, err: McpError) -> McpError:
    """The clear error for a runtime that Colab recycled (or that was deleted)."""
    forget_runtime(runtime)
    return McpError(
        f"{runtime} no longer exists (Colab recycles idle runtimes, or it was deleted): "
        "everything on it (files, jobs, logs) is lost. Create a new runtime.",
        err.status,
        "NOT_FOUND",
    )


def ensure_runtime(runtime: str) -> str:
    """Fail fast, before any long wait, if the runtime is gone."""
    try:
        call_with_backoff("get_runtime", {"name": runtime}, timeout=30)
    except McpError as err:
        if err.code == "NOT_FOUND":
            raise gone(runtime, err) from err
        raise
    return runtime


def resolve_runtime(value: str | None, *, check: bool = True) -> str:
    """Runtime to act on: explicit, else the last one this script created, else the only one."""
    name = None
    if value:
        name = normalize_runtime(value)
    elif load_state().get("last"):
        name = load_state()["last"]
    else:
        runtimes = call_with_backoff("list_runtimes", {}).get("runtimes", [])
        if len(runtimes) == 1:
            name = runtimes[0]["name"]
    if name is None:
        raise SystemExit(
            "error: pass --runtime (none recorded, and not exactly one runtime exists)"
        )
    return ensure_runtime(name) if check else name


# ----------------------------------------------------------------------- runtime / code / files


def spec_label(spec: dict[str, Any]) -> str:
    shape = str(spec.get("shape", "")).replace("SHAPE_", "").lower()
    accel = spec.get("accelerator", "NONE")
    return f"{str(spec.get('variant', '')).replace('VARIANT_', '')}/{accel}/{shape}"


def create_runtime(variant: str, accelerator: str, shape: str) -> dict[str, Any]:
    """create_runtime with a fixed requestId so a retry joins the same creation."""
    arguments = {
        "runtime": {
            "runtimeSpec": {"variant": variant, "accelerator": accelerator, "shape": shape}
        },
        "requestId": str(uuid.uuid4()),
    }
    last_error: Exception | None = None
    for _ in range(4):
        try:
            return call_with_backoff("create_runtime", arguments, timeout=720)
        except McpError as err:
            if err.code not in ("DEADLINE_EXCEEDED", "UNAVAILABLE"):
                raise
            last_error = err
        except TRANSPORT_ERRORS as err:
            last_error = err
        time.sleep(3)
    raise McpError(f"create_runtime did not complete: {last_error}")


def execute(
    runtime: str, code: str, *, session_id: str = SESSION_ID, total_timeout: float = 900
) -> dict[str, Any]:
    """execute_code in a session; on DEADLINE_EXCEEDED/UNAVAILABLE re-attach with the same ids.

    Measured: a call is cut by Google's front end at ~300 s with an HTML 502 (treated as
    UNAVAILABLE here); the kernel keeps running and an identical call re-attaches.
    """
    session = f"{runtime}/sessions/{session_id}"
    execution_id = str(uuid.uuid4())
    deadline = time.time() + total_timeout
    while True:
        try:
            return call_tool(
                "execute_code",
                {"code": code, "session": session, "executionId": execution_id},
                timeout=clamp_timeout(min(660, max(1.0, deadline - time.time()))),
            )
        except McpError as err:
            if err.code == "NOT_FOUND":
                raise gone(runtime, err) from err
            if err.code == "RESOURCE_EXHAUSTED":
                time.sleep(5)
            elif err.code not in ("DEADLINE_EXCEEDED", "UNAVAILABLE"):
                raise
        except TRANSPORT_ERRORS:
            time.sleep(2)
        if time.time() > deadline:
            raise McpError("execute: gave up re-attaching", code="DEADLINE_EXCEEDED")


def connection(runtime: str) -> tuple[str, str]:
    info = call_with_backoff("get_runtime", {"name": runtime})["connectionInfo"]
    return info["url"].rstrip("/"), info["token"]


def _proxy_headers(token: str) -> dict[str, str]:
    return {"X-Colab-Runtime-Proxy-Token": token, "content-type": "application/json"}


def _quote_path(path: str) -> str:
    return urllib.parse.quote(path.lstrip("/"), safe="/")


def put_file(runtime: str, local: Path, remote: str, chunk_bytes: int = 30 * 2**20) -> int:
    """Upload through the Jupyter contents API (<50 MB per request; larger files are chunked)."""
    url, token = connection(runtime)
    remote = remote.lstrip("/")
    parts = remote.split("/")[:-1]
    for i in range(1, len(parts) + 1):  # parent directories must exist, one level per request
        directory = "/".join(parts[:i])
        http_request(
            "PUT",
            f"{url}/api/contents/{_quote_path(directory)}",
            headers=_proxy_headers(token),
            data=json.dumps({"type": "directory"}).encode(),
            timeout=60,
        )
    size = local.stat().st_size
    n_chunks = max(1, -(-size // chunk_bytes))
    with local.open("rb") as handle:
        for i in range(1, n_chunks + 1):
            body: dict[str, Any] = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(handle.read(chunk_bytes)).decode(),
            }
            if n_chunks > 1:
                body["chunk"] = -1 if i == n_chunks else i
            status, _, raw = http_request(
                "PUT",
                f"{url}/api/contents/{_quote_path(remote)}",
                headers=_proxy_headers(token),
                data=json.dumps(body).encode(),
                timeout=300,
            )
            if status >= 300:
                raise McpError(f"upload failed: HTTP {status} {raw[:200]!r}", status)
    return size


def get_file(runtime: str, remote: str, local: Path) -> int:
    url, token = connection(runtime)
    req = urllib.request.Request(  # noqa: S310
        f"{url}/files/{_quote_path(remote)}",
        headers={"X-Colab-Runtime-Proxy-Token": token, "user-agent": USER_AGENT},
    )
    local.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with (
            urllib.request.urlopen(req, timeout=clamp_timeout(300)) as resp,  # noqa: S310
            local.open("wb") as out,
        ):
            while block := resp.read(2**20):
                out.write(block)
                total += len(block)
    except urllib.error.HTTPError as err:
        raise McpError(f"download failed: HTTP {err.code} (missing file or expired token)") from err
    return total


JOB_START = """
import json, os, subprocess, time
P = json.loads(__PARAMS__)
d = f"{P['jobs']}/{P['name']}"
os.makedirs(d, exist_ok=True)
for stale in ("exit_code",):
    if os.path.exists(f"{d}/{stale}"):
        os.remove(f"{d}/{stale}")
with open(f"{d}/run.sh", "w") as fh:
    fh.write(f"#!/bin/bash\\ncd {P['cwd']}\\n(\\n{P['cmd']}\\n)\\necho $? > {d}/exit_code\\n")
log = open(f"{d}/log.txt", "ab", buffering=0)
proc = subprocess.Popen(
    ["bash", f"{d}/run.sh"], stdout=log, stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL, start_new_session=True,
)
with open(f"{d}/meta.json", "w") as fh:
    json.dump({"pid": proc.pid, "started": time.time(), "cmd": P["cmd"]}, fh)
print(json.dumps({"pid": proc.pid, "dir": d}))
"""

JOB_STATUS = """
import json, os, subprocess, time
P = json.loads(__PARAMS__)
d = f"{P['jobs']}/{P['name']}"
deadline = time.time() + P["wait"]

def snapshot():
    meta = json.load(open(f"{d}/meta.json"))
    code_file = f"{d}/exit_code"
    exit_code = open(code_file).read().strip() if os.path.exists(code_file) else None
    try:
        state = open(f"/proc/{meta['pid']}/stat").read().rsplit(")", 1)[1].split()[0]
    except OSError:
        state = None
    if exit_code is not None:
        status = "finished"
    elif state not in (None, "Z"):
        status = "running"
    else:
        status = "died"
    return meta, exit_code, status

while True:
    meta, exit_code, status = snapshot()
    if status != "running" or time.time() >= deadline:
        break
    time.sleep(3)
with open(f"{d}/log.txt", "rb") as fh:
    fh.seek(0, 2)
    size = fh.tell()
    fh.seek(max(0, size - P["tail_bytes"]))
    tail = fh.read().decode("utf-8", "replace")
extra = {}
try:
    extra["gpu"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
except Exception:
    pass
print(json.dumps({
    "status": status, "exit_code": exit_code, "elapsed_s": round(time.time() - meta["started"]),
    "log_bytes": size, "tail": tail, **extra,
}))
"""


def job_code(template: str, **params: Any) -> str:
    return template.replace("__PARAMS__", repr(json.dumps(params)))


def run_json(runtime: str, code: str) -> dict[str, Any]:
    result = execute(runtime, code)
    if result.get("executionError"):
        error = result["executionError"]
        raise McpError(f"remote error {error.get('name')}: {error.get('value')}")
    lines = (result.get("stdout") or "").strip().splitlines()
    return json.loads(lines[-1]) if lines else {}


# ---------------------------------------------------------------------------------- commands


def cmd_login(args: argparse.Namespace) -> int:
    gcloud = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk" / "bin" / "gcloud")
    if not Path(gcloud).exists():
        print("gcloud not found: install the Google Cloud CLI first (see docs/COLAB.md).")
        return 1
    if not args.skip_login:
        scopes = ",".join(LOGIN_SCOPES)
        subprocess.run(
            [gcloud, "auth", "application-default", "login", f"--scopes={scopes}"],
            check=True,
            timeout=600,
        )
    if args.project:
        subprocess.run(
            [gcloud, "auth", "application-default", "set-quota-project", args.project],
            check=True,
            timeout=120,
        )
    print("\n== checking ==")
    return cmd_status(argparse.Namespace(enable=True))


def api_state(project: str) -> str:
    """ENABLED / DISABLED / HTTP <code> for the Colab API on the quota project."""
    url = f"{SERVICE_USAGE_URL}/projects/{project}/services/{COLAB_API}"
    code, _, raw = http_request("GET", url, headers=auth_headers())
    if code != 200:
        return f"HTTP {code}"
    return str(json.loads(raw or b"{}").get("state", "unknown"))


def enable_api(project: str) -> None:
    url = f"{SERVICE_USAGE_URL}/projects/{project}/services/{COLAB_API}:enable"
    headers = {**auth_headers(), "content-type": "application/json"}
    code, _, _ = http_request("POST", url, headers=headers, data=b"{}", timeout=120)
    print(f"  enable request: HTTP {code}")
    for _ in range(12):  # propagation can take a few seconds
        if api_state(project) == "ENABLED":
            return
        time.sleep(5)


def cmd_status(args: argparse.Namespace) -> int:
    try:
        adc = load_adc()
        print(f"ADC file: {adc_file()} (client {adc.get('client_id', '?')[:12]}...)")
        token = access_token()
        print("refresh token: OK (an access token was minted)")
    except AuthError as err:
        print(f"credentials: FAIL - {err}")
        return 1
    ok = True
    status, _, raw = http_request(
        "POST",
        TOKENINFO_URL,
        headers={"content-type": "application/x-www-form-urlencoded"},
        data=urllib.parse.urlencode({"access_token": token}).encode(),
    )
    info = json.loads(raw or b"{}") if status == 200 else {}
    scopes = (info.get("scope") or _TOKEN_CACHE["scope"]).split()
    has_scope = COLAB_SCOPE in scopes
    print(f"scopes granted: {len(scopes)}; colaboratory scope: {'yes' if has_scope else 'NO'}")
    print(f"account: {info.get('email', '(unknown)')}")
    ok &= has_scope
    project = quota_project()
    print(f"quota project: {project or 'NOT SET (run login --project ID)'}")
    if project:
        state = api_state(project)
        if state == "DISABLED" and getattr(args, "enable", False):
            enable_api(project)
            state = api_state(project)
        print(f"{COLAB_API} on {project}: {state}")
        ok &= state == "ENABLED"
    else:
        ok = False
    try:
        tier = call_with_backoff("get_subscription", {})
        print(f"MCP get_subscription: {tier.get('tier', tier)}")
    except (McpError, AuthError, *TRANSPORT_ERRORS) as err:
        print(f"MCP get_subscription: FAIL - {err}")
        ok = False
    return 0 if ok else 1


def cmd_headers(args: argparse.Namespace) -> int:
    """For Claude Code's `headersHelper`: JSON object of string headers on stdout.

    The output contains a live access token, so it is only printed when Claude Code runs the
    helper (it sets CLAUDE_CODE_MCP_SERVER_NAME) or when --force is given.
    """
    if not os.environ.get("CLAUDE_CODE_MCP_SERVER_NAME") and not args.force:
        print(
            "refusing: `headers` prints a live access token. Claude Code runs it itself "
            "(headersHelper); use --force only if you really need it in a shell.",
            file=sys.stderr,
        )
        return 2
    try:
        print(json.dumps(auth_headers()))
    except (AuthError, *TRANSPORT_ERRORS) as err:
        print(f"colab_mcp headers: {err}", file=sys.stderr)
        return 1
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    claude = shutil.which("claude")
    if not claude:
        print("`claude` not found on PATH")
        return 1
    helper = f"python3 {Path(__file__).resolve()} headers"
    config = json.dumps({"type": "http", "url": MCP_URL, "headersHelper": helper})
    subprocess.run([claude, "mcp", "remove", args.name, "--scope", "user"], capture_output=True)
    done = subprocess.run([claude, "mcp", "add-json", args.name, config, "--scope", "user"])
    return done.returncode


def cmd_tools(_: argparse.Namespace) -> int:
    result, _ = rpc("tools/list", auth=False)
    for tool in result["tools"]:
        required = tool.get("inputSchema", {}).get("required", [])
        print(f"{tool['name']:20} required={required}")
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    arguments = json.loads(args.json) if args.json else {}
    print(json.dumps(call_with_backoff(args.tool, arguments, timeout=args.timeout), indent=2))
    return 0


def cmd_subscription(_: argparse.Namespace) -> int:
    print(call_with_backoff("get_subscription", {}).get("tier"))
    return 0


def cmd_specs(args: argparse.Namespace) -> int:
    for item in call_with_backoff("list_runtime_specs", {}).get("runtimeSpecs", []):
        eligible = item.get("eligible", False)
        if eligible or args.all:
            print(f"{'eligible' if eligible else 'NOT eligible':13} {spec_label(item['key'])}")
    return 0


def cmd_runtimes(_: argparse.Namespace) -> int:
    """List runtimes (tokens and URLs are deliberately not printed)."""
    state = load_state()
    for rt in call_with_backoff("list_runtimes", {}).get("runtimes", []):
        mine = "created-by-this-script" if rt["name"] in state["created"] else "NOT ours"
        expire = rt.get("connectionInfo", {}).get("expireTime", "?")
        print(
            f"{rt['name']}  {spec_label(rt.get('runtimeSpec', {}))}  token_expires={expire}  {mine}"
        )
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    if args.tpu:
        variant, accelerator = "VARIANT_TPU", args.tpu.upper()
    elif args.gpu:
        variant, accelerator = "VARIANT_GPU", args.gpu.upper()
    else:
        variant, accelerator = "VARIANT_CPU", "NONE"
    shape = "SHAPE_HIGHMEM" if args.high_mem else "SHAPE_STANDARD"
    started = time.time()
    try:
        runtime = create_runtime(variant, accelerator, shape)
    except McpError as err:
        if err.code == "FAILED_PRECONDITION":
            print(
                f"error: {err}\n"
                "hint: no capacity for this accelerator right now, quota used up, or too many\n"
                "active runtimes (measured: the free tier allows ONE active runtime; delete the\n"
                "other one first, or retry later)."
            )
            return 1
        raise
    elapsed = time.time() - started
    state = load_state()
    state["created"][runtime["name"]] = {
        "spec": spec_label(runtime["runtimeSpec"]),
        "at": time.time(),
    }
    state["last"] = runtime["name"]
    save_state(state)
    print(f"{runtime['name']}  {spec_label(runtime['runtimeSpec'])}  created in {elapsed:.0f} s")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    runtime = resolve_runtime(args.runtime, check=False)
    state = load_state()
    if runtime not in state["created"] and not args.force:
        print(f"refusing: {runtime} was not created by this script (use --force if you are sure)")
        return 1
    call_with_backoff("delete_runtime", {"name": runtime, "allowMissing": True})
    state["created"].pop(runtime, None)
    if state.get("last") == runtime:
        state["last"] = None
    save_state(state)
    print(f"deleted {runtime}")
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    runtime = resolve_runtime(args.runtime)
    if args.code is not None:
        code = args.code
    elif args.file:
        code = Path(args.file).read_text()
    else:
        code = sys.stdin.read()
    result = execute(runtime, code)
    sys.stdout.write(result.get("stdout", ""))
    sys.stderr.write(result.get("stderr", ""))
    if result.get("result"):
        print(f"[result] {result['result']}")
    if result.get("outputTruncated"):
        print("[output truncated by the runtime]", file=sys.stderr)
    error = result.get("executionError")
    if error:
        print(f"[error] {error.get('name')}: {error.get('value')}", file=sys.stderr)
        return 1
    return 0


def cmd_put(args: argparse.Namespace) -> int:
    size = put_file(resolve_runtime(args.runtime), Path(args.local), args.remote)
    print(f"uploaded {size} bytes -> {args.remote}")
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    size = get_file(resolve_runtime(args.runtime), args.remote, Path(args.local))
    print(f"downloaded {size} bytes -> {args.local}")
    return 0


def job_status(runtime: str, name: str, *, wait: float, tail_bytes: int) -> dict[str, Any]:
    return run_json(
        runtime,
        job_code(JOB_STATUS, jobs=JOBS_DIR, name=name, wait=wait, tail_bytes=tail_bytes),
    )


def cmd_job(args: argparse.Namespace) -> int:
    runtime = resolve_runtime(args.runtime)  # fails fast if the runtime is gone
    if args.action == "start":
        command = " ".join(args.command).strip()
        if not command:
            raise SystemExit("error: job start NAME -- COMMAND...")
        info = run_json(
            runtime,
            job_code(JOB_START, jobs=JOBS_DIR, name=args.name, cmd=command, cwd=args.cwd),
        )
        print(json.dumps(info))
        return 0
    tail_bytes = args.tail * 200
    if args.action == "wait":
        # Short remote cells (<= 45 s each) so the wall-clock deadline is honoured and the
        # kernel is never busy-blocked for long; progress goes to stderr.
        end = time.time() + args.timeout
        last_tick = time.time()
        while True:
            gap = time.time() - last_tick
            if gap > 150:  # one iteration lasts <= ~50 s: a longer gap means suspend or stall
                print(
                    f"[job {args.name}] wall-clock gap of {gap / 60:.0f} min (machine suspended?); "
                    "re-checking that the runtime still exists",
                    file=sys.stderr,
                    flush=True,
                )
                ensure_runtime(runtime)
            last_tick = time.time()
            slice_s = max(1.0, min(45.0, end - time.time()))
            info = job_status(runtime, args.name, wait=slice_s, tail_bytes=tail_bytes)
            print(
                f"[job {args.name}] {info['status']} elapsed={info['elapsed_s']}s "
                f"log={info['log_bytes']}B",
                file=sys.stderr,
                flush=True,
            )
            if info["status"] != "running" or time.time() >= end:
                break
    else:
        info = job_status(runtime, args.name, wait=0, tail_bytes=tail_bytes)
    tail = info.pop("tail", "")
    print(json.dumps(info))
    print("--- log tail ---")
    print("\n".join(tail.splitlines()[-args.tail :]))
    return 0 if info.get("status") != "died" else 1


# Hard wall-clock limits (seconds) per command; override with the global --deadline.
DEFAULT_DEADLINES = {
    "headers": 8,  # Claude Code kills headersHelper after 10 s
    "tools": 60,
    "status": 180,
    "subscription": 60,
    "specs": 60,
    "runtimes": 60,
    "register": 60,
    "call": 900,
    "create": 900,
    "delete": 120,
    "exec": 1200,
    "put": 900,
    "get": 900,
    "job": 180,
    "login": 900,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--deadline",
        type=float,
        help="hard wall-clock limit in seconds for the whole command (default depends on it)",
    )
    sub = parser.add_subparsers(dest="command_name", required=True)

    def add(name: str, func: Any, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        return p

    p = add("login", cmd_login, "gcloud ADC login with the Colab scopes + quota project + checks")
    p.add_argument("--project", help="Google Cloud project used for API quota")
    p.add_argument("--skip-login", action="store_true", help="only set the project and check")
    p = add("status", cmd_status, "check credentials, scope, quota project, API and MCP")
    p.add_argument("--enable", action="store_true", help="enable the Colab API if disabled")
    p = add("headers", cmd_headers, "auth headers as JSON (for Claude Code headersHelper)")
    p.add_argument("--force", action="store_true", help="print the token even outside Claude Code")
    p = add("register", cmd_register, "register this endpoint in Claude Code (user scope)")
    p.add_argument("--name", default="colab")
    add("tools", cmd_tools, "list MCP tools (public, no credentials needed)")
    p = add("call", cmd_call, "raw tools/call: call TOOL ['{json arguments}']")
    p.add_argument("tool")
    p.add_argument("json", nargs="?")
    p.add_argument("--timeout", type=float, default=120)
    add("subscription", cmd_subscription, "Colab tier of the account")
    p = add("specs", cmd_specs, "runtime specs you are eligible for")
    p.add_argument("--all", action="store_true", help="include non-eligible specs")
    add("runtimes", cmd_runtimes, "list runtimes (no tokens printed)")
    p = add("create", cmd_create, "create a runtime (CPU unless --gpu/--tpu)")
    p.add_argument("--gpu", help="T4, L4, G4, A100, H100")
    p.add_argument("--tpu", help="V5E1, V6E1")
    p.add_argument("--high-mem", action="store_true")
    p = add("delete", cmd_delete, "delete a runtime created by this script")
    p.add_argument("-r", "--runtime")
    p.add_argument("--force", action="store_true", help="allow deleting a runtime not ours")
    p = add("exec", cmd_exec, "run Python in the runtime kernel (keep each call < ~4 min)")
    p.add_argument("-r", "--runtime")
    p.add_argument("-c", "--code")
    p.add_argument("-f", "--file")
    p = add("put", cmd_put, "upload LOCAL to REMOTE path on the runtime")
    p.add_argument("-r", "--runtime")
    p.add_argument("local")
    p.add_argument("remote")
    p = add("get", cmd_get, "download REMOTE path from the runtime to LOCAL")
    p.add_argument("-r", "--runtime")
    p.add_argument("remote")
    p.add_argument("local")
    p = add("job", cmd_job, "detached background job: start | status | wait")
    p.add_argument("action", choices=["start", "status", "wait"])
    p.add_argument("name")
    p.add_argument("command", nargs="*", help="(start) shell command, after --")
    p.add_argument("-r", "--runtime")
    p.add_argument("--cwd", default="/content")
    p.add_argument("--tail", type=int, default=15, help="log lines to show")
    p.add_argument("--timeout", type=float, default=240, help="(wait) max seconds to block")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    deadline = args.deadline
    if deadline is None:
        deadline = DEFAULT_DEADLINES.get(args.command_name, 600)
        if args.command_name == "job" and args.action == "wait":
            deadline = args.timeout + 90
    start_watchdog(deadline)
    try:
        return args.func(args)
    except (AuthError, McpError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as err:
        print(f"error: command failed ({err.returncode}): {' '.join(map(str, err.cmd[:4]))} ...")
        return 1
    except TRANSPORT_ERRORS as err:
        print(f"network error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
