"""Single-shot provider and conservative short-context USD accounting for Issue #86."""

from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import re
import stat
import time

from textaware.review_contract import CHOICES

LIMIT_NANO = 200_000_000_000
HOST = "api.openai.com"


class PilotHold(ValueError):
    """Only fixed diagnostics are safe to show in a terminal."""


def _require(ok, message):
    if not ok:
        raise PilotHold(message)


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(obj):
    return sha256(_bytes(obj)).hexdigest()


def _unique(pairs):
    d = dict(pairs)
    _require(len(d) == len(pairs), "duplicate response field")
    return d


def _key(path: Path) -> str:
    """Read a dedicated private file only. Never evaluate or export its contents."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.geteuid()
                 and stat.S_IMODE(st.st_mode) in (0o400, 0o600), "unsafe key file")
        raw = stream.read(600)
    match = re.fullmatch(rb"OPENAI_API_KEY=(sk-[A-Za-z0-9_-]{20,500})\n?", raw)
    _require(match, "use a private single-key .env")
    return match[1].decode("ascii")


class OpenAI:
    """One direct TLS POST. No redirects, proxies, tools, SDK retries or service logging."""

    def __init__(self, path: Path):
        self._key = _key(path)

    def post(self, endpoint: str, payload: dict) -> dict:
        _require(endpoint in ("/v1/responses", "/v1/decisions", "/v1/responses/input_tokens"),
                 "unexpected endpoint")
        conn = http.client.HTTPSConnection(HOST, timeout=120)
        try:
            conn.request("POST", endpoint, body=_bytes(payload), headers={
                "Authorization": "Bearer " + self._key,
                "Content-Type": "application/json", "Accept": "application/json",
            })
            response = conn.getresponse()
            _require(response.status == 200, f"provider HTTP status {response.status}")
            raw = response.read(1_048_577)
            _require(len(raw) <= 1_048_576, "oversize response")
            obj = json.loads(raw, object_pairs_hook=_unique)
            _require(type(obj) is dict, "unexpected response")
            return obj
        finally:
            conn.close()



def count_input(transport, body):
    # Count the complete Responses prompt including its schema and image.
    payload = {k: body[k] for k in ("model", "instructions", "input", "reasoning", "text")}
    # Only token counting is retryable. No automatic retries of paid calls.
    for pause in (3, 9, 0):
        try:
            count = transport.post("/v1/responses/input_tokens", payload)
            break
        except (OSError, http.client.HTTPException, PilotHold) as error:
            if not pause or (isinstance(error, PilotHold) and str(error) not in {
                    f"provider HTTP status {n}" for n in (408, 429, 500, 502, 503, 504)}):
                raise
            time.sleep(pause)
    n = count.get("input_tokens")
    _require(count.get("object") == "response.input_tokens" and type(n) is int and 0 < n <= 4096,
             "unknown or oversized input count")
    return n



# Uncached input, cache read, cache write, output (including reasoning).
_RATES = {"luna": (100, 10, 125, 500), "astra": (8_000, 400, 10_000, 40_000)}
_CACHE_KEYS = ("cached_tokens", "cache_write_tokens")



def _limits(role: str, stage: str) -> tuple[int, int | None]:
    """None means Decisions reports output usage but charges for input only."""
    _require(type(role) is str and role in _RATES and type(stage) is str and stage in CHOICES,
             "invalid role or stage")
    return (65_536, None) if role == "luna" and stage != "locate" else (4096, 2048)


def reservation_nano(role: str, stage: str) -> int:
    inputs, outputs = _limits(role, stage)
    _, _, write, output = _RATES[role]
    return inputs * write + (outputs or 0) * output


def _receipt(role: str, stage: str, usage: dict) -> tuple[dict, int]:
    max_in, max_out = _limits(role, stage)
    _require(type(usage) is dict, "missing usage")
    inputs = usage.get("input_tokens")
    decisions = max_out is None
    outputs = usage.get("output_tokens", 0 if decisions else None)
    _require(type(inputs) is int and 0 < inputs <= max_in
             and type(outputs) is int and outputs >= 0 and (decisions or outputs <= max_out),
             "invalid token count")
    details = usage.get("input_tokens_details")
    if details is None:
        details = {}
    _require(type(details) is dict, "invalid cache breakdown")
    counts = {key: details[key] for key in _CACHE_KEYS if key in details}
    _require(all(type(v) is int and v >= 0 for v in counts.values())
             and sum(counts.values()) <= inputs, "invalid cache counts")
    plain, read, write, output = _RATES[role]
    # No unreported cache discount. Retain only the accounting fields.
    input_cost = inputs * write
    if len(counts) == 2:
        cached, written = counts["cached_tokens"], counts["cache_write_tokens"]
        input_cost = (inputs - cached - written) * plain + cached * read + written * write
    safe = dict(input_tokens=inputs, input_tokens_details=counts, output_tokens=outputs)
    # Preserve the reported counts separately from the output charge. Reasoning
    # tokens are already included in Responses output, never an extra charge.
    if "output_tokens_details" in usage:
        breakdown = usage["output_tokens_details"]
        _require(type(breakdown) is dict, "invalid output breakdown")
        safe["output_tokens_details"] = {}
        if "reasoning_tokens" in breakdown:
            reasoning = breakdown["reasoning_tokens"]
            _require(type(reasoning) is int and 0 <= reasoning <= outputs, "invalid reasoning count")
            safe["output_tokens_details"]["reasoning_tokens"] = reasoning
    if "total_tokens" in usage:
        total = usage["total_tokens"]
        _require(type(total) is int and total == inputs + outputs, "invalid token total")
        safe["total_tokens"] = total
    return safe, input_cost + (0 if decisions else outputs * output)


def usage_nano(role: str, stage: str, usage: dict) -> int:
    """Estimate cost from provider totals, with full write pricing for unknown splits."""
    return _receipt(role, stage, usage)[1]
