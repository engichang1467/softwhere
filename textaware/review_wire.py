"""Machine-only RefCLEF payloads. The caller owns the blind lock and per-role history."""

import base64
from datetime import date
import json
import math
from typing import Literal
from zlib import crc32

from textaware.review_contract import CHOICES

Role = Literal["luna", "astra"]
Stage = Literal["describe", "locate", "verify"]
_MODELS = {"luna": "gpt-6-luna", "astra": "gpt-6.3-astra"}
_FIELDS = {"choice", "x", "y", "confidence", "probabilities"}
_PROMPTS = {
    "describe": (
        "Classify only the wording of the quoted expression. Fine cues include color, "
        "pattern, texture or other visible detail. Size alone (such as small) is not "
        "a fine cue. Location means a position or spatial relation. Choose neither, "
        "fine for detail alone, location for position alone, or both."
    ),
    "locate": (
        "Find the referent of the quoted expression in the full image. If exactly one "
        "object fits, choose unique and give one integer pixel inside its visible part. "
        "Avoid edges, shared contact points with other objects, shadows and background. "
        "Choose multiple for several plausible matches, unidentifiable if you cannot "
        "identify a match, or invalid for an unusable expression. For all three set "
        "both x and y to null. Do not guess."
    ),
    "verify": (
        "Judge whether the marked box identifies the referent of the quoted expression. "
        "Choose accept for the correct reference, multiple for several plausible matches, "
        "unidentifiable if you cannot tell, mismatch for the wrong box, or invalid for "
        "an unusable expression. Judge the box independently of your earlier point or "
        "abstention. Leave that earlier answer unchanged."
    ),
}


class CalibrationError(ValueError):
    """Public diagnostics carry only a fixed category, never provider text."""

    code = "calibration"

    def __init__(self) -> None:
        super().__init__(self.code)


class RefusalError(CalibrationError):
    code = "refusal"


class IncompleteError(CalibrationError):
    code = "incomplete"


class SchemaError(CalibrationError):
    code = "schema"


def _require(ok: bool) -> None:
    if not ok:
        raise SchemaError()


class _Location(dict):
    """Keep direct handoffs bound to their source without serializing any extra keys."""

    __slots__ = ("_binding",)


def _point(choice: str, x: object, y: object, width: int, height: int) -> None:
    if choice == "unique":
        _require(type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height)
    else:
        _require(x is None and y is None)


def _context(role: Role, stage: Stage, width: int, height: int, previous: dict | None) -> str:
    _require(type(role) is str and role in _MODELS and type(stage) is str and stage in CHOICES)
    _require(type(width) is int and type(height) is int and width > 0 and height > 0)
    if stage != "verify":
        _require(previous is None)
        return ""
    # A JSON round trip loses ownership. The coordinator must select the same
    # target and role from its locked history when passing a plain dictionary.
    _require(type(previous) in (dict, _Location) and set(previous) == _FIELDS)
    choice, x, y = previous["choice"], previous["x"], previous["y"]
    _require(type(choice) is str and choice in CHOICES["locate"])
    _require(previous["confidence"] is None and previous["probabilities"] is None)
    _point(choice, x, y, width, height)
    if isinstance(previous, _Location):
        _require(getattr(previous, "_binding", None) == (role, width, height, choice, x, y))
    return json.dumps(dict(choice=choice, x=x, y=y), separators=(",", ":"))


def _image_uri(png: bytes | None, width: int, height: int) -> str:
    """Accept one metadata-free PNG with matching dimensions, never a URL or file."""
    _require(type(png) is bytes and png.startswith(b"\x89PNG\r\n\x1a\n"))
    offset, pixels = 8, False
    while offset + 12 <= len(png):
        n = int.from_bytes(png[offset:offset + 4], "big")
        kind = png[offset + 4:offset + 8]
        end = offset + 8 + n
        _require(end + 4 <= len(png))
        _require(crc32(png[offset + 4:end]) == int.from_bytes(png[end:end + 4], "big"))
        if offset == 8:
            _require(kind == b"IHDR" and n == 13)
            _require(int.from_bytes(png[16:20], "big") == width)
            _require(int.from_bytes(png[20:24], "big") == height)
        elif kind == b"IEND":
            _require(n == 0 and pixels and end + 4 == len(png))
            return "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        else:
            _require(kind in (b"PLTE", b"tRNS", b"IDAT", b"sRGB", b"gAMA", b"cHRM"))
            pixels |= kind == b"IDAT" and n > 0
        offset = end + 4
    raise SchemaError()


def _decisions(role: Role, stage: Stage) -> bool:
    return role == "luna" and stage != "locate"


def build_request(role: Role, stage: Stage, *, text: str, width: int, height: int,
                  image_png: bytes | None = None, previous: dict | None = None) -> tuple[str, dict]:
    """Build a fresh request for one expression. Only Verify may take a prior."""
    prior = _context(role, stage, width, height, previous)
    _require(type(text) is str and bool(text.strip()))
    instructions = _PROMPTS[stage]
    parts = [{"type": "input_text", "text": json.dumps(text, ensure_ascii=False)}]
    if stage == "describe":
        _require(image_png is None)
    else:
        instructions += (f" Supplied raster: {width} pixels wide by {height} pixels high. "
                         f"Origin top left, x increases right (0 to {width - 1}), "
                         f"y increases down (0 to {height - 1}). Use pixels, not percentages.")
        parts.append(dict(type="input_image", image_url=_image_uri(image_png, width, height),
                          detail="original"))
    if prior:
        parts.append(dict(type="input_text", text="Your locked Locate answer: " + prior))
    body = dict(model=_MODELS[role], input=[dict(role="user", content=parts)])
    if _decisions(role, stage):
        body["questions"] = [dict(type="choice", name=stage, instructions=instructions,
                                  choices=[dict(value=c) for c in CHOICES[stage]])]
        return "/v1/decisions", body

    properties = {"choice": {"type": "string", "enum": list(CHOICES[stage])}}
    if stage == "locate":
        for axis in ("x", "y"):
            properties[axis] = {"type": ["integer", "null"]}
    schema = dict(type="object", properties=properties, required=list(properties),
                  additionalProperties=False)
    body.update(instructions=instructions, reasoning=dict(effort="low"),
                max_output_tokens=2048, store=False,
                text=dict(format=dict(type="json_schema", name=stage, strict=True, schema=schema)))
    return "/v1/responses", body


def _one(items: object) -> dict:
    _require(type(items) is list and len(items) == 1 and type(items[0]) is dict)
    return items[0]


def _unit(value: object) -> float:
    _require(type(value) in (int, float) and 0 <= value <= 1)
    return float(value)


def _decision(raw: dict, stage: Stage) -> dict:
    answer = _one(raw.get("answers"))
    if answer.get("type") == "refusal":
        raise RefusalError()
    _require(set(answer) == {"name", "type", "choice", "confidence", "probabilities"})
    _require(answer["type"] == "choice" and answer["name"] == stage)
    choice, rows = answer["choice"], answer["probabilities"]
    _require(type(choice) is str and choice in CHOICES[stage])
    _require(type(rows) is list and len(rows) == len(CHOICES[stage]))
    probabilities = {}
    for row in rows:
        _require(type(row) is dict and set(row) == {"value", "probability"})
        key = row["value"]
        _require(type(key) is str and key in CHOICES[stage] and key not in probabilities)
        probabilities[key] = _unit(row["probability"])
    _require(math.isclose(math.fsum(probabilities.values()), 1.0, abs_tol=1e-5))
    peak = max(probabilities.values())
    if sum(p == peak for p in probabilities.values()) > 1:
        _require(probabilities[choice] == peak)
        return dict(choice="tie", x=None, y=None, confidence=_unit(answer["confidence"]),
                    probabilities=probabilities)
    _require(probabilities[choice] == peak)
    return dict(choice=choice, x=None, y=None, confidence=_unit(answer["confidence"]),
                probabilities=probabilities)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    _require(len(obj) == len(pairs))
    return obj


def _response(raw: dict, stage: Stage) -> dict:
    _require(raw.get("status") == "completed" and type(raw.get("output")) is list)
    messages = []
    for item in raw["output"]:
        _require(type(item) is dict and item.get("type") in ("reasoning", "message"))
        if item.get("status") == "incomplete":
            raise IncompleteError()
        _require(item.get("status", "completed") in (None, "completed"))
        if item["type"] == "message":
            messages.append(item)
    message = _one(messages)
    _require(message.get("role") == "assistant")
    _require(message.get("status", "completed") == "completed")
    part = _one(message.get("content"))
    if part.get("type") == "refusal":
        raise RefusalError()
    _require(part.get("type") == "output_text" and type(part.get("text")) is str)
    try:
        data = json.loads(part["text"], object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        raise SchemaError() from None
    required = {"choice", "x", "y"} if stage == "locate" else {"choice"}
    _require(type(data) is dict and set(data) == required)
    _require(type(data["choice"]) is str and data["choice"] in CHOICES[stage])
    return dict(choice=data["choice"], x=data.get("x"), y=data.get("y"),
                confidence=None, probabilities=None)


def _validate_model(role: Role, model: object) -> None:
    """Check identity and calendar syntax only. Series consistency belongs to the caller."""
    alias = _MODELS[role]
    _require(type(model) is str)
    if model == alias:
        return
    _require(model.startswith(alias + "-"))
    suffix = model[len(alias) + 1:]
    try:
        day = date.fromisoformat(suffix)
    except ValueError:
        raise SchemaError() from None
    # fromisoformat also accepts compact dates and ISO week dates.
    _require(suffix == day.isoformat())


def parse_answer(role: Role, stage: Stage, raw: dict, *, width: int, height: int,
                 previous: dict | None = None) -> dict:
    """Normalize one complete wire result. Never infer a click or revise the prior."""
    _context(role, stage, width, height, previous)
    _require(type(raw) is dict)
    if "model" in raw:
        _validate_model(role, raw["model"])
    if raw.get("status") == "incomplete" or raw.get("incomplete_details") is not None:
        raise IncompleteError()
    _require(raw.get("error") is None and raw.get("status", "completed") == "completed")
    if _decisions(role, stage):
        _require("output" not in raw)
        return _decision(raw, stage)
    _require("answers" not in raw)
    answer = _response(raw, stage)
    if stage == "locate":
        answer = _Location(answer)
        _point(answer["choice"], answer["x"], answer["y"], width, height)
        answer._binding = (role, width, height, answer["choice"], answer["x"], answer["y"])
    return answer
