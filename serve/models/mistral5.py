"""Text-only Mistral 5 Nano chat, following the release's Tekken v15 instruct encoder.

The pack has no Jinja template. The model opens its own reasoning block; its three effort levels (low, high, max)
do not include a thinking-off switch. Tools and media are not part of this dialect.
"""
from __future__ import annotations

import json
from itertools import groupby

from serve.frontend import Event, TemplateRequestError, literal_tags
from serve.models import Dialect

THINK, THINK_END = "[THINK]", "[/THINK]"
MARKS = {THINK: "\udc00", THINK_END: "\udc01"}  # ordinary UTF-8 cannot produce these marks
EFFORTS = ("max", "high", "low")
NO_TOOLS = "Mistral 5 text chat does not support tools"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = content or []
    if any(part.get("type") != "text" for part in parts):
        raise TemplateRequestError("Mistral 5 chat supports text content only")
    return "".join(part.get("text", "") for part in parts)


class Mistral5Template:
    """Encode each control token and text run separately, as the release tokenizer does."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
                     reasoning_effort=None, preserve_thinking=True, **_) -> tuple[str, list, list]:
        if tools or any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            raise TemplateRequestError(NO_TOOLS)
        if not messages or add_generation_prompt and messages[-1].get("role") not in ("user", "system"):
            raise TemplateRequestError("Mistral 5 conversations must end with a user or system message to generate")
        effort = reasoning_effort or "high"
        if enable_thinking is False or effort not in EFFORTS:
            raise TemplateRequestError("Mistral 5 reasoning_effort must be low, high or max; thinking cannot be disabled")

        fragments, plain, cuts, end = [], [], [], 0

        def emit(text: str, data: bool = False):
            nonlocal end
            if not text:
                return
            if fragments:
                cuts.append(end)
            fragments.append(text)
            start, end = end, end + len(text)
            if data:
                plain.append((start, end))

        emit("<s>")
        settings = False
        for role, run in groupby(messages, key=lambda m: m.get("role")):
            if role == "system":
                for m in run:
                    emit("[SYSTEM_PROMPT]")
                    emit(_text(m.get("content")), data=True)
                    emit("[/SYSTEM_PROMPT]")
            elif role == "user":
                if not settings:
                    emit("[MODEL_SETTINGS]")
                    emit(json.dumps({"reasoning_effort": effort}), data=True)
                    emit("[/MODEL_SETTINGS]")
                    settings = True
                emit("[INST]")
                emit("\n\n".join(filter(None, (_text(m.get("content")) for m in run))), data=True)
                emit("[/INST]")
            elif role == "assistant":
                texts = []
                for m in run:
                    if preserve_thinking and (thought := m.get("reasoning_content")):
                        emit("\n\n".join(texts), data=True)
                        texts.clear()
                        emit(THINK)
                        emit(thought, data=True)
                        emit(THINK_END)
                    if text := _text(m.get("content")):
                        texts.append(text)
                emit("\n\n".join(texts), data=True)
                emit("</s>")
            else:
                raise TemplateRequestError(f"Mistral 5 chat does not support role {role!r}")
        return "".join(fragments), plain, cuts


class Mistral5Parser:
    """Split only actual delimiter tokens, not ordinary text that spells `[THINK]` or `[/THINK]`."""
    buf = ""  # control marks are single characters; no partial match to buffer

    def __init__(self):
        self.state = "content"

    def feed(self, text: str) -> list[Event]:
        out = []
        for special, run in groupby(text, key=lambda c: c in MARKS.values()):
            if not special:
                out.append(Event(self.state, "".join(run)))
                continue
            for c in run:
                if c == MARKS[THINK] and self.state == "content":
                    self.state = "reasoning"
                elif c == MARKS[THINK_END] and self.state == "reasoning":
                    self.state = "content"
                else:
                    out.append(Event(self.state, THINK if c == MARKS[THINK] else THINK_END))
        return out

    def finish(self) -> list[Event]:
        return []


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = ("</s>",)
    reasoning_close = THINK_END
    reasoning_ban = THINK
    marked_controls = tuple(MARKS)
    caps = dict(Dialect.caps, supports_reasoning_effort=True, supports_system_role=True, supports_preserve_reasoning=True)

    def effort_level(self, level):
        if level not in EFFORTS:
            raise ValueError("Mistral 5 reasoning_effort must be low, high or max")
        return level

    def supported_efforts(self):
        return list(EFFORTS)

    def template(self, source):
        return Mistral5Template()

    def control_mark(self, tag):
        return MARKS[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser()

    def literal_tags(self, controls):
        return literal_tags(controls)

    def forced_opening(self, name):
        raise ValueError(NO_TOOLS)
