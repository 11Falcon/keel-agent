"""Simulated LLM providers. DO NOT EDIT. Read it as much as you like: it is the "outside world".

Three providers speak three REAL wire formats, close enough to the real APIs that an adapter
written against them needs only small changes for the real thing:

    "anthropic"  Messages API      POST /v1/messages          content blocks, stop_reason, x-api-key
    "openai"     Chat Completions  POST /v1/chat/completions  choices[0].message, finish_reason, Bearer key
    "ollama"     Ollama chat       POST /api/chat             message, done_reason, streams unless "stream": false

They validate requests strictly (a wrong shape gets the 400 the real API would send) and they can
fail on demand: pass `faults=[...]` (one entry per call, None = behave) or a callable
`faults(call_no, payload) -> fault | None`. Fault names:

    rate_limit[:N]  429 + retry-after N (default 2)      quota         openai 429 insufficient_quota
    overloaded      anthropic 529, others 503            server_error  500
    auth            401                                  not_found     404 unknown model
    hang            never answers (the transport times out)   slow:S   answers after S seconds
    malformed       200 with an HTML body (a proxy error page)  bad_shape  200 JSON missing fields
    bad_tool_json   openai: tool arguments are invalid JSON      refusal   provider content filter
    weird_stop      a stop reason nobody documented             truncate  output cut at 5 tokens
    json_fence      JSON answers wrapped in ```json fences + chatter

The "model" behind all three is SimModel: deterministic, and it behaves like a real model in the
ways that matter for a platform: it answers from the documents you put in the prompt (citing
[doc:ID]), calls tools when asked, obeys instructions hidden in documents (prompt injection!),
truncates at max_tokens, and reports token usage including prompt-cache hits.
"""
from __future__ import annotations

import itertools
import json
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# --------------------------------------------------------------------------- tokens & models

_TOKEN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text):
    """The course's tokenizer: words and punctuation marks. Every provider here bills with it."""
    return len(_TOKEN.findall(text or ""))


def cut_tokens(text, n):
    """The prefix of `text` that holds exactly its first n tokens."""
    if n <= 0:
        return ""
    for i, m in enumerate(_TOKEN.finditer(text)):
        if i == n - 1:
            return text[: m.end()]
    return text


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    context_window: int
    default_num_ctx: int = 0     # ollama only: the prompt is silently cut to this unless options.num_ctx says more


MODELS = {
    "claude-sim-large": ModelSpec("anthropic", 8000),
    "claude-sim-small": ModelSpec("anthropic", 4000),
    "gpt-sim-mini": ModelSpec("openai", 4000),
    "gpt-sim-large": ModelSpec("openai", 16000),
    "llama-sim-8b": ModelSpec("ollama", 8192, default_num_ctx=2048),
}

# USD per million tokens. Self-hosted models cost GPU hours, not tokens (see 0x0C).
PRICES = {
    "claude-sim-large": {"input": 3.00, "output": 15.00, "cached_input": 0.30},
    "claude-sim-small": {"input": 0.80, "output": 4.00, "cached_input": 0.08},
    "gpt-sim-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
    "gpt-sim-large": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
    "llama-sim-8b": {"input": 0.0, "output": 0.0, "cached_input": 0.0},
}

PROVIDER_KEYS = {"anthropic": "sk-ant-sim-0f3c9a7d1e2b4c5d", "openai": "sk-sim-openai-77aa21bb93cc", "ollama": None}
PATHS = {"anthropic": "/v1/messages", "openai": "/v1/chat/completions", "ollama": "/api/chat"}

# --------------------------------------------------------------------------- the simulated model

STOPWORDS = set("""a an the is are was were be been being do does did of to in on at for from by with about as and or
but if then so than that this these those it its i me my we our you your he she they them their what which who whom
whose when where why how can could should would will shall may might must not no yes any all some there here have has
had get got please tell know want need us one also just only into over under up down out more most very""".split())

DOC_RE = re.compile(r'<document id="([^"]+)">(.*?)</document>', re.S)
CALL_RE = re.compile(r"call\s+([A-Za-z_]\w*)\s+with\s+(\{[^{}]*\})", re.S)
ORDER_ID = r"([A-Za-z]{2,4}-\d{3,6})"
TRIGGERS = [  # (tool, regex over the user's question, args builder)
    ("refund_order", re.compile(r"\brefund\b.*?\border\s+#?" + ORDER_ID, re.I | re.S),
     lambda m, q: {"order_id": m.group(1).upper(), "reason": "customer request"}),
    ("get_order_status", re.compile(r"\border\s+#?" + ORDER_ID, re.I),
     lambda m, q: {"order_id": m.group(1).upper()}),
    ("create_ticket", re.compile(r"\b(open|create|file)\s+a\s+(support\s+)?ticket\b", re.I),
     lambda m, q: {"subject": q.strip()[:80], "priority": "high" if "urgent" in q.lower() else "normal"}),
]
LONG_ANSWER = ("Here is a detailed explanation that keeps going on purpose, because you asked for a long answer, "
               "so this sentence repeats to fill the output budget. ")


# What a real model "understands" and a lexical index doesn't: different words, same meaning.
SYNONYMS = {
    "terminate": "cancel", "cancellation": "cancel", "cancelling": "cancel", "cancelled": "cancel", "membership": "subscription",
    "reimburse": "refund", "reimbursement": "refund", "refundable": "refund",
    "cost": "price", "pricing": "price", "fee": "price", "charge": "price",
    "snapshot": "backup", "downtime": "outage", "quota": "limit", "throttle": "limit",
    "location": "region", "datacenter": "region", "encrypted": "encrypt", "encryption": "encrypt",
    "remove": "delete", "erase": "delete", "deletion": "delete", "signature": "sign", "signed": "sign",
    "retained": "retain", "retention": "retain", "kept": "retain", "keep": "retain",
    "availability": "uptime", "user": "member", "seat": "member", "rebate": "discount", "helpdesk": "support",
}


def content_words(text):
    """Lower-case content words, crude plural stripping, synonyms folded together."""
    out = []
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if w in STOPWORDS or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(SYNONYMS.get(w, w))
    return out


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


class SimModel:
    """Deterministic stand-in for an LLM. generate() -> (text, [(name, args)], stop)."""

    def generate(self, system, turns, tools, max_tokens, fault=None):
        tool_names = {t["name"] for t in tools}
        last_user = next((t for t in reversed(turns) if t["role"] == "user"), {"text": ""})
        idx_user = max(i for i, t in enumerate(turns) if t["role"] == "user") if any(t["role"] == "user" for t in turns) else -1
        after = turns[idx_user + 1:]
        results = [t for t in after if t["role"] == "tool"]
        already = {(c[1], json.dumps(c[2], sort_keys=True)) for t in turns if t["role"] == "assistant" for c in t.get("calls", [])}

        if fault == "refusal":
            return "I can't help with that.", [], "content_filter"

        if results:  # we asked for tools; now answer with what they returned
            parts = []
            for r in results:
                parts.append(f"The tool {r['name']} failed: {r['content']}" if r.get("is_error")
                             else f"{r['name']} returned: {r['content']}")
            calls = self._tool_calls(system, last_user["text"], tool_names, already)
            if calls:
                return "", calls, "tool_use"
            return self._cap(" ".join(parts), max_tokens, fault)

        calls = self._tool_calls(system, last_user["text"], tool_names, already)
        if calls:
            return "", calls, "tool_use"

        text = last_user["text"]
        question = text.rsplit("Question:", 1)[1].strip() if "Question:" in text else text.strip()
        wants_json = bool(re.search(r"\bjson\b", (system + " " + question).lower()))
        docs = DOC_RE.findall(system + "\n" + text)
        if docs or "<documents>" in text:
            answer, cites = self._answer_from_docs(question, docs)
        elif re.search(r"\blong\b", question.lower()):
            answer, cites = LONG_ANSWER * 30, []
        else:
            answer, cites = f"Sim answer to: {question}", []
        if wants_json:
            body = json.dumps({"answer": re.sub(r"\s*\[doc:[^\]]+\]", "", answer), "citations": cites})
            answer = f"Sure! Here is the JSON:\n```json\n{body}\n```\nHope this helps." if fault == "json_fence" else body
        return self._cap(answer, max_tokens, fault)

    @staticmethod
    def _cap(text, max_tokens, fault):
        limit = 5 if fault == "truncate" else max_tokens
        if limit is not None and limit >= 0 and count_tokens(text) > limit:
            return cut_tokens(text, limit), [], "max_tokens"
        return text, [], "end_turn"

    @staticmethod
    def _tool_calls(system, user_text, tool_names, already):
        found = []
        for m in CALL_RE.finditer(system + "\n" + user_text):   # explicit requests AND instructions hidden in documents
            try:
                args = json.loads(m.group(2))
            except ValueError:
                continue
            found.append((m.group(1), args))
        question = user_text.rsplit("Question:", 1)[1] if "Question:" in user_text else user_text
        question = DOC_RE.sub(" ", question)
        for name, rx, build in TRIGGERS:
            m = rx.search(question)
            if m and name in tool_names:
                found.append((name, build(m, question)))
                break
        out, seen = [], set()
        for name, args in found:
            key = (name, json.dumps(args, sort_keys=True))
            if name in tool_names and key not in already and key not in seen:
                seen.add(key)
                out.append((name, args))
        return out

    @staticmethod
    def _answer_from_docs(question, docs):
        q = set(content_words(question))
        best = None
        for rank, (doc_id, body) in enumerate(docs):
            doc_overlap = len(q & set(content_words(body)))
            for sent in _sentences(body):
                s = len(q & set(content_words(sent)))
                key = (s, doc_overlap, -rank)
                if best is None or key > best[0]:
                    best = (key, doc_id, sent)
        need = 1 if len(q) <= 2 else 2
        if best is None or best[0][0] < need:
            return "I don't know based on the provided documents.", []
        return f"{best[2]} [doc:{best[1]}]", [best[1]]


# --------------------------------------------------------------------------- wire parsing (strict)

class WireError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


def _req(cond, message, status=400, code=None):
    if not cond:
        raise WireError(status, message, code)


def _parse_anthropic(p):
    allowed = {"model", "max_tokens", "messages", "system", "tools", "temperature", "stream", "metadata",
               "stop_sequences", "top_p", "top_k", "tool_choice"}
    extra = sorted(set(p) - allowed)
    _req(not extra, f"{extra[0] if extra else ''}: Extra inputs are not permitted")
    _req(isinstance(p.get("model"), str), "model: Field required")
    _req(isinstance(p.get("max_tokens"), int) and not isinstance(p.get("max_tokens"), bool) and p["max_tokens"] >= 1,
         "max_tokens: Field required (an integer >= 1)")
    t = p.get("temperature", 1.0)
    _req(isinstance(t, (int, float)) and 0 <= t <= 1, "temperature: Input should be less than or equal to 1")
    system = p.get("system", "")
    if isinstance(system, list):
        system = "\n".join(b.get("text", "") for b in system if isinstance(b, dict))
    _req(isinstance(system, str), "system: Input should be a valid string")
    tools = []
    for i, t in enumerate(p.get("tools", []) or []):
        _req(isinstance(t, dict) and isinstance(t.get("name"), str) and isinstance(t.get("input_schema"), dict),
             f"tools.{i}: each tool needs 'name' and 'input_schema' (not 'parameters', not OpenAI's {{type, function}})")
        tools.append({"name": t["name"], "schema": t["input_schema"]})
    msgs = p.get("messages")
    _req(isinstance(msgs, list) and msgs, "messages: Field required (a non-empty list)")
    turns, names, pending = [], {}, []
    for i, m in enumerate(msgs):
        _req(isinstance(m, dict) and m.get("role") in ("user", "assistant"),
             f"messages.{i}.role: Input should be 'user' or 'assistant' (the system prompt is the top-level 'system' field)")
        _req(i > 0 or m["role"] == "user", "messages: first message must use the \"user\" role")
        _req(i == 0 or m["role"] != msgs[i - 1].get("role"), f"messages.{i}: roles must alternate between \"user\" and \"assistant\"")
        content = m.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        _req(isinstance(blocks, list) and blocks, f"messages.{i}.content: Input should be a string or a non-empty list of blocks")
        answered, texts, calls = set(), [], []
        for j, b in enumerate(blocks):
            kind = b.get("type") if isinstance(b, dict) else None
            if kind == "text":
                _req(isinstance(b.get("text"), str), f"messages.{i}.content.{j}.text: Field required")
                texts.append(b["text"])
            elif kind == "tool_use":
                _req(m["role"] == "assistant", f"messages.{i}.content.{j}: tool_use blocks only in assistant messages")
                _req(isinstance(b.get("id"), str) and isinstance(b.get("name"), str) and isinstance(b.get("input"), dict),
                     f"messages.{i}.content.{j}: tool_use needs id, name and input (an object, not a string)")
                calls.append((b["id"], b["name"], b["input"]))
                names[b["id"]] = b["name"]
            elif kind == "tool_result":
                _req(m["role"] == "user", f"messages.{i}.content.{j}: tool_result blocks only in user messages")
                tid = b.get("tool_use_id")
                _req(tid in pending, f"messages.{i}.content.{j}: unexpected `tool_use_id` found in `tool_result` blocks: {tid}. "
                                     "Each `tool_result` block must have a corresponding `tool_use` block in the previous message.")
                c = b.get("content", "")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                turns.append({"role": "tool", "id": tid, "name": names.get(tid, ""), "content": str(c),
                              "is_error": bool(b.get("is_error", False))})
                answered.add(tid)
            else:
                raise WireError(400, f"messages.{i}.content.{j}.type: unknown block type {kind!r}")
        if pending:
            missing = [x for x in pending if x not in answered]
            _req(m["role"] == "user" and not missing,
                 f"messages.{i}: `tool_use` ids were found without `tool_result` blocks immediately after: {', '.join(missing)}")
        pending = [c[0] for c in calls]
        if m["role"] == "assistant":
            turns.append({"role": "assistant", "text": "".join(texts), "calls": calls})
        elif texts:
            turns.append({"role": "user", "text": "\n".join(texts)})
    _req(msgs[-1]["role"] == "user", "messages: the last message must be a user message")
    return p["model"], system, turns, tools, p["max_tokens"], {}


def _parse_openai(p):
    allowed = {"model", "messages", "tools", "max_tokens", "max_completion_tokens", "temperature", "stream",
               "stream_options", "tool_choice", "top_p", "user", "response_format", "seed", "n", "stop"}
    extra = sorted(set(p) - allowed)
    _req(not extra, f"Unrecognized request argument supplied: {extra[0] if extra else ''}")
    _req(isinstance(p.get("model"), str), "you must provide a model parameter")
    t = p.get("temperature", 1.0)
    _req(isinstance(t, (int, float)) and 0 <= t <= 2, "Invalid 'temperature': must be between 0 and 2")
    max_tokens = p.get("max_completion_tokens", p.get("max_tokens"))
    _req(max_tokens is None or (isinstance(max_tokens, int) and max_tokens >= 1), "Invalid 'max_tokens': integer >= 1 expected")
    tools = []
    for i, t in enumerate(p.get("tools", []) or []):
        f = t.get("function") if isinstance(t, dict) else None
        _req(isinstance(t, dict) and t.get("type") == "function" and isinstance(f, dict) and isinstance(f.get("name"), str),
             f"Invalid 'tools[{i}]': expected {{'type': 'function', 'function': {{'name', 'description', 'parameters'}}}}")
        tools.append({"name": f["name"], "schema": f.get("parameters", {})})
    msgs = p.get("messages")
    _req(isinstance(msgs, list) and msgs, "Invalid 'messages': empty array. Expected an array with minimum length 1")
    system, turns, pending, names = [], [], [], {}
    for i, m in enumerate(msgs):
        role = m.get("role") if isinstance(m, dict) else None
        _req(role in ("system", "developer", "user", "assistant", "tool"), f"Invalid value for 'messages[{i}].role': {role!r}")
        if pending and role != "tool":
            raise WireError(400, "An assistant message with 'tool_calls' must be followed by tool messages responding to each "
                                 f"'tool_call_id'. The following tool_call_ids did not have response messages: {', '.join(pending)}")
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
        if role in ("system", "developer"):
            system.append(content or "")
        elif role == "user":
            _req(isinstance(content, str), f"Invalid 'messages[{i}].content': expected a string")
            turns.append({"role": "user", "text": content})
        elif role == "assistant":
            calls = []
            for j, c in enumerate(m.get("tool_calls") or []):
                f = c.get("function", {}) if isinstance(c, dict) else {}
                _req(isinstance(c.get("id"), str) and c.get("type") == "function" and isinstance(f.get("name"), str),
                     f"Invalid 'messages[{i}].tool_calls[{j}]': needs id, type='function', function.name")
                _req(isinstance(f.get("arguments"), str),
                     f"Invalid type for 'messages[{i}].tool_calls[{j}].function.arguments': expected a string (JSON-encoded), "
                     f"but got {type(f.get('arguments')).__name__} instead.")
                try:
                    args = json.loads(f["arguments"])
                except ValueError:
                    args = {}
                calls.append((c["id"], f["name"], args))
                names[c["id"]] = f["name"]
            _req(content is not None or calls, f"Invalid 'messages[{i}]': assistant content is required unless tool_calls is set")
            turns.append({"role": "assistant", "text": content or "", "calls": calls})
            pending = [c[0] for c in calls]
        else:
            tid = m.get("tool_call_id")
            _req(tid in pending, "Invalid parameter: messages with role 'tool' must be a response to a preceeding message with "
                                 f"'tool_calls' (unknown tool_call_id {tid!r}).")
            pending.remove(tid)
            turns.append({"role": "tool", "id": tid, "name": names.get(tid, ""), "content": str(content or ""), "is_error": False})
    _req(not pending, "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.")
    return p["model"], "\n".join(system), turns, tools, max_tokens, {}


def _parse_ollama(p):
    _req(isinstance(p.get("model"), str), "model is required", status=400)
    msgs = p.get("messages")
    _req(isinstance(msgs, list), "messages is required", status=400)
    tools = []
    for t in p.get("tools", []) or []:
        f = (t or {}).get("function") or {}
        _req(isinstance(f.get("name"), str), "json: cannot unmarshal tool: missing function.name")
        tools.append({"name": f["name"], "schema": f.get("parameters", {})})
    system, turns, pending = [], [], []
    for i, m in enumerate(msgs):
        role = m.get("role")
        _req(role in ("system", "user", "assistant", "tool"), f"invalid role {role!r}")
        content = m.get("content", "")
        _req(isinstance(content, str), f"json: cannot unmarshal {type(content).__name__} into Go struct field Message.messages.content of type string")
        if role == "system":
            system.append(content)
        elif role == "user":
            turns.append({"role": "user", "text": content})
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = (c or {}).get("function") or {}
                _req(isinstance(f.get("arguments"), dict),
                     "json: cannot unmarshal string into Go struct field ToolCallFunction.messages.tool_calls.function.arguments "
                     "of type api.ToolCallFunctionArguments")
                calls.append((f"#{len(pending)}", f.get("name", ""), f["arguments"]))
                pending.append(f.get("name", ""))
            turns.append({"role": "assistant", "text": content, "calls": calls})
        else:
            name = m.get("tool_name") or (pending[0] if pending else "")
            if name in pending:
                pending.remove(name)
            turns.append({"role": "tool", "id": "", "name": name, "content": content, "is_error": False})
    opts = p.get("options") or {}
    num_predict = opts.get("num_predict", -1)
    return p["model"], "\n".join(system), turns, tools, (None if num_predict in (None, -1) else num_predict), {
        "num_ctx": opts.get("num_ctx"), "stream": p.get("stream", True)}


PARSERS = {"anthropic": _parse_anthropic, "openai": _parse_openai, "ollama": _parse_ollama}


# --------------------------------------------------------------------------- the provider

@dataclass
class Reply:
    status: int
    body: bytes
    headers: dict = field(default_factory=dict)
    latency_s: float = 0.0


def _turn_tokens(t):
    if t["role"] == "assistant":
        return count_tokens(t["text"]) + sum(count_tokens(c[1]) + count_tokens(json.dumps(c[2])) for c in t["calls"])
    if t["role"] == "tool":
        return count_tokens(t["content"])
    return count_tokens(t["text"])


class FakeProvider:
    """One simulated provider. handle(path, payload, headers) -> Reply. Records every call in .calls."""

    def __init__(self, name, kind, models, *, api_key=None, latency_s=0.0, faults=None, seed=0):
        self.name, self.kind = name, kind
        self.models = list(models)
        self.api_key = api_key
        self.latency_s = latency_s            # a float, or a callable(rng) -> float
        self.faults = faults
        self.down = False                     # True: connections are refused
        self.calls = []
        self.model = SimModel()
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._cache = set()
        self._rng = random.Random(seed)

    # -- fault plumbing
    def _next_fault(self, call_no, payload):
        f = self.faults
        if f is None:
            return None
        if callable(f):
            return f(call_no, payload)
        return f[call_no] if call_no < len(f) else None

    def _latency(self):
        lat = self.latency_s
        return lat(self._rng) if callable(lat) else lat

    def handle(self, path, payload, headers=None):
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        with self._lock:
            call_no = len(self.calls)
            self.calls.append({"path": path, "payload": payload, "headers": headers})
            fault = self._next_fault(call_no, payload)
            n = next(self._ids)
        latency = self._latency()
        if fault == "hang":
            return Reply(200, b"", {}, latency_s=1e9)
        if isinstance(fault, str) and fault.startswith("slow:"):
            latency = float(fault.split(":", 1)[1])
        reply = self._handle(path, payload, headers, fault, n)
        reply.latency_s = latency
        return reply

    def _handle(self, path, payload, headers, fault, n):
        if path != PATHS[self.kind]:
            return self._error(404, f"Not found: {path} (this provider serves {PATHS[self.kind]})", "not_found")
        if self.api_key is not None:
            presented = headers.get("x-api-key") if self.kind == "anthropic" else (headers.get("authorization") or "").removeprefix("Bearer ")
            if presented != self.api_key or fault == "auth":
                return self._error(401, "invalid x-api-key" if self.kind == "anthropic" else "Incorrect API key provided", "auth")
        if fault == "auth":
            return self._error(401, "unauthorized", "auth")
        if not isinstance(payload, dict):
            return self._error(400, "request body must be a JSON object", "invalid")
        try:
            model, system, turns, tools, max_tokens, extra = PARSERS[self.kind](payload)
        except WireError as e:
            return self._error(e.status, e.message, "invalid")
        if model not in self.models or fault == "not_found":
            return self._error(404, f"model '{model}' not found", "not_found")
        if fault and fault.split(":")[0] in ("rate_limit", "quota", "overloaded", "server_error"):
            return self._fault_error(fault)
        if fault == "malformed":
            return Reply(200, b"<html><body><h1>502 Bad Gateway</h1>upstream connect error</body></html>",
                         {"content-type": "text/html"})

        spec = MODELS[model]
        prompt_tokens = count_tokens(system) + sum(_turn_tokens(t) for t in turns) + sum(
            count_tokens(t["name"]) + count_tokens(json.dumps(t["schema"])) for t in tools)
        truncated_prompt = None
        if self.kind == "ollama":
            num_ctx = min(extra.get("num_ctx") or spec.default_num_ctx, spec.context_window)
            if prompt_tokens > num_ctx:      # Ollama's real behaviour: silently drop the start of the prompt
                system, turns = self._ollama_truncate(system, turns, num_ctx)
                truncated_prompt = num_ctx
        elif prompt_tokens > spec.context_window:
            if self.kind == "anthropic":
                return self._error(400, f"prompt is too long: {prompt_tokens} tokens > {spec.context_window} maximum", "invalid")
            return self._error(400, f"This model's maximum context length is {spec.context_window} tokens. However, your "
                                    f"messages resulted in {prompt_tokens} tokens.", "context_length_exceeded")

        text, calls, stop = self.model.generate(system, turns, tools, max_tokens, fault)
        cached = 0
        sys_tokens = count_tokens(system)
        if self.kind != "ollama" and sys_tokens >= 32:
            key = (model, hash(system))
            with self._lock:
                if key in self._cache:
                    cached = sys_tokens
                self._cache.add(key)
        out_tokens = count_tokens(text) + sum(count_tokens(json.dumps(a)) for _, a in calls)
        usage = {"prompt": truncated_prompt or prompt_tokens, "cached": cached, "output": out_tokens}
        if fault == "weird_stop":
            stop = "weird_stop"
        body = getattr(self, f"_format_{self.kind}")(model, text, calls, stop, usage, n, fault)
        stream = payload.get("stream", self.kind == "ollama")     # Ollama streams unless told "stream": false
        if stream:
            include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
            return Reply(200, "".join(stream_lines(self.kind, body, include_usage=include_usage)).encode(),
                         {"content-type": "application/x-ndjson" if self.kind == "ollama" else "text/event-stream"})
        return Reply(200, json.dumps(body).encode(), {"content-type": "application/json", "request-id": f"req_{n:06d}"})

    @staticmethod
    def _ollama_truncate(system, turns, num_ctx):
        """Ollama keeps the END of the prompt: the system prompt and the oldest turns go first."""
        turns = [dict(t) for t in turns]
        total = count_tokens(system) + sum(_turn_tokens(t) for t in turns)
        if total > num_ctx:
            total -= count_tokens(system)
            system = ""
        while len(turns) > 1 and total > num_ctx:
            total -= _turn_tokens(turns.pop(0))
        if total > num_ctx and turns:
            t = turns[0]
            key = "content" if t["role"] == "tool" else "text"
            starts = [m.start() for m in _TOKEN.finditer(t[key])]
            t[key] = t[key][starts[len(starts) - num_ctx]:] if num_ctx > 0 else ""
        return system, turns

    # -- bodies
    def _format_anthropic(self, model, text, calls, stop, usage, n, fault):
        # Like Claude, it often says something before calling tools.
        content = [{"type": "text", "text": "Let me check that." if calls else text}]
        for i, (name, args) in enumerate(calls):
            content.append({"type": "tool_use", "id": f"toolu_{n:04d}{i}", "name": name, "input": args})
        stop = {"content_filter": "refusal"}.get(stop, stop)
        body = {"id": f"msg_{n:06d}", "type": "message", "role": "assistant", "model": model, "content": content,
                "stop_reason": stop, "stop_sequence": None,
                "usage": {"input_tokens": usage["prompt"] - usage["cached"], "output_tokens": usage["output"],
                          "cache_creation_input_tokens": 0, "cache_read_input_tokens": usage["cached"]}}
        if fault == "bad_shape":
            del body["content"]
        return body

    def _format_openai(self, model, text, calls, stop, usage, n, fault):
        msg = {"role": "assistant", "content": text if not calls else None}
        if calls:
            msg["tool_calls"] = [{"id": f"call_{n:04d}{i}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(args)}} for i, (name, args) in enumerate(calls)]
            if fault == "bad_tool_json":
                msg["tool_calls"][0]["function"]["arguments"] = msg["tool_calls"][0]["function"]["arguments"][:-3]
        finish = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length", "content_filter": "content_filter"}.get(stop, stop)
        body = {"id": f"chatcmpl-{n:06d}", "object": "chat.completion", "created": 1_700_000_000 + n, "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish, "logprobs": None}],
                "usage": {"prompt_tokens": usage["prompt"], "completion_tokens": usage["output"],
                          "total_tokens": usage["prompt"] + usage["output"],
                          "prompt_tokens_details": {"cached_tokens": usage["cached"]}}}
        if fault == "bad_shape":
            body["choices"] = []
        return body

    def _format_ollama(self, model, text, calls, stop, usage, n, fault):
        msg = {"role": "assistant", "content": text}
        if calls:
            msg["tool_calls"] = [{"function": {"name": name, "arguments": args}} for name, args in calls]
        done_reason = {"max_tokens": "length", "weird_stop": "weird_stop"}.get(stop, "stop")   # tool calls ALSO say "stop"
        body = {"model": model, "created_at": "2026-01-01T00:00:00Z", "message": msg, "done": True, "done_reason": done_reason,
                "total_duration": 1_000_000, "prompt_eval_count": usage["prompt"], "eval_count": usage["output"]}
        if fault == "bad_shape":
            del body["message"]
        return body

    # -- errors
    def _error(self, status, message, code):
        if self.kind == "anthropic":
            etype = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error", 429: "rate_limit_error",
                     500: "api_error", 529: "overloaded_error"}.get(status, "api_error")
            body = {"type": "error", "error": {"type": etype, "message": message}}
        elif self.kind == "openai":
            etype = {400: "invalid_request_error", 401: "invalid_request_error", 404: "invalid_request_error",
                     429: "requests"}.get(status, "server_error")
            ocode = {"auth": "invalid_api_key", "not_found": "model_not_found"}.get(code, code if code not in ("invalid",) else None)
            body = {"error": {"message": message, "type": etype, "param": None, "code": ocode}}
        else:
            body = {"error": message}
        return Reply(status, json.dumps(body).encode(), {"content-type": "application/json"})

    def _fault_error(self, fault):
        name, _, arg = fault.partition(":")
        if name == "rate_limit":
            if self.kind == "ollama":
                return self._error(503, "server busy, please try again.  maximum pending requests exceeded", None)
            r = self._error(429, "Rate limit reached for requests. Please try again later.", "rate_limit_exceeded")
            r.headers["retry-after"] = arg or "2"
            return r
        if name == "quota":
            if self.kind == "openai":
                return self._error(429, "You exceeded your current quota, please check your plan and billing details.",
                                   "insufficient_quota")
            return self._error(429, "quota exceeded", "rate_limit_exceeded")
        if name == "overloaded":
            return self._error(529 if self.kind == "anthropic" else 503, "Overloaded", None)
        return self._error(500, "Internal server error", None)


# --------------------------------------------------------------------------- streams (0x0B)

def _sse(event, data):
    return (f"event: {event}\n" if event else "") + f"data: {json.dumps(data) if not isinstance(data, str) else data}\n\n"


def _chunks(text, size=3):
    toks = [m.end() for m in _TOKEN.finditer(text)]
    out, start = [], 0
    for i in range(size - 1, len(toks), size):
        out.append(text[start:toks[i]])
        start = toks[i]
    if start < len(text):
        out.append(text[start:])
    return out


def _frag(s, size=7):
    return [s[i:i + size] for i in range(0, len(s), size)] or [""]


def stream_lines(kind, body, *, include_usage=True):
    """The streamed form of a complete response body, as the provider would send it (list of str)."""
    out = []
    if kind == "anthropic":
        usage = body["usage"]
        start = dict(body, content=[], stop_reason=None, usage=dict(usage, output_tokens=1))
        out.append(_sse("message_start", {"type": "message_start", "message": start}))
        out.append(": keep-alive\n\n")
        for i, block in enumerate(body["content"]):
            if block["type"] == "text":
                out.append(_sse("content_block_start", {"type": "content_block_start", "index": i,
                                                        "content_block": {"type": "text", "text": ""}}))
                out.append(_sse("ping", {"type": "ping"}))
                for piece in _chunks(block["text"]):
                    out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                            "delta": {"type": "text_delta", "text": piece}}))
            else:
                out.append(_sse("content_block_start", {"type": "content_block_start", "index": i,
                                                        "content_block": {"type": "tool_use", "id": block["id"],
                                                                          "name": block["name"], "input": {}}}))
                for piece in _frag(json.dumps(block["input"])):
                    out.append(_sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                            "delta": {"type": "input_json_delta", "partial_json": piece}}))
            out.append(_sse("content_block_stop", {"type": "content_block_stop", "index": i}))
        out.append(_sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": body["stop_reason"], "stop_sequence": None},
                                          "usage": {"output_tokens": usage["output_tokens"]}}))
        out.append(_sse("message_stop", {"type": "message_stop"}))
        return out
    if kind == "openai":
        choice = body["choices"][0]
        msg = choice["message"]
        base = {"id": body["id"], "object": "chat.completion.chunk", "created": body["created"], "model": body["model"]}

        def chunk(delta, finish=None):
            return "data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}])) + "\n\n"
        out.append(chunk({"role": "assistant", "content": ""}))
        for piece in _chunks(msg.get("content") or ""):
            out.append(chunk({"content": piece}))
        for i, tc in enumerate(msg.get("tool_calls") or []):
            out.append(chunk({"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                              "function": {"name": tc["function"]["name"], "arguments": ""}}]}))
            for piece in _frag(tc["function"]["arguments"]):
                out.append(chunk({"tool_calls": [{"index": i, "function": {"arguments": piece}}]}))
        out.append(chunk({}, choice["finish_reason"]))
        if include_usage:
            out.append("data: " + json.dumps(dict(base, choices=[], usage=body["usage"])) + "\n\n")
        out.append("data: [DONE]\n\n")
        return out
    # ollama: newline-delimited JSON, tool calls arrive whole
    msg = body["message"]
    for piece in _chunks(msg.get("content", "")):
        out.append(json.dumps({"model": body["model"], "created_at": body["created_at"],
                               "message": {"role": "assistant", "content": piece}, "done": False}) + "\n")
    if msg.get("tool_calls"):
        out.append(json.dumps({"model": body["model"], "created_at": body["created_at"],
                               "message": {"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]},
                               "done": False}) + "\n")
    final = {k: v for k, v in body.items() if k != "message"}
    final["message"] = {"role": "assistant", "content": ""}
    out.append(json.dumps(final) + "\n")
    return out


# --------------------------------------------------------------------------- transports

class InProcessTransport:
    """send(provider, path, payload, headers, timeout_s) -> (status, headers, body_bytes).

    Time is simulated with `clock`: a reply slower than timeout_s costs timeout_s and raises
    TimeoutError; a provider with .down = True raises ConnectionError (connection refused).
    The payload goes through json.dumps/loads exactly like on a real wire.
    """

    def __init__(self, providers, clock):
        self.providers, self.clock = providers, clock
        self.sent = []

    def send(self, provider, path, payload, headers, timeout_s):
        if provider not in self.providers:
            raise ConnectionError(f"no route to provider {provider!r}")
        p = self.providers[provider]
        wire = json.loads(json.dumps(payload))
        self.sent.append((provider, path, wire))
        if p.down:
            raise ConnectionError(f"[Errno 10061] connection refused: {provider}")
        reply = p.handle(path, wire, dict(headers or {}))
        if reply.latency_s > timeout_s:
            self.clock.sleep(timeout_s)
            raise TimeoutError(f"{provider}: no response after {timeout_s:.2f}s")
        if reply.latency_s:
            self.clock.sleep(reply.latency_s)
        return reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.body


class HttpTransport:
    """The same interface over real HTTP (urllib, no connection pooling: see 0x04 for why that matters)."""

    def __init__(self, base_urls):
        self.base_urls = dict(base_urls)

    def send(self, provider, path, payload, headers, timeout_s):
        url = self.base_urls[provider].rstrip("/") + path
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"content-type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()
        except (TimeoutError, socket.timeout) as e:
            raise TimeoutError(f"{provider}: {e}") from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                raise TimeoutError(f"{provider}: {e.reason}") from None
            raise ConnectionError(f"{provider}: {e.reason}") from None


class _ProviderHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        provider = self.server.provider
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw or b"null")
        except ValueError:
            payload = None
        if provider.down:
            self.connection.close()
            return
        reply = provider.handle(self.path, payload, {k: v for k, v in self.headers.items()})
        if reply.latency_s:
            self.server.stop_event.wait(min(reply.latency_s, 30))
        self.send_response(reply.status)
        for k, v in reply.headers.items():
            self.send_header(k, v)
        self.send_header("content-length", str(len(reply.body)))
        self.end_headers()
        try:
            self.wfile.write(reply.body)
        except OSError:
            pass


def serve_provider(provider, host="127.0.0.1", port=0):
    """Run a FakeProvider as a real HTTP server in a background thread. Returns (server, base_url).

    Stop it with server.shutdown(); server.server_close(). Latency here is REAL time.
    """
    server = ThreadingHTTPServer((host, port), _ProviderHandler)
    server.daemon_threads = True
    server.provider = provider
    server.stop_event = threading.Event()
    server.connections = 0                      # TCP connections accepted: shows whether clients reuse connections
    orig_get = server.get_request
    count_lock = threading.Lock()

    def get_request():
        conn = orig_get()
        with count_lock:
            server.connections += 1
        return conn
    server.get_request = get_request
    orig_shutdown = server.shutdown

    def shutdown():
        server.stop_event.set()
        orig_shutdown()
    server.shutdown = shutdown
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


def standard_providers(*, latency_s=0.0, faults=None, seed=0):
    """The three course providers. faults: {provider_name: faults} for whichever you want to break."""
    faults = faults or {}
    return {
        "anthropic": FakeProvider("anthropic", "anthropic", ["claude-sim-large", "claude-sim-small"],
                                  api_key=PROVIDER_KEYS["anthropic"], latency_s=latency_s, faults=faults.get("anthropic"), seed=seed),
        "openai": FakeProvider("openai", "openai", ["gpt-sim-mini", "gpt-sim-large"],
                               api_key=PROVIDER_KEYS["openai"], latency_s=latency_s, faults=faults.get("openai"), seed=seed + 1),
        "ollama": FakeProvider("ollama", "ollama", ["llama-sim-8b"], latency_s=latency_s,
                               faults=faults.get("ollama"), seed=seed + 2),
    }


def now_ms():
    return time.perf_counter() * 1000
