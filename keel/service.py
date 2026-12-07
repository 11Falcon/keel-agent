"""Module 0x09 — the final service: everything you built, wired into one deployable app.

    browser (keel/settings.html) --> Service.handle --> API key (0x05) --> rate limit (0x05)
        PUT  /api/settings  --> UserModels.save (0x07)                       the user picks their model
        POST /api/chat      --> Assistant.ask:  RAG (0x04) + agent with tools (0x03) on THE USER'S model (0x07)
        GET  /metrics       --> Metrics (0x06)          and one log line per request (0x06)

Run it for real:  python -m keel      (see keel/__main__.py for the environment variables)

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import platform_kit as P
from keel.agent import Tool, run_agent
from keel.byom import SettingsError, split_thinking
from keel.observability import log_line
from keel.rag import SYSTEM, build_context
from keel.types import LLMError, Message

PAGE = (Path(__file__).parent / "settings.html").read_bytes()
ROUTES = {"/": {"GET"}, "/healthz": {"GET"}, "/metrics": {"GET"}, "/api/settings": {"GET", "PUT"},
          "/api/chat": {"POST"}}


def order_tool(backends, tenant):
    """Given: the agent's tool, bound to ONE customer: it can only ever read that customer's orders."""
    return Tool("get_order_status", P.TOOL_DESCRIPTIONS["get_order_status"], P.TOOL_SCHEMAS["get_order_status"],
                lambda order_id: backends.order_status(tenant, order_id))


# =====================================================================================================
# TASK 1 — the assistant: RAG + tools, on the model the user chose
#
# Assistant(models, index, backends, tenants)       tenants: {user: tenant}, e.g. {"alice": "acme"}
# ask(user, question) -> {"answer", "sources", "provider", "model"}
#   1. gateway, alias = models.gateway_for(user)                  (LookupError if no model chosen: let it propagate)
#   2. tenant = tenants[user];  docs = index.search(question, tenant);  context = build_context(docs, 1500)
#   3. tools = {"get_order_status": order_tool(backends, tenant)}
#   4. text, _ = run_agent(gateway, alias, [Message("user", f"{context}\n\nQuestion: {question}")], tools, system=SYSTEM)
#   5. answer = split_thinking(text)[0]
#      sources = the [doc:ID] ids in the answer that are in docs (like rag.answer)
#      provider, model = the user's choice (models.view(user))
# =====================================================================================================

class Assistant:
    def __init__(self, models, index, backends, tenants):
        self.models, self.index, self.backends, self.tenants = models, index, backends, dict(tenants)

    def ask(self, user, question): 
        gateway, alias = self.models.gateway_for(user)
        tenant = self.tenants[user]
        docs = self.index.search(question, tenant)
        context = build_context(docs, 1500)
        tools = {"get_order_status": order_tool(self.backends, tenant)}
        text, _ = run_agent(gateway, alias, [Message("user", f"{context}\n\nQuestion: {question}")], tools, system=SYSTEM)
        answer = split_thinking(text)[0]
        given = [d.id for d in docs]
        sources = [i for i in re.findall(r"\[doc:([^\]]+)\]", answer) if i in given]
        choice = self.models.view(user)
        provider, model = choice["provider"], choice["model"]
        return {"answer": answer,
                "sources": sources,
                "provider": provider,
                "model": model}



# =====================================================================================================
# TASK 2 — the HTTP service
#
# Service(assistant, models, keys, limiter, metrics, log=print).handle(method, path, headers, body) -> (status, headers, body)
#   GET  /            -> 200, content-type "text/html; charset=utf-8", PAGE              (no key needed)
#   GET  /healthz     -> 200 {"status": "ok"}                                            (no key needed)
#   GET  /metrics     -> 200, content-type "text/plain", metrics.render()                (no key needed)
#   every /api/ path needs "authorization: Bearer <api key>" -> keys.user_for(...); missing/unknown -> 401
#   GET  /api/settings  -> 200 models.view(user), or 404 {"error": "no model chosen yet"}
#   PUT  /api/settings  -> 200 models.save(user, body) | 400 {"errors": SettingsError.errors} | bad JSON -> 400
#   POST /api/chat      body {"message": "..."}:  limiter.allow(user) False -> 429
#                       message not a non-empty string -> 400;  no model chosen (LookupError) -> 409
#                       LLMError or RuntimeError (agent stuck) -> 502 {"error": "model call failed"}
#                       ok -> 200 assistant.ask(user, message);  also metrics.observe("chat_latency_seconds", seconds)
#   unknown path -> 404, known path + other method -> 405.  JSON responses: content-type "application/json".
#   For EVERY request: metrics.inc("requests_total", path=path, status=str(status))
#                      and log(log_line("request", method=..., path=..., status=..., user=<user or None>))
#   (path labels only for KNOWN paths: use path="other" for a 404, or a scanner creates infinite metric series)
# =====================================================================================================

class Service:
    def __init__(self, assistant, models, keys, limiter, metrics, log=print):
        self.assistant, self.models, self.keys = assistant, models, keys
        self.limiter, self.metrics, self.log = limiter, metrics, log
        self._server = None

    def handle(self, method, path, headers, body):  # TASK 0x09.2
        status, resp_headers, resp_body, user = self._route(method.upper(), path, headers, body)
        label = path if path in ROUTES else "other"
        self.metrics.inc("requests_total", path=label, status=str(status))
        self.log(log_line("request", method=method, path=label, status=status, user=user))
        return status, resp_headers, resp_body

    def _route(self, method, path, headers, body):
        def respond(status, data, user=None):
            return status, {"content-type": "application/json"}, json.dumps(data).encode("utf-8"), user

        if path not in ROUTES:
            return respond(404, {'error': 'not found'})
        if method not in ROUTES[path]:
            return respond(405, {"error": "method not allowed"})

        if path == "/":
            return 200, {"content-type": "text/html; charset=utf-8"}, PAGE, None
        if path == "/healthz":
            return respond(200, {"status": 'ok'})
        if path == "/metrics":
            return 200, {"content-type": "text/plain"}, self.metrics.render().encode("utf-8"), None

        # evething left is /api/...: who is asking?:

        headers = {k.lower(): v for k, v in headers.items()}
        parts = headers.get("authorization", "").split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return respond(401, {"error": "invalid API key"})
        user = self.keys.user_for(parts[1])
        if user is None:
            return respond(401, {"error": "invalid API key"})

        # settings:
        if path == "/api/settings":
            if method == "GET":
                view = self.models.view(user)
                if view is None:
                    return respond(404, {"error": "no model chosen yet"}, user)
                return respond(200, view, user)
            try:
                settings = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                return respond(400, {"error": "invalid JSON"}, user)

            if not isinstance(settings, dict):
                return respond(400, {"error": "body must be a JSON object"}, user)
            try:
                return respond(200, self.models.save(user, settings), user)
            except SettingsError as e:
                return respond(400, {"errors": e.errors}, user)

        # chat
        if not self.limiter.allow(user):
            return respond(429, {"error": "rate limited"}, user)
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return respond(400, {"error": "invalid JSON"}, user)
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, str) or not message.strip():
            return respond(400, {"error": "message must be a non-empty string"}, user)
        start = time.perf_counter()
        try:
            out = self.assistant.ask(user, message)
        except LookupError:
            return respond(409, {"error": "choose a model in the settings first"}, user)
        except (LLMError, RuntimeError):
            return respond(502, {"error": "model call failed"}, user)
        self.metrics.observe("chat_latency_seconds", time.perf_counter() - start)
        return respond(200, out, user)    

    def serve(self, host="127.0.0.1", port=0):
        from keel.api import serve
        self._server = serve(self.handle, host, port)
        return f"http://{host}:{self._server.server_address[1]}"

    def shutdown(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
