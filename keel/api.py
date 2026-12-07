"""Module 0x05 — the API: put the gateway behind HTTP, with API keys and a rate limit.

    client --POST /v1/chat + "authorization: Bearer <key>"--> App.handle --> who is it? (KeyStore)
                                                                        --> too fast? (RateLimiter)
                                                                        --> Gateway.complete --> JSON answer

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading

from keel.types import LLMError, LLMRequest, Message


# =====================================================================================================
# TASK 1 — API keys: store a HASH, never the key
#
# hash_key(key) -> "sha256:" + the sha256 hex digest of the key
#   If your database leaks, hashes are useless to the attacker. The key itself is shown to the user ONCE.
#
# KeyStore(entries): entries = {"sha256:...": "alice", ...}  (hash -> user)
# user_for(presented_key) -> the user, or None
#   compare hashes with hmac.compare_digest (constant time: no timing attack), never with ==
# =====================================================================================================

def hash_key(key):
    return "sha256:" + hashlib.sha256(key.encode("utf-8")).hexdigest()


class KeyStore:
    def __init__(self, entries):
        self.entries = dict(entries)

    def user_for(self, presented_key): 
        if not presented_key:
            return None
        presented_hash = hash_key(presented_key)

        for stored_hash, user in self.entries.items():
            if hmac.compare_digest(stored_hash, presented_hash):
                return user
        return None
# =====================================================================================================
# TASK 2 — a rate limit per user (token bucket)
#
# RateLimiter(rate_per_s, burst, clock)
# allow(user) -> True or False
#   each user has a bucket that starts FULL with `burst` tokens and refills at `rate_per_s` tokens per second
#   (never more than `burst`). A request takes 1 token: enough -> take it, True; not enough -> False.
#   Time comes from clock.now() (seconds). Users don't share buckets. Use a threading.Lock: requests arrive in parallel.
# =====================================================================================================

class RateLimiter:
    def __init__(self, rate_per_s, burst, clock): 
        self.burst = burst
        self.buckets = {}
        self.rate_per_s = rate_per_s
        self.clock = clock
        self.lock = threading.Lock()


    def allow(self, user): 
        with self.lock:
            now = self.clock.now()

            if user not in self.buckets:
                self.buckets[user] = (self.burst, now)

            tokens, last_time = self.buckets[user]

            passed_time = now - last_time

            tokens = min(self.burst, tokens + passed_time * self.rate_per_s)
            Allowed = tokens >= 1
            if Allowed:
                tokens -= 1
            self.buckets[user] = (tokens , now)
            return Allowed



# =====================================================================================================
# TASK 3 — the HTTP handler
#
# App(keys, limiter, gateway, model).handle(method, path, headers, body_bytes) -> (status, headers, body_bytes)
#   headers arrive with any case: lower-case them first.  Every response is JSON: {"content-type": "application/json"}.
#   GET  /healthz              -> 200 {"status": "ok"}                    (no key needed: the load balancer calls it)
#   POST /v1/chat              body {"message": "..."}:
#       no / unknown key (header "authorization: Bearer <key>")  -> 401 {"error": "invalid API key"}
#       limiter.allow(user) is False                             -> 429 {"error": "rate limited"}
#       body isn't JSON, or "message" isn't a non-empty string   -> 400 {"error": "..."}
#       gateway raises an LLMError                               -> 502 {"error": "model call failed"}
#       ok -> 200 {"answer": resp.text, "model": resp.model, "provider": resp.provider}
#            (the request: LLMRequest(self.model, [Message("user", message)]))
#   any other path -> 404 {"error": "not found"}; a known path with another method -> 405 {"error": "method not allowed"}
# =====================================================================================================

class App:
    def __init__(self, keys, limiter, gateway, model):
        self.keys, self.limiter, self.gateway, self.model = keys, limiter, gateway, model
        self._server = None

    def handle(self, method, path, headers, body):  # TASK 0x05.3
        headers = {key.lower(): value for key, value in headers.items()}

        def respond(status, data):
            response_headers = {"content-type": "application/json"}
            response_body = json.dumps(data).encode("utf-8")
            return status, response_headers, response_body
        
        method = method.upper()

        if method == "GET" and path == "/healthz":
            return respond(200, {"status": "ok"})

        if path != "/v1/chat":
            return respond(404, {"error": "not found"})

        if method != "POST":
            return respond(405, {"error": "method not allowed"})
        authorization =  headers.get("authorization", "")
        parts = authorization.split()

        if len(parts) != 2 or parts[0].lower() != "bearer":
            return respond(401, {"error": "invalid API key"})
        user = self.keys.user_for(parts[1])
        if user is None:
            return respond(401, {"error": "invalid API key"})

        if not self.limiter.allow(user):
            return respond(429, {"error": "rate limited"})

        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return respond(400, {"error": "invalid JSON"})

        if not isinstance(payload, dict):
            return respond(400, {"error": "body must be json object"})

        message = payload.get("message")

        if not isinstance(message, str) or not message.strip():
            return respond(400, {"error": "message must be non-empty string"})

        request = LLMRequest(self.model, [Message("user", message)])
        try:
            resp = self.gateway.complete(request)
        except LLMError:
            return respond(502, {"error":"model call failed"})

        return respond(200, {
            "answer": resp.text,
            "model": resp.model,
            "provider": resp.provider
        })
    
    def serve(self, host="127.0.0.1", port=0):
        """Run handle() behind a real HTTP server in a background thread. Returns the base URL."""
        self._server = serve(self.handle, host, port)
        return f"http://{host}:{self._server.server_address[1]}"

    def shutdown(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def serve(handle, host="127.0.0.1", port=0):
    """Given: a tiny threaded HTTP server that calls handle(method, path, headers, body) for every request."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _serve(self):
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else b""
            status, h, out = handle(self.command, self.path.split("?", 1)[0], dict(self.headers.items()), body)
            self.send_response(status)
            for k, v in h.items():
                self.send_header(k, v)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        do_GET = do_POST = do_PUT = do_DELETE = _serve

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
