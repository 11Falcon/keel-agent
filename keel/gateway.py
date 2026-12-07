"""Module 0x02 — the gateway: ONE function your agent calls, whatever model is behind it.

    agent --LLMRequest--> Gateway.complete --> adapter.to_wire --> transport.send --> provider
          <--LLMResponse--                <-- adapter.from_wire / error_for <--

transport.send(provider_name, path, payload, headers, timeout_s) -> (status, headers, body_bytes)
  raises TimeoutError (no answer in time) or ConnectionError (can't connect).
  In the checks it's llm_kit.InProcessTransport (simulated) or llm_kit.HttpTransport (real HTTP).

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from keel.adapters import error_for
from keel.types import LLMError, ModelNotFound, Overloaded, Timeout


@dataclass
class Provider:
    """One place we can send requests: its name (for the transport), adapter, and key (None for Ollama)."""
    name: str
    adapter: object
    api_key: str | None = None


# =====================================================================================================
# TASK 1 — one call, no retry
#
# call_once(transport, provider, model, req, timeout_s=30) -> LLMResponse
#   1. body = provider.adapter.to_wire(req), but with "model" set to `model` (req.model is an alias like "smart")
#   2. status, headers, raw = transport.send(provider.name, provider.adapter.path, body,
#                                            provider.adapter.headers(provider.api_key), timeout_s)
#      TimeoutError    -> raise Timeout(...)
#      ConnectionError -> raise Overloaded(...)          (the server is down: same handling as overloaded)
#   3. status != 200 -> raise error_for(status)
#   4. return provider.adapter.from_wire(json.loads(raw))
# =====================================================================================================
def call_once(transport, provider, model, req, timeout_s=30.0):  # TASK 0x02.1
    body = provider.adapter.to_wire(req)
    body["model"] = model
    try:
        status, headers, raw = transport.send(provider.name, provider.adapter.path, body, provider.adapter.headers(provider.api_key), timeout_s)
    except TimeoutError as e:
        raise Timeout(f"Request timed out: {e}") from e
    except ConnectionError as e:
        raise Overloaded(f"Connection failed: {e}") from e

    if status != 200:
        raise error_for(status)
    return provider.adapter.from_wire(json.loads(raw))



# =====================================================================================================
# TASK 2 — retry what is worth retrying
#
# with_retries(fn, clock, max_attempts=3, base_delay_s=0.5) -> fn()'s result
#   call fn(). If it raises an LLMError with .retryable True and attempts are left:
#   clock.sleep(base_delay_s * 2 ** (attempt - 1))   (0.5, 1.0, 2.0 ... : exponential backoff), then call again.
#   Not retryable (AuthError, ModelNotFound...) -> re-raise at once: waiting won't fix a wrong key.
#   Out of attempts -> re-raise the last error.  Don't sleep after the last attempt.
# =====================================================================================================

def with_retries(fn, clock, max_attempts=3, base_delay_s=0.5):  # TASK 0x02.2
    attempt = 1
    while attempt <= max_attempts:
        try:
            return fn()
        except LLMError  as e:
            if e.retryable and attempt != max_attempts:
                clock.sleep(base_delay_s * 2 ** (attempt - 1))
                attempt += 1
            else:
                raise 



# =====================================================================================================
# TASK 3 — routes and fallback
#
# Gateway(providers, routes, transport, clock, max_attempts=3)
#   providers: {"openai": Provider(...), ...}
#   routes:    {"smart": [("anthropic", "claude-sim-large"), ("openai", "gpt-sim-large")], ...}
#              an alias -> a list of (provider_name, model) to try IN ORDER
#
# complete(req) -> LLMResponse
#   - req.model not in routes -> raise ModelNotFound
#   - for each (provider_name, model) of the route:
#       try with_retries(lambda: call_once(...), clock, max_attempts)
#       success -> set resp.provider = provider_name and return it
#       LLMError -> remember it and try the NEXT target (this is "fallback")
#   - every target failed -> raise the last error
# =====================================================================================================

class Gateway:
    def __init__(self, providers, routes, transport, clock, max_attempts=3):
        self.providers, self.routes = providers, routes
        self.transport, self.clock, self.max_attempts = transport, clock, max_attempts

    def complete(self, req):  # TASK 0x02.3
        remember_error = []
        if req.model not in self.routes:
            raise ModelNotFound(f"Unknown model alias: {req.model}")
        for (provider_name, model) in self.routes[req.model]:
            try :
                resp = with_retries(
                    lambda: call_once(self.transport, self.providers[provider_name], model, req),
                        self.clock,
                        self.max_attempts)
                resp.provider = provider_name
                return resp
            except LLMError as e:
                print(f"Provider {provider_name} failed: {e}")
                remember_error.append(e)
        raise remember_error[-1]



# =====================================================================================================
# TASK 4 — what did it cost?
#
# cost_usd(resp, prices) -> float
#   prices: {"model-name": {"input": usd_per_million_tokens, "output": usd_per_million_tokens}}
#   = input_tokens * input / 1e6 + output_tokens * output / 1e6
#   a model missing from prices (a local Ollama model) costs 0.0
# =====================================================================================================

def cost_usd(resp, prices):  # TASK 0x02.4
    if  prices.get(resp.model, "") == "":
        return 0.0 
    price = resp.input_tokens * prices[resp.model]["input"] / 1e6 + resp.output_tokens * prices[resp.model]['output']/1e6
    return price
