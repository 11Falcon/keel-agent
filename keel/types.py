"""The shapes every layer speaks. GIVEN: read it, don't change it.

Your agent, your API and your settings page only ever see THESE types. Only keel/adapters.py knows what
Anthropic, OpenAI or Ollama put on the wire. That's what lets a user switch model without touching the agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Why the model stopped, in OUR words (each provider has its own).
END_TURN = "end_turn"      # finished its answer
TOOL_USE = "tool_use"      # wants tools called before it can answer
MAX_TOKENS = "max_tokens"  # cut off: the answer is INCOMPLETE


@dataclass(frozen=True)
class ToolCall:
    id: str        # the tool's answer points back to this id
    name: str
    args: dict     # always a parsed dict, never a JSON string


@dataclass
class Message:
    role: str                                  # "user" | "assistant" | "tool"
    text: str = ""                             # what was said (for "tool": the tool's result)
    tool_calls: list[ToolCall] = field(default_factory=list)   # assistant only
    tool_call_id: str = ""                     # tool only: which call this answers
    name: str = ""                             # tool only: the tool's name


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict           # JSON Schema of the arguments


@dataclass
class LLMRequest:
    model: str
    messages: list[Message]
    system: str = ""
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int = 256


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str           # END_TURN | TOOL_USE | MAX_TOKENS
    input_tokens: int
    output_tokens: int
    model: str
    provider: str = ""


class LLMError(Exception):
    retryable = False          # may the SAME call succeed if we wait and retry?


class RateLimited(LLMError):   # 429
    retryable = True


class Overloaded(LLMError):    # 5xx, 529, or the server can't be reached
    retryable = True


class Timeout(LLMError):       # no answer in time
    retryable = True


class AuthError(LLMError):     # 401 / 403: wrong key
    pass


class ModelNotFound(LLMError): # 404: no such model there
    pass


class InvalidRequest(LLMError):  # any other 4xx: the request itself is wrong
    pass
