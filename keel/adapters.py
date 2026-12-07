"""Module 0x01 — adapters: translate OUR types <-> each provider's JSON.

Each adapter has the same 4 methods, so the rest of the code never cares which provider it talks to:

    path                          the URL path to POST to
    headers(api_key) -> dict      how this provider wants the key
    to_wire(req)     -> dict      LLMRequest  -> the JSON body
    from_wire(body)  -> LLMResponse   the JSON answer -> our LLMResponse

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import json

from keel.types import (END_TURN, MAX_TOKENS, TOOL_USE, AuthError, InvalidRequest, LLMResponse, ModelNotFound,
                        Overloaded, RateLimited, ToolCall)


# =====================================================================================================
# TASK 1 — OpenAI  (POST /v1/chat/completions)
#
# to_wire(req) must return:
#   {"model": req.model, "max_tokens": req.max_tokens, "messages": [...], "tools": [...] (only if req.tools)}
#   messages:
#     - req.system (if not empty) becomes the FIRST message: {"role": "system", "content": req.system}
#     - user:      {"role": "user", "content": text}
#     - assistant: {"role": "assistant", "content": text}  and, if it has tool calls, also
#                  "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}]
#     - tool:      {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.text}
#   tools: [{"type": "function", "function": {"name", "description", "parameters"}}]
#
# from_wire(body): the answer is in body["choices"][0]
#   text        = message["content"] or ""          (it is None when the model only calls tools)
#   tool_calls  = arguments arrive as a JSON STRING -> json.loads them
#   stop_reason = finish_reason: "stop" -> END_TURN, "tool_calls" -> TOOL_USE, "length" -> MAX_TOKENS
#   tokens      = body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]
#   model       = body["model"], provider = "openai"
# =====================================================================================================

class OpenAIAdapter:
    path = "/v1/chat/completions"

    def headers(self, api_key):
        return {"authorization": f"Bearer {api_key}", "content-type": "application/json"}

    def to_wire(self, req):  # TASK 0x01.1
        """
        must return:
            {"model": req.model, "max_tokens": req.max_tokens, "messages": [...], "tools": [...] (only if req.tools)}
            messages:
                - req.system (if not empty) becomes the FIRST message: {"role": "system", "content": req.system}
                - user:      {"role": "user", "content": text}
                - assistant: {"role": "assistant", "content": text}  and, if it has tool calls, also
                            "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}]
                - tool:      {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.text}
            tools: [{"type": "function", "function": {"name", "description", "parameters"}}]
        """
        messages = []
        tools = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        for m in req.messages:
            if m.role == "user":
                messages.append({"role": "user", "content": m.text})
            elif m.role == "assistant":
                new_m = {"role": "assistant", "content": m.text}
                if m.tool_calls:
                    new_m["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}} for c in m.tool_calls]
                messages.append(new_m)
            elif m.role == "tool":
                messages.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.text})

        for t in req.tools:
            tools.append({"type": "function",
                          "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters
                          }})

        body =  {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": messages,
        }
        if tools:
            body["tools"] = tools
        return body

    def from_wire(self, body):  # TASK 0x01.1
        """
        from_wire(body): the answer is in body["choices"][0]
        text        = message["content"] or ""          (it is None when the model only calls tools)
        tool_calls  = arguments arrive as a JSON STRING -> json.loads them
        stop_reason = finish_reason: "stop" -> END_TURN, "tool_calls" -> TOOL_USE, "length" -> MAX_TOKENS
        tokens      = body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]
        model       = body["model"], provider = "openai"
        """

        message = body["choices"][0]
        tool_calls = []

        finish_reason = message['finish_reason']
        if finish_reason == "stop":
            stop_reason = END_TURN
        elif finish_reason == "tool_calls":
            stop_reason = TOOL_USE
        elif finish_reason == "length":
            stop_reason = MAX_TOKENS
        else:
            raise ValueError(f"Unknown finish_reason {finish_reason}")
        if "content" in message["message"]:
            text = message["message"]["content"]
        else:
            text = None

        for call in message["message"].get("tool_calls") or []:
            tool_calls.append(ToolCall(call["id"], call["function"]["name"], args= json.loads(call["function"]["arguments"])))
        if text:
            return LLMResponse(text=text, tool_calls = tool_calls, stop_reason=stop_reason, input_tokens=body["usage"]["prompt_tokens"], output_tokens=body["usage"]["completion_tokens"], model=body["model"], provider="openai" )
        else:
            return LLMResponse(text="", tool_calls=tool_calls, stop_reason=stop_reason, input_tokens=body["usage"]["prompt_tokens"], output_tokens=body["usage"]["completion_tokens"], model=body["model"], provider="openai")
        

# =====================================================================================================
# TASK 2 — Anthropic  (POST /v1/messages)
#
# to_wire(req) must return:
#   {"model", "max_tokens", "messages": [...], "system": req.system (only if not empty), "tools": [...] (only if req.tools)}
#   Anthropic messages hold a LIST of content blocks:
#     - user:      {"role": "user", "content": [{"type": "text", "text": text}]}
#     - assistant: {"role": "assistant", "content": [{"type": "text", "text": text} (only if text),
#                                                    {"type": "tool_use", "id", "name", "input": args} for each call]}
#     - tool:      a USER message: {"role": "user", "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id,
#                                                                "content": m.text}]}
#   RULE: two messages in a row with the same role are NOT allowed -> merge them (append the blocks
#         to the previous message). That happens with 2 tool results, or a tool result then a user message.
#   tools: [{"name", "description", "input_schema": parameters}]
#
# from_wire(body):
#   text        = all blocks with type "text" joined with ""
#   tool_calls  = blocks with type "tool_use": ToolCall(block["id"], block["name"], block["input"])  (already a dict)
#   stop_reason = body["stop_reason"]: "end_turn" -> END_TURN, "tool_use" -> TOOL_USE, "max_tokens" -> MAX_TOKENS
#   tokens      = body["usage"]["input_tokens"], body["usage"]["output_tokens"];  provider = "anthropic"
# =====================================================================================================

class AnthropicAdapter:
    path = "/v1/messages"

    def headers(self, api_key):
        return {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}

    def to_wire(self, req):  # TASK 0x01.2
        """
        to_wire(req) must return:
          {"model", "max_tokens", "messages": [...], "system": req.system (only if not empty), "tools": [...] (only if req.tools)}
          Anthropic messages hold a LIST of content blocks:
            - user:      {"role": "user", "content": [{"type": "text", "text": text}]}
            - assistant: {"role": "assistant", "content": [{"type": "text", "text": text} (only if text),
                                                           {"type": "tool_use", "id", "name", "input": args} for each call]}
            - tool:      a USER message: {"role": "user", "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id,
                                                                       "content": m.text}]}
          RULE: two messages in a row with the same role are NOT allowed -> merge them (append the blocks
                to the previous message). That happens with 2 tool results, or a tool result then a user message.
          tools: [{"name", "description", "input_schema": parameters}]
#
        """
        messages = []
        tools = []
        previous_role = None
        for m in req.messages:
            if m.role == "user":
                if previous_role == "user":
                    messages[-1]["content"].append({"type": "text", "text": m.text})
                else:
                    messages.append({"role": "user", "content": [{"type": "text", "text": m.text}]})
                previous_role = "user"
            elif m.role == "assistant":
                if previous_role == "assistant":
                    previous = messages[-1]
                    if m.text:
                        previous["content"].append({
                            "type": "text",
                            "text": m.text})
                    for c in m.tool_calls:
                        previous["content"].append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
                else:
                    if m.text:
                        messages.append({"role": "assistant", "content": [{"type": "text", "text": m.text}]})
                    else:
                        messages.append({"role": "assistant", "content": []})
                    for c in m.tool_calls:
                        messages[-1]["content"].append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
                previous_role = "assistant"
            elif m.role == "tool":
                if previous_role == "user":
                    messages[-1]["content"].append({"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.text})
                else:
                    messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.text}]})
                previous_role = "user"

        for tool in req.tools:
            tools.append({"name": tool.name,
                          "description": tool.description,
                          "input_schema": tool.parameters})
            
        body = {"model": req.model,
                "max_tokens": req.max_tokens,
                "messages": messages
        }
        if req.system:
            body["system"] = req.system
        if tools:
            body["tools"] = tools
        return body

    def from_wire(self, body):  # TASK 0x01.2
        """
        from_wire(body):
          text        = all blocks with type "text" joined with ""
          tool_calls  = blocks with type "tool_use": ToolCall(block["id"], block["name"], block["input"])  (already a dict)
          stop_reason = body["stop_reason"]: "end_turn" -> END_TURN, "tool_use" -> TOOL_USE, "max_tokens" -> MAX_TOKENS
          tokens      = body["usage"]["input_tokens"], body["usage"]["output_tokens"];  provider = "anthropic"
        """

        text = ""
        tool_calls = []

        for block in body["content"]:
            if block["type"] == "text":
                text += block["text"]
            elif block["type"] == "tool_use":
                tool_calls.append(ToolCall(id=block["id"], name=block["name"], args=block['input']))
        stop = body["stop_reason"]
        if stop == "end_turn":
            stop_reason = END_TURN
        elif stop == "tool_use":
            stop_reason = TOOL_USE
        elif stop == "max_tokens":
            stop_reason = MAX_TOKENS
        else:
            raise ValueError(f"Unknown finish_reason {stop}")
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason= stop_reason,
            input_tokens= body["usage"]["input_tokens"],
            output_tokens=body['usage']["output_tokens"],
            model=body["model"],
            provider= "anthropic"
        )
        
    

# =====================================================================================================
# TASK 3 — Ollama: your local model, e.g. Qwen3  (POST /api/chat)
#
# to_wire(req) must return:
#   {"model", "messages": [...], "stream": False, "options": {"num_predict": req.max_tokens}, "tools": [...] (only if req.tools)}
#     - "stream": False is REQUIRED (Ollama streams by default)
#     - max_tokens goes in options.num_predict
#     - messages: like OpenAI (system first, user, assistant), EXCEPT
#         assistant tool calls: [{"function": {"name": c.name, "arguments": c.args}}]   <- a dict, no id
#         tool results:         {"role": "tool", "content": m.text, "tool_name": m.name}
#     - tools: same format as OpenAI
#
# from_wire(body):
#   text = body["message"]["content"];  tool calls in body["message"].get("tool_calls") (arguments already a dict)
#   Ollama gives NO ids: invent one per call, f"call_{i}_{name}" (i = position)
#   stop_reason: TOOL_USE if there are tool calls, else done_reason "length" -> MAX_TOKENS, anything else -> END_TURN
#   tokens = body.get("prompt_eval_count", 0), body.get("eval_count", 0);  provider = "ollama"
# =====================================================================================================

class OllamaAdapter:
    path = "/api/chat"

    def headers(self, api_key):
        return {"content-type": "application/json"}

    def to_wire(self, req):  # TASK 0x01.3
        """
        to_wire(req) must return:
            {"model", "messages": [...], "stream": False, "options": {"num_predict": req.max_tokens}, "tools": [...] (only if req.tools)}
                - "stream": False is REQUIRED (Ollama streams by default)
                - max_tokens goes in options.num_predict
                - messages: like OpenAI (system first, user, assistant), EXCEPT
                    assistant tool calls: [{"function": {"name": c.name, "arguments": c.args}}]   <- a dict, no id
                    tool results:         {"role": "tool", "content": m.text, "tool_name": m.name}
                "
                    messages:
                                    - req.system (if not empty) becomes the FIRST message: {"role": "system", "content": req.system} done
                                    - user:      {"role": "user", "content": text}
                                    - assistant: {"role": "assistant", "content": text}  and, if it has tool calls, also
                                                "tool_calls": [{"function": {"name": c.name, "arguments": c.args}}]
                                    - tool:      {"role": "tool", "content": m.text, "tool_name": m.name}
                    tools: [{"type": "function", "function": {"name", "description", "parameters"}}]
                "
                - tools: same format as OpenAI
        """
        messages = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        for m in req.messages:
            if m.role == "user":
                messages.append({"role": "user", "content": m.text})
            elif m.role == "assistant":
                ms = {"role": "assistant", "content": m.text}
                if m.tool_calls:
                    calls = []
                    for c in m.tool_calls:
                        calls.append({"function": {"name": c.name, "arguments": c.args}})
                    ms["tool_calls"] = calls
                messages.append(ms)
            elif m.role == "tool":
                messages.append({"role": "tool", "content": m.text, "tool_name": m.name})

        tools = []
        for tool in req.tools:
            tools.append({"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters}})
        body = {
            "model": req.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": req.max_tokens},
        }
        if tools :
            body["tools"] = tools
        return body

    def from_wire(self, body):  # TASK 0x01.3
        """
        from_wire(body):
          text = body["message"]["content"];  tool calls in body["message"].get("tool_calls") (arguments already a dict)
          Ollama gives NO ids: invent one per call, f"call_{i}_{name}" (i = position)
          stop_reason: TOOL_USE if there are tool calls, else done_reason "length" -> MAX_TOKENS, anything else -> END_TURN
          tokens = body.get("prompt_eval_count", 0), body.get("eval_count", 0);  provider = "ollama"
        """
        text = body["message"].get("content") or ""
        tool_calls = body["message"].get("tool_calls")
        calls = []
        if tool_calls:
            stop_reason = TOOL_USE
            for i, call in enumerate(tool_calls):
                calls.append(ToolCall(id=f"call_{i}_{call['function']['name']}", name=call['function']['name'], args=call['function']["arguments"]))
        elif body.get("done_reason") == "length":
            stop_reason = MAX_TOKENS
        else:
            stop_reason = END_TURN

        return LLMResponse(text=text, tool_calls=calls,stop_reason=stop_reason, input_tokens=body.get("prompt_eval_count", 0), output_tokens=body.get("eval_count", 0),model=body["model"], provider="ollama")


ADAPTERS = {"openai": OpenAIAdapter, "anthropic": AnthropicAdapter, "ollama": OllamaAdapter}


# =====================================================================================================
# TASK 4 — one error function for every provider
#
# error_for(status) -> an LLMError instance (keel/types.py), message f"HTTP {status}":
#   401, 403 -> AuthError       404 -> ModelNotFound       429 -> RateLimited
#   500 and above (529 included) -> Overloaded              any other status -> InvalidRequest
# =====================================================================================================

def error_for(status):  # TASK 0x01.4
    # YOUR CODE HERE  (task 0x01.4)
    if status in {401, 403}:
        return AuthError(f"HTTP {status}")
    elif status == 404:
        return ModelNotFound(f"HTTP {status}")
    elif status == 429:
        return RateLimited(f"HTTP {status}")
    elif 500 <= status <= 529:
        return Overloaded(f"HTTP {status}")
    else:
        return InvalidRequest(f'HTTP {status}')