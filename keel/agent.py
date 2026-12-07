"""Module 0x03 — the agent: a loop that lets the model call your tools until it can answer.

    question -> model -> "call get_order_status(AC-1001)" -> your code runs the tool -> result back to the model
             -> model -> final answer

The agent only talks to the Gateway (0x02): it never knows which provider answers.

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from keel.types import TOOL_USE, LLMRequest, Message, ToolSpec


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict          # JSON Schema, e.g. {"type": "object", "properties": {...}, "required": [...]}
    fn: Callable              # called as fn(**args), returns something printable

    def spec(self):
        return ToolSpec(self.name, self.description, self.parameters)


# =====================================================================================================
# TASK 1 — never trust the model's arguments
#
# validate_args(schema, args) -> list of error strings (empty list = valid)
#   - args is not a dict                                   -> ["arguments must be an object"]
#   - each name in schema["required"] missing from args    -> f"missing: {name}"
#   - schema.get("additionalProperties") is False and a key isn't in schema["properties"] -> f"unexpected: {key}"
#   - for each key that IS in properties, check its "type":
#       "string" -> str,  "integer" -> int (but NOT bool),  "number" -> int or float (not bool),  "boolean" -> bool
#     wrong type -> f"{key}: expected {type}"
#   - if the property has "enum" and the value isn't in it -> f"{key}: must be one of {enum}"
# =====================================================================================================
type_transform = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}
def validate_args(schema, args):  # TASK 0x03.1
    list_errors = []
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    
    for name in schema.get('required', []):
        if name not in args:
            list_errors.append(f"missing: {name}")

    if schema.get("additionalProperties") == False:
        keys = args.keys()
        for key in keys:
            if key not in schema["properties"]:
                list_errors.append(f"unexpected: {key}")

    for key in schema["properties"]:
        if key not in args:
            continue
        t = schema["properties"][key]["type"]
        the_type = type_transform.get(t)
        if the_type:
            if t in ("integer", "number") and isinstance(args[key], bool):
                list_errors.append(f"{key}: expected {t}")
            elif not isinstance(args[key], the_type):
                list_errors.append(f"{key}: expected {t}")
            elif "enum" in schema["properties"][key] and not args[key] in schema["properties"][key]["enum"]:
                list_errors.append(f"{key}: must be one of {schema['properties'][key]['enum']}")
        else:
            list_errors.append(f"{key}: expected {t}")            
    return list_errors


# =====================================================================================================
# TASK 2 — run one tool call, and never crash
#
# execute(tools, call) -> Message(role="tool", text=..., tool_call_id=call.id, name=call.name)
#   tools: {name: Tool}
#   - unknown tool              -> text f"error: unknown tool {call.name}"
#   - validate_args finds errors -> text "error: " + "; ".join(errors)        (the tool is NOT called)
#   - the tool raises           -> text f"error: {exception}"
#   - otherwise                 -> text str(tool.fn(**call.args))
#   An error goes BACK TO THE MODEL as text: it can fix its arguments or explain. Your server must not crash.
# =====================================================================================================

def execute(tools, call):  # TASK 0x03.2
    tool = tools.get(call.name)
    if tool is None:
        text =  f"error: unknown tool {call.name}"
        return Message(role="tool", text=text, tool_call_id=call.id, name=call.name)
    errors = validate_args(tool.parameters, call.args)
    if errors != []:
        text = "error: " + "; ".join(errors)
        return Message(role="tool", text=text, tool_call_id=call.id, name=call.name)
    try:
        text = str(tools[call.name].fn(**call.args))
        return Message(role="tool", text=text, tool_call_id=call.id, name=call.name)
    except Exception as e:
        text =  f"error: {e}"
        return Message(role="tool", text=text, tool_call_id=call.id, name=call.name)

# =====================================================================================================
# TASK 3 — the agent loop
#
# run_agent(gateway, model, messages, tools, system="", max_steps=5) -> (answer_text, messages)
#   messages: the conversation so far (a list of Message). Work on a COPY: don't change the caller's list.
#   repeat at most max_steps times:
#     resp = gateway.complete(LLMRequest(model, messages, system, [t.spec() for t in tools.values()]))
#     append Message("assistant", resp.text, resp.tool_calls)
#     if resp.stop_reason == TOOL_USE: append execute(tools, call) for EACH call, and loop again
#     else: return resp.text, messages
#   too many steps -> raise RuntimeError("agent: too many steps")   (a model stuck calling tools forever)
# =====================================================================================================

def run_agent(gateway, model, messages, tools, system="", max_steps=5):  # TASK 0x03.3
    mesgs = messages[:]
    for i in range(max_steps):
        resp = gateway.complete(LLMRequest(model, mesgs, system, [t.spec() for t in tools.values()]))
        mesgs.append(Message("assistant", resp.text, resp.tool_calls))
        if resp.stop_reason == TOOL_USE:
            for call in resp.tool_calls:
                call_exec = execute(tools, call)
                mesgs.append(call_exec)
        else:
                return (resp.text, mesgs)

    raise RuntimeError("agent: too many steps")
