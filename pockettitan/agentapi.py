"""What coding agents and chat apps need from the server, beyond plain chat: tool calls (OpenAI and Anthropic forms),
the Anthropic Messages API (Claude Code and other Anthropic clients), and prompts that stay the same from one agent turn
to the next, so the engine reuses what it already read.

Tool calls, two spellings, read from what the model writes:
    json  <tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>        (Qwen3, Qwen3-Next)
    xml   <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>   (Qwen3.8, Qwen4)
Ideas taken from Strata's server (serve/frontend.py): stable tool order, late system messages as user turns, the Claude
Code billing stamp pinned, Anthropic events built from the same turn as the OpenAI ones.
"""
from __future__ import annotations

import collections
import json
import re
import threading
import time
import uuid

OPEN, CLOSE = "<tool_call>", "</tool_call>"
OMITTED = "[image omitted: this server reads text only]"
# Where a call starts, and the tag that ends it. <tool_call> is a special token in some tokenizers (Qwen4) and is then
# dropped from the decoded text: the bare <function=...> block is a call too.
OPENERS = {OPEN: CLOSE, "<function=": "</function>"}
LONGEST = max(map(len, OPENERS))


class RequestError(ValueError):
    """A request this module cannot accept (the server answers 400)."""


# ------------------------------------------------------------------------------------------------ tool output ----
def tool_format(template):
    """'xml' or 'json': the spelling the chat template tells the model to use."""
    t = template if isinstance(template, str) else ""
    return "xml" if "<function=" in t and "<parameter=" in t else "json"


def _typed(value, schema):
    """An XML parameter's text as the type its JSON schema declares (strings stay strings)."""
    kind = (schema or {}).get("type")
    if kind == "string" or (isinstance(kind, list) and "string" in kind and len(kind) == 1):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_call(body, schemas=None):
    """The text between <tool_call> and </tool_call> -> dict(name, arguments: dict), or None if it is not a call."""
    b = body.strip()
    if b.startswith("<function="):
        m = re.match(r"<function=([^>\n]+)>", b)
        if not m:
            return None
        name = m.group(1).strip()
        props = ((schemas or {}).get(name) or {}).get("properties") or {}
        args = {}
        for k, v in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", b, re.S):
            args[k.strip()] = _typed(v, props.get(k.strip()))
        return dict(name=name, arguments=args)
    try:
        obj, _ = json.JSONDecoder().raw_decode(b)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    return dict(name=obj["name"], arguments=args if isinstance(args, dict) else {})


class ToolStream:
    """Generated text pieces -> ("text", str) and ("call", dict(id, name, arguments: JSON string)) as they arrive.
    Text that may be the start of <tool_call> is held back until it is known. A call the answer ended inside, or one
    that does not parse, comes back as text: nothing the model wrote is lost."""

    def __init__(self, schemas=None, prefix=""):
        self.schemas, self.buf, self.inside, self.calls = schemas or {}, prefix, False, 0  # inside: the closing tag
        self.after_call = False  # the newlines (and a stray closing tag) after a call belong to it, even in later pieces
        self.emitted = False  # any text given out yet (blank text before a first call is held, then dropped)

    @staticmethod
    def _end(buf, closer):
        """(index, closing tag) of the end of the call that buf starts with, or (-1, None). A </function> counts only
        when every <parameter= before it is closed (a parameter may itself contain "</function>"); a <tool_call> whose
        body is a <function=> block may also end at that block's end (its own closing tag can be dropped by decode)."""
        tags = (closer,) if closer == "</function>" or not buf[len(OPEN):].lstrip().startswith("<function=")             else (closer, "</function>")
        best = (-1, None)
        for tag in tags:
            j = buf.find(tag)
            while j >= 0 and tag == "</function>" and buf.count("<parameter=", 0, j) != buf.count("</parameter>", 0, j):
                j = buf.find(tag, j + 1)
            if j >= 0 and (best[0] < 0 or j < best[0]):
                best = (j, tag)
        return best

    def _skip_after_call(self):
        """False while what follows a call is still unknown (newlines, or perhaps a stray closing tag)."""
        while self.after_call:
            self.buf = self.buf.lstrip("\n")
            if not self.buf or (CLOSE.startswith(self.buf) and self.buf != CLOSE):
                return False
            if self.buf.startswith(CLOSE):
                self.buf = self.buf[len(CLOSE):]
                continue
            self.after_call = False
        return True

    def feed(self, s):
        self.buf += s
        out = []
        while True:
            if not self._skip_after_call():
                return out
            if not self.inside:
                hits = [(self.buf.find(o), o) for o in OPENERS]
                hits = [h for h in hits if h[0] >= 0]
                if not hits:
                    keep = next((k for k in range(min(LONGEST - 1, len(self.buf)), 0, -1)
                                 if any(o.startswith(self.buf[-k:]) for o in OPENERS)), 0)
                    text = self.buf[:len(self.buf) - keep]
                    if not self.emitted and not self.calls and not text.strip():
                        return out  # blank so far: wait (a call may follow)
                    self.buf = self.buf[len(self.buf) - keep:]
                    if text:
                        self.emitted = True
                        out.append(("text", text))
                    return out
                i, opener = min(hits)
                if i:
                    text = self.buf[:i]
                    if self.calls or text.strip() or self.emitted:  # the newline before a first call is not an answer
                        self.emitted = True
                        out.append(("text", text))
                self.buf, self.inside = self.buf[i:], OPENERS[opener]
            j, tag = self._end(self.buf, self.inside)
            if j < 0:
                return out
            raw = self.buf[:j + len(tag)]
            self.buf, self.inside = self.buf[j + len(tag):], False
            body = raw[len(OPEN):] if raw.startswith(OPEN) else raw
            body = body[:-len(CLOSE)] if body.endswith(CLOSE) else body
            c = parse_call(body, self.schemas)
            if c is None:
                out.append(("text", raw))
                continue
            self.calls += 1
            self.after_call = True
            out.append(("call", dict(id="call_" + uuid.uuid4().hex[:24], name=c["name"],
                                     arguments=json.dumps(c["arguments"], ensure_ascii=False))))

    def finish(self):
        rest, self.buf, self.inside = self.buf, "", False
        return [("text", rest)] if rest.strip() else []


def forced_prefix(choice, fmt):
    """Text the answer must start with for tool_choice "required" or a named function; "" for auto."""
    if choice is None or choice == "auto":
        return ""
    if choice == "required":
        return OPEN + "\n"
    name = choice
    return OPEN + ("\n<function=" + name + ">\n" if fmt == "xml" else '\n{"name": "' + name + '", "arguments": ')


# ------------------------------------------------------------------------------------------- OpenAI requests ----
_ORDERS, _ORDERS_LOCK = collections.OrderedDict(), threading.Lock()


def stable_order(tools):
    """The same set of tools in the order it was first seen: clients send them in the order their plugins registered,
    which can change between requests, and the template writes the tools at the very start of the prompt, so one swap
    would make the whole conversation be read again (Strata, opencode issue 23571)."""
    names = [t["function"]["name"] for t in tools]
    if len(tools) < 2 or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _ORDERS_LOCK:
        order = _ORDERS.get(key)
        if order is None:
            _ORDERS[key] = tuple(names)
            while len(_ORDERS) > 64:
                _ORDERS.popitem(last=False)
            return tools
        _ORDERS.move_to_end(key)
    pos = {n: i for i, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["function"]["name"]])


def openai_tools(d):
    """(tools for the chat template, {name: parameters schema}, tool_choice: None | "required" | a name)."""
    tools = d.get("tools")
    if tools is None and d.get("functions"):  # the older OpenAI form
        tools = [{"type": "function", "function": f} for f in d["functions"]]
    if not tools:
        return None, {}, None
    if not isinstance(tools, list):
        raise RequestError("tools must be a list")
    out = []
    for t in tools:
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
            if isinstance(t, dict) and t.get("type") not in (None, "function"):
                continue  # a built-in tool of another service (web search, ...): not ours to run
            raise RequestError("each tool needs {type: function, function: {name, ...}}")
        f = {k: f[k] for k in ("name", "description", "parameters") if k in f}
        f.setdefault("parameters", {"type": "object", "properties": {}})
        out.append({"type": "function", "function": f})
    choice = d.get("tool_choice", d.get("function_call"))
    if choice in (None, "auto"):
        choice = None
    elif choice == "none":
        return None, {}, None
    elif choice in ("required", "any"):
        choice = "required"
    elif isinstance(choice, dict):
        choice = (choice.get("function") or {}).get("name") or choice.get("name")
        if not isinstance(choice, str):
            raise RequestError("tool_choice: give a function name")
    else:
        raise RequestError("tool_choice must be auto, none, required or a function")
    out = stable_order(out)
    return out, {t["function"]["name"]: t["function"]["parameters"] for t in out}, choice


def _args_dict(a):
    if isinstance(a, dict):
        return a
    if a in (None, ""):
        return {}
    try:
        v = json.loads(a)
    except (TypeError, ValueError):
        raise RequestError("tool_calls[].function.arguments must be a JSON object") from None
    return v if isinstance(v, dict) else {}


def assistant_calls(calls):
    """OpenAI tool_calls of an earlier assistant message -> the template's form (arguments as a dict)."""
    if not isinstance(calls, list):
        raise RequestError("tool_calls must be a list")
    out = []
    for c in calls:
        f = c.get("function") if isinstance(c, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise RequestError("each tool call needs function.name")
        out.append({"id": c.get("id") or "call_0", "type": "function",
                    "function": {"name": f["name"], "arguments": _args_dict(f.get("arguments"))}})
    return out


def late_system_to_user(messages):
    """System messages after the first one become user messages, in place: templates take a system message only at
    the start, and merging them into the first would change the prompt's start every turn (Strata)."""
    return [dict(m, role="user") if m["role"] == "system" and i else m for i, m in enumerate(messages)]


# ---------------------------------------------------------------------------------------- Anthropic requests ----
BILLING = "x-anthropic-billing-header:"


def pin_billing_stamp(text):
    """Claude Code starts its system prompt with a billing line whose `cch=` value changes on every request (and the
    version's last part every session): pinned to f's, as llama.cpp and Strata do, or every turn would read the whole
    prompt again. Only that line, only at the very start."""
    if not text.startswith(BILLING):
        return text
    line, nl, rest = text.partition("\n")
    line = re.sub(r"(cch=)[0-9a-zA-Z]{1,16}", lambda m: m.group(1) + "f" * (len(m.group(0)) - 4), line)
    line = re.sub(r"(cc_version=\d+\.\d+\.\d+\.)([^;\s]{1,48})", lambda m: m.group(1) + "f" * len(m.group(2)), line)
    return line + nl + rest


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
        raise RequestError("content must be a string or a list of blocks")
    return content


def _text_of(blocks, sep=""):
    out = []
    for b in _blocks(blocks):
        t = b.get("type") if isinstance(b, dict) else None
        if t == "text":
            out.append(b.get("text") or "")
        elif t in ("image", "document"):
            out.append(OMITTED)
    return sep.join(out)


def anthropic_to_openai(d, need_max=True):
    """An Anthropic Messages request -> the OpenAI chat request the rest of the server understands."""
    if not isinstance(d, dict):
        raise RequestError("the body must be a JSON object")
    if need_max and not isinstance(d.get("max_tokens"), int):
        raise RequestError("max_tokens is required")
    msgs = []
    sys_ = d.get("system")
    if sys_:
        msgs.append({"role": "system", "content": pin_billing_stamp(_text_of(sys_, "\n"))})
    for m in d.get("messages") or []:
        role = m.get("role") if isinstance(m, dict) else None
        if role == "system":  # Claude Code sends its environment block this way; late_system_to_user places it
            msgs.append({"role": "system", "content": _text_of(m.get("content") or "")})
            continue
        if role not in ("user", "assistant"):
            raise RequestError("each message needs a role: user, assistant or system")
        blocks = _blocks(m.get("content"))
        if role == "assistant":
            text, think, calls = [], [], []
            for b in blocks:
                t = b.get("type")
                if t == "text":
                    text.append(b.get("text") or "")
                elif t == "thinking":
                    think.append(b.get("thinking") or "")
                elif t in ("tool_use", "server_tool_use"):
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
            am = {"role": "assistant", "content": "".join(text)}
            if think:
                am["reasoning_content"] = "".join(think)
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
            continue
        text = []
        for b in blocks:
            t = b.get("type")
            if t == "tool_result":
                c = b.get("content")
                body = c if isinstance(c, str) else _text_of(c or [])
                if b.get("is_error"):
                    body = "Error: " + body
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": body})
            elif t == "text":
                text.append(b.get("text") or "")
            elif t in ("image", "document"):
                text.append(OMITTED)
        if text or not blocks:
            msgs.append({"role": "user", "content": "".join(text)})
    out = {"messages": msgs, "stream": bool(d.get("stream"))}
    if isinstance(d.get("max_tokens"), int):
        out["max_tokens"] = d["max_tokens"]
    for k in ("temperature", "top_p", "top_k"):
        if d.get(k) is not None:
            out[k] = d[k]
    if d.get("stop_sequences"):
        out["stop"] = d["stop_sequences"][:4]
    th = d.get("thinking")
    if isinstance(th, dict):
        if th.get("type") == "disabled":
            out["think"] = False
        elif th.get("type") == "enabled" and isinstance(th.get("budget_tokens"), int):
            out["reasoning_budget_tokens"] = th["budget_tokens"]
    tools = [t for t in d.get("tools") or [] if isinstance(t, dict) and t.get("name") and
             (t.get("type") in (None, "custom") or "input_schema" in t)]  # server tools (web search, ...) are not ours
    if tools:
        out["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                          "parameters": t.get("input_schema") or {"type": "object"}}}
                        for t in tools]
        tc = d.get("tool_choice") or {}
        kind = tc.get("type") if isinstance(tc, dict) else None
        out["tool_choice"] = {"any": "required", "none": "none", "tool": {"function": {"name": tc.get("name")}}}.get(kind, "auto")
    return out


def anthropic_stop(finish):
    return {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(finish, "end_turn")


# ------------------------------------------------------------------------------------ OpenAI Responses API ----
# POST /v1/responses, the API OpenAI Codex CLI speaks (wire_api = "responses"). Stateless: the client sends the whole
# conversation every turn (Codex does, with store=false); previous_response_id is refused with a clear message.
# Codex's freeform tools are mapped onto plain function calls: a custom tool (apply_patch) becomes a function with one
# string parameter `input`, the local_shell tool a function `local_shell(command[], workdir, timeout_ms)`; the model's
# calls go back out as custom_tool_call / local_shell_call items.
SHELL_PARAMS = {"type": "object", "properties": {
    "command": {"type": "array", "items": {"type": "string"}, "description": "The command and its arguments, e.g. [\"bash\", \"-lc\", \"ls\"]"},
    "workdir": {"type": "string", "description": "The working directory"},
    "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds"}}, "required": ["command"]}
GRAMMAR_CHARS = 6000  # a custom tool's grammar goes into its parameter's description, up to this length


def _parts_text(content):
    """Responses content (a string or input_text / output_text / input_image ... parts) -> text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not all(isinstance(p, dict) for p in content):
        raise RequestError("content must be a string or a list of content parts")
    out = []
    for p in content:
        t = p.get("type")
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            out.append(p.get("text") or "")
        elif t == "refusal":
            out.append(p.get("refusal") or "")
        elif t in ("input_image", "input_file", "input_audio", "image"):
            out.append(OMITTED)
    return "".join(out)


def _responses_tools(tools):
    """Responses tools -> (chat tools, {name: kind}); kind is function, custom or local_shell. Built-in tools of
    OpenAI's service (web_search, file_search, computer_use, ...) are dropped: not ours to run."""
    if tools is None:
        return None, {}
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise RequestError("tools must be a list of objects")
    out, kinds = [], {}
    for t in tools:
        kind = t.get("type")
        if kind == "function":
            if not isinstance(t.get("name"), str) or not t["name"]:
                raise RequestError("each function tool needs a name")
            f = {"name": t["name"], "description": t.get("description") or "",
                 "parameters": t.get("parameters") or {"type": "object", "properties": {}}}
        elif kind == "custom":
            if not isinstance(t.get("name"), str) or not t["name"]:
                raise RequestError("each custom tool needs a name")
            fmt = t.get("format") if isinstance(t.get("format"), dict) else {}
            desc = "The tool's whole input, as plain text (not JSON)."
            if fmt.get("type") == "grammar" and isinstance(fmt.get("definition"), str):
                desc += " It must follow this " + str(fmt.get("syntax") or "") + " grammar:\n" + fmt["definition"][:GRAMMAR_CHARS]
            f = {"name": t["name"], "description": t.get("description") or "",
                 "parameters": {"type": "object", "properties": {"input": {"type": "string", "description": desc}},
                                "required": ["input"]}}
        elif kind == "local_shell":
            f = {"name": "local_shell", "description": "Run a command in a local shell and get its output.",
                 "parameters": SHELL_PARAMS}
        else:
            continue
        kinds[f["name"]] = kind
        out.append({"type": "function", "function": f})
    return out or None, kinds


def _responses_choice(tc):
    if tc is None or tc == "auto":
        return "auto"
    if tc in ("none", "required"):
        return tc
    if isinstance(tc, dict):
        if tc.get("type") in ("function", "custom") and isinstance(tc.get("name"), str):
            return {"function": {"name": tc["name"]}}
        if tc.get("type") == "local_shell":
            return {"function": {"name": "local_shell"}}
        if tc.get("type") == "allowed_tools":
            return "required" if tc.get("mode") == "required" else "auto"
        return "auto"  # a built-in tool of OpenAI's service: we have none
    raise RequestError("tool_choice must be auto, none, required or a tool")


def responses_to_openai(d):
    """A Responses request -> (the OpenAI chat request the rest of the server understands, meta for the answer)."""
    if not isinstance(d, dict):
        raise RequestError("the body must be a JSON object")
    if d.get("previous_response_id") or d.get("conversation"):
        raise RequestError("previous_response_id and conversation are not supported: this server keeps no responses."
                           " Send the whole conversation in input (store=false)")
    if d.get("background"):
        raise RequestError("background responses are not supported")
    inp = d.get("input")
    if isinstance(inp, str):
        inp = [{"role": "user", "content": inp}]
    if not isinstance(inp, list) or not inp or not all(isinstance(i, dict) for i in inp):
        raise RequestError("input must be a string or a non-empty list of items")
    msgs = []
    if d.get("instructions"):
        if not isinstance(d["instructions"], str):
            raise RequestError("instructions must be a string")
        msgs.append({"role": "system", "content": d["instructions"]})
    think = []  # reasoning items wait for the assistant turn they belong to

    def assistant(new_text=None, call=None):
        last = msgs[-1] if msgs else None
        if not (last and last["role"] == "assistant" and (call or not last.get("tool_calls"))):
            last = {"role": "assistant", "content": ""}
            msgs.append(last)
        if think:
            last["reasoning_content"] = last.get("reasoning_content", "") + "".join(think)
            think.clear()
        if new_text:
            last["content"] += new_text
        if call:
            last.setdefault("tool_calls", []).append(call)

    def call(cid, name, args):
        if not isinstance(name, str) or not name:
            raise RequestError("each call item needs a name")
        assistant(call={"id": cid or "call_0", "type": "function", "function": {"name": name, "arguments": _args_dict(args)}})

    def result(cid, output):
        body = output if isinstance(output, str) else _parts_text(output) if isinstance(output, list) else json.dumps(output)
        msgs.append({"role": "tool", "tool_call_id": cid or "", "content": body})

    for it in inp:
        t = it.get("type") or ("message" if "role" in it else None)
        if t == "message":
            role = it.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise RequestError("each message needs a role: user, assistant, system or developer")
            text = _parts_text(it.get("content"))
            if role == "assistant":
                assistant(new_text=text)
            else:
                msgs.append({"role": "system" if role == "developer" else role, "content": text})
        elif t == "reasoning":
            text = _parts_text(it.get("content")) or _parts_text(it.get("summary"))
            if text:
                think.append(text)
        elif t == "function_call":
            call(it.get("call_id"), it.get("name"), it.get("arguments"))
        elif t == "custom_tool_call":
            call(it.get("call_id"), it.get("name"), {"input": it.get("input") or ""})
        elif t == "local_shell_call":
            a = it.get("action") if isinstance(it.get("action"), dict) else {}
            args = {"command": a.get("command") or []}
            if a.get("working_directory"):
                args["workdir"] = a["working_directory"]
            if a.get("timeout_ms"):
                args["timeout_ms"] = a["timeout_ms"]
            call(it.get("call_id") or it.get("id"), "local_shell", args)
        elif t in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            result(it.get("call_id") or it.get("id"), it.get("output"))
        elif t == "item_reference":
            raise RequestError("item_reference is not supported: this server keeps no items; send them in full")
        # other items (web_search_call, image_generation_call, ...): results of OpenAI's own tools, not ours
    tools, kinds = _responses_tools(d.get("tools"))
    out = {"messages": msgs, "stream": d.get("stream", False)}
    for k in ("temperature", "top_p", "top_k", "seed", "reasoning", "stream_options"):
        if d.get(k) is not None:
            out[k] = d[k]
    if d.get("max_output_tokens") is not None:
        out["max_tokens"] = d["max_output_tokens"]
    if tools:
        out["tools"], out["tool_choice"] = tools, _responses_choice(d.get("tool_choice"))
    fmt = (d.get("text") or {}).get("format") if isinstance(d.get("text"), dict) else None
    if isinstance(fmt, dict) and fmt.get("type") == "json_object":
        out["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        out["response_format"] = {"type": "json_schema", "json_schema": {"schema": fmt.get("schema")}}
    echo = {k: d.get(k) for k in ("instructions", "max_output_tokens", "temperature", "top_p", "metadata")}
    echo.update(tools=d.get("tools") or [], tool_choice=d.get("tool_choice") or "auto", store=False,
                parallel_tool_calls=d.get("parallel_tool_calls", True), reasoning=d.get("reasoning"),
                text=d.get("text") or {"format": {"type": "text"}}, metadata=d.get("metadata") or {})
    return out, {"kinds": kinds, "echo": echo}


def responses_usage(r):
    """A generation Result -> the Responses usage object."""
    return {"input_tokens": r.prompt_tokens, "input_tokens_details": {"cached_tokens": r.reused_tokens},
            "output_tokens": r.completion_tokens, "output_tokens_details": {"reasoning_tokens": r.reasoning_tokens},
            "total_tokens": r.prompt_tokens + r.completion_tokens}


def _new_id(prefix):
    return prefix + "_" + uuid.uuid4().hex


class ResponseTurn:
    """A turn's events ("reasoning", "text", "call", "done") -> Responses stream events (dicts with type and
    sequence_number), building the response object as it goes (`response` is the whole answer when not streaming)."""

    def __init__(self, meta, model):
        self.kinds, self.seq, self.open = meta["kinds"], 0, None  # open: [item, part type, text] of a text item
        self.response = {"id": _new_id("resp"), "object": "response", "created_at": int(time.time()),
                         "status": "in_progress", "error": None, "incomplete_details": None, "model": model,
                         "output": [], "previous_response_id": None, "truncation": "disabled", "usage": None,
                         **meta["echo"]}

    def _ev(self, kind, **f):
        e = {"type": kind, "sequence_number": self.seq, **f}
        self.seq += 1
        return e

    def _snapshot(self):
        return json.loads(json.dumps(self.response))

    def start(self):
        return [self._ev("response.created", response=self._snapshot()),
                self._ev("response.in_progress", response=self._snapshot())]

    def _close(self):
        if not self.open:
            return []
        item, part, text = self.open
        self.open, i = None, len(self.response["output"])
        p = {"type": part, "text": text} | ({"annotations": []} if part == "output_text" else {})
        item.update(status="completed", content=[p])
        self.response["output"].append(item)
        loc = dict(item_id=item["id"], output_index=i, content_index=0)
        prefix = "response.output_text" if part == "output_text" else "response.reasoning_text"
        return [self._ev(prefix + ".done", **loc, text=text), self._ev("response.content_part.done", **loc, part=p),
                self._ev("response.output_item.done", output_index=i, item=item)]

    def _text(self, part, s):
        out = []
        if not self.open or self.open[1] != part:
            out += self._close()
            item = ({"id": _new_id("msg"), "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                    if part == "output_text" else
                    {"id": _new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": [], "content": []})
            self.open = [item, part, ""]
            i = len(self.response["output"])
            p = {"type": part, "text": ""} | ({"annotations": []} if part == "output_text" else {})
            out += [self._ev("response.output_item.added", output_index=i, item=dict(item)),
                    self._ev("response.content_part.added", item_id=item["id"], output_index=i, content_index=0, part=p)]
        self.open[2] += s
        i = len(self.response["output"])
        loc = dict(item_id=self.open[0]["id"], output_index=i, content_index=0)
        if part == "output_text":
            return out + [self._ev("response.output_text.delta", **loc, delta=s, logprobs=[])]
        return out + [self._ev("response.reasoning_text.delta", **loc, delta=s)]

    def _call(self, c):
        out, i = self._close(), len(self.response["output"])
        kind = self.kinds.get(c["name"], "function")
        args = json.loads(c["arguments"]) if kind != "function" else None
        if kind == "custom":
            v = args.get("input")
            if not isinstance(v, str):  # the model named the parameter otherwise: its one string, else the JSON
                strs = [x for x in args.values() if isinstance(x, str)]
                v = strs[0] if len(strs) == 1 else json.dumps(args, ensure_ascii=False)
            item = {"id": _new_id("ctc"), "type": "custom_tool_call", "status": "completed", "call_id": c["id"],
                    "name": c["name"], "input": v}
            loc = dict(item_id=item["id"], output_index=i)
            out += [self._ev("response.output_item.added", output_index=i, item=dict(item, input="", status="in_progress")),
                    self._ev("response.custom_tool_call_input.delta", **loc, delta=v),
                    self._ev("response.custom_tool_call_input.done", **loc, input=v)]
        elif kind == "local_shell":
            cmd = args.get("command")
            cmd = [cmd] if isinstance(cmd, str) else [str(x) for x in cmd] if isinstance(cmd, list) else []
            action = {"type": "exec", "command": cmd, "env": {}}
            if args.get("workdir"):
                action["working_directory"] = args["workdir"]
            if isinstance(args.get("timeout_ms"), int):
                action["timeout_ms"] = args["timeout_ms"]
            item = {"id": _new_id("lsh"), "type": "local_shell_call", "status": "completed", "call_id": c["id"],
                    "action": action}
            out.append(self._ev("response.output_item.added", output_index=i, item=dict(item, status="in_progress")))
        else:
            item = {"id": _new_id("fc"), "type": "function_call", "status": "completed", "call_id": c["id"],
                    "name": c["name"], "arguments": c["arguments"]}
            loc = dict(item_id=item["id"], output_index=i)
            out += [self._ev("response.output_item.added", output_index=i, item=dict(item, arguments="", status="in_progress")),
                    self._ev("response.function_call_arguments.delta", **loc, delta=c["arguments"]),
                    self._ev("response.function_call_arguments.done", **loc, name=c["name"], arguments=c["arguments"])]
        self.response["output"].append(item)
        return out + [self._ev("response.output_item.done", output_index=i, item=item)]

    def feed(self, ev):
        """One event of the turn -> the stream events it makes (none for "prefill")."""
        kind = ev[0]
        if kind == "text":
            return self._text("output_text", ev[1])
        if kind == "reasoning":
            return self._text("reasoning_text", ev[1])
        if kind == "call":
            return self._call(ev[1])
        if kind == "done":
            out = self._close()
            self.response["usage"] = responses_usage(ev[1])
            if ev[2] == "length":
                self.response.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
                return out + [self._ev("response.incomplete", response=self._snapshot())]
            self.response["status"] = "completed"
            return out + [self._ev("response.completed", response=self._snapshot())]
        return []

    def fail(self, message):
        self.response.update(status="failed", error={"code": "server_error", "message": message})
        return [self._ev("response.failed", response=self._snapshot())]
