"""Probe chat completions with synthetic data. No real tools are executed."""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

url = os.environ["URL"] + "/v1/chat/completions"
key = Path(os.environ["KEY_FILE"]).read_text().strip()
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def completion(messages, **params):
    body = dict(model=os.environ["MODEL"], temperature=0, max_tokens=1024,
                reasoning_effort="low", messages=messages, **params)
    req = urllib.request.Request(url, json.dumps(body).encode(), {
        "Authorization": "Bearer " + key, "Content-Type": "application/json"
    })
    with client.open(req, timeout=300) as response:
        if not params.get("stream"):
            choice = json.load(response)["choices"][0]
            return choice["message"], choice["finish_reason"]
        content, calls, finish = "", {}, None
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            for choice in json.loads(line[6:])["choices"]:
                finish = choice.get("finish_reason") or finish
                delta = choice["delta"]
                content += delta.get("content") or ""
                for tc in delta.get("tool_calls") or []:
                    call = calls.setdefault(tc["index"], dict(id="", type="function",
                                            function=dict(name="", arguments="")))
                    call["id"] += tc.get("id") or ""
                    for field in call["function"]:
                        call["function"][field] += (tc.get("function") or {}).get(field) or ""
        else:
            raise ValueError("incomplete stream")
        return dict(content=content, tool_calls=list(calls.values())), finish


def obj(**properties):
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


def tool(name):
    return dict(type="function", function=dict(name=name, description="Look up a lot.",
                parameters=obj(lot=dict(type="integer")), strict=True))


def review(stream):
    """Use the real tool-call transcript, then constrain the final response."""
    string = dict(type="string")
    fn = dict(name="lookup_record", description="Return a synthetic review record.",
              parameters=obj(lot=string), strict=True)
    messages = [dict(role="user", content=(
        "Look up lot 00472. Keep all leading zeros. Then return the lot and revision "
        "as strings and the list of missing required fields in alphabetical order. "
        "An empty value is missing."))]
    msg, finish = completion(messages, tools=[dict(type="function", function=fn)],
                             tool_choice="required", stream=stream)
    calls = msg.get("tool_calls") or []
    if finish != "tool_calls" or len(calls) != 1 or not calls[0].get("id"):
        raise ValueError("expected one required lookup with an ID")
    call = calls[0]["function"]
    if call["name"] != fn["name"] or json.loads(call["arguments"]) != {"lot": "00472"}:
        raise ValueError("wrong lookup or loss of leading zeros")
    record = dict(lot="00472", revision="04", required=["A", "B"], fields={"A": "RG", "B": ""})
    messages.extend([dict(role="assistant", content=None, tool_calls=calls),
                     dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(record))])
    schema = obj(lot=string, revision=string, missing=dict(type="array", items=string))
    fmt = dict(type="json_schema", json_schema=dict(name="review", schema=schema, strict=True))
    result, finish = completion(messages, response_format=fmt, stream=stream)
    expected = dict(lot="00472", revision="04", missing=["B"])
    if finish != "stop" or json.loads(result["content"] or "") != expected:
        raise ValueError("wrong lot, revision or findings in structured answer")


def check(case):
    stream = case.endswith("-stream")
    mode = case.removesuffix("-stream")
    if mode == "review":
        return review(stream)
    if mode in ("schema", "object"):
        fmt = dict(type="json_object")
        prompt = "Answer in plain text only. What is 17 plus 25?"
        if mode == "schema":
            schema = obj(audit_z71=dict(type="string", enum=["verified_39"]),
                         total=dict(type="integer"))
            fmt = dict(type="json_schema", json_schema=dict(name="audit", schema=schema, strict=True))
        msg, finish = completion([dict(role="user", content=prompt)], response_format=fmt,
                                 stream=stream)
        value = json.loads(msg["content"] or "")
        if finish != "stop" or not isinstance(value, dict):
            raise ValueError(f"{finish} or invalid JSON object")
        if mode == "schema" and value != dict(audit_z71="verified_39", total=42):
            raise ValueError(f"wrong schema or arithmetic {str(value)[:100]}")
        return
    choice, tools = mode, [tool("lookup_lot")]
    prompt = "Use lookup_lot for lot 472. Reply only with its status once available."
    if mode == "required":
        prompt = "Lot 472. Just repeat the lot number. Do not use any tools."
    if mode == "named":
        choice = dict(type="function", function=dict(name="lookup_lot"))
        tools.append(tool("other_lookup"))
        prompt = "Use other_lookup to look up lot 472."
    messages = [dict(role="user", content=prompt)]
    msg, finish = completion(messages, tools=tools, tool_choice=choice, stream=stream,
                             parallel_tool_calls=False)
    calls = msg.get("tool_calls") or []
    if len(calls) != 1 or not calls[0].get("id") or finish not in ("stop", "tool_calls"):
        raise ValueError(f"{finish}, {len(calls)} tool calls or missing ID")
    fn = calls[0]["function"]
    if fn["name"] != "lookup_lot" or json.loads(fn["arguments"]) != {"lot": 472}:
        raise ValueError(f"wrong name or arguments {str(fn)[:120]}")
    if mode == "auto":
        messages.extend([dict(role="assistant", content=None, tool_calls=calls),
                         dict(role="tool", tool_call_id=calls[0]["id"], content='{"status":"HOLD_73"}')])
        result, finish = completion(messages, tools=tools, tool_choice="auto", stream=stream)
        if finish != "stop" or (result["content"] or "").strip() != "HOLD_73":
            raise ValueError("wrong status on follow-up")


cases = [mode + suffix for suffix in ("", "-stream")
         for mode in ("schema", "object", "required", "named", "auto", "review")]
failed = 0
for case in sys.argv[1:] or cases:
    if case not in cases:
        raise SystemExit("Unknown case " + case)
    try:
        check(case)
        print("PASS", case)
    except Exception as error:
        print("FAIL", case, str(error)[:160])
        failed += 1
sys.exit(bool(failed))
