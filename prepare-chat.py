"""Generate compatibility mounts for the pinned vLLM Glimmer chat parsers."""
import hashlib
from pathlib import Path
import sys


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit(f"Unexpected {path.name}. Review the chat adapter before upgrading.")
    return raw.decode()


def change(source, old, new):
    if source.count(old) != 1:
        raise SystemExit(f"Unexpected adapter anchor: {old}")
    return source.replace(old, new)


def write(name, source):
    if name.endswith(".py"):
        compile(source, name, "exec")
    Path(".state", name).write_text(source)


# Mark the request before the prompt is rendered. The parser and template
# must agree on whether the generated tokens contain ATEM headers.
protocol = checked(Path(".state/protocol.orig"),
                   "aaf118064bacbcd9aeb9c533bb56f3cbece5ddc126c41a171673f21f27aca507")
anchor = "        user_kwargs = self.chat_template_kwargs or {}"
protocol = change(protocol, anchor, anchor + '''
        extra_kwargs["muse_direct"] = self.muse_direct()
        if self.tool_choice == "required":
            extra_kwargs["muse_instruction"] = (
                "Call at least one supplied function. Output a JSON array of calls, "
                "each with a name and a parameters object containing the arguments."
            )
        elif isinstance(self.tool_choice, ChatCompletionNamedToolChoiceParam):
            extra_kwargs["muse_instruction"] = (
                "Return only a JSON object of arguments for the required function "
                + self.tool_choice.function.name + "."
            )
        elif getattr(self.response_format, "type", None) == "json_object":
            extra_kwargs["muse_instruction"] = "Return only a JSON object."
        if self.response_format is not None:
            extra_kwargs["response_format"] = self.response_format.model_dump(
                by_alias=True, exclude_none=True, mode="json"
            )
''')
anchor = "    def build_chat_params("
protocol = change(protocol, anchor, '''
    def muse_direct(self) -> bool:
        kwargs = self.chat_template_kwargs or {}
        no_thinking = (
            (self.reasoning_effort or kwargs.get("reasoning_effort")) == "none"
            or kwargs.get("enable_thinking") is False
        )
        return (
            self.tool_choice == "required"
            or isinstance(self.tool_choice, ChatCompletionNamedToolChoiceParam)
            or getattr(self.response_format, "type", None) in ("json_object", "json_schema")
            or (no_thinking and (not self.tools or self.tool_choice == "none"))
        )

''' + anchor)
write("protocol.py", protocol)

template = checked(Path(sys.argv[1]),
                   "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3")
template = change(template, "{'low': 8,", "{'none': 0, 'low': 8,")
template = change(template, "{{- '<|start|>assistant' -}}",
                  """{{- '<|start|>assistant' -}}
    {%- if muse_direct -%}{{- ' to=user<|message|>' -}}{%- endif -%}""")
anchor = "{%- if tools -%}\n    {%- set sys.parts"
template = change(template, anchor, """{%- if muse_instruction -%}
    {%- set sys.parts = sys.parts + [esc(muse_instruction)] -%}
{%- endif -%}
""" + anchor)
write("chat_template.jinja", template)

reasoning = checked(Path(".state/reasoning.orig"),
                    "277909827c3792ee0e9f30e9cfd6a32c583ff8a22bb060e960f5792e7d99c3fd")
write("reasoning.py", reasoning + '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direct = (kwargs.get("chat_template_kwargs") or {}).get("muse_direct", False)

    def is_reasoning_end(self, input_ids):
        return self.direct or super().is_reasoning_end(input_ids)

    def extract_reasoning(self, model_output, request):
        if self.direct:
            return None, model_output
        return super().extract_reasoning(model_output, request)
''')

tools = checked(Path(".state/tools.orig"),
                "f2fcda570ef6df8b12baa8ed7025bb3c778f760614585bb5850591be3dbbde8f")
write("tools.py", tools + '''
    supports_required_and_named = True

    def adjust_request(self, request):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers.abstract_tool_parser import ToolParser

        if isinstance(request, ChatCompletionRequest) and request.muse_direct():
            # The generic vLLM hook derives the grammar for forced tool calls.
            request.skip_special_tokens = True
            return ToolParser.adjust_request(self, request)
        return super().adjust_request(request)
''')

# Bound whitespace outside strings. Muse favors spaces after colons, and
# forbidding them can make it emit punctuation in place of field values.
grammar = checked(Path(".state/grammar.orig"),
                  "5717e8815253911448f50d396eb8fd12c9effb59b2dbb13f5b3f2842d5631672")
anchor = "                any_whitespace=not self.disable_any_whitespace,"
if grammar.count(anchor) != 2:
    raise SystemExit("Unexpected XGrammar JSON compiler layout")
write("grammar.py", grammar.replace(anchor, anchor + "\n                max_whitespace_cnt=2,"))
