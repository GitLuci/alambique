"""Render the eval prompt with the same engine used in training (Jinja2).

Why the eval renders instead of sending `messages` + `tools` and letting the
server build the prompt: measured on 2026-09-15, the same template produces two
different prompts depending on the engine. The `| string` filter over the tool
menu yields a dict `repr` in Jinja2 (**single quotes**) and JSON in minja
(llama.cpp, inside LM Studio), and training saw single quotes because
`transformers` uses Jinja2. On top of that, servers inject blocks of their own
(`## Custom Instructions`, `[TOOL_REQUEST]`) and change the date format.

None of this is server configuration: it is the engine. Rendering here with
Jinja2 and talking to `/v1/completions` is the only way to guarantee a prompt
identical to training and, above all, **identical between the two models being
compared**, without which a paired comparison is meaningless.

The environment options mirror `transformers._compile_jinja_template`:
`trim_blocks`, `lstrip_blocks`, the `tojson` filter, `raise_exception`,
`strftime_now` and the `{% generation %}` tags (which mark the loss region in
training and have no effect here).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, ClassVar

from jinja2 import nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationNoop(Extension):
    """`{% generation %}...{% endgeneration %}` renders its body and nothing else.

    In training the tag delimits what enters the loss; in the eval render it has
    no effect, but it must exist or the model's template does not compile.
    """

    tags: ClassVar[set[str]] = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _raise_exception(message: str):
    raise TemplateError(message)


def _tojson(obj: Any, ensure_ascii: bool = False, **kwargs: Any) -> str:
    return json.dumps(obj, ensure_ascii=ensure_ascii, **kwargs)


def environment(now: datetime | None = None) -> ImmutableSandboxedEnvironment:
    """Jinja2 environment matching `transformers`; `now` pins the date (tests)."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[GenerationNoop, loopcontrols],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: (now or datetime.now()).strftime(fmt)
    return env


def render_prompt(
    template: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    add_generation_prompt: bool = True,
    now: datetime | None = None,
    **extra: Any,
) -> str:
    """The prompt as text, exactly as training saw it, single-quoted tool menu included."""
    compiled = environment(now).from_string(template)
    return compiled.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        **extra,
    )
