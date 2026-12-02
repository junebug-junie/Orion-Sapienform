"""The exact edits that turn Qwen3.5-9B's embedded GGUF chat template into
config/chat_templates/qwen3.5-9b.jinja. Same two fixes as the Bonsai patch
(tests/bonsai_template_patch.py), fitted to the 9B template's simpler layout:

1. Narrow the 'No user query found in messages.' raise. A request with only a system message
   (for example [{"role": "system", ...}]) was an HTTP 500 on every 9B lane. The raise now fires
   only when the request carries no instruction at all: every message is a leading system/developer
   message and their merged text is empty. That 500 is kept on purpose.
2. Merge leading system/developer messages into one system block, joined by a newline. Two
   leading system messages were an HTTP 500 ('System message must be at the beginning.').
   A system message after a user turn is still refused.

Request shapes the embedded template already accepted render byte-identical
(tests/test_qwen35_9b_chat_template.py checks its test matrix).

Fixture: the live /props chat_template of llamacpp-fast on circe (b10398,
/models/gguf/Qwen3.5-9B-UD-Q5_K_XL.gguf, no template override), 2026-11-30.
"""
from __future__ import annotations

EDITS: list[tuple[str, str]] = [
    (  # 1. the raise: kept only for a request with no instruction at all
        "{%- if ns.multi_step_tool %}\n"
        "    {{- raise_exception('No user query found in messages.') }}\n"
        "{%- endif %}\n",
        "{%- if ns.multi_step_tool and num_sys == messages|length and not merged_system %}\n"
        "    {{- raise_exception('No user query found in messages.') }}\n"
        "{%- endif %}\n",
    ),
    (  # 2a. collect leading system/developer messages (render_content is defined above this point)
        "{%- if not messages %}\n"
        "    {{- raise_exception('No messages provided.') }}\n"
        "{%- endif %}\n",
        "{%- if not messages %}\n"
        "    {{- raise_exception('No messages provided.') }}\n"
        "{%- endif %}\n"
        "{%- set sysns = namespace(count=0, text='') %}\n"
        "{%- for message in messages %}\n"
        "    {%- if sysns.count == loop.index0 and (message.role == 'system' or message.role == 'developer') %}\n"
        "        {%- set sys_content = render_content(message.content, false, true)|trim %}\n"
        "        {%- if sys_content %}\n"
        "            {%- set sysns.text = sysns.text + ('\\n' if sysns.text else '') + sys_content %}\n"
        "        {%- endif %}\n"
        "        {%- set sysns.count = sysns.count + 1 %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- set num_sys = sysns.count %}\n"
        "{%- set merged_system = sysns.text %}\n",
    ),
    (  # 2b. tools branch: emit the merged system text
        "    {%- if messages[0].role == 'system' %}\n"
        "        {%- set content = render_content(messages[0].content, false, true)|trim %}\n"
        "        {%- if content %}\n"
        "            {{- '\\n\\n' + content }}\n"
        "        {%- endif %}\n"
        "    {%- endif %}\n",
        "    {%- if merged_system %}\n"
        "        {{- '\\n\\n' + merged_system }}\n"
        "    {%- endif %}\n",
    ),
    (  # 2c. no-tools branch: a system block whenever there was a leading system message (as before)
        "    {%- if messages[0].role == 'system' %}\n"
        "        {%- set content = render_content(messages[0].content, false, true)|trim %}\n"
        "        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}\n"
        "    {%- endif %}\n",
        "    {%- if num_sys > 0 %}\n"
        "        {{- '<|im_start|>system\\n' + merged_system + '<|im_end|>\\n' }}\n"
        "    {%- endif %}\n",
    ),
    (  # 2d. main loop: skip the merged leading system messages; a later one is still an error
        "{%- for message in messages %}\n"
        "    {%- set content = render_content(message.content, true)|trim %}\n"
        "    {%- if message.role == \"system\" %}\n"
        "        {%- if not loop.first %}\n"
        "            {{- raise_exception('System message must be at the beginning.') }}\n"
        "        {%- endif %}\n",
        "{%- for message in messages %}\n"
        "    {%- if loop.index0 >= num_sys %}\n"
        "    {%- set content = render_content(message.content, true)|trim %}\n"
        "    {%- if message.role == \"system\" or message.role == \"developer\" %}\n"
        "        {{- raise_exception('System message must be at the beginning.') }}\n",
    ),
    (  # 2e. close the skip guard
        "        {{- raise_exception('Unexpected message role.') }}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n",
        "        {{- raise_exception('Unexpected message role.') }}\n"
        "    {%- endif %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n",
    ),
]

TRAILER = (
    "\n{#- Orion: Qwen3.5-9B's embedded GGUF template with two fixes: 'No user query found' raised only when"
    " the request has no instruction at all (system-only requests 500'd), and leading system/developer"
    " messages merged. Generated by"
    " services/orion-llamacpp-host/tests/qwen35_9b_template_patch.py #}"
)


def build(embedded: str) -> str:
    out = embedded
    for old, new in EDITS:
        if out.count(old) != 1:
            raise ValueError(f"edit anchor not found exactly once: {old[:60]!r}")
        out = out.replace(old, new)
    return out + TRAILER


if __name__ == "__main__":
    import sys
    sys.stdout.write(build(open(sys.argv[1], encoding="utf-8").read()))
