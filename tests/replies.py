"""Reading prompts and writing replies in DSPy's text formats.

Uses only the standard library, because `fake_claude.py` starts once per model call.
"""

from __future__ import annotations

import json
import re
from typing import Any

_XML_FIELDS = re.compile(r"<(\w+)>\n(?:\{\1\}|<item>)")
_JSON_FIELDS = re.compile(r"Respond with a JSON object in the following order of fields: (.*)")


def wanted_fields(message: str) -> tuple[list[str], bool]:
    """The output fields a prompt asks for, and whether it wants them as JSON."""
    as_json = _JSON_FIELDS.search(message)
    fields = re.findall(r"`(\w+)`", as_json[1]) if as_json else _XML_FIELDS.findall(message)
    return fields, as_json is not None


def write_reply(values: dict[str, Any], *, as_json: bool) -> str:
    if as_json:
        return json.dumps(values)
    return "\n\n".join(
        f"<{name}>\n{_xml_value(value)}\n</{name}>" for name, value in values.items()
    )


def _xml_value(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(f"<item>\n{_xml_value(item)}\n</item>" for item in value)
    return value if isinstance(value, str) else json.dumps(value)
