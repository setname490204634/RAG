"""Convert process-template exports (``.tpl``) into Markdown.

A ``.tpl`` file is a UTF-8 (BOM) JSON export of one or more BPM process
templates. Docling does not understand it, so we render the parts that are
meaningful for retrieval (process, variables, tasks, flow, events, lists...)
as Markdown and let Docling parse that instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

# Long JS blocks would dominate embeddings; keep them but cap their length.
MAX_CODE_CHARS = 3000
MAX_LOV_VALUES = 50
MAX_DYNAMIC_TABLE_ROWS = 100

TASK_TYPES = {
    "S": "start",
    "A": "automatic",
    "W": "user task",
    "E": "event",
    "N": "notification",
    "P": "subprocess",
}

VAR_TYPES = {
    "T": "text",
    "N": "number",
    "D": "date",
    "LT": "list (text)",
    "LN": "list (number)",
    "LD": "list (date)",
    "DT": "dynamic table",
    "DL": "dynamic list",
    "DR": "dynamic rows",
    "F": "file",
    "TA": "text area",
}

STATUS = {"A": "active", "D": "deleted", "N": "inactive"}


def load_tpl(path: str | Path) -> Any:
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def tpl_file_to_markdown(path: str | Path) -> str:
    return tpl_to_markdown(load_tpl(path), source_name=Path(path).name)


def tpl_to_markdown(data: Any, source_name: str | None = None) -> str:
    exports = data if isinstance(data, list) else [data]
    parts: list[str] = []

    for export in exports:
        if not isinstance(export, dict):
            continue

        users = {u.get("user_id"): _user_name(u) for u in export.get("users") or []}

        for tproc in export.get("template_processes") or []:
            parts.append(_render_process(tproc, export, users, source_name))

    if not parts:
        raise ValueError("No template_processes found in .tpl file")

    return "\n\n".join(parts).strip() + "\n"


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _render_process(tproc: dict, export: dict, users: dict, source_name: str | None) -> str:
    name = _first(tproc, "tproc_name", "tproc_name_cs", "tproc_name_en") or "Unnamed process"
    out: list[str] = [f"# Process template: {name}"]

    meta = [
        ("Source file", source_name),
        ("Template ID", tproc.get("tproc_id")),
        ("Version", tproc.get("tproc_version")),
        ("Status", STATUS.get(tproc.get("tproc_status"), tproc.get("tproc_status"))),
        ("Owner", users.get(tproc.get("tproc_owner_user_id"))),
        ("Last changed", tproc.get("tproc_last_changed_date")),
        ("Last changed by", users.get(tproc.get("tproc_last_changed_by_user_id"))),
        ("Default case name", tproc.get("tproc_default_case_name")),
        ("Localized names", _localized(tproc, "tproc_name")),
    ]
    out.append(_bullets(meta))

    description = _first(tproc, "tproc_description", "tproc_description_cs", "tproc_description_en")
    if description:
        out.append(f"## Description\n\n{description}")
    if tproc.get("tproc_note"):
        out.append(f"## Note\n\n{tproc['tproc_note']}")

    out.extend(
        section
        for section in (
            _render_headers(tproc.get("headers") or []),
            _render_sections(tproc.get("template_sections") or []),
            _render_variables(tproc),
            _render_tasks(tproc),
            _render_links(tproc.get("template_links") or []),
            _render_events(export.get("events") or []),
            _render_roles(export.get("roles") or []),
            _render_orgstrs(export.get("orgstrs") or []),
            _render_dynamic_tables(export.get("dynamic_tables") or []),
            _render_prints(tproc.get("template_prints") or []),
            _render_custom_views(tproc.get("custom_views") or []),
            _render_calc_scripts(export.get("calculations_scripts") or []),
        )
        if section
    )

    return "\n\n".join(out)


def _render_headers(headers: list[dict]) -> str:
    if not headers:
        return ""
    lines = ["## Headers"]
    for h in headers:
        roles = ", ".join(r.get("role_name") for r in h.get("header_roles") or [] if r.get("role_name"))
        enabled = "enabled" if h.get("header_enabled") == "Y" else "disabled"
        line = f"- **{h.get('header_name')}** ({enabled}, code: {h.get('header_code')})"
        if roles:
            line += f" – roles: {roles}"
        lines.append(line)
    return "\n".join(lines)


def _render_sections(sections: list[dict]) -> str:
    if not sections:
        return ""
    lines = ["## Form sections"]
    for s in sections:
        lines.append(f"- {s.get('tsec_name')}{_paren(_localized(s, 'tsec_name'))}")
    return "\n".join(lines)


def _render_variables(tproc: dict) -> str:
    variables = tproc.get("template_variables") or []
    if not variables:
        return ""

    lovs = tproc.get("template_variable_lovs") or {}
    out = ["## Variables"]

    for v in sorted(variables, key=lambda x: str(x.get("tvar_name") or "")):
        name = v.get("tvar_name") or v.get("tvar_alias")
        vtype = VAR_TYPES.get(v.get("tvar_type"), v.get("tvar_type"))
        block = [f"### Variable: {name}"]
        block.append(
            _bullets(
                [
                    ("Type", vtype),
                    ("Label", _first(v, "tvar_label", "tvar_label_cs", "tvar_label_en")),
                    ("Localized names", _localized(v, "tvar_name")),
                    ("Description", _first(v, "tvar_tooltip", "tvar_tooltip_cs", "tvar_tooltip_en")),
                    ("Multiple values", "yes" if v.get("tvar_multi") == "Y" else None),
                    ("Shared", "yes" if v.get("tvar_is_shared") == "Y" else None),
                    ("Dynamic list", v.get("dlist_name")),
                    ("Default value", _first(v, "tvar_text_value", "tvar_number_value", "tvar_date_value")),
                ]
            )
        )

        values = _lov_values(lovs.get(str(v.get("tvar_id"))) or lovs.get(v.get("tvar_id")) or [])
        if values:
            block.append("Allowed values: " + "; ".join(values))

        columns = _table_columns(v.get("tvar_meta"))
        if columns:
            block.append("Table columns: " + "; ".join(columns))

        out.append("\n\n".join(b for b in block if b))

    return "\n\n".join(out)


def _render_tasks(tproc: dict) -> str:
    tasks = [t for t in tproc.get("template_tasks") or [] if t.get("ttask_is_deleted") != "Y"]
    if not tasks:
        return ""

    var_names = {v.get("tvar_id"): v.get("tvar_name") for v in tproc.get("template_variables") or []}
    out = ["## Tasks"]

    for t in tasks:
        block = [f"### Task: {t.get('ttask_name')}"]
        block.append(
            _bullets(
                [
                    ("Type", TASK_TYPES.get(t.get("ttask_type"), t.get("ttask_type"))),
                    ("Localized names", _localized(t, "ttask_name")),
                    ("Assigned role", t.get("ttask_assesment_role_name")),
                    ("Assigned org unit", t.get("ttask_assesment_orgstr_name")),
                    ("Reference user", t.get("ttask_reference_user")),
                    ("Mandatory", "yes" if t.get("ttask_duty") == "Y" else None),
                    ("Delegatable", "yes" if t.get("ttask_is_delegatable") == "Y" else None),
                    ("Rejectable", "yes" if t.get("ttask_is_rejectable") == "Y" else None),
                    ("Duration", t.get("ttask_duration")),
                    ("Due offset", t.get("ttask_due_offset")),
                    ("Event", t.get("ttask_event")),
                    ("Subprocess template ID", _positive(t.get("ttask_subprocess_tproc_id"))),
                    ("Email notification subject", t.get("ttask_enot_subject")),
                ]
            )
        )

        if t.get("ttask_description"):
            block.append(f"Description: {t['ttask_description']}")
        if t.get("ttask_instruction"):
            block.append(f"Instruction: {t['ttask_instruction']}")

        usages = [
            f"{var_names.get(u.get('tvar_id'), u.get('tvar_id'))} ({_usage(u.get('ttaskvarusg_usage'))})"
            for u in t.get("variable_usages") or []
        ]
        if usages:
            block.append("Form variables: " + ", ".join(usages))

        if t.get("ttask_js"):
            block.append("Form script:\n\n" + _code(t["ttask_js"], "javascript"))

        for calc in t.get("js_calculations") or []:
            if calc.get("ttjscalc_js"):
                block.append("Calculation script:\n\n" + _code(calc["ttjscalc_js"], "javascript"))

        out.append("\n\n".join(b for b in block if b))

    return "\n\n".join(out)


def _render_links(links: list[dict]) -> str:
    if not links:
        return ""
    lines = ["## Process flow (task links)"]
    for link in links:
        line = (
            f"- {link.get('ttasklink_from_ttask_name')} → {link.get('ttasklink_to_ttask_name')}"
            f" ({link.get('ttasklink_type') or 'link'})"
        )
        conditions = [
            f"{c.get('tcond_variable')} {c.get('tcond_operator')} {c.get('tcond_value')}"
            for c in link.get("conditions") or []
        ]
        if conditions:
            line += " if " + " and ".join(conditions)
        lines.append(line)
    return "\n".join(lines)


def _render_events(events: list[dict]) -> str:
    if not events:
        return ""
    lines = ["## Events"]
    for e in events:
        rules = [f"{r.get('rdef_type')}: {r.get('rdef_value')}" for r in e.get("rules") or []]
        line = f"- **{e.get('evedef_name')}**"
        if e.get("evedef_description"):
            line += f" – {e['evedef_description']}"
        if rules:
            line += " (rules: " + "; ".join(rules) + ")"
        lines.append(line)
    return "\n".join(lines)


def _render_roles(roles: list[dict]) -> str:
    names = [r.get("role_name") for r in roles if r.get("role_name")]
    return "## Roles\n\n" + "\n".join(f"- {n}" for n in names) if names else ""


def _render_orgstrs(orgstrs: list[dict]) -> str:
    if not orgstrs:
        return ""
    lines = ["## Organization units"]
    for o in orgstrs:
        line = f"- {o.get('orgstr_name')}"
        if o.get("manager_user_name"):
            line += f" (manager: {o['manager_user_name']})"
        lines.append(line)
    return "\n".join(lines)


def _render_dynamic_tables(tables: list[dict]) -> str:
    if not tables:
        return ""
    out = ["## Dynamic tables"]
    for table in tables:
        cols = [c.get("dlc_name") for c in table.get("dll_cols") or []]
        block = [f"### Dynamic table: {table.get('dll_name')}"]
        if cols:
            block.append("Columns: " + ", ".join(str(c) for c in cols))
        rows = table.get("dll_values") or []
        if rows:
            rendered = []
            for row in rows[:MAX_DYNAMIC_TABLE_ROWS]:
                cells = [str(row.get(f"col_{i + 1}")) for i in range(len(cols)) if row.get(f"col_{i + 1}") is not None]
                rendered.append(" | ".join(cells) if cells else str(row.get("dlv_value")))
            if len(rows) > MAX_DYNAMIC_TABLE_ROWS:
                rendered.append(f"... ({len(rows) - MAX_DYNAMIC_TABLE_ROWS} more rows)")
            block.append("Values:\n" + "\n".join(f"- {r}" for r in rendered))
        out.append("\n\n".join(block))
    return "\n\n".join(out)


def _render_prints(prints: list[dict]) -> str:
    active = [p for p in prints if p.get("prnt_status") != "D"]
    if not active:
        return ""
    return "## Print templates\n\n" + "\n".join(f"- {p.get('prnt_name')}" for p in active)


def _render_custom_views(views: list[dict]) -> str:
    active = [v for v in views if v.get("cv_is_deleted") != "Y"]
    if not active:
        return ""
    return "## Custom views (reports)\n\n" + "\n".join(f"- {v.get('cv_name')}" for v in active)


def _render_calc_scripts(scripts: list[dict]) -> str:
    if not scripts:
        return ""
    out = ["## Calculation scripts"]
    for s in scripts:
        name = _first(s, "name", "cs_name", "script_name") or "script"
        code = _first(s, "js", "cs_js", "script")
        out.append(f"### Script: {name}" + (f"\n\n{_code(code, 'javascript')}" if code else ""))
    return "\n\n".join(out)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _user_name(user: dict) -> str | None:
    return _first(user, "user_display_name", "user_full_name", "user_name")


def _first(obj: dict, *keys: str) -> Any:
    for key in keys:
        value = obj.get(key)
        if value not in (None, ""):
            return value
    return None


def _localized(obj: dict, prefix: str) -> str | None:
    pairs = []
    for key, value in obj.items():
        if key.startswith(prefix + "_") and value not in (None, ""):
            lang = key[len(prefix) + 1 :]
            if len(lang) == 2:
                pairs.append(f"{lang}: {value}")
    return ", ".join(pairs) or None


def _bullets(items: Iterable[tuple[str, Any]]) -> str:
    return "\n".join(f"- {label}: {value}" for label, value in items if value not in (None, ""))


def _paren(text: str | None) -> str:
    return f" ({text})" if text else ""


def _positive(value: Any) -> Any:
    return value if isinstance(value, int) and value > 0 else None


def _usage(code: str | None) -> str:
    return {"M": "mandatory", "W": "writable", "R": "read-only", "H": "hidden"}.get(code or "", code or "?")


def _lov_values(lovs: list[dict]) -> list[str]:
    values = []
    for lov in lovs:
        value = _first(lov, "tvarlov_text_value", "tvarlov_number_value", "tvarlov_date_value")
        if value is not None:
            values.append(str(value))
    if len(values) > MAX_LOV_VALUES:
        values = values[:MAX_LOV_VALUES] + [f"... ({len(values) - MAX_LOV_VALUES} more)"]
    return values


def _table_columns(meta: Any) -> list[str]:
    """Extract column captions from a dynamic-rows variable's ``tvar_meta``."""
    if not meta:
        return []
    try:
        meta_obj = json.loads(meta) if isinstance(meta, str) else meta
        definition = meta_obj.get("tableDefinition")
        if isinstance(definition, str):
            definition = json.loads(definition)
        columns = (definition or {}).get("columns") or []
    except (ValueError, AttributeError, TypeError):
        return []
    return [
        f"{c.get('caption') or c.get('name')} ({c.get('type')})" if c.get("type") else str(c.get("caption") or c.get("name"))
        for c in columns
        if isinstance(c, dict)
    ]


def _code(code: str, lang: str) -> str:
    code = code.strip()
    if len(code) > MAX_CODE_CHARS:
        code = code[:MAX_CODE_CHARS] + f"\n// ... truncated ({len(code) - MAX_CODE_CHARS} more chars)"
    return f"```{lang}\n{code.replace('```', '` ` `')}\n```"
