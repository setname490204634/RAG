import json

import pytest

from src.rag.ingest.tpl_converter import MAX_CODE_CHARS, tpl_file_to_markdown, tpl_to_markdown


def _export(**process_overrides):
    process = {
        "tproc_id": 1,
        "tproc_version": 2,
        "tproc_name": "BPM | Projekt",
        "tproc_status": "A",
        "tproc_owner_user_id": 10,
        "tproc_description": "Projektový proces",
        "template_sections": [{"tsec_name": "General", "tsec_name_cs": "Obecné"}],
        "template_variables": [
            {"tvar_id": 7, "tvar_name": "Typ reportu", "tvar_type": "LT", "tvar_tooltip": "Oficiální nebo interní"},
            {
                "tvar_id": 8,
                "tvar_name": "members",
                "tvar_type": "DR",
                "tvar_meta": json.dumps(
                    {"tableDefinition": json.dumps({"columns": [{"name": "Name", "caption": "Jméno", "type": "DL"}]})}
                ),
            },
        ],
        "template_variable_lovs": {"7": [{"tvarlov_text_value": "Oficiální"}, {"tvarlov_text_value": "Interní"}]},
        "template_tasks": [
            {
                "ttask_name": "Edit",
                "ttask_type": "W",
                "ttask_is_deleted": "N",
                "ttask_js": "x" * (MAX_CODE_CHARS + 10),
                "variable_usages": [{"tvar_id": 7, "ttaskvarusg_usage": "M"}],
            },
            {"ttask_name": "Gone", "ttask_type": "W", "ttask_is_deleted": "Y"},
        ],
        "template_links": [
            {
                "ttasklink_from_ttask_name": "Start",
                "ttasklink_to_ttask_name": "Edit",
                "ttasklink_type": "AND",
                "conditions": [{"tcond_variable": "Typ reportu", "tcond_operator": "eq", "tcond_value": "Oficiální"}],
            }
        ],
    }
    process.update(process_overrides)
    return [
        {
            "template_processes": [process],
            "users": [{"user_id": 10, "user_display_name": "Jan Novák"}],
            "roles": [{"role_name": "Sales"}],
            "dynamic_tables": [
                {"dll_name": "Typy", "dll_cols": [{"dlc_name": "Typ"}], "dll_values": [{"col_1": "SLA"}]}
            ],
        }
    ]


def test_renders_core_template_content():
    md = tpl_to_markdown(_export(), source_name="x.tpl")

    assert md.startswith("# Process template: BPM | Projekt")
    assert "- Owner: Jan Novák" in md
    assert "Projektový proces" in md
    assert "### Variable: Typ reportu" in md
    assert "Allowed values: Oficiální; Interní" in md
    assert "Table columns: Jméno (DL)" in md
    assert "Form variables: Typ reportu (mandatory)" in md
    assert "Start → Edit (AND) if Typ reportu eq Oficiální" in md
    assert "- Sales" in md
    assert "- SLA" in md
    assert "Gone" not in md
    assert "truncated (10 more chars)" in md


def test_reads_utf8_bom_file(tmp_path):
    path = tmp_path / "t.tpl"
    path.write_text(json.dumps(_export(), ensure_ascii=False), encoding="utf-8-sig")

    assert "BPM | Projekt" in tpl_file_to_markdown(path)


def test_rejects_file_without_processes():
    with pytest.raises(ValueError):
        tpl_to_markdown([{"users": []}])
