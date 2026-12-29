"""Fills the report template with numbers from summary.json.

No result number is typed by hand in the report. The template says, for example,
{{groups.random.primary_speed.median|.3f}} and this module looks the value up.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

PLACEHOLDER = re.compile(r"\{\{([^}|]+)\|([^}]+)\}\}")


def format_p(p: float) -> str:
    """p values as 0.012 or 3.1e-08."""
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def fill(template: str, summary: dict) -> str:
    def value(match: re.Match) -> str:
        node = summary
        for key in match.group(1).strip().split("."):
            # Keys such as "0.5" contain a dot, so "~" stands for "." inside one key.
            node = node[key.replace("~", ".")]
        spec = match.group(2).strip()
        if node is None:
            return "n/a"
        if spec == "p":
            return format_p(node)
        return format(100 * node if spec.endswith("%") else node, spec.rstrip("%")) \
            + ("%" if spec.endswith("%") else "")
    return PLACEHOLDER.sub(value, template)


def robustness_table(cells: pd.DataFrame) -> str:
    """The sweep as a Markdown table, one row per cell."""
    names = ("random", "fixed20", "fixed12")
    lines = ["| Learning rate | g | Extra updates | Failed (R / F20 / F12) | Lost again (R / F20 / F12) "
             "| Median movement (R / F20 / F12) | Delta F20 | Delta F12 | Effect |",
             "|---|---|---|---|---|---|---|---|---|"]

    def number(x: float, spec: str) -> str:
        return "n/a" if pd.isna(x) else format(x, spec)

    for _, c in cells.iterrows():
        failed = " / ".join(str(c[f"failed_{n}"]) for n in names)
        lost = " / ".join(str(c[f"lost_{n}"]) for n in names)
        speed = " / ".join(number(c[f"speed_{n}"], ".3f") for n in names)
        lines.append(f"| {c.learning_rate:g} | {c.g:g} | {c.extra_updates} | {failed} | {lost} | {speed} "
                     f"| {number(c.delta_fixed20, '.2f')} | {number(c.delta_fixed12, '.2f')} | {c.effect} |")
    return "\n".join(lines)


def build(root: Path, results: Path, write_to_project: bool) -> None:
    """Render report and README from their templates. Runs that go to another folder
    (quick mode, clean rerun) keep their copies there."""
    summary = json.loads((results / "summary.json").read_text())
    table = robustness_table(pd.read_csv(results / "robustness_cells.csv"))
    for template, target in ((root / "report" / "report.template.md", root / "report" / "report.md"),
                             (root / "report" / "README.template.md", root / "README.md")):
        if template.exists():
            text = template.read_text(encoding="utf-8").replace("{{ROBUSTNESS_TABLE}}", table)
            text = fill(text, summary)
            path = target if write_to_project else results / target.name
            path.write_text(text, encoding="utf-8")
