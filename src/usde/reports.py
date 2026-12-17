"""Experiment reports in Markdown, JSON and HTML.

The HTML report is built from escaped text only: no scripts, no inline event handlers,
no external resources. Every number in a report comes from the stored experiment and
result records.
"""

from __future__ import annotations

import html
import json
from typing import Any

from .schemas import CandidateEquation, DiscoveryResult, Experiment

CANDIDATE_LABEL = "candidate (not a verified UNDE model)"


def _fmt(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}g}"


def _recommended(result: DiscoveryResult) -> CandidateEquation | None:
    return next((c for c in result.candidates if c.id == result.recommended_id), None)


def sections(exp: Experiment, result: DiscoveryResult | None, profile_md: str | None = None) -> list[tuple[str, str]]:
    """The report as (heading, Markdown body) pairs."""
    cfg = exp.configuration
    obj = cfg.objective
    out: list[tuple[str, str]] = []
    goal = f"Task: **{obj.task}**, engine **{cfg.engine_id}**."
    if obj.target:
        goal += f" Target `{obj.target}`"
        if obj.inputs:
            goal += " from " + ", ".join(f"`{v}`" for v in obj.inputs)
        goal += "."
    if obj.states:
        goal += " States: " + ", ".join(f"`{s}`" for s in obj.states) + "."
    out.append(("Objective", goal + f"\n\nExperiment `{exp.id}` ({exp.name or 'unnamed'}), status **{exp.status}**."))
    out.append(("Dataset", f"Dataset `{cfg.dataset.dataset_id}`, version `{cfg.dataset.version}` "
                           "(the SHA-256 of the imported bytes)."))
    out.append(("Data quality", profile_md.strip() if profile_md else
                "No profile was attached to this report; run `usde dataset profile` for one."))
    if cfg.engine_id in ("D22", "D27"):
        split_line = (f"- split: blocked by time; fitting block = first {cfg.options.get('split', 0.75)} of the "
                      "distinct observation times, the rest held out")
    elif cfg.engine_id == "D21":
        split_line = "- split: none (compatibility is a filter, nothing is fitted)"
    elif cfg.engine_id == "D15":
        split_line = "- split: none (every node regression uses all samples; see the result's split summary)"
    elif cfg.engine_id in ("D12", "D14"):
        split_line = "- split: blocked by time (60/20/20 train/validation/test)"
    else:
        split_line = (f"- split: {cfg.split} (60/20/20 train/validation/test)"
                      + (f" along `{cfg.split_variable}`" if cfg.split_variable else ""))
    method = [split_line,
              f"- seed: {cfg.seed}", f"- time limit: {cfg.time_limit_s:g} s",
              f"- backends requested: {', '.join(cfg.backends) or 'engine default'}"]
    if cfg.options:
        method.append(f"- options: `{json.dumps(cfg.options, sort_keys=True)}`")
    if result is not None:
        method.append(f"- ranking rule: {result.ranking_rule}")
        for b in result.backends:
            method.append(f"- backend `{b.backend}`: {b.status}, {b.n_candidates} candidates, "
                          f"{b.seconds:.2f} s" + (f" ({b.message})" if b.message else ""))
    out.append(("Method", "\n".join(method)))
    if result is None:
        out.append(("Result", f"No result: {exp.error or exp.status}."))
        out.append(("Reproducibility", _repro(exp)))
        return out

    arena = result.details.get("arena")
    if isinstance(arena, dict):
        out.extend(_arena_sections(arena, result))
        out.append(("Reproducibility", _repro(exp, result)))
        return out

    rows = ["| | equation | complexity | validation RMSE | front | selection rate |",
            "|---|---|---|---|---|---|"]
    for c in sorted(result.candidates, key=lambda c: (not c.on_pareto_front, c.complexity))[:40]:
        mark = "**rec.**" if c.recommended else ""
        lhs = f"{c.lhs} = " if c.lhs else ""
        rows.append(f"| {mark} | `{lhs}{c.infix}` | {c.complexity} | {_fmt(c.metrics.rmse_validation)} | "
                    f"{'yes' if c.on_pareto_front else ''} | {_fmt(c.selection_rate, 3)} |")
    out.append(("Candidates", f"All equations below are **{CANDIDATE_LABEL}**.\n\n" + "\n".join(rows)))

    rec = _recommended(result)
    if rec is None:
        out.append(("Recommended equation", "No candidate was recommended."))
    else:
        lhs = rec.lhs or (obj.target or "y")
        body = [f"$$ {lhs} = {rec.latex} $$", "", f"`{lhs} = {rec.infix}` — evidence status: **{CANDIDATE_LABEL}**."]
        if rec.units_consistent is not None or rec.units_note:
            body.append(f"\nUnits: {rec.units_note or rec.units_consistent}.")
        out.append(("Recommended equation", "\n".join(body)))
        prow = ["| constant | value | interval | fixed |", "|---|---|---|---|"]
        for p in rec.parameters:
            interval = f"[{_fmt(p.low)}, {_fmt(p.high)}]" if p.low is not None or p.high is not None else "n/a"
            prow.append(f"| {p.name} | {_fmt(p.value, 6)} | {interval} | {'yes' if p.fixed else 'no'} |")
        res = rec.residuals
        rtext = "No residual diagnostics."
        if res is not None:
            rtext = (f"Shapiro–Wilk p = {_fmt(res.shapiro_p)}, lag-1 autocorrelation = "
                     f"{_fmt(res.lag1_autocorrelation)}, Spearman(|residual|, fitted) = "
                     f"{_fmt(res.heteroscedasticity_rho)} (p = {_fmt(res.heteroscedasticity_p)})."
                     + ("".join(f" {n}" for n in res.notes)))
        out.append(("Constants and residuals", "\n".join(prow) + "\n\n" + rtext))
        m = rec.metrics
        out.append(("Held-out test", f"Test rows were scored once, after ranking. Test RMSE {_fmt(m.rmse_test)}, "
                                     f"R² {_fmt(m.r2_test)}, n = {m.n_test}. Validation RMSE "
                                     f"{_fmt(m.rmse_validation)}, n = {m.n_validation}; training n = {m.n_train}."))
    lim = [f"- **{w.severity}** `{w.code}`: {w.message}" for w in result.warnings]
    lim.append("- A discovered equation describes this dataset; it is a candidate for further testing, "
               "not a verified mechanism and not a UNDE model.")
    if result.extrapolation:
        lim.append(f"- extrapolation: `{json.dumps(result.extrapolation, sort_keys=True, default=str)[:600]}`")
    out.append(("Limitations", "\n".join(lim)))
    out.append(("Follow-up", "- Test the recommended equation on data not used here (another period, site or "
                             "experiment).\n- Check that its terms have a mechanistic interpretation and "
                             "consistent units.\n- Rerun with another seed (`usde experiments rerun`) to "
                             "check stability."))
    out.append(("Reproducibility", _repro(exp, result)))
    return out


def _arena_sections(arena: dict[str, Any], result: DiscoveryResult) -> list[tuple[str, str]]:
    """Report sections of a model-arena (D27) result: one table, the rule, no composite score."""
    rows = ["| rank | contestant | model | held-out RMSE | fitting-block RMSE | parameters | warnings |",
            "|---|---|---|---|---|---|---|"]
    ok = sorted((r for r in arena.get("rows", []) if r.get("status") == "ok"), key=lambda r: r.get("rank", 0))
    for r in ok:
        tie = " (not distinguishable from the best)" if r.get("tied_with_best") and r.get("rank", 1) > 1 else ""
        rows.append(f"| {r.get('rank')} | `{r['contestant']}` | `{str(r.get('model', ''))[:200]}` | "
                    f"{_fmt(r.get('rmse_held_out'))}{tie} | {_fmt(r.get('rmse_fit'))} | {r.get('n_params', '')} | "
                    f"{', '.join(r.get('warnings') or [])} |")
    failed = [f"- `{r['contestant']}`: {r.get('error', 'failed')}" for r in arena.get("rows", [])
              if r.get("status") != "ok"]
    body = (f"Target `{arena.get('target')}`; fitted on observations up to t = {_fmt(arena.get('t_split'))}, "
            f"scored on the rest by {arena.get('metric')}. Every model here is a **{CANDIDATE_LABEL}** "
            "or a calibrated reference model; the ranking is not evidence that any of them is correct.\n\n"
            + "\n".join(rows))
    if failed:
        body += "\n\nNot ranked:\n" + "\n".join(failed)
    lim = [f"- **{w.severity}** `{w.code}`: {w.message}" for w in result.warnings]
    return [("Arena", body), ("Limitations", "\n".join(lim))]


def _repro(exp: Experiment, result: DiscoveryResult | None = None) -> str:
    p = exp.provenance
    lines = [f"- experiment `{exp.id}`" + (f", rerun of `{exp.rerun_of}`" if exp.rerun_of else ""),
             f"- result SHA-256: `{exp.result_sha256 or 'none'}`"]
    if p is not None:
        lines.append(f"- python {p.python} on {p.platform}")
        lines.append(f"- git commit `{p.git_commit or 'unknown'}`")
        lines.append("- packages: " + ", ".join(f"{k} {v}" for k, v in sorted(p.packages.items())))
    lines.append(f"- rerun: `usde experiments rerun {exp.id}`")
    return "\n".join(lines)


def render_markdown(exp: Experiment, result: DiscoveryResult | None, profile_md: str | None = None) -> str:
    parts = [f"# USDE experiment report: {exp.name or exp.id}", ""]
    for head, body in sections(exp, result, profile_md):
        parts += [f"## {head}", "", body, ""]
    return "\n".join(parts)


def render_json(exp: Experiment, result: DiscoveryResult | None) -> dict[str, Any]:
    return {"experiment": exp.model_dump(mode="json"),
            "result": None if result is None else result.model_dump(mode="json"),
            "label": CANDIDATE_LABEL}


def _md_inline_to_html(text: str) -> str:
    """Escape, then turn `code` and **bold** into tags (the only markup produced above)."""
    out = []
    for i, seg in enumerate(html.escape(text, quote=True).split("`")):
        if i % 2:
            out.append(f"<code>{seg}</code>")
        else:
            bits = seg.split("**")
            out.append("".join(f"<strong>{b}</strong>" if j % 2 else b for j, b in enumerate(bits)))
    return "".join(out)


def _body_to_html(body: str) -> str:
    lines = body.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows if not set(r) <= set("|-: ")]
            out.append("<table>")
            for k, r in enumerate(cells):
                tag = "th" if k == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{_md_inline_to_html(c)}</{tag}>" for c in r) + "</tr>")
            out.append("</table>")
            continue
        if line.startswith("- "):
            out.append("<ul>")
            while i < len(lines) and lines[i].startswith("- "):
                out.append(f"<li>{_md_inline_to_html(lines[i][2:])}</li>")
                i += 1
            out.append("</ul>")
            continue
        if line.startswith("$$"):
            out.append(f"<pre class=\"math\">{html.escape(line.strip('$ '))}</pre>")
        elif line.startswith("#"):
            out.append(f"<h3>{_md_inline_to_html(line.lstrip('# '))}</h3>")
        elif line.strip():
            out.append(f"<p>{_md_inline_to_html(line)}</p>")
        i += 1
    return "\n".join(out)


def render_html(exp: Experiment, result: DiscoveryResult | None, profile_md: str | None = None) -> str:
    title = html.escape(f"USDE experiment report: {exp.name or exp.id}")
    parts = ["<!DOCTYPE html>", "<html lang=\"en\"><head><meta charset=\"utf-8\">",
             "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
             f"<title>{title}</title>",
             "<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;"
             "line-height:1.5}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.25rem .5rem;"
             "text-align:left}code,pre{background:#f4f4f4}</style></head><body>", f"<h1>{title}</h1>"]
    for head, body in sections(exp, result, profile_md):
        parts.append(f"<h2>{html.escape(head)}</h2>")
        parts.append(_body_to_html(body))
    parts.append("</body></html>")
    return "\n".join(parts)
