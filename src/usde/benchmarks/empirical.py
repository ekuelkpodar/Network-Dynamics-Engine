"""Empirical demonstration: one wave of weekly COVID-19 cases in Washington State.

Data: CDC, "Weekly United States COVID-19 Cases and Deaths by State - ARCHIVED"
(data.cdc.gov dataset ``pwn4-m3yp``), the rows for ``state=WA``, stored unchanged in
``data/empirical/cdc_covid_weekly_wa.csv``. Licence: Public Domain U.S. Government
(the dataset's own metadata on data.cdc.gov). See ``data/empirical/README.md``.

The demonstration cuts one wave (:data:`WINDOW`), stores it as a USDE dataset and runs
D11, D12, D22 and the D27 arena through the experiment store, so every number in the
written report comes from those runs. A fit to one empirical dataset is not empirical
validation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

#: the stored CDC slice and its SHA-256 (checked before use)
DATA_FILE = Path(__file__).resolve().parents[3] / "data" / "empirical" / "cdc_covid_weekly_wa.csv"
DATA_SHA256 = "da071b97001003cec8e321dd53a93afb5e14055619d6888411df59c64d168876"
#: the wave: weeks ending on these dates, inclusive (USDE decision D-20)
WINDOW = (date(2021, 12, 8), date(2022, 3, 30))
#: nominal population for the SIR fits. With incidence observed through a reporting
#: fraction rho, N and rho enter only as the product N * rho; it is that product (the
#: reported-case pool of the wave) that the fit determines, not N (decision D-20)
NOMINAL_N = 10_000_000
#: D22 options shared by the calibration and the arena's SIR contestant
CALIBRATION: dict[str, Any] = {
    "model": "reference:km-sir", "observed": {"cases": "incidence"}, "population": NOMINAL_N,
    "fit_rho": True, "noise": "negative-binomial", "fit_dispersion": True, "step": 7, "split": 0.75,
}


def load_wave(path: Path = DATA_FILE) -> list[tuple[int, int, str]]:
    """``(day, new_cases, end_date)`` for the weeks in :data:`WINDOW`; day 0 is the first week's end."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError(f"{path} does not match the stored CDC slice (SHA-256 differs)")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    out: list[tuple[int, int, str]] = []
    for r in rows:
        end = date.fromisoformat(r["end_date"][:10])
        if WINDOW[0] <= end <= WINDOW[1]:
            if r["state"] != "WA":
                raise ValueError(f"unexpected state {r['state']!r}")
            out.append(((end - WINDOW[0]).days, int(float(r["new_cases"])), end.isoformat()))
    return out


def load_full(path: Path = DATA_FILE) -> list[tuple[int, int, str]]:
    """Every week of the stored slice, ``(day, new_cases, end_date)``; day 0 is the first week's end."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError(f"{path} does not match the stored CDC slice (SHA-256 differs)")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    first = date.fromisoformat(rows[0]["end_date"][:10])
    return [((date.fromisoformat(r["end_date"][:10]) - first).days, int(float(r["new_cases"])), r["end_date"][:10])
            for r in rows]


def _csv(wave: list[tuple[int, int, str]]) -> bytes:
    return ("t,cases\n" + "".join(f"{d},{c}\n" for d, c, _ in wave)).encode()


def run(progress: Callable[[str], None] = lambda m: None, root: Path | None = None) -> dict[str, Any]:
    """Run D11, D12, D22 and D27 on the wave; return their stored results and provenance."""
    from ..discovery.base import RunContext
    from ..experiments import ExperimentStore
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    wave = load_wave()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(root) if root is not None else Path(tmp)
        exps = ExperimentStore(base)
        _, ver = exps.datasets.import_bytes(
            _csv(wave), "cdc-wa-omicron.csv", dataset_id="cdc-wa-omicron",
            description="CDC weekly new COVID-19 cases, Washington State, weeks ending 2021-12-08 to 2022-03-30; "
                        "t = days since the first week's end",
            provenance={"source": "data.cdc.gov pwn4-m3yp, state=WA", "licence": "Public Domain U.S. Government"})
        ref = DatasetRef(dataset_id="cdc-wa-omicron", version=ver.version)
        full = load_full()
        _, fver = exps.datasets.import_bytes(
            _csv(full), "cdc-wa-full.csv", dataset_id="cdc-wa-full",
            description="CDC weekly new COVID-19 cases, Washington State, every week of the archived series",
            provenance={"source": "data.cdc.gov pwn4-m3yp, state=WA", "licence": "Public Domain U.S. Government"})
        fref = DatasetRef(dataset_id="cdc-wa-full", version=fver.version)
        configs = {
            "D11": DiscoveryConfiguration(
                engine_id="D11", dataset=ref, split="blocked", seed=0, time_limit_s=600.0,
                objective=DiscoveryObjective(task="symbolic-regression", target="cases", inputs=["t"]),
                backends=["templates", "sparse"]),
            "D12": DiscoveryConfiguration(
                engine_id="D12", dataset=ref, split="blocked", seed=0, time_limit_s=600.0,
                objective=DiscoveryObjective(task="dynamics", time_column="t", states=["cases"])),
            "D11-full": DiscoveryConfiguration(
                engine_id="D11", dataset=fref, split="blocked", seed=0, time_limit_s=600.0,
                objective=DiscoveryObjective(task="symbolic-regression", target="cases", inputs=["t"]),
                backends=["templates", "sparse"]),
            "D12-full": DiscoveryConfiguration(
                engine_id="D12", dataset=fref, split="blocked", seed=0, time_limit_s=600.0,
                objective=DiscoveryObjective(task="dynamics", time_column="t", states=["cases"])),
            "D22": DiscoveryConfiguration(
                engine_id="D22", dataset=ref, split="blocked", seed=0, time_limit_s=1200.0,
                objective=DiscoveryObjective(task="calibration", time_column="t"), options=dict(CALIBRATION)),
            "D27": DiscoveryConfiguration(
                engine_id="D27", dataset=ref, split="blocked", seed=0, time_limit_s=1800.0,
                objective=DiscoveryObjective(task="model-selection", time_column="t", target="cases"),
                options={"contestants": ["d11", "d12", "reference:km-sir"], "split": 0.75,
                         "calibration": {k: v for k, v in CALIBRATION.items() if k not in ("model", "split")}}),
        }
        out: dict[str, Any] = {"wave": wave, "full": full, "dataset_version": ver.version,
                               "full_version": fver.version, "runs": {}}
        for eid, cfg in configs.items():
            progress(f"empirical: {eid}")
            t0 = time.monotonic()
            exp = exps.create(cfg, name=f"empirical {eid}")
            done = exps.execute(exp.id, RunContext())
            entry: dict[str, Any] = {"status": done.status, "error": done.error,
                                     "seconds": round(time.monotonic() - t0, 1)}
            if done.status == "succeeded":
                entry["result"] = exps.result(exp.id)
                entry["provenance"] = done.provenance
            out["runs"][eid] = entry
        return out


def _f(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def to_markdown(out: dict[str, Any]) -> str:
    """The report; every number is read from ``out``."""
    wave = out["wave"]
    lines = [
        "## Data",
        "",
        f"{len(wave)} weekly counts of new cases, weeks ending {wave[0][2]} to {wave[-1][2]} "
        f"(t = 0 to {wave[-1][0]} days); peak {max(c for _, c, _ in wave)} cases in the week ending "
        f"{max(wave, key=lambda w: w[1])[2]}. Dataset version `{out['dataset_version'][:12]}`.",
        "",
        f"The full series has {len(out['full'])} weeks ({out['full'][0][2]} to {out['full'][-1][2]}, several "
        f"waves), dataset version `{out['full_version'][:12]}`; it is used only to show D11 and D12 on real "
        "data, because one weekly wave has fewer rows than they need.",
        "",
    ]
    for eid, title in (("D11", "Symbolic regression (D11) on the wave: cases = f(t)"),
                       ("D12", "System identification (D12) on the wave: d(cases)/dt = f(cases)"),
                       ("D11-full", "Symbolic regression (D11) on the full series: cases = f(t)"),
                       ("D12-full", "System identification (D12) on the full series: d(cases)/dt = f(cases)"),
                       ("D22", "Calibration (D22): Kermack–McKendrick SIR, incidence observed"),
                       ("D27", "Arena (D27)")):
        run_ = out["runs"][eid]
        lines += [f"## {title}", ""]
        if run_["status"] != "succeeded":
            lines += [f"Run {run_['status']} (the engine refused or failed; this is the result): {run_['error']}", ""]
            continue
        res = run_["result"]
        warn = ", ".join(sorted({w.code for w in res.warnings})) or "none"
        lines.append(f"Runtime {run_['seconds']} s. Warnings: {warn}.")
        lines.append("")
        if eid.startswith(("D11", "D12")):
            rec = next((c for c in res.candidates if c.id == res.recommended_id), None)
            if rec is None:
                lines += ["No recommended candidate.", ""]
                continue
            lines += [f"Recommended: `{(rec.lhs + ' = ') if rec.lhs else ''}{rec.infix}` "
                      f"(complexity {rec.complexity}); held-out RMSE {_f(rec.metrics.rmse_test)}, "
                      f"n_test {rec.metrics.n_test}.", ""]
        elif eid == "D22":
            d = res.details
            cal = d["calibration"]
            est = {p["name"]: p for p in cal["parameters"]}
            lines += ["| parameter | estimate | low | high | method |", "|---|---|---|---|---|"]
            for p in cal["parameters"]:
                lines.append(f"| {p['name']} | {_f(p['value'])} | {_f(p.get('low'))} | {_f(p.get('high'))} | "
                             f"{p.get('method', '')} |")
            lines.append("")
            rho = next((p for n, p in est.items() if n == "rho" or n.endswith(".rho")), None)
            if rho is not None and rho.get("value") is not None:
                lines.append(f"Reported-case pool N × rho = {_f(NOMINAL_N * rho['value'])} "
                             f"(N = {NOMINAL_N} is nominal; only the product is determined).")
            if "beta" in est and "gamma" in est:
                lines.append(f"beta / gamma = {_f(est['beta']['value'] / est['gamma']['value'])} "
                             "(the basic reproduction number of this model if the whole pool were susceptible).")
            ident = d["identifiability"]
            lines.append(f"Flat profiles: {', '.join(ident.get('flat', [])) or 'none'}.")
            fc = d["forecast"]
            pr = d["predictive"]
            lines.append(f"Held-out forecast (weeks after t = {_f(fc.get('t_split'))}): RMSE "
                         f"{_f(fc['error'].get('rmse'))}, relative RMSE {_f(fc['error'].get('relative_rmse'))}; "
                         f"share of held-out points inside the 90 % predictive band: {_f(pr.get('coverage'))} "
                         f"(of {fc['error'].get('n')} points).")
            r = res.candidates[0].residuals if res.candidates else None
            if r is not None:
                lines.append(f"Residuals on the fitting block: Shapiro–Wilk p = {_f(r.shapiro_p)}, lag-1 "
                             f"autocorrelation = {_f(r.lag1_autocorrelation)}.")
            lines.append("")
        else:
            a = res.details["arena"]
            lines += [f"Split at t = {_f(a['t_split'])}; metric: {a['metric']}.", "",
                      "| rank | contestant | model | held-out RMSE | fitting RMSE | n_params |",
                      "|---|---|---|---|---|---|"]
            for row in a["rows"]:
                lines.append(f"| {_f(row.get('rank'))} | {row['contestant']} | {row.get('model') or row.get('error', '')}"
                             f" | {_f(row.get('rmse_held_out'))} | {_f(row.get('rmse_fit'))} | "
                             f"{_f(row.get('n_params'))} |")
            lines.append("")
    return "\n".join(lines)


def main(path: Path, progress: Callable[[str], None] = lambda m: None) -> None:
    """Run the demonstration and write the report to ``path``."""
    from ..experiments import provenance

    prov = provenance()
    out = run(progress)
    head = (
        "# Empirical demonstration: one COVID-19 wave in Washington State\n\n"
        f"Generated by `usde demo empirical` on {prov.created[:10]} (git commit "
        f"`{(prov.git_commit or 'unknown')[:12]}`, Python {prov.python}). Every number below comes from that run.\n\n"
        "**A fit to one empirical dataset is not empirical validation.** The SIR model here ignores "
        "immunity from earlier waves and vaccination, changes in testing and behaviour, and the "
        "network of contacts; a good fit does not show that it is the mechanism.\n\n"
        "Source: CDC, *Weekly United States COVID-19 Cases and Deaths by State - ARCHIVED* "
        "(data.cdc.gov, dataset `pwn4-m3yp`), rows for Washington State; public domain (U.S. Government). "
        "Credit: CDC COVID-19 Response. Use of these data does not imply endorsement by CDC. "
        "The data are available free of charge on data.cdc.gov.\n\n"
        "Window and nominal population: USDE decision D-20.\n\n")
    path.write_text(head + to_markdown(out), encoding="utf-8")
