"""Command line interface: ``unde --help``."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from .toolkit.cli import app as lab_app

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="UNDE: dynamics and extreme events on complex networks.")
models_app = typer.Typer(no_args_is_help=True, help="Browse the model registry.")
app.add_typer(models_app, name="models")
app.add_typer(lab_app, name="lab")


def _pairs(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"expected name=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _graph(spec: str, graph_seed: int | None) -> Any:
    """``generator:arg=value,arg=value`` or a path to an edge list."""
    import unde

    if spec == "none":
        return None
    if ":" not in spec and Path(spec).exists():
        return unde.graphs.read_edgelist(spec)
    name, _, rest = spec.partition(":")
    if name not in unde.graphs.GENERATORS:
        raise typer.BadParameter(f"unknown generator {name!r}; choose from {sorted(unde.graphs.GENERATORS)}")
    args = _pairs(rest.split(",") if rest else [])
    if graph_seed is not None:
        args["seed"] = graph_seed
    return unde.graphs.GENERATORS[name](**args)


@models_app.command("list")
def models_list(
    text: Annotated[str, typer.Argument(help="Text to search for in names and mechanisms.")] = "",
    engine: Annotated[str | None, typer.Option(help="Engine code, e.g. E1.")] = None,
    family: Annotated[str | None, typer.Option(help="Family letter or name.")] = None,
    implemented: Annotated[bool, typer.Option(help="Only models that can be run.")] = False,
) -> None:
    """List registry models."""
    import unde

    done = {s.id for s in unde.models.implemented()}
    for m in unde.models.search(text, engine=engine, family=family, implemented_only=implemented):
        mark = "run" if m.id in done else ("blocked" if m.id in unde.models.BLOCKED else "-")
        typer.echo(f"{m.id}  {m.engine:<3}  {mark:<7}  {m.name}")


@models_app.command("show")
def models_show(name: str) -> None:
    """Show one model: equations source, parameters, verification."""
    import unde

    try:
        s = unde.models.get(name)
    except KeyError as exc:
        typer.echo(str(exc).strip('"'))
        raise typer.Exit(1) from None
    typer.echo(f"{s.id}  {s.name}  (engine {s.engine})\n\n{s.summary}\n")
    typer.echo(f"Implemented from: {s.source.implemented_from}\n  {s.source.url}\n  read: "
               f"{s.source.read}; {s.source.locations}")
    if s.source.substitute:
        typer.echo(f"  SUBSTITUTE for the registry source {s.source.registry_source}")
    typer.echo("\nParameters:")
    for p in s.params:
        default = "required (no default in the source)" if p.default is None else (
            f"default {p.default} ({p.default_origin}" + (f": {p.default_reason}" if p.default_reason else "") + ")")
        typer.echo(f"  {p.name:<20} {p.meaning}. {default}")
    if s.variants:
        typer.echo(f"\nVariants: {', '.join(s.variants)}")
    typer.echo("\nVerified by:")
    for t in s.verification:
        typer.echo(f"  {t}")
    if s.notes:
        typer.echo(f"\nNotes: {s.notes}")


GraphOpt = Annotated[str, typer.Option("--graph", "-g", help="generator:arg=value,... or an edge-list file, "
                                       "e.g. erdos_renyi:n=10000,mean_degree=8; omit for models "
                                       "that have no network")]
ParamOpt = Annotated[list[str] | None, typer.Option("--param", "-p", help="name=value (repeatable).")]


@app.command()
def run(
    model: str, graph: GraphOpt = "none", param: ParamOpt = None,
    initial: Annotated[int, typer.Option(help="Number of random seed nodes.")] = 1,
    seed: Annotated[int, typer.Option(help="Random seed of the run.")] = 0,
    graph_seed: Annotated[int | None, typer.Option(help="Random seed of the graph generator.")] = None,
    max_time: Annotated[float | None, typer.Option()] = None,
    max_steps: Annotated[int | None, typer.Option()] = None,
    variant: Annotated[str | None, typer.Option()] = None,
    out: Annotated[Path | None, typer.Option(help="Directory to save the result in.")] = None,
) -> None:
    """Run one realisation."""
    import unde

    res = unde.simulate(model, _graph(graph, graph_seed), _pairs(param), initial=initial, seed=seed,
                        max_time=max_time, max_steps=max_steps, variant=variant)
    typer.echo(f"stop: {res.stop_reason}")
    for k, v in res.scalars.items():
        typer.echo(f"{k}: {v}")
    if out:
        typer.echo(f"saved to {res.save(out)}")


@app.command()
def ensemble(
    model: str, graph: GraphOpt = "none", param: ParamOpt = None,
    n: Annotated[int, typer.Option("-n", help="Number of realisations.")] = 100,
    initial: Annotated[int, typer.Option(help="Number of random seed nodes.")] = 1,
    seed: Annotated[int, typer.Option()] = 0,
    graph_seed: Annotated[int | None, typer.Option()] = None,
    max_time: Annotated[float | None, typer.Option()] = None,
    max_steps: Annotated[int | None, typer.Option()] = None,
    variant: Annotated[str | None, typer.Option()] = None,
    out: Annotated[Path | None, typer.Option(help="Directory to save the result in.")] = None,
) -> None:
    """Run many realisations in parallel and summarise their distributions."""
    import numpy as np

    import unde

    res = unde.ensemble(model, _graph(graph, graph_seed), _pairs(param), n=n, initial=initial,
                        seed=seed, max_time=max_time, max_steps=max_steps, variant=variant)
    reasons, counts = np.unique(res.stop_reasons, return_counts=True)
    typer.echo("stop reasons: " + ", ".join(f"{r} {c}" for r, c in zip(reasons, counts, strict=True)))
    typer.echo(f"{'':<16}{'mean':>12}{'s.e.':>12}{'min':>12}{'median':>12}{'max':>12}")
    for k, s in res.summary().items():
        typer.echo(f"{k:<16}{s['mean']:>12.6g}{s['sem']:>12.3g}{s['min']:>12.6g}"
                   f"{s['median']:>12.6g}{s['max']:>12.6g}")
    typer.echo(f"wall time: {res.provenance['wall_seconds']:.3f} s on {res.provenance['threads']} thread(s)")
    if out:
        typer.echo(f"saved to {res.save(out)}")


@app.command()
def explain(
    model: str,
    graph: Annotated[str | None, typer.Option(
        help="Optional network, to say where the parameters sit relative to known thresholds.")] = None,
    param: ParamOpt = None,
    graph_seed: Annotated[int | None, typer.Option()] = None,
    variant: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Explain an implemented model in plain language."""
    import unde

    g = _graph(graph, graph_seed) if graph else None
    typer.echo(str(unde.explain(model, g, _pairs(param), variant)))


@app.command()
def tail(
    result: Annotated[Path, typer.Argument(help="Directory of a saved ensemble.")],
    scalar: Annotated[str, typer.Option(help="Which quantity to analyse.")] = "cascade_size",
    xmin: Annotated[float | None, typer.Option(help="Start of the tail (default: chosen by the fit).")] = None,
    boot: Annotated[int, typer.Option(help="Bootstrap repetitions for intervals and the p-value.")] = 100,
) -> None:
    """Tail of a distribution from a saved ensemble: power-law fit and return levels."""
    import unde
    from unde import extremes

    ens = unde.EnsembleResult.load(result)
    if scalar not in ens.scalars:
        typer.echo(f"no scalar {scalar!r}; available: {', '.join(sorted(ens.scalars))}")
        raise typer.Exit(1)
    x = ens.scalars[scalar]
    typer.echo(f"{scalar}: {len(x)} realisations, min {x.min():g}, median {float(sorted(x)[len(x) // 2]):g}, max {x.max():g}")
    try:
        fit = extremes.fit_power_law(x, xmin=xmin, n_boot=boot)
        ci = f", {fit.ci_level:.0%} interval {fit.alpha_ci[0]:.3g} to {fit.alpha_ci[1]:.3g}" if fit.alpha_ci else ""
        typer.echo(f"power-law tail: exponent {fit.alpha:.3g} (s.e. {fit.alpha_se:.2g}{ci}) from "
                   f"x >= {fit.xmin:g}, {fit.n_tail} of {fit.n} values")
        if fit.p_value is not None:
            verdict = "the power law is rejected" if fit.p_value < 0.1 else "the power law is not rejected"
            typer.echo(f"goodness of fit: p = {fit.p_value:.2f} ({verdict})")
        for alt in ("lognormal", "exponential"):
            c = extremes.compare(x, fit, alt)
            typer.echo(f"against {alt}: log-likelihood ratio {c.loglik_ratio:+.3g}, p = {c.p_value:.3g}, "
                       f"favours {c.favours}")
    except ValueError as exc:
        typer.echo(f"no power-law fit: {exc}")
    try:
        gpd = extremes.fit_gpd(x)
        typer.echo(f"generalised Pareto above {gpd.threshold:g}: shape {gpd.xi:.3g} (s.e. {gpd.xi_se:.2g}), "
                   f"scale {gpd.sigma:.3g}, {gpd.n_exceed} exceedances")
        for m in (100, 1_000, 10_000, 100_000):
            if m * gpd.rate > 1:
                est, lo, hi = gpd.return_level(m, method="bootstrap", n_boot=200)
                note = "  (beyond the data)" if m > gpd.n else ""
                typer.echo(f"  1-in-{m:,} level: {est:.5g}  (95 % interval {lo:.5g} to {hi:.5g}){note}")
    except ValueError as exc:
        typer.echo(f"no return levels: {exc}")


@app.command()
def rare(
    model: str, graph: GraphOpt,
    target: Annotated[int, typer.Option(help="Number of nodes in the state that defines the event.")],
    param: ParamOpt = None,
    state: Annotated[str | None, typer.Option(help="State to count (default: the model's active state).")] = None,
    n: Annotated[int, typer.Option("-n", help="Trajectories per stage.")] = 1000,
    repeats: Annotated[int, typer.Option(help="Independent repeats, for the standard error.")] = 10,
    levels: Annotated[int, typer.Option(help="Number of intermediate levels.")] = 8,
    initial: Annotated[int, typer.Option(help="Number of random seed nodes.")] = 1,
    seed: Annotated[int, typer.Option()] = 0,
    graph_seed: Annotated[int | None, typer.Option()] = None,
    max_time: Annotated[float | None, typer.Option()] = None,
) -> None:
    """Probability of a rare event by multilevel splitting (compartmental models)."""
    from unde import extremes

    res = extremes.model_rare_event(
        model, _graph(graph, graph_seed), _pairs(param), target=target, state=state, n=n,
        repeats=repeats, n_levels=levels, initial=initial, seed=seed, max_time=max_time)
    typer.echo(res.description)
    typer.echo(f"probability: {res.probability:.4g}  (standard error {res.standard_error:.2g}, "
               f"{res.relative_error:.0%} relative)")
    typer.echo("levels: " + ", ".join(f"{lv:g}" for lv in res.levels))
    typer.echo("stage success fractions: " + ", ".join(f"{p:.3g}" for p in res.stage_probabilities))
    typer.echo(f"{res.n_trajectories:,} trajectory segments in {repeats} repeats")
    if res.stalled_at is not None:
        typer.echo(f"No trajectory reached level {res.stalled_at:g} in any repeat, so the estimate is 0. "
                   "That does not mean the event is impossible: use more levels (--levels) or more "
                   "trajectories per stage (-n).")


@app.command()
def influence(
    model: str, graph: GraphOpt,
    k: Annotated[int, typer.Option("-k", help="Number of seed nodes to choose.")],
    n: Annotated[int, typer.Option("-n", help="Sampled realisations used to compare candidates.")],
    param: ParamOpt = None,
    seed: Annotated[int, typer.Option()] = 0,
    graph_seed: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Influence maximization: greedy seed selection (Independent Cascade, Linear Threshold)."""
    from unde import problems

    g = _graph(graph, graph_seed)
    res = problems.influence_maximization(model, g, k, _pairs(param), n_realisations=n, seed=seed)
    typer.echo("seeds, in the order chosen: " + ", ".join(str(v) for v in res.seeds))
    typer.echo(f"expected spread: {res.expected_spread:.5g} nodes  (standard error "
               f"{res.standard_error:.2g}, from {n:,} realisations not used for the selection)")
    fresh = problems.SpreadSample(model, g, _pairs(param), n_realisations=n, seed=seed, first=n)
    for label, nodes in (("highest-degree", problems.heuristic_seeds(g, k, "degree")),
                         ("random", problems.heuristic_seeds(g, k, "random", seed=seed))):
        est = fresh.spread(nodes)
        typer.echo(f"for comparison, {k} {label} nodes: {est.mean:.5g}  "
                   f"(standard error {est.standard_error:.2g})")


@app.command()
def immunize(
    graph: GraphOpt,
    p: Annotated[float, typer.Option("-p", help="Fraction of nodes asked to name an acquaintance "
                                                "(may exceed 1).")],
    seed: Annotated[int, typer.Option()] = 0,
    graph_seed: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Acquaintance immunization, compared with random immunization of as many nodes."""
    from unde import problems

    g = _graph(graph, graph_seed)
    acq = problems.acquaintance_immunization(g, p, seed=seed)
    rnd = problems.random_immunization(g, acq.fraction, seed=seed)
    typer.echo(f"{acq.n_requests:,} nodes asked; {acq.immunized.size:,} of {g.n_nodes:,} nodes immunized "
               f"({acq.fraction:.2%})")
    for label, res in (("acquaintance", acq), ("random", rnd)):
        top = int(problems.component_sizes(g, res)[0]) if res.immunized.size < g.n_nodes else 0
        typer.echo(f"largest group of connected unprotected nodes, {label} immunization: {top:,} "
                   f"({top / g.n_nodes:.2%} of all nodes)")
    p_c, f_c = problems.acquaintance_immunization_threshold(g)
    typer.echo(f"analytic threshold for a network with these degrees and no degree correlations: "
               f"p = {p_c:.3g}, immunized fraction {f_c:.2%}")


@app.command()
def bench(
    nodes: Annotated[int, typer.Option()] = 100_000,
    mean_degree: Annotated[float, typer.Option()] = 10.0,
    realisations: Annotated[int, typer.Option()] = 100,
    beta: Annotated[float, typer.Option()] = 0.3,
    repeats: Annotated[int, typer.Option()] = 3,
) -> None:
    """Time the reference workload: SIR ensemble on a sparse random graph."""
    import numba
    import numpy as np

    import unde

    all_threads = int(numba.get_num_threads())
    t0 = time.perf_counter()
    g = unde.graphs.erdos_renyi(nodes, mean_degree, seed=1)
    typer.echo(f"graph: {g.n_nodes} nodes, {g.n_edges} edges, built in {time.perf_counter() - t0:.2f} s")
    t0 = time.perf_counter()
    unde.ensemble("SIR", unde.graphs.erdos_renyi(1000, 5, seed=1), beta=beta, n=4)
    typer.echo(f"first call incl. JIT compilation: {time.perf_counter() - t0:.2f} s")
    for threads in sorted({1, all_threads}):
        numba.set_num_threads(threads)
        times = []
        for r in range(repeats):
            t0 = time.perf_counter()
            res = unde.ensemble("SIR", g, beta=beta, gamma=1.0, n=realisations, initial=1, seed=r)
            times.append(time.perf_counter() - t0)
        ev = float(res.scalars["n_events"].sum())
        typer.echo(f"{threads} thread(s): {realisations} realisations in min {min(times):.2f} s, "
                   f"median {float(np.median(times)):.2f} s  ({ev / min(times) / 1e6:.1f} M events/s; "
                   f"mean attack rate {float(res.scalars['cascade_size'].mean()) / nodes:.3f})")


@app.command()
def status(
    write: Annotated[Path | None, typer.Option(help="Write the report here (e.g. docs/STATUS.md).")] = None,
    tests: Annotated[Path, typer.Option(help="Directory of verification tests.")] = Path("tests/verification"),
) -> None:
    """Run the verification tests and report the state of every registry ID."""
    from unde.status import STATES, model_states, read_junit, render, store_outcomes

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        proc = subprocess.run([sys.executable, "-m", "pytest", str(tests), "-q", "-o",
                               "junit_family=xunit1", f"--junitxml={report}"], check=False)
        if not report.exists():
            typer.echo("pytest produced no report")
            raise typer.Exit(2)
        outcomes = read_junit(report)
    states = model_states(outcomes)
    for s in STATES:
        typer.echo(f"{s}: {sum(1 for v in states.values() if v[0] == s)}")
    if write:
        write.write_text(render(outcomes))
        store_outcomes(outcomes)
        typer.echo(f"wrote {write}")
    raise typer.Exit(0 if proc.returncode == 0 else 1)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    data_dir: Annotated[Path | None, typer.Option(
        help="Where finished runs are kept. Default: $UNDE_DATA_DIR, else ~/.unde")] = None,
) -> None:
    """Start the web interface and API (needs the 'api' extra)."""
    try:
        import uvicorn

        from unde.api import create_app
    except ImportError:
        typer.echo("The web service needs extra packages: install with  uv sync --extra api")
        raise typer.Exit(1) from None
    uvicorn.run(create_app(data_dir=data_dir), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
