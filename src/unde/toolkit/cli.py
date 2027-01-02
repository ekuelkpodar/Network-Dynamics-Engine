"""``unde lab``: the expansion toolkit from the command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Expansion toolkit: fixtures, benchmarks and the freight-hub experiment.",
                  no_args_is_help=True)

PACKAGES = {
    "A2": "unde.toolkit.topology - labelled graph fixtures, components, JSON round trip",
    "A3": "unde.toolkit.walks - square-lattice walk, MSD before boundary contact, track fit",
    "A4": "unde.toolkit.coverage - discrete Lloyd vs the PM-464 flow; coverage apart from cost",
    "B1": "unde.toolkit.markov - row-stochastic chains, absorption, hitting times, periods",
    "B2": "unde.toolkit.reliability - structures with shared components, exact and lifetime MC",
    "B3": "unde.toolkit.arrivals - Poisson streams, finite queue with a balancing ledger",
    "C1": "unde.toolkit.stockflow - dimensioned stocks and flows, no clipping, step halving",
    "C2": "unde.toolkit.events - hybrid switching/reset integration, thermostat, ball, PI",
    "C3": "unde.toolkit.transport - graph diffusion with a separate reaction budget",
    "C6": "unde.toolkit.decisions - small routes checked against exhaustive enumeration",
    "A1": "usde.evaluation.generators - D16 on random and spatial graphs, rejection rate",
    "A5": "usde.evaluation.recovery - power-law exponent, unseen radii, optional D11",
    "B4": "usde.evaluation.uncertainty - bootstrap, block bootstrap, exact intervals, coverage",
    "B5": "usde.evaluation.temporal - expanding windows, train-only transforms, persistence",
    "C4": "usde.evaluation.observation - frequency under noise, causal low-pass",
    "C5": "usde.evaluation.spatial_events - region/time hold-out, Poisson vs clustered",
}


@app.command("list")
def list_packages() -> None:
    """List the work packages and where they live."""
    for k, v in PACKAGES.items():
        typer.echo(f"{k}  {v}")


@app.command()
def freight(
    policy: Annotated[str, typer.Option(help="no-transfers, transfers-2h, transfers-6h or transfers-6h-fixed")] = "transfers-2h",
    capacity2: Annotated[float, typer.Option(help="Service capacity of hub 2 (loads/hour).")] = 100.0,
    dt: Annotated[float, typer.Option(help="Step in hours; must divide 48.")] = 0.125,
    staffing: Annotated[bool, typer.Option(help="Let capacities follow the staffing rule.")] = False,
    staff_t: Annotated[float, typer.Option("--staff-T", help="Backlog clearing time T (hours).")] = 4.0,
    staff_l: Annotated[float, typer.Option("--staff-L", help="Capacity adjustment time L (hours).")] = 8.0,
    forecast_includes_transfers: Annotated[bool, typer.Option()] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Write the replayable result here.")] = None,
) -> None:
    """Run one configuration of the two-hub freight experiment."""
    from . import freight as fr

    if policy not in fr.POLICIES:
        typer.echo(f"unknown policy {policy!r}; choose from {', '.join(fr.POLICIES)}")
        raise typer.Exit(2)
    try:
        cfg = fr.FreightConfig(capacity=(100.0, capacity2), dt=dt, transfer=fr.POLICIES[policy],
                               staffing=fr.Staffing(enabled=staffing, T=staff_t, L=staff_l,
                                                    forecast_includes_transfers=forecast_includes_transfers))
    except ValueError as e:
        typer.echo(f"invalid configuration: {e}")
        raise typer.Exit(2) from None
    res = fr.run(cfg)
    v = res.values
    typer.echo(f"outstanding at hour {cfg.horizon:g}: {v['outstanding']:.3f} loads "
               f"(queues {v['final_queue']}, in transit {v['final_transit']:.3f})")
    typer.echo(f"completed {v['completed']:.3f}; total load-hours {v['total_load_hours']:.3f} "
               f"(transit {v['transit_load_hours']:.3f}); max ledger error {v['max_ledger_error']:.2e}")
    for w in res.warnings:
        typer.echo(f"note: {w}")
    if output:
        res.save(output)
        typer.echo(f"wrote {output} (input digest {res.input_digest})")


@app.command()
def compare(capacity2: Annotated[float, typer.Option()] = 100.0,
            dt: Annotated[float, typer.Option()] = 0.125,
            as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Compare the transfer policies on identical inputs."""
    from . import freight as fr

    rows = fr.compare_policies(capacity2, dt)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    typer.echo(f"{'policy':20} {'outstanding':>12} {'completed':>10} {'peak local':>11} {'peak transit':>13} {'load-hours':>11}")
    for r in rows:
        typer.echo(f"{r['policy']:20} {r['outstanding']:12.3f} {r['completed']:10.3f} {r['peak_local']:11.3f} "
                   f"{r['peak_transit']:13.3f} {r['load_hours']:11.3f}")


@app.command()
def rerun(path: Path) -> None:
    """Repeat a saved freight result and check it is identical."""
    from . import freight as fr
    from .result import ToolResult

    old = ToolResult.load(path)
    new = fr.rerun(old)
    same = new.to_dict()["values"] == old.values
    typer.echo(f"input digest {new.input_digest}: {'identical' if same else 'DIFFERENT'} result")
    raise typer.Exit(0 if same else 1)
