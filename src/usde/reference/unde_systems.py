"""Reference trajectories simulated by UNDE itself.

These reuse UNDE's verified models (``unde.simulate`` / ``unde.ensemble``) with explicit
seeds, so USDE is tested against the same code UNDE's verification covers. Where UNDE
does not record what discovery needs, the gap is stated:

* **PM-026 Gompertz**: ``unde.simulate`` records the number living ``L`` at each age.
* **PM-275 Lorenz-96**: UNDE records only summaries of the sites (mean, standard
  deviation, twin error), not every site. The full state is integrated here with UNDE's
  own tendency function :func:`unde.engines.e4_boxes.lorenz96_tendency` (Eq. 1 of
  Lorenz and Emanuel 1998 as implemented in UNDE).
* **PM-058 Kuramoto**: UNDE records the order parameter ``r`` over time and the
  phases only at the end of a run. The phase trajectory is built by running UNDE in
  consecutive pieces, each starting from the phases the previous piece ended with,
  with the natural frequencies given explicitly (``frequencies="given"``), so every
  piece integrates the same equations.
* **PM-003 / PM-005 / PM-004 SIR / SEIR / SIRS** on a complete graph: a single
  seeded stochastic realisation, or the mean of ``n`` seeded realisations
  (``unde.ensemble``), as fractions of the population.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..simulation.ode import Trajectory, integrate

FloatArray = NDArray[np.float64]

EPIDEMIC = {"sir": "PM-003", "seir": "PM-005", "sirs": "PM-004"}


def gompertz(max_time: float = 60.0, n_grid: int = 201, **params: Any) -> Trajectory:
    """UNDE PM-026: persons living by age, from ``start_age`` for ``max_time`` years."""
    import unde

    res = unde.simulate("PM-026", params=params or None, seed=0, max_time=max_time, n_grid=n_grid)
    return Trajectory(t=np.asarray(res.t, np.float64), series={"L": np.asarray(res.series["living"], np.float64)},
                      states=("L",), provenance={"unde_model": "PM-026", "params": params, "seed": 0})


def lorenz96(sites: int = 8, forcing: float = 8.0, t_end: float = 10.0, n_points: int = 1001,
             seed: int = 0, spin_up: float = 5.0) -> Trajectory:
    """Lorenz-96 with UNDE's tendency function; the start is drawn with ``seed`` and spun up."""
    from unde.engines.e4_boxes import lorenz96_tendency

    rng = np.random.default_rng(seed)
    x0 = forcing + rng.normal(0.0, 1.0, sites)

    def f(t: float, y: FloatArray) -> FloatArray:
        return np.asarray(lorenz96_tendency(y, forcing), np.float64)

    if spin_up > 0:
        warm = integrate(f, x0, np.array([0.0, spin_up]), ("X",), n_nodes=sites, rtol=1e-10, atol=1e-12)
        x0 = warm.series["X"][-1]
    tr = integrate(f, x0, np.linspace(0.0, t_end, n_points), ("X",), n_nodes=sites, rtol=1e-10, atol=1e-12,
                   provenance={"unde_model": "PM-275", "tendency": "unde.engines.e4_boxes.lorenz96_tendency",
                               "sites": sites, "forcing": forcing, "seed": seed, "spin_up": spin_up})
    # one series per site, named X0, X1, ... for tabular use
    series = {f"X{k}": tr.series["X"][:, k] for k in range(sites)}
    return Trajectory(t=tr.t, series=series, states=tuple(series), success=tr.success, message=tr.message,
                      provenance=tr.provenance)


def kuramoto(graph: Any, coupling: float, omega: FloatArray, theta0: FloatArray, t_end: float,
             n_points: int = 201, normalisation: str = "none") -> Trajectory:
    """Phases of UNDE PM-058 at ``n_points`` times, by consecutive UNDE runs (see module doc)."""
    import unde

    n = int(graph.n_nodes)
    omega = np.asarray(omega, np.float64)
    theta = np.asarray(theta0, np.float64).copy()
    if omega.shape != (n,) or theta.shape != (n,):
        raise ValueError(f"omega and theta0 need one value per node ({n})")
    times = np.linspace(0.0, t_end, n_points)
    out = np.empty((n_points, n))
    out[0] = theta
    params = {"coupling": float(coupling), "normalisation": normalisation, "frequencies": "given",
              "omega": omega.tolist()}
    for k in range(1, n_points):
        res = unde.simulate("PM-058", graph, params, initial=unde.InitSpec(mode="values", values=theta.tolist()),
                            seed=0, max_time=float(times[k] - times[k - 1]), n_grid=2)
        # UNDE reports the phase wrapped to (-pi, pi]; unwrap against the previous value
        wrapped = np.asarray(res.node["phase"], np.float64)
        theta = theta + np.angle(np.exp(1j * (wrapped - theta)))
        out[k] = theta
    return Trajectory(t=times, series={"theta": out}, states=("theta",),
                      provenance={"unde_model": "PM-058", "coupling": coupling, "normalisation": normalisation,
                                  "n_nodes": n, "method": "consecutive UNDE runs"})


def epidemic(model: str = "sir", n_nodes: int = 1000, params: dict[str, float] | None = None,
             initial: int = 10, seed: int = 0, n: int = 1, max_time: float = 100.0,
             n_grid: int = 201) -> Trajectory:
    """UNDE PM-003/005/004 on a complete graph, as population fractions.

    ``n == 1``: one realisation (``unde.simulate``, realisation 0 of ``seed``);
    ``n > 1``: the mean over ``n`` realisations (``unde.ensemble``).
    """
    import unde

    pm = EPIDEMIC[model]
    g = unde.graphs.complete(n_nodes)
    p = dict(params or {})
    if n == 1:
        res = unde.simulate(pm, g, p, initial=initial, seed=seed, max_time=max_time, n_grid=n_grid)
        t = np.asarray(res.t, np.float64)
        series = {k: np.asarray(v, np.float64) / n_nodes for k, v in res.series.items()}
    else:
        ens = unde.ensemble(pm, g, p, n=n, initial=initial, seed=seed, max_time=max_time, n_grid=n_grid,
                            keep_series=True)
        t = np.asarray(ens.t, np.float64)
        series = {k: np.asarray(v, np.float64).mean(axis=0) / n_nodes for k, v in ens.series.items()}
    states = tuple(k for k in series if k in ("S", "E", "I", "R"))
    return Trajectory(t=t, series={k: series[k] for k in states}, states=states,
                      provenance={"unde_model": pm, "graph": f"complete({n_nodes})", "params": p,
                                  "initial": initial, "seed": seed, "realisations": n})
