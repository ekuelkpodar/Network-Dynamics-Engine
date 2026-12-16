"""D12 recovers the exact term structure of known systems from synthetic data (default configuration).

Tolerances, stated before the runs: with 1 % additive noise every recovered coefficient is
within 5 % (relative) of the true value; noise-free Lorenz-63 coefficients are within 1 %.
The expected structure comes from the ground-truth manifest, which only the test reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from usde.datasets import DatasetStore
from usde.discovery.base import RunContext
from usde.discovery.dynamics import SystemIdentificationEngine
from usde.discovery.dynamics.sindy_backend import available as sindy_available
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, DiscoveryResult
from usde.synthetic import SyntheticSpec, generate

#: true structure as {state: {library term label: name of the true parameter, with sign}}
STRUCTURE: dict[str, dict[str, dict[str, tuple[str, float]]]] = {
    "lotka-volterra": {"x": {"x": ("alpha", 1.0), "x*y": ("beta", -1.0)},
                       "y": {"y": ("gamma", -1.0), "x*y": ("delta", 1.0)}},
    "km-sir": {"S": {"S*I": ("beta", -1.0)}, "I": {"S*I": ("beta", 1.0), "I": ("gamma", -1.0)},
               "R": {"I": ("gamma", 1.0)}},
    "lorenz-63": {"x": {"x": ("sigma", -1.0), "y": ("sigma", 1.0)},
                  "y": {"x": ("rho", 1.0), "y": ("", -1.0), "x*z": ("", -1.0)},
                  "z": {"z": ("b", -1.0), "x*y": ("", 1.0)}},
}

BACKENDS = ["default", "builtin-stlsq"]


def _run(tmp_path: Path, spec: SyntheticSpec, options: dict[str, Any] | None = None
         ) -> tuple[DiscoveryResult, dict[str, Any]]:
    ds, man = generate(spec, dataset_id=f"ds-{spec.system}-{spec.seed}", root=tmp_path)
    data = DatasetStore(tmp_path / "datasets").load(ds.id)
    cfg = DiscoveryConfiguration(engine_id="D12", dataset=DatasetRef(dataset_id=ds.id),
                                 objective=DiscoveryObjective(task="dynamics"), options=options or {},
                                 seed=spec.seed)
    return SystemIdentificationEngine().run(data, cfg, RunContext()), man.true_params


def _check(res: DiscoveryResult, params: dict[str, Any], system: str, rel_tol: float) -> None:
    found = res.details["recommended_terms"]
    want = STRUCTURE[system]
    assert {s: set(t) for s, t in found.items()} == {s: set(t) for s, t in want.items()}, found
    for s, ts in want.items():
        for label, (pname, sign) in ts.items():
            true = sign * (float(params[pname]) if pname else 1.0)
            assert abs(found[s][label] - true) <= rel_tol * abs(true), (s, label, found[s][label], true)
    model = res.details["candidate_model"]
    assert model["kind"] == "ode" and set(model["equations"]) == set(want)
    assert sum(len(v) for v in want.values()) == len(model["parameters"])
    rec = [c for c in res.candidates if c.recommended]
    assert {c.lhs for c in rec} == {f"d{s}/dt" for s in want}
    assert all(c.evidence_status == "candidate" for c in res.candidates)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_usde_dynamics_recovers_lotka_volterra(tmp_path: Path, seed: int, backend: str) -> None:
    if backend == "default" and not sindy_available()[0]:
        pytest.skip("pysindy not installed")
    opts = {} if backend == "default" else {"backend": backend}
    res, params = _run(tmp_path, SyntheticSpec(system="lotka-volterra", noise=0.01, seed=seed), opts)
    _check(res, params, "lotka-volterra", 0.05)
    assert res.details["backend"]["name"] == ("sindy" if backend == "default" else backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_usde_dynamics_recovers_sir(tmp_path: Path, seed: int, backend: str) -> None:
    """t_end = 60: with the reference default (120) the validation block lies in the settled tail."""
    if backend == "default" and not sindy_available()[0]:
        pytest.skip("pysindy not installed")
    opts = {} if backend == "default" else {"backend": backend}
    res, params = _run(tmp_path, SyntheticSpec(system="km-sir", noise=0.01, seed=seed, t_end=60.0), opts)
    _check(res, params, "km-sir", 0.05)
    # S + I + R = 1 makes the quadratic library nearly collinear; the engine says so
    assert "non-identifiable" in {w.code for w in res.warnings}


def test_usde_dynamics_recovers_lorenz_noise_free(tmp_path: Path) -> None:
    res, params = _run(tmp_path, SyntheticSpec(system="lorenz-63", noise=0.0, seed=0, n_samples=2001))
    _check(res, params, "lorenz-63", 0.01)
    chaos = res.details["chaotic"]
    assert chaos["used"] and chaos["lyapunov"] > 0
    assert "short horizon" in res.details["ranking_metric"]


def test_usde_dynamics_sir_settled_validation_is_flagged(tmp_path: Path) -> None:
    res, _ = _run(tmp_path, SyntheticSpec(system="km-sir", noise=0.01, seed=0), {"backend": "builtin-stlsq",
                                                                                 "ensemble": False})
    assert "uninformative-validation" in {w.code for w in res.warnings}
