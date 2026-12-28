"""Engine E12, model collapse under recursive training (I. Shumailov,
Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson and Y. Gal, 'AI models
collapse when trained on recursively generated data', Nature 631 (2024)
755-759; section 'Theoretical intuition').

Executes :class:`~unde.spec.ModelCollapseRule`.  Generation 0 is the true
distribution D_0.  Each generation n draws M samples X^n from the current
model and fits generation n + 1 to them, with no functional approximation
error:

* "discrete": the model is the empirical distribution of the samples
  (F(p) = p).  The parameters form a Markov chain whose only absorbing
  states are delta functions, so the chain ends on a single state, state i
  with the probability q_i it had under D_0; low-probability states (q <=
  1/M) are lost first;
* "gaussian": the model is N(mu, Sigma) with the unbiased sample mean and
  covariance (Theorem 3.1).  Sigma_n -> 0 almost surely and the expected
  squared Wasserstein-2 distance to D_0 grows without bound.

D_0 is the standard normal in ``dimension`` dimensions, or the geometric
distribution q_i proportional to ``ratio``^i on ``states`` states.  A share
``original`` of each sample is drawn from D_0 instead of the model (the
source's language-model runs keep 10% of the original data); 0 is the
setting of the theory.  One engine step is one generation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelCollapseRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("samples", "dimension", "states", "ratio", "original")


def geometric(states: int, ratio: float) -> NDArray[np.float64]:
    q = ratio ** np.arange(states, dtype=np.float64)
    return q / q.sum()


def w2_squared_to_standard_normal(mu: NDArray[np.float64], sigma: NDArray[np.float64]) -> float:
    """Squared Wasserstein-2 distance between N(mu, Sigma) and N(0, I):
    |mu|^2 + tr(Sigma + I - 2 Sigma^(1/2))."""
    vals = np.clip(np.linalg.eigvalsh(sigma), 0.0, None)    # tr Sigma^(1/2) = sum sqrt(eigenvalues)
    return float(mu @ mu + vals.sum() + mu.size - 2.0 * np.sqrt(vals).sum())


def gaussian_generation(mu: NDArray[np.float64], sigma: NDArray[np.float64], m: int,
                        original: float, rng: np.random.Generator
                        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    d = mu.size
    k = round(original * m)
    vals, vecs = np.linalg.eigh(sigma)
    root = vecs * np.sqrt(np.clip(vals, 0.0, None))     # Sigma = root root^T, also when singular
    x = mu + rng.standard_normal((m - k, d)) @ root.T
    if k:
        x = np.vstack([x, rng.standard_normal((k, d))])
    return x.mean(axis=0), np.atleast_2d(np.cov(x, rowvar=False, ddof=1))


def discrete_generation(p: NDArray[np.float64], q0: NDArray[np.float64], m: int,
                        original: float, rng: np.random.Generator) -> NDArray[np.float64]:
    k = round(original * m)
    counts = rng.multinomial(m - k, p) + (rng.multinomial(k, q0) if k else 0)
    return counts / m


class ModelCollapseEngine(SteppedEngine):
    """Engine E12 for recursive training (see the module docstring)."""

    code = "E12"
    default_max_steps = 100_000
    time_label = "Generations"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: ModelCollapseRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ModelCollapseRule)
        v = self._values(params, rule)
        for name in ("samples", "dimension", "states"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["samples"] < 2:
            raise ValueError(f"{spec.id}: each generation needs at least two samples")
        if v["dimension"] < 1 or v["states"] < 2:
            raise ValueError(f"{spec.id}: at least one dimension and two states")
        if not 0.0 < v["ratio"] <= 1.0:
            raise ValueError(f"{spec.id}: the geometric ratio must lie in (0, 1]")
        if not 0.0 <= v["original"] < 1.0:
            raise ValueError(f"{spec.id}: the share of original data must lie in [0, 1)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "family": rule.family}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.rule.family == "discrete":
            return ("states with positive probability", "probability of the rarest original "
                    "state", "total variation distance to D_0")
        return ("trace of the covariance", "squared Wasserstein-2 distance to D_0",
                "distance of the mean from 0")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        if c["family"] == "discrete":
            q0 = geometric(int(c["states"]), c["ratio"])
            state.data.update(rng=rng, q0=q0, p=q0.copy())
        else:
            d = int(c["dimension"])
            state.data.update(rng=rng, mu=np.zeros(d), sigma=np.eye(d))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        if "p" in d:
            p, q0 = d["p"], d["q0"]
            return [float(np.count_nonzero(p)), float(p[-1]), float(0.5 * np.abs(p - q0).sum())]
        return [float(np.trace(d["sigma"])), w2_squared_to_standard_normal(d["mu"], d["sigma"]),
                float(np.linalg.norm(d["mu"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        m = int(c["samples"])
        if "p" in d:
            d["p"] = discrete_generation(d["p"], d["q0"], m, c["original"], d["rng"])
            state.time = float(state.step + 1)
            if c["original"] == 0.0 and np.count_nonzero(d["p"]) == 1:
                return "absorbed"
            return None
        d["mu"], d["sigma"] = gaussian_generation(d["mu"], d["sigma"], m, c["original"], d["rng"])
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        if "p" in d:
            p = d["p"]
            return {"support": int(np.count_nonzero(p)), "absorbed": bool(np.count_nonzero(p) == 1),
                    "final_state": int(np.argmax(p)),
                    "total_variation": float(0.5 * np.abs(p - d["q0"]).sum())}
        return {"covariance_trace": float(np.trace(d["sigma"])),
                "w2_squared": w2_squared_to_standard_normal(d["mu"], d["sigma"]),
                "mean_norm": float(np.linalg.norm(d["mu"]))}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"probabilities": d["p"].copy()} if "p" in d else {"mean": d["mu"].copy()}
