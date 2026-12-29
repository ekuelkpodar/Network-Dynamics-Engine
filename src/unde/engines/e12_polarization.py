"""Engine E12, issue interest and political polarization (D. Baldassarri and
P. Bearman, 'Dynamics of political polarization', American Sociological
Review 72 (2007) 784-811).

Executes :class:`~unde.spec.IssuePolarizationRule`.  N actors each hold an
interest in four (``issues``) independent issues, a value in [-100, 100]
whose sign is the side taken and whose size is both interest and extremity;
initial values are normal with mean 0 and standard deviation 33.3 (Table 1),
cut to the range.

Each iteration (Table 1):

* Selection of partners (Eq. 3).  Each pair a, b talks with probability
  P_ab = eta [m_a^2 + m_b^2] (1 - lambda_ab) / 100, where m is an actor's mean
  absolute interest and lambda_ab the perceived ideological distance.  The
  real distance d_ab (Eq. 1) is the Euclidean distance in the space of the
  issues divided by its largest value over all pairs at that time; the
  perceived distance starts at the mean of d at time 0 and becomes the real
  distance whenever the two talk (Eq. 2).  Footnote 7 draws a sample of
  potential partners whose size grows with the squared mean interest and then
  keeps each with probability 1 - lambda; the per-pair form of Eq. 3 is used
  here.
* Interpersonal influence.  The selected pairs talk in random order.  Each
  pair discusses the issue on which |a_i| + |b_i| is largest (Eq. 4).  The
  size of each actor's change is Delta a_i = mu | |a_i| - |b_i| | / |a_i|
  (Eq. 5).  Its direction follows Table 2: with the same sign both move away
  from zero (reinforcement); with opposite signs both move away from zero if
  they disagree on most of the other issues (conflict) and towards zero if
  they agree on most of them (compromise).  Values are kept within the range.
  The pair's perceived distance then becomes their real distance.

The paper prints mu = 0.1 below Eq. 5, but its three worked scenarios (a
change of 0.6 for a = 50, b = 20) need mu = 1, and its stated largest change
(19.9 points for a = 1, b = 100) fits neither; ``scale`` sets mu, with the
printed 0.1 as the default: it reproduces the variance and kurtosis of Figs.
2 and 5, while mu = 1 makes almost every run take off (REGISTRY_ISSUES 41.B.2).

Each engine step is one iteration; the paper runs 500.

Outputs: the frequency of discussion of each issue per iteration (Fig. 1),
the variance and kurtosis of each issue (Figs. 2 and 5) and the
Herfindahl-Hirschman index of the shares of discussion (Eq. 6).
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import IssuePolarizationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("actors", "issues", "spread", "rate", "scale")
LIMIT = 100.0


@numba.njit(cache=True)
def change(a: float, b: float, mu: float) -> float:
    """Eq. 5: the size of actor a's change after talking to b about one issue."""
    if a == 0.0:
        return 0.0
    return mu * abs(abs(a) - abs(b)) / abs(a)


@numba.njit(cache=True)
def talk(x: NDArray[np.float64], a: int, b: int, mu: float) -> int:
    """One discussion between actors ``a`` and ``b`` (Eqs. 4-5, Table 2), in place.
    Returns the issue discussed."""
    k = x.shape[1]
    issue = 0
    best = -1.0
    for i in range(k):
        s = abs(x[a, i]) + abs(x[b, i])
        if s > best:
            best = s
            issue = i
    ai, bi = x[a, issue], x[b, issue]
    da, db = change(ai, bi, mu), change(bi, ai, mu)
    sa = 1.0 if ai > 0 else -1.0
    sb = 1.0 if bi > 0 else -1.0
    if sa == sb:
        out = 1.0  # reinforcement: both away from zero
    else:
        agree = 0
        disagree = 0
        for i in range(k):
            if i != issue:
                p = x[a, i] * x[b, i]
                if p > 0:
                    agree += 1
                elif p < 0:
                    disagree += 1
        out = -1.0 if agree > disagree else 1.0  # compromise towards zero, else conflict
    x[a, issue] = min(LIMIT, max(-LIMIT, ai + out * sa * da))
    x[b, issue] = min(LIMIT, max(-LIMIT, bi + out * sb * db))
    return issue


@numba.njit(cache=True)
def largest_distance(x: NDArray[np.float64]) -> float:
    """The largest Euclidean distance over all pairs, the denominator of Eq. 1."""
    n = x.shape[0]
    top = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            s = 0.0
            for i in range(x.shape[1]):
                s += (x[a, i] - x[b, i]) ** 2
            top = max(top, s)
    return np.sqrt(top)


def distances(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Eq. 1: Euclidean distances divided by their largest value."""
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    top = d.max()
    return d / top if top > 0 else d


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def iteration(x: NDArray[np.float64], lam: NDArray[np.float64], eta: float, mu: float,
              counts: NDArray[np.int64], talks: NDArray[np.int64]) -> int:
    """One iteration: select pairs by Eq. 3, then let them talk in random order.  Adds
    the discussions per issue to ``counts`` and per pair to ``talks``.  Returns the
    number of discussions."""
    n = x.shape[0]
    m2 = np.empty(n)
    for a in range(n):
        m2[a] = np.mean(np.abs(x[a])) ** 2
    pa = np.empty(n * (n - 1) // 2, np.int64)
    pb = np.empty(n * (n - 1) // 2, np.int64)
    c = 0
    for a in range(n):
        for b in range(a + 1, n):
            p = eta * (m2[a] + m2[b]) * (1.0 - lam[a, b]) / 100.0
            if np.random.random() < p:  # noqa: NPY002  (numba's generator)
                pa[c] = a
                pb[c] = b
                c += 1
    order = np.random.permutation(c)  # noqa: NPY002  (numba's generator)
    top = largest_distance(x)
    for j in order:
        a, b = pa[j], pb[j]
        counts[talk(x, a, b, mu)] += 1
        talks[a, b] += 1
        talks[b, a] += 1
        s = 0.0
        for i in range(x.shape[1]):
            s += (x[a, i] - x[b, i]) ** 2
        # Eq. 2: the perceived distance becomes the real one (Eq. 1, scaled at time t)
        lam[a, b] = lam[b, a] = min(1.0, np.sqrt(s) / top) if top > 0 else 0.0
    return c


def kurtosis(v: NDArray[np.float64]) -> float:
    """Footnote 9: sum (v - mean)^4 / (N sd^4) - 3."""
    sd = v.std()
    return float(np.mean((v - v.mean()) ** 4) / sd ** 4 - 3.0) if sd > 0 else 0.0


def hh_index(counts: NDArray[np.int64]) -> float:
    """Eq. 6: the sum of squared shares of discussion."""
    total = counts.sum()
    return float(np.sum((counts / total) ** 2)) if total else 0.0


class IssuePolarizationEngine(SteppedEngine):
    """Engine E12 for Baldassarri and Bearman's polarization model (see the module
    docstring)."""

    code = "E12"
    default_max_steps = 100_000
    time_label = "Iterations"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: IssuePolarizationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, IssuePolarizationRule)
        v = self._values(params, rule)
        if v["actors"] != int(v["actors"]) or not 2 <= v["actors"] <= 5000:
            raise ValueError(f"{spec.id}: the number of actors must be a whole number from 2 "
                             "to 5000")
        if v["issues"] != int(v["issues"]) or not 2 <= v["issues"] <= 50:
            raise ValueError(f"{spec.id}: the number of issues must be a whole number from 2 "
                             "to 50")
        if v["spread"] <= 0 or v["rate"] < 0 or v["scale"] < 0:
            raise ValueError(f"{spec.id}: the spread must be positive and eta and mu "
                             "non-negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        k = int(compiled.data["issues"])
        return (*(f"discussions of issue {i + 1}" for i in range(k)), "HH index",
                "mean variance", "mean kurtosis")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, k = int(c["actors"]), int(c["issues"])
        rng = generator(state.seed)
        x = np.clip(rng.normal(0.0, c["spread"], (n, k)), -LIMIT, LIMIT)
        d = distances(x)
        lam = np.full((n, n), float(d[np.triu_indices(n, 1)].mean()))
        _seed(int(rng.integers(2 ** 31)))
        state.data.update(x=x, lam=lam, counts=np.zeros(k, np.int64),
                          talks=np.zeros((n, n), np.int64), discussions=0,
                          per_actor=np.zeros(n, np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        x = d["x"]
        return [*map(float, d["counts"]), hh_index(d["counts"]), float(x.var(axis=0).mean()),
                float(np.mean([kurtosis(x[:, i]) for i in range(x.shape[1])]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["counts"] = np.zeros(int(c["issues"]), np.int64)
        before = d["talks"].sum(axis=1)
        d["discussions"] = iteration(d["x"], d["lam"], c["rate"], c["scale"], d["counts"],
                                     d["talks"])
        d["per_actor"] = d["talks"].sum(axis=1) - before
        state.time = float(state.step + 1)
        return None

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        x = state.data["x"]
        return {f"interest in issue {i + 1}": x[:, i].copy() for i in range(x.shape[1])}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        x, counts = d["x"], d["counts"]
        hh = hh_index(counts)
        out: dict[str, Any] = {"hh_index": hh, "takeoff": float(hh > 0.4),
                               "discussions": int(d["discussions"]),
                               "top_issue": int(np.argmax(counts)) + 1 if counts.sum() else 0,
                               "mean_variance": float(x.var(axis=0).mean()),
                               "mean_kurtosis": float(np.mean([kurtosis(x[:, i])
                                                               for i in range(x.shape[1])])),
                               "max_conversations": int(d["per_actor"].max())}
        for i in range(x.shape[1]):
            out[f"variance_{i + 1}"] = float(x[:, i].var())
            out[f"kurtosis_{i + 1}"] = kurtosis(x[:, i])
        return out
