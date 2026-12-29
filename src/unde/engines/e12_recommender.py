"""Engine E12, the recommendation feedback loop (A. J. B. Chaney, B. M. Stewart
and B. E. Engelhardt, 'How algorithmic confounding in recommendation systems
increases homogeneity and decreases utility', RecSys 2018; read from
arXiv:1710.11214v2).

Executes :class:`~unde.spec.RecommenderLoopRule`.  Interaction model
(Section 4): user u's utility for item i is V_ui ~ Beta'(rho_u . alpha_i), a
beta distribution with that mean and standard deviation 1e-5 (footnote 2),
with preferences rho_u ~ Dirichlet(mu_rho), mu_rho = 10 Dirichlet(1), and item
attributes alpha_i ~ Dirichlet(mu_alpha), mu_alpha = 0.1 Dirichlet(100), in
K = 20 dimensions (Section 5.1).  The user knows the share eta_ui ~ Beta'(0.98)
of it, P_ui = eta_ui V_ui (Assumption 4).  Each iteration ``new`` items appear
and every user takes exactly one item not taken before, the one maximising
f(rank) P_ui with f(n) = n^-0.8 (Definition 2, footnote 4), where rank is the
item's place in the list the platform shows that user.

The list (Assumption 7): during start-up the newest items in random order,
then the older ones; once a recommender is trained, the newest items are
interleaved with the recommender's ranking of the items that existed when it
was trained.  Ties in a ranking are broken at random (Appendix A.1).

Recommenders (Section 5.1, Appendix A): ``popularity`` (beta_i = number of
past interactions, theta_u = 1); ``content`` (binary item attributes from a
threshold on alpha_i, every item keeping its largest one; user preferences by
non-negative least squares on the user's interactions, as with
scipy.optimize.nnls); ``mf`` (Gaussian matrix factorisation with confidence
weights a = 1 for observed and b = 0.001 for unobserved entries, K = 20,
alternating least squares); ``social`` (a homophilous network from the
covariance of the users' preferences, binarised at the largest threshold that
leaves every user a connection; scores count the connections who took the
item); ``random``; ``ideal`` (ranks by the true utility V).

``schedule`` "repeated": ``startup`` iterations of start-up, then retraining
on all data every iteration; "single": start-up, one training, then no
retraining (the paper's two paradigms: 10 + 90 and 50 + 50 iterations).

Choices made here, as the paper does not state them: the attribute threshold
1/K, the regularisation 0.01 and five sweeps of the matrix factorisation, the
binary (not learned-trust) social weights, and pairing users for the local
homogenisation by the cosine similarity of their true preferences (the paper
pairs by the recommender's theta).  See REGISTRY_ISSUES 41.B.5.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RecommenderLoopRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("users", "new", "dimensions", "startup", "known", "exponent")
SD = 1e-5
MF_REG, MF_SWEEPS, MF_A, MF_B = 0.01, 5, 1.0, 0.001


def beta_prime(mean: NDArray[np.float64], rng: np.random.Generator, sd: float = SD) -> NDArray[np.float64]:
    """Draws from Beta'(mean) with standard deviation ``sd`` (footnote 2)."""
    m = np.clip(mean, 1e-9, 1 - 1e-9)
    a = ((1 - m) / sd ** 2 - 1 / m) * m ** 2
    a = np.maximum(a, 1e-6)
    b = a * (1 / m - 1)
    return rng.beta(a, b)


def gini(counts: NDArray[np.float64]) -> float:
    """Eq. 8: sum_i (2 RP(i) - |I| - 1) c_i / (|I| sum_i c_i), RP the rank by count."""
    n = counts.size
    total = counts.sum()
    if n == 0 or total == 0:
        return 0.0
    rp = np.empty(n)
    rp[np.argsort(counts, kind="stable")] = np.arange(1, n + 1)
    return float(np.sum((2 * rp - n - 1) * counts) / (n * total))


def jaccard(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    """Eq. 7 for two users' sets of items."""
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 0.0


def social_network(rho: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Binarised covariance of user preferences, every user keeping a connection."""
    cov = np.cov(rho)
    np.fill_diagonal(cov, -np.inf)
    threshold = cov.max(axis=1).min()
    net = cov >= threshold
    np.fill_diagonal(net, False)
    return net | net.T


def item_tags(alpha: NDArray[np.float64]) -> NDArray[np.float64]:
    """Binary item attributes: alpha_ia > 1/K, plus each item's largest attribute."""
    tags = alpha > 1.0 / alpha.shape[1]
    tags[np.arange(alpha.shape[0]), alpha.argmax(axis=1)] = True
    return tags.astype(float)


def factorise(r: NDArray[np.float64], k: int, rng: np.random.Generator,
              start: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
              ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Confidence-weighted Gaussian matrix factorisation by alternating least squares
    (weights a on observed, b on unobserved entries)."""
    n_u, n_i = r.shape
    if start is None or start[1].shape[0] != n_i:
        theta = rng.normal(0, 0.1, (n_u, k))
        beta = rng.normal(0, 0.1, (n_i, k))
        if start is not None:
            beta[: start[1].shape[0]] = start[1]
            theta = start[0]
    else:
        theta, beta = start
    eye = MF_REG * np.eye(k)
    for _ in range(MF_SWEEPS):
        for side in (0, 1):
            fixed = beta if side == 0 else theta
            target = r if side == 0 else r.T
            base = MF_B * fixed.T @ fixed + eye
            out = np.empty((target.shape[0], k))
            for row in range(target.shape[0]):
                obs = target[row] > 0
                f = fixed[obs]
                out[row] = np.linalg.solve(base + (MF_A - MF_B) * f.T @ f, MF_A * f.sum(axis=0))
            if side == 0:
                theta = out
            else:
                beta = out
    return theta, beta


class RecommenderLoopEngine(SteppedEngine):
    """Engine E12 for the recommendation feedback loop (see the module docstring)."""

    code = "E12"
    default_max_steps = 100_000
    time_label = "Iterations"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: RecommenderLoopRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RecommenderLoopRule)
        v = self._values(params, rule)
        for name in ("users", "new", "dimensions", "startup"):
            if v[name] != int(v[name]) or v[name] < (0 if name == "startup" else 2):
                raise ValueError(f"{spec.id}: {name} must be a whole number"
                                 + ("" if name == "startup" else " of at least 2"))
        if not 0 < v["known"] <= 1:
            raise ValueError(f"{spec.id}: the known share of utility lies in (0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "recommender": rule.recommender,
                "schedule": rule.schedule}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean utility", "global Jaccard", "local Jaccard", "Gini coefficient")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n_u, k = int(c["users"]), int(c["dimensions"])
        mu_rho = 10.0 * rng.dirichlet(np.ones(k))
        mu_alpha = 0.1 * rng.dirichlet(100.0 * np.ones(k))
        rho = rng.dirichlet(mu_rho, size=n_u)
        perm = rng.permutation(n_u)
        sims = rho @ rho.T / np.outer(np.linalg.norm(rho, axis=1), np.linalg.norm(rho, axis=1))
        np.fill_diagonal(sims, -np.inf)
        state.data.update(
            world=np.random.Generator(np.random.PCG64(int(rng.integers(2 ** 63)))),
            choice=np.random.Generator(np.random.PCG64(int(rng.integers(2 ** 63)))),
            mu_alpha=mu_alpha, rho=rho, alpha=np.zeros((0, k)),
            V=np.zeros((n_u, 0)), P=np.zeros((n_u, 0)), taken=np.zeros((n_u, 0), bool),
            utility=[], pairs=perm, nearest=sims.argmax(axis=1),
            net=social_network(rho), trained=None, mf=None)

    def _metrics(self, state: SteppedState) -> list[float]:
        d = state.data
        taken = d["taken"]
        if taken.shape[1] == 0 or not d["utility"]:
            return [0.0, 0.0, 0.0, 0.0]
        n_u = taken.shape[0]
        perm = d["pairs"]
        glob = np.mean([jaccard(taken[perm[2 * j]], taken[perm[2 * j + 1]])
                        for j in range(n_u // 2)])
        loc = np.mean([jaccard(taken[u], taken[d["nearest"][u]]) for u in range(n_u)])
        return [float(np.mean(d["utility"])), float(glob), float(loc),
                gini(taken.sum(axis=0).astype(float))]

    def _row(self, state: SteppedState) -> list[float]:
        return self._metrics(state)

    def _train(self, state: SteppedState) -> NDArray[np.float64]:
        """Scores s_ui for the items that exist now (Appendix A)."""
        c, d = state.compiled.data, state.data
        taken = d["taken"].astype(float)
        n_u, n_i = taken.shape
        rec = c["recommender"]
        if rec == "popularity":
            return np.tile(taken.sum(axis=0), (n_u, 1))
        if rec == "ideal":
            return d["V"].copy()
        if rec == "random":
            return d["choice"].random((n_u, n_i))
        if rec == "social":
            return d["net"].astype(float) @ taken
        if rec == "content":
            tags = item_tags(d["alpha"])
            theta = np.array([nnls(tags, taken[u])[0] for u in range(n_u)])
            return theta @ tags.T
        theta, beta = factorise(taken, int(c["dimensions"]), d["choice"], d["mf"])
        d["mf"] = (theta, beta)
        return theta @ beta.T

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng, pick = d["world"], d["choice"]
        n_u, n_new = int(c["users"]), int(c["new"])
        alpha_new = rng.dirichlet(d["mu_alpha"], size=n_new)
        v_new = beta_prime(d["rho"] @ alpha_new.T, rng)
        eta = beta_prime(np.full(v_new.shape, c["known"]), rng)
        d["alpha"] = np.vstack([d["alpha"], alpha_new])
        d["V"] = np.hstack([d["V"], v_new])
        d["P"] = np.hstack([d["P"], eta * v_new])
        d["taken"] = np.hstack([d["taken"], np.zeros((n_u, n_new), bool)])
        n_i = d["V"].shape[1]
        new = np.arange(n_i - n_new, n_i)
        it = state.step + 1
        startup = int(c["startup"])
        if it > startup and (c["schedule"] == "repeated" or d["trained"] is None):
            # train on all data up to the previous iteration (the new items have none)
            d["taken_view"] = d["taken"][:, : n_i - n_new]
            saved = d["taken"]
            d["taken"] = d["taken_view"]
            alpha_all, d["alpha"] = d["alpha"], d["alpha"][: n_i - n_new]
            v_all, d["V"] = d["V"], d["V"][:, : n_i - n_new]
            d["trained"] = self._train(state)
            d["taken"], d["alpha"], d["V"] = saved, alpha_all, v_all
        weights = np.arange(1, n_i + 1, dtype=float) ** (-c["exponent"])
        chosen_u = []
        for u in range(n_u):
            new_order = pick.permutation(new)
            if d["trained"] is None:
                old = pick.permutation(n_i - n_new)
                order = np.concatenate([new_order, old])
            else:
                s = d["trained"][u]
                rec = np.lexsort((pick.random(s.size), -s))
                m = min(n_new, rec.size)
                mixed = np.empty(2 * m, np.int64)
                mixed[0::2] = new_order[:m]
                mixed[1::2] = rec[:m]
                # items that arrived after a single training and are no longer the newest
                unranked = pick.permutation(np.arange(s.size, n_i - n_new))
                order = np.concatenate([mixed, new_order[m:], rec[m:], unranked])
            p = d["P"][u, order] * weights
            p[d["taken"][u, order]] = -np.inf
            i = int(order[int(np.argmax(p))])
            d["taken"][u, i] = True
            chosen_u.append(d["V"][u, i])
        d["utility"].extend(chosen_u)
        state.time = float(it)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        util, glob, loc, g = self._metrics(state)
        return {"mean_utility": util, "global_jaccard": glob, "local_jaccard": loc, "gini": g,
                "items": int(state.data["V"].shape[1])}
