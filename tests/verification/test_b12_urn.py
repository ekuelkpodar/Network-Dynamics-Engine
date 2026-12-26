"""PM-400, the urn model with triggering.

Checked against F. Tria, V. Loreto, V. D. P. Servedio and S. H. Strogatz,
'The dynamics of correlated novelties', Sci. Rep. 4 (2014) 5890: Heaps'
exponent nu/rho and Zipf exponent rho/nu (Fig. 1 caption), linear growth when
triggering beats reinforcement (text), and the drop of the normalized entropy
below the reshuffled sequence in the semantic model (Fig. 2d, Methods).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_urn import label_entropy, reshuffled, urn_heaps_exponent, urn_zipf_exponent
from unde.engines.e6_urn import Urn
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-400")


def test_heaps_exponent_is_nu_over_rho() -> None:
    """D(N) ~ N^(nu/rho) for nu < rho: slope of the late log-log range."""
    for rho, nu, seed in ((10, 5, 1), (4, 1, 2), (10, 3, 3)):
        run = simulate(MODEL, None, {"rho": rho, "nu": nu, "initial": nu + 1,
                                     "draws": 300_000}, seed=seed)
        assert abs(run.scalars["heaps_exponent_fit"] - urn_heaps_exponent(rho, nu)) < 0.05
        d = np.asarray(run.series["distinct elements drawn"])
        assert np.all(np.diff(d) >= 0) and d[-1] < 0.02 * run.scalars["draws"]


def test_triggering_stronger_than_reinforcement_grows_linearly() -> None:
    """nu > rho: novelties keep a finite share of draws (slope 1); nu = rho is in between."""
    fast = simulate(MODEL, None, {"rho": 5, "nu": 10, "initial": 11, "draws": 200_000}, seed=4)
    assert fast.scalars["heaps_exponent_fit"] > 0.95
    share = np.asarray(fast.series["share of draws that were new"])
    assert share[-1] > 0.4
    even = simulate(MODEL, None, {"rho": 10, "nu": 10, "initial": 11, "draws": 200_000}, seed=5)
    assert 0.75 < even.scalars["heaps_exponent_fit"] < 0.95
    assert urn_heaps_exponent(5, 10) == 1.0


def test_zipf_tail_is_the_inverse_exponent() -> None:
    """Frequency-rank f(R) ~ R^(-rho/nu): slope near -2 for rho = 10, nu = 5."""
    urn = Urn(10, 5, 1.0, 6, False, np.random.default_rng(2), 10)
    for _ in range(1_000_000):
        urn.draw()
    f = np.sort(np.bincount(urn.sequence))[::-1]
    f = f[f > 0]
    r = np.arange(1, f.size + 1)
    sl = slice(10, 300)
    slope = np.polyfit(np.log(r[sl]), np.log(f[sl]), 1)[0]
    assert abs(slope + urn_zipf_exponent(10, 5)) < 0.3


def test_semantic_triggering_clusters_labels() -> None:
    """Fig. 2d: with eta = 0.3 (rho = 8, nu = 10, N0 = nu + 1) the normalized entropy of each
    label's occurrences lies below the globally reshuffled sequence; with eta = 1 the model
    is the simple urn and the two agree."""
    gaps = {}
    for eta in (0.3, 1.0):
        run = simulate(MODEL, None, {"rho": 8, "nu": 10, "eta": eta, "initial": 11,
                                     "draws": 200_000}, seed=3, variant="semantic")
        labels = run.events["labels"]
        s, r = label_entropy(labels), label_entropy(reshuffled(labels, 1))
        ks = [k for k in s if k in r and 3 <= k <= 60]
        gaps[eta] = float(np.mean([r[k] - s[k] for k in ks]))
        if eta < 1:
            assert np.mean(labels[1:] == labels[:-1]) > 0.5
    assert gaps[0.3] > 0.05
    assert abs(gaps[1.0]) < 0.02
