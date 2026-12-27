"""PM-461, the fitness wave of beneficial mutation-selection balance.

Checked against M. M. Desai and D. S. Fisher, 'Beneficial mutation-selection
balance and the effect of linkage on positive selection' (arXiv
q-bio/0612016v1, the preprint of Genetics 176 (2007) 1759): the speed of
Eq. 43 against simulations at the parameters of Fig. 6, its logarithmic
dependence on N and U_b, and the steady width of the wave.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_wave import wave_lead, wave_lead_iterated, wave_speed
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-461")


def test_speed_of_eq_43() -> None:
    """Fig. 6: simulated speeds lie at or a little above Eq. 43 (the source finds its theory
    slightly underestimates v), at N = 10^6-10^8, U_b = 10^-5-10^-4, s = 0.01-0.02."""
    for n, u, s, seed in ((1e6, 1e-5, 0.01, 1), (1e8, 1e-5, 0.01, 2), (1e6, 1e-4, 0.01, 3),
                          (1e6, 1e-5, 0.02, 4)):
        run = simulate(MODEL, None, {"population": n, "mutation": u, "selection": s},
                       seed=seed)
        ratio = run.scalars["speed"] / wave_speed(n, u, s)
        assert 0.95 < ratio < 1.6


def test_speed_grows_only_logarithmically() -> None:
    """A hundredfold N or tenfold U_b raises v by well under twofold and threefold, and v
    is not a function of N U_b alone: (10^7, 10^-5) and (10^6, 10^-4) differ."""
    v = {}
    for n, u, seed in ((1e6, 1e-5, 5), (1e8, 1e-5, 6), (1e7, 1e-5, 7), (1e6, 1e-4, 8)):
        v[n, u] = simulate(MODEL, None, {"population": n, "mutation": u}, seed=seed).scalars["speed"]
    assert 1.1 < v[1e8, 1e-5] / v[1e6, 1e-5] < 2.0
    assert 1.5 < v[1e6, 1e-4] / v[1e6, 1e-5] < 3.0
    assert v[1e6, 1e-4] > 1.2 * v[1e7, 1e-5]
    assert wave_speed(1e8, 1e-5, 0.01) / wave_speed(1e6, 1e-5, 0.01) < 2


def test_wave_keeps_a_steady_shape() -> None:
    """The lead and the number of occupied classes stay bounded while the mean moves on:
    the second half of the run has the same width as the first. The lead grows with N, as
    Eqs. 41-42 do, and lies below them here (see the spec's notes)."""
    run = simulate(MODEL, None, {}, seed=9)
    lead = np.asarray(run.series["lead q (most-fit minus mean)"])
    width = np.asarray(run.series["classes occupied"])
    h = lead.size // 3
    a, b = slice(h, 2 * h), slice(2 * h, None)
    assert abs(lead[a].mean() - lead[b].mean()) < 0.3
    assert abs(width[a].mean() - width[b].mean()) < 0.6
    assert run.scalars["mean_mutations"] > 30
    big = simulate(MODEL, None, {"population": 1e8}, seed=10)
    assert big.scalars["mean_lead"] > run.scalars["mean_lead"] + 0.7
    assert run.scalars["mean_lead"] < wave_lead(1e6, 1e-5, 0.01) < wave_lead_iterated(1e6, 1e-5, 0.01)
