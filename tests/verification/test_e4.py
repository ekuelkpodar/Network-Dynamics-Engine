"""Verification of engine E4 with the Bass model."""

from __future__ import annotations

import numpy as np
import pytest

from unde import analytic, simulate

#: Bass (1969) Table I (m in thousands, p, q) and Table 2 (predicted time of peak
#: in years, predicted magnitude of peak in millions)
TABLE = {
    "Electric refrigerators": (40001, 0.0026167, 0.21566, 20.1, 2.20),
    "Home freezers": (21973, 0.018119, 0.17110, 11.6, 1.2),
    "Black & white television": (96717, 0.027877, 0.25105, 7.8, 7.5),
    "Water softeners": (5793, 0.017703, 0.29695, 8.9, 0.5),
    "Room air conditioners": (16895, 0.010399, 0.41861, 8.6, 1.8),
    "Clothes dryers": (15092, 0.017206, 0.35688, 8.1, 1.5),
    "Power lawnmowers": (44751, 0.0091837, 0.33790, 10.3, 4.0),
    "Electric bed coverings": (76589, 0.005876, 0.24387, 14.9, 4.8),
    "Automatic coffee makers": (58838, 0.017135, 0.30145, 9.0, 4.8),
    "Steam irons": (55696, 0.028632, 0.32791, 6.8, 5.5),
    "Record players": (21937, 0.024796, 0.65410, 4.8, 3.8),
}


@pytest.mark.parametrize(("p", "q"), [(0.027877, 0.25105), (0.0026167, 0.21566), (0.3, 0.1), (0.05, 0.05)])
def test_bass_matches_closed_form(p: float, q: float) -> None:
    """Integrating dF/dT = (p + qF)(1 - F) reproduces Bass's closed form
    F(T) = (1 - e^{-(p+q)T}) / (1 + (q/p) e^{-(p+q)T}) (p. 218), and the
    identities S = m f and Y = m F, including a case with q <= p (no interior peak)."""
    m = 1000.0
    r = simulate("PM-024", p=p, q=q, m=m, max_time=40.0)
    f = analytic.bass_fraction(p, q, r.t)
    assert r.t[0] == 0.0 and r.t[-1] == 40.0 and r.stop_reason == "time-limit"
    assert np.max(np.abs(r.series["F"] - f)) < 1e-9
    assert np.allclose(r.series["adopters"], m * f, atol=1e-6)
    assert np.allclose(r.series["sales"], m * (p + q * f) * (1 - f), atol=1e-6)
    if q <= p:
        assert r.scalars["peak_sales_time"] == 0.0  # sales fall from the start (Fig. 3)


def test_bass_reproduces_table_2() -> None:
    """Bass (1969), Table 2: predicted time and magnitude of the sales peak for the
    eleven products, from the Table I estimates via T* = ln(q/p)/(p+q) and
    S(T*) = m (p+q)^2 / 4q.

    The simulated peak equals those formulas (to the output spacing).  The
    formulas evaluated on the printed Table I values differ from the printed
    Table 2 by up to 0.27 years (home freezers: 11.87 against 11.6) and
    0.15 million (coffee makers: 4.95 against 4.8); the paper's two tables are
    not exactly consistent at the precision printed (docs/REGISTRY_ISSUES.md).
    The tolerances below are those observed gaps, not tuned to hide a defect:
    the exact check is test_bass_matches_closed_form."""
    for name, (m, p, q, t_star, s_star) in TABLE.items():
        t_formula, s_formula = analytic.bass_peak(p, q, m)
        horizon = 2.0 * t_formula
        r = simulate("PM-024", p=p, q=q, m=m, max_time=horizon)
        dt = horizon / 200
        assert abs(r.scalars["peak_sales_time"] - t_formula) <= dt, name
        assert r.scalars["peak_sales"] == pytest.approx(s_formula, rel=1e-3), name
        # adopters at the peak: Y(T*) = m (q - p) / 2q
        k = int(np.argmin(np.abs(r.t - t_formula)))
        assert r.series["adopters"][k] == pytest.approx(m * (q - p) / (2 * q), rel=0.02), name
        assert abs(t_formula - t_star) < 0.3, name
        assert abs(s_formula / 1000 - s_star) < 0.16, name
