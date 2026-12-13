"""Closed forms for the banking package: interbank deposits under a liquidity
shock (PM-254; Allen & Gale, 'Financial Contagion') and the leverage cycle
(PM-252; Aymanns & Farmer, 'The dynamics of the leverage cycle').  Equation
numbers are those of the sources.  :mod:`unde.analytic` re-exports the
functions.
"""

from __future__ import annotations

import math

__all__ = ["deposit_run_buffer", "deposit_run_contract", "deposit_run_liquidation_value",
           "deposit_run_shock_threshold", "leverage_cycle_initial_price",
           "leverage_cycle_market_price", "leverage_cycle_target"]


# ------------------------------------------------------- interbank deposits
def deposit_run_contract(early_fraction: float, short_asset: float,
                         long_return: float) -> tuple[float, float]:
    """The deposit contract (c1, c2) a bank can just honour when the share
    ``early_fraction`` of its consumers withdraws early: c1 = y / gamma from the
    short asset y (Allen & Gale Eq. 2) and c2 = R (1 - y) / (1 - gamma) from the
    long asset (Eqs. 1 and 3)."""
    return short_asset / early_fraction, long_return * (1.0 - short_asset) / (1.0 - early_fraction)


def deposit_run_buffer(early_share: float, early_fraction: float, short_asset: float,
                       long_return: float, scrap_value: float) -> float:
    """The buffer b(omega) = r (x - (1 - omega) c1 / R) of Allen & Gale
    Sec. 5.3: what a bank whose share ``early_share`` of consumers withdraws
    early can raise by liquidating the long asset while still leaving its late
    consumers c1 each."""
    c1, _ = deposit_run_contract(early_fraction, short_asset, long_return)
    return scrap_value * ((1.0 - short_asset) - (1.0 - early_share) * c1 / long_return)


def deposit_run_liquidation_value(claims_total: float, early_fraction: float, short_asset: float,
                                  scrap_value: float, long_return: float) -> float:
    """Value of one unit of deposits in a bankrupt bank whose own deposits in
    other banks, ``claims_total`` in all, are all in banks that pay in full,
    and which has issued as many deposits to other banks as it holds:
    (y + r x + Z c1) / (1 + Z).  With Z = z this is the upper bound of Allen &
    Gale Eq. 10, with Z = 3 z / 2 their Eq. 12; with Z = 0 it is the value
    y + r x at which a whole market ends (their Proposition 2, Step 3)."""
    c1, _ = deposit_run_contract(early_fraction, short_asset, long_return)
    return ((short_asset + scrap_value * (1.0 - short_asset) + claims_total * c1)
            / (1.0 + claims_total))


def deposit_run_shock_threshold(early_fraction: float, short_asset: float, long_return: float,
                                scrap_value: float) -> float:
    """The largest shock epsilon a bank survives on its own: the solution of
    epsilon c1 = b(gamma + epsilon) (Allen & Gale condition 8 with equality),
    epsilon = b(gamma) / (c1 (1 - r / R)).  A larger shock bankrupts the bank
    (condition 9)."""
    c1, _ = deposit_run_contract(early_fraction, short_asset, long_return)
    buffer = deposit_run_buffer(early_fraction, early_fraction, short_asset, long_return, scrap_value)
    return buffer / (c1 * (1.0 - scrap_value / long_return))


# ----------------------------------------------------------- leverage cycle
def leverage_cycle_target(riskiness: float, variance: float, cyclicality: float = -0.5,
                          risk_offset: float = 0.0) -> float:
    """The target leverage alpha (sigma^2 + sigma_0)^b of Aymanns & Farmer
    (their generalised target leverage, Sec. 2.1.5)."""
    return riskiness * math.pow(variance + risk_offset, cyclicality)


def leverage_cycle_initial_price(initial_leverage: float, equity: float, bank_weight: float,
                                 ownership: float) -> float:
    """The price at which a bank with the given equity that owns the share
    ``ownership`` of the asset and keeps the share ``bank_weight`` of its
    assets in it has assets of ``initial_leverage`` times its equity:
    lambda_0 E_0 w_B / n_0 (from A = n p / w_B, Aymanns & Farmer Sec. 4.2)."""
    return initial_leverage * equity * bank_weight / ownership


def leverage_cycle_market_price(bank_weight: float, bank_cash: float, bank_shares: float,
                                balance_sheet_change: float, noise_weight: float,
                                noise_cash: float) -> float:
    """The price that clears the market for one asset with one bank and one
    noise trader: the solution p of
    p = w_B (c_B + n p + dB) + w_N (c_N + (1 - n) p),
    the market-clearing condition of Aymanns & Farmer Sec. 2.4 for two
    investors whose shares add up to 1.  ``noise_weight`` is the weight the
    noise trader uses in this clearing."""
    return ((bank_weight * (bank_cash + balance_sheet_change) + noise_weight * noise_cash)
            / (1.0 - bank_weight * bank_shares - noise_weight * (1.0 - bank_shares)))
