"""Results of L. Lamport, 'Time, clocks, and the ordering of events in a
distributed system', CACM 21(7), 558-565 (1978), for PM-530
(lamport-clocks rule)."""

from __future__ import annotations

__all__ = ["lamport_anomaly_free", "lamport_skew_bound"]


def lamport_skew_bound(d: int, kappa: float, tau: float, xi: float) -> float:
    """Theorem: with diameter d, drift below kappa, a message every tau
    over every arc with unpredictable delay below xi, PC2 holds with
    epsilon ~ d (2 kappa tau + xi) for t > t0 + tau d (for mu + xi << tau)."""
    return d * (2 * kappa * tau + xi)


def lamport_anomaly_free(epsilon: float, kappa: float, mu: float) -> bool:
    """epsilon / (1 - kappa) <= mu: with PC1 and PC2 the Strong Clock
    Condition holds and anomalous behaviour is impossible."""
    return epsilon / (1 - kappa) <= mu
