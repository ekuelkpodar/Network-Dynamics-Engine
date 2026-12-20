"""Engine E4, the BitTorrent fluid model (D. Qiu and R. Srikant, ACM
SIGCOMM Computer Communication Review 34 (2004) 367-378).

Executes :class:`~unde.spec.BitTorrentRule` with no network.  Two
numbers are followed: the downloaders x and the seeds y, obeying Eq. 1,

    dx/dt = lambda - theta x - min{c x, mu (eta x + y)},
    dy/dt = min{c x, mu (eta x + y)} - gamma y.

Downloaders arrive at ``arrival``, upload to one another at the
fraction ``efficiency`` of their bandwidth, finish and turn into seeds,
and the seeds leave at ``seed_departure``.  Which of the two terms in
the minimum binds decides everything: either the download bandwidth or
the sharing between peers is the bottleneck, and the source's single
rate beta covers both cases.

With ``piece_sharing`` set the efficiency is not a parameter but is
computed at every step from Eq. 7, with the number of connected
downloaders taken as min(x - 1, K).  With ``fluctuations`` set the
Ornstein-Uhlenbeck process of Eqs. 12-13 is integrated alongside and
added to the two counts, which is the source's Gaussian description of
how far a real swarm wanders from the fluid model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_bittorrent import (
    bittorrent_dies,
    bittorrent_download_time,
    bittorrent_efficiency,
    bittorrent_eigenvalues,
    bittorrent_equilibrium,
    bittorrent_jacobian,
    bittorrent_noise,
    bittorrent_rate,
    bittorrent_upload_limited,
    bittorrent_variance,
)
from ..run.config import InitSpec, StopSpec
from ..spec import BitTorrentRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("arrival", "upload", "download", "abort", "seed_departure", "efficiency", "pieces",
         "max_peers", "start_downloaders", "start_seeds", "step", "block")


class BitTorrentEngine(SteppedEngine):
    """Engine E4 for the BitTorrent fluid model (see the module docstring)."""

    code = "E4"
    default_max_steps = 2000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: BitTorrentRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BitTorrentRule)
        v = self._values(params, rule)
        for key in ("arrival", "upload", "download", "seed_departure", "step", "block"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key.replace('_', ' ')} must be positive")
        if v["abort"] < 0:
            raise ValueError(f"{spec.id}: the rate at which downloads are given up cannot be "
                             "negative")
        if not 0 <= v["efficiency"] <= 1:
            raise ValueError(f"{spec.id}: the sharing efficiency lies in [0, 1]")
        if v["download"] < v["upload"]:
            raise ValueError(f"{spec.id}: the source takes the download bandwidth to be at least "
                             "the upload bandwidth of a peer")
        if v["start_downloaders"] < 0 or v["start_seeds"] < 0:
            raise ValueError(f"{spec.id}: a swarm cannot start with a negative number of peers")
        if rule.piece_sharing and (v["pieces"] < 2 or v["max_peers"] < 1):
            raise ValueError(f"{spec.id}: sharing by pieces needs at least two pieces and one "
                             "connection")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BitTorrentRule)
        v = self._values(params, rule)
        efficiency = v["efficiency"]
        if rule.piece_sharing:
            efficiency = bittorrent_efficiency(int(v["pieces"]), int(v["max_peers"]))
        rate = bittorrent_rate(v["download"], v["upload"], efficiency, v["seed_departure"])
        limited = bittorrent_upload_limited(v["download"], v["upload"], efficiency,
                                            v["seed_departure"])
        jacobian = bittorrent_jacobian(v["abort"], v["upload"], efficiency, v["seed_departure"],
                                       v["download"], limited)
        downloaders, seeds = bittorrent_equilibrium(v["arrival"], v["abort"], rate,
                                                    v["seed_departure"])
        data = {**v, "fluctuations": rule.fluctuations, "piece_sharing": rule.piece_sharing,
                "settled_efficiency": efficiency, "rate": rate, "upload_limited": limited,
                "jacobian": jacobian, "eigenvalues": bittorrent_eigenvalues(jacobian),
                "equilibrium": (downloaders, seeds),
                "download_time": bittorrent_download_time(v["abort"], rate),
                "dies": bittorrent_dies(efficiency, v["upload"], v["seed_departure"])}
        if rule.fluctuations and rate > 0.0:
            noise = bittorrent_noise(v["abort"], rate)
            data["noise"] = noise
            data["covariance"] = bittorrent_variance(jacobian, noise)
        return data

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("downloaders", "seeds", "completion rate", "sharing efficiency")

    @staticmethod
    def _efficiency(c: dict[str, Any], downloaders: float) -> float:
        if not c["piece_sharing"]:
            return float(c["efficiency"])
        peers = int(min(max(downloaders - 1.0, 0.0), c["max_peers"]))
        return bittorrent_efficiency(int(c["pieces"]), peers)

    def _rates(self, c: dict[str, Any], state: NDArray[np.float64]) -> NDArray[np.float64]:
        downloaders, seeds = max(float(state[0]), 0.0), max(float(state[1]), 0.0)
        efficiency = self._efficiency(c, downloaders)
        served = min(c["download"] * downloaders,
                     c["upload"] * (efficiency * downloaders + seeds))
        return np.array([c["arrival"] - c["abort"] * downloaders - served,
                         served - c["seed_departure"] * seeds], dtype=np.float64)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(y=np.array([c["start_downloaders"], c["start_seeds"]],
                                     dtype=np.float64),
                          wander=np.zeros(2, dtype=np.float64), t=0.0,
                          rng=generator(state.seed))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        downloaders, seeds = float(d["y"][0]), float(d["y"][1])
        efficiency = self._efficiency(c, downloaders)
        served = min(c["download"] * downloaders,
                     c["upload"] * (efficiency * downloaders + seeds))
        spread = np.sqrt(c["arrival"]) * d["wander"] if c["fluctuations"] else 0.0
        shown = np.maximum(np.array([downloaders, seeds]) + spread, 0.0)
        return [float(shown[0]), float(shown[1]), served, efficiency]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, dt = c["block"], c["step"]
        while left > 1e-15:
            step = min(dt, left)
            y = d["y"]
            k1 = self._rates(c, y)
            k2 = self._rates(c, y + 0.5 * step * k1)
            k3 = self._rates(c, y + 0.5 * step * k2)
            k4 = self._rates(c, y + step * k3)
            d["y"] = np.maximum(y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)
            if c["fluctuations"] and "noise" in c:
                # Euler-Maruyama on Eq. 12, the Ornstein-Uhlenbeck process about the fluid model
                draw = d["rng"].standard_normal(c["noise"].shape[1]) * np.sqrt(step)
                d["wander"] = (d["wander"] + step * (c["jacobian"] @ d["wander"])
                               + c["noise"] @ draw)
            left -= step
            d["t"] += step
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        downloaders, seeds = float(d["y"][0]), float(d["y"][1])
        predicted_x, predicted_y = c["equilibrium"]
        eigenvalues = c["eigenvalues"]
        out: dict[str, Any] = {
            "downloaders": downloaders,
            "seeds": seeds,
            "predicted_downloaders": predicted_x,
            "predicted_seeds": predicted_y,
            "effective_rate": c["rate"],
            "download_time": c["download_time"],
            # Little's law on the swarm as the source applies it: T = x / lambda
            "measured_download_time": downloaders / c["arrival"],
            "upload_limited": bool(c["upload_limited"]),
            "sharing_efficiency": c["settled_efficiency"],
            "slowest_decay": float(np.max(eigenvalues.real)),
            "locally_stable": bool(np.max(eigenvalues.real) < 0.0),
            "swarm_dies": bool(c["dies"]),
        }
        if "covariance" in c:
            out["downloader_variance"] = float(c["covariance"][0, 0] * c["arrival"])
            out["seed_variance"] = float(c["covariance"][1, 1] * c["arrival"])
        return out
