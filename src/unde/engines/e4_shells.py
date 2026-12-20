"""Engine E4, the turbulence shell model (K. Ohkitani and M. Yamada,
Progress of Theoretical Physics 81 (1989) 329-341).

Executes :class:`~unde.spec.ShellTurbulenceRule` with no network.
Wavenumber space is cut into ``shells`` geometric shells and each
carries one complex amplitude obeying Eq. 2.1, with the coefficients
of Eq. 2.2.  Energy is put in at one shell by a steady complex force
and taken out at the small scales by viscosity; in between the
nonlinear term moves it from shell to shell and conserves it exactly.

The amplitudes are marched with the classical fourth-order Runge-Kutta
rule at the step the source gives, and the run records the energy, the
dissipation rate and the flux through the middle of the inertial range
every ``block``.  After ``burn_in`` the spectrum, the flux and the
transfer are accumulated, and the scalars report the time averages:
the slope of the spectrum, which should be -5/3, the flux, which
should be flat across the inertial range and equal to the dissipation
rate, and the kurtosis of the transfer, which is the temporal
intermittency the paper is about.

With ``conservative`` set the viscosity and the forcing are dropped,
which leaves the nonlinear term alone and lets the conserved sums be
checked.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_shells import (
    shell_coefficients,
    shell_dissipation_wavenumber,
    shell_energy,
    shell_enstrophy,
    shell_second_invariant_exponent,
    shell_wavenumbers,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ShellTurbulenceRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("shells", "ratio", "base_wavenumber", "viscosity", "coupling", "force_real",
         "force_imaginary", "forced_shell", "inertial_low", "inertial_high", "step", "block",
         "burn_in", "sample")


class ShellTurbulenceEngine(SteppedEngine):
    """Engine E4 for the turbulence shell model (see the module docstring)."""

    code = "E4"
    default_max_steps = 600
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: ShellTurbulenceRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ShellTurbulenceRule)
        v = self._values(params, rule)
        count = int(v["shells"])
        if count < 6 or count != v["shells"]:
            raise ValueError(f"{spec.id}: the chain needs a whole number of shells, at least six")
        if v["ratio"] <= 1.0:
            raise ValueError(f"{spec.id}: each shell must be wider than the last, so the ratio "
                             "must exceed one")
        if v["base_wavenumber"] <= 0 or v["step"] <= 0 or v["block"] <= 0:
            raise ValueError(f"{spec.id}: the base wavenumber and the two steps must be positive")
        if v["viscosity"] < 0:
            raise ValueError(f"{spec.id}: the viscosity cannot be negative")
        if v["burn_in"] < 0:
            raise ValueError(f"{spec.id}: the burn-in cannot be negative")
        if v["sample"] < 1 or v["sample"] != int(v["sample"]):
            raise ValueError(f"{spec.id}: the sampling stride must be a whole number of steps")
        if not 1 <= v["forced_shell"] <= count or v["forced_shell"] != int(v["forced_shell"]):
            raise ValueError(f"{spec.id}: the forced shell must be one of the shells")
        low, high = int(v["inertial_low"]), int(v["inertial_high"])
        if not 1 <= low < high <= count:
            raise ValueError(f"{spec.id}: the inertial range must be a run of shells inside the "
                             "chain")
        if low <= v["forced_shell"]:
            raise ValueError(f"{spec.id}: the inertial range must lie above the forced shell")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ShellTurbulenceRule)
        v = self._values(params, rule)
        count = int(v["shells"])
        wavenumbers = shell_wavenumbers(count, v["ratio"], v["base_wavenumber"])
        first, second, third = shell_coefficients(wavenumbers, v["coupling"])
        force = np.zeros(count, dtype=np.complex128)
        viscosity = np.zeros(count, dtype=np.float64)
        if not rule.conservative:
            force[int(v["forced_shell"]) - 1] = complex(v["force_real"], v["force_imaginary"])
            viscosity = v["viscosity"] * wavenumbers**2
        return {**v, "conservative": rule.conservative, "n": count, "k": wavenumbers,
                "c1": first, "c2": second, "c3": third, "force": force, "damping": viscosity,
                "inertial": slice(int(v["inertial_low"]) - 1, int(v["inertial_high"])),
                "exponent": shell_second_invariant_exponent(v["coupling"], v["ratio"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("energy", "enstrophy", "dissipation rate", "flux through the inertial range",
                "energy input")

    @staticmethod
    def _nonlinear(c: dict[str, Any], u: NDArray[np.complex128]) -> NDArray[np.complex128]:
        up1 = np.concatenate((u[1:], [0.0]))
        up2 = np.concatenate((u[2:], [0.0, 0.0]))
        down1 = np.concatenate(([0.0], u[:-1]))
        down2 = np.concatenate(([0.0, 0.0], u[:-2]))
        return np.asarray(1j * (c["c1"] * np.conj(up1) * np.conj(up2)
                                + c["c2"] * np.conj(down1) * np.conj(up1)
                                + c["c3"] * np.conj(down1) * np.conj(down2)),
                          dtype=np.complex128)

    def _rates(self, c: dict[str, Any], u: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return np.asarray(self._nonlinear(c, u) - c["damping"] * u + c["force"],
                          dtype=np.complex128)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        # started on the Kolmogorov scaling, which cuts the transient from days to a few
        # turnover times; the amplitude is set by the forcing it will have to carry
        size = abs(complex(c["force_real"], c["force_imaginary"])) or 1.0
        amplitude = (size / c["k"]) ** (1.0 / 3.0)
        phase = np.exp(2j * np.pi * rng.random(c["n"]))
        state.data.update(u=np.asarray(amplitude * phase, dtype=np.complex128), t=0.0,
                          spectrum=np.zeros(c["n"]), flux=np.zeros(c["n"]),
                          transfer=[], dissipation=0.0, input=0.0, samples=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        u = d["u"]
        energy, enstrophy = shell_energy(u), shell_enstrophy(u, c["k"])
        transfer = np.real(np.conj(u) * self._nonlinear(c, u))
        flux = float(np.cumsum(transfer[::-1])[::-1][c["inertial"]].mean())
        return [energy, enstrophy, 2.0 * c["viscosity"] * enstrophy if not c["conservative"]
                else 0.0, flux, float(np.real(np.conj(u) @ c["force"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dt, stride = c["step"], int(c["sample"])
        steps = max(1, round(c["block"] / dt))
        u = d["u"]
        for index in range(steps):
            k1 = self._rates(c, u)
            k2 = self._rates(c, u + 0.5 * dt * k1)
            k3 = self._rates(c, u + 0.5 * dt * k2)
            k4 = self._rates(c, u + dt * k3)
            u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if d["t"] + (index + 1) * dt >= c["burn_in"] and index % stride == 0:
                squares = np.abs(u) ** 2
                transfer = np.real(np.conj(u) * self._nonlinear(c, u))
                d["spectrum"] += squares / (2.0 * c["k"])
                d["flux"] += np.cumsum(transfer[::-1])[::-1]
                d["dissipation"] += float(np.sum(c["viscosity"] * c["k"] ** 2 * squares))
                d["input"] += float(np.real(np.conj(u) @ c["force"]))
                d["transfer"].append(float(transfer[c["inertial"]].mean()))
                d["samples"] += 1
        d["u"] = u
        d["t"] += steps * dt
        if not np.all(np.isfinite(u)):
            return "the amplitudes have blown up: the step is too long for this viscosity"
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        u = d["u"]
        out: dict[str, Any] = {"energy": shell_energy(u), "enstrophy": shell_enstrophy(u, c["k"]),
                               "samples": int(d["samples"]),
                               "second_invariant_exponent": c["exponent"]}
        if d["samples"] == 0:
            return out
        spectrum = d["spectrum"] / d["samples"]
        flux = d["flux"] / d["samples"]
        dissipation = d["dissipation"] / d["samples"]
        band = c["inertial"]
        slope = float(np.polyfit(np.log(c["k"][band]), np.log(spectrum[band]), 1)[0])
        transfer = np.asarray(d["transfer"], dtype=np.float64)
        centred = transfer - transfer.mean()
        spread = float(centred.std())
        out.update({
            "spectrum_slope": slope,
            "mean_dissipation": dissipation,
            "mean_input": float(d["input"] / d["samples"]),
            "mean_flux": float(flux[band].mean()),
            "flux_spread_over_inertial_range": (float(np.ptp(flux[band]) / abs(flux[band].mean()))
                                                if flux[band].mean() else float("nan")),
            "flux_over_dissipation": (float(flux[band].mean() / dissipation) if dissipation
                                      else float("nan")),
            "dissipation_wavenumber": (shell_dissipation_wavenumber(dissipation, c["viscosity"])
                                       if dissipation > 0 and c["viscosity"] > 0
                                       else float("nan")),
            "transfer_kurtosis": (float((centred**4).mean() / spread**4) if spread > 0
                                  else float("nan")),
        })
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        samples = max(d["samples"], 1)
        return {"wavenumber": np.asarray(c["k"], dtype=np.float64),
                "amplitude": np.asarray(np.abs(d["u"]), dtype=np.float64),
                "mean_spectrum": np.asarray(d["spectrum"] / samples, dtype=np.float64),
                "mean_flux": np.asarray(d["flux"] / samples, dtype=np.float64)}
