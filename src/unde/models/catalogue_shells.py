"""Specification of the turbulence shell model of batch B10 (PM-368,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, ShellTurbulenceRule, SourceRef

_T = "tests/verification/test_b10_shells.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "shells", "ratio", "base_wavenumber", "viscosity", "coupling", "force_real",
    "force_imaginary", "forced_shell", "inertial_low", "inertial_high", "step", "block",
    "burn_in", "sample")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


SHELLS = ModelSpec(
    id="PM-368", name="Turbulence shell model", engine="E4",
    summary="A chain of scales, each one twice as fine as the last, passing energy down from "
            "the scale it is fed at to the scale where viscosity burns it. The chain reproduces "
            "Kolmogorov's -5/3 spectrum, and the energy does not trickle down steadily: it goes "
            "in bursts separated by quiet stretches.",
    rule=ShellTurbulenceRule(**_R),
    variants={"conservative": ShellTurbulenceRule(**_R, conservative=True)},
    substrates=("none",),
    params=(
        _p("shells", "N", "number of shells in the chain", 24.0,
           "N = 24, the chain the source integrates", origin="source", lower=6.0, upper=100.0),
        _p("ratio", "q", "ratio between one shell's wavenumber and the last", 2.0,
           "q = 2", origin="source", lower=1.001, upper=100.0),
        _p("base_wavenumber", "k_0", "wavenumber the chain is built from", 0.0625,
           "k_0 = 2^-4", origin="source", lower=1e-9, upper=1e6),
        _p("viscosity", "nu", "kinematic viscosity", 1e-8,
           "nu = 10^-8, which puts the dissipation scale near the top of the chain",
           origin="source", upper=1.0),
        _p("coupling", "beta", "constant that fixes the three coupling coefficients", 0.5,
           "beta = 1/2, chosen by the source so that energy is the only conserved sum; any "
           "beta above one adds a second one", origin="source", lower=-10.0, upper=10.0),
        _p("force_real", "Re f", "real part of the steady force", 0.005,
           "f = (1 + i) x 5 x 10^-3", origin="source", lower=-1e6, upper=1e6),
        _p("force_imaginary", "Im f", "imaginary part of that force", 0.005,
           "f = (1 + i) x 5 x 10^-3", origin="source", lower=-1e6, upper=1e6),
        _p("forced_shell", "n_f", "shell the force acts on", 4.0,
           "the Kronecker delta of Eq. 2.1 is at n = 4", origin="source", lower=1.0, upper=100.0),
        _p("inertial_low", "n_1", "first shell of the range the averages are taken over", 6.0,
           "two shells above the forced one, which is where the flux has flattened out",
           lower=1.0, upper=100.0),
        _p("inertial_high", "n_2", "last shell of that range", 16.0,
           "eight shells below the end of the chain, so the average stops well short of the "
           "dissipation range", lower=2.0, upper=100.0),
        _p("step", "dt", "integration step", 1e-4,
           "dt = 10^-4, the step the source marches with; the viscous rate on the finest shell "
           "is about 10^4, so a longer step is unstable", origin="source", unit="time",
           lower=1e-9, upper=1.0),
        _p("block", "block", "time between recorded rows", 0.1,
           "a tenth of a unit of time, which is a thousand steps a row", unit="time",
           lower=1e-6, upper=100.0),
        _p("burn_in", "t_0", "time thrown away before the averages start", 10.0,
           "ten units of time; starting the chain on the Kolmogorov scaling makes the transient "
           "a few units long", unit="time", upper=1e6),
        _p("sample", "stride", "steps between samples of the averaged quantities", 50.0,
           "every fiftieth step, which is far more often than the turnover time of any shell "
           "in the range averaged over", lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1143/ptp.81.329",
        implemented_from="K. Ohkitani and M. Yamada, 'Temporal intermittency in the energy "
                         "cascade process and local Lyapunov analysis in fully-developed model "
                         "turbulence', Progress of Theoretical Physics 81 (1989) 329-341, the "
                         "copy indexed by typeset.io",
        url="https://typeset.io/papers/temporal-intermittency-in-the-energy-cascade-process-and-2h2kw0qyxq",
        read="full",
        locations="Section 2.1 for the model (Eqs. 2.1-2.2) and its parameter values, Section "
                  "2.2 for the Kolmogorov scaling (Eqs. 2.3-2.4) with Figs. 1-3, and Section 3 "
                  "for the intermittency of the energy cascade",
        notes="The chain, its conserved sums, the Kolmogorov spectrum, the flat energy flux and "
              "the burstiness of the transfer are built. The measured spectrum slope over the "
              "inertial range is about -1.70 against the -5/3 the source draws. The dissipation "
              "rate is strongly intermittent here: twenty-unit windows of a long run range from "
              "0.8 x 10^-3 to 3.2 x 10^-3 around a mean of 1.6 x 10^-3, which brackets the "
              "1.29 x 10^-3 the source reports but does not pin it down. Sixty units of time are "
              "not long enough for the chain to forget its initial condition: over the "
              "default run the viscosity takes out about two and a half times what the "
              "forcing puts in, the difference being the energy the chain started with, "
              "and the energy budget closes on that difference. The source's turnover "
              "time, the square root of the mean square of u_n over its own rate of change, "
              "falls off as k^-0.50 here rather than the k^-2/3 the source reads off Fig. 3, so "
              "it is not built. The Lyapunov spectrum and the Lyapunov vectors of Sections 2.3 "
              "and 4, which are the second half of the paper, are not built.",
    ),
    analytic=("shell_wavenumbers", "shell_coefficients", "shell_nonlinear", "shell_energy",
              "shell_enstrophy", "shell_spectrum", "shell_transfer", "shell_flux",
              "shell_second_invariant_exponent", "shell_generalised_invariant",
              "shell_dissipation_wavenumber", "shell_kolmogorov_spectrum"),
    verification=(
        _T + "test_the_coupling_coefficients_conserve_energy",
        _T + "test_a_second_sum_is_conserved_when_the_coupling_exceeds_one",
        _T + "test_the_chain_conserves_energy_without_forcing_or_viscosity",
        _T + "test_the_spectrum_follows_the_kolmogorov_law",
        _T + "test_the_flux_is_flat_and_equals_the_dissipation",
        _T + "test_the_energy_arrives_in_bursts",
    ),
)

SHELL_SPECS = (SHELLS,)
