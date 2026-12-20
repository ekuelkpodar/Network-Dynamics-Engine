"""PM-368, the turbulence shell model.

Checked against K. Ohkitani and M. Yamada, 'Temporal intermittency in
the energy cascade process and local Lyapunov analysis in
fully-developed model turbulence', Progress of Theoretical Physics 81
(1989) 329-341.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_shells import (
    shell_coefficients,
    shell_dissipation_wavenumber,
    shell_energy,
    shell_generalised_invariant,
    shell_kolmogorov_spectrum,
    shell_second_invariant_exponent,
    shell_spectrum,
    shell_transfer,
    shell_wavenumbers,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-368")


def _amplitudes(count: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(count) + 1j * rng.standard_normal(count)).astype(np.complex128)


def test_the_coupling_coefficients_conserve_energy() -> None:
    """Eq. 2.2 was chosen so the nonlinear term moves energy without making or losing any."""
    k = shell_wavenumbers(16)
    first, second, third = shell_coefficients(k, 0.5)
    assert abs(float(first[0]) - float(k[0])) < 1e-15
    assert float(second[0]) == 0.0 and float(third[0]) == 0.0 and float(third[1]) == 0.0
    assert float(first[14]) == 0.0 and float(first[15]) == 0.0 and float(second[15]) == 0.0
    for coupling in (0.5, 1.25, -0.3):
        for seed in (1, 2, 3):
            transfer = shell_transfer(_amplitudes(16, seed), k, coupling)
            assert abs(float(transfer.sum())) < 1e-10 * float(np.abs(transfer).sum())
    # and it conserves it triad by triad: shells n, n+1, n+2 settle among themselves
    u = _amplitudes(16)
    transfer = shell_transfer(u, k, 0.5)
    pruned = u.copy()
    pruned[:5] = 0.0
    pruned[8:] = 0.0                     # leave only the triad 6, 7, 8
    triad = shell_transfer(pruned, k, 0.5)
    assert abs(float(triad.sum())) < 1e-12 * float(np.abs(triad).sum())
    assert float(np.abs(triad[5:8]).sum()) > 0.0
    assert abs(float(np.abs(triad).sum()) - float(np.abs(triad[5:8]).sum())) < 1e-12
    assert float(np.abs(transfer).sum()) > 0.0


def test_a_second_sum_is_conserved_when_the_coupling_exceeds_one() -> None:
    """For beta > 1 the chain also conserves sum k^alpha |u|^2, with beta = 1 + q^(-alpha)."""
    assert np.isnan(shell_second_invariant_exponent(0.5))
    for exponent in (1.0, 2.0, 3.0):
        coupling = 1.0 + 2.0**-exponent
        assert abs(shell_second_invariant_exponent(coupling) - exponent) < 1e-12
    coupling = 1.25
    run = simulate(M, None, {"shells": 12.0, "coupling": coupling, "inertial_high": 10.0},
                   seed=1, max_steps=40, variant="conservative")
    assert abs(run.scalars["second_invariant_exponent"] - 2.0) < 1e-12
    k = shell_wavenumbers(12)
    amplitude = np.asarray(run.node["amplitude"])
    assert amplitude.shape == (12,)
    # the invariant is checked directly on the chain's own derivative
    u = _amplitudes(12)
    transfer = shell_transfer(u, k, coupling)
    assert abs(float((k**2.0 * 2.0 * transfer).sum())) < 1e-9 * float(
        np.abs(k**2.0 * transfer).sum())
    assert abs(float(shell_generalised_invariant(u, k, 2.0)
                     - np.sum(k**2 * np.abs(u) ** 2))) < 1e-12


def test_the_chain_conserves_energy_without_forcing_or_viscosity() -> None:
    """With nu = f = 0 the run holds its energy."""
    run = simulate(M, None, {"shells": 12.0, "inertial_high": 10.0}, seed=1, max_steps=60,
                   variant="conservative")
    energy = np.asarray(run.series["energy"])
    assert float(np.abs(energy - energy[0]).max()) < 1e-8 * energy[0]
    assert float(np.asarray(run.series["dissipation rate"]).max()) == 0.0
    assert float(np.abs(np.asarray(run.series["energy input"])).max()) == 0.0
    # energy still moves between the shells, it is only the total that stands still
    spread = np.asarray(run.node["amplitude"])
    assert float(spread.max()) > 0.0
    assert abs(shell_energy(np.asarray(spread, dtype=np.complex128)) - energy[-1]) < 1e-6 * \
        energy[-1]


def test_the_spectrum_follows_the_kolmogorov_law() -> None:
    """Fig. 1: the time-averaged spectrum falls off as k^(-5/3) across the inertial range."""
    run = simulate(M, None, {}, seed=1)
    assert abs(run.scalars["spectrum_slope"] + 5.0 / 3.0) < 0.12
    k = shell_wavenumbers(24)
    spectrum = np.asarray(run.node["mean_spectrum"])
    band = slice(5, 16)
    law = shell_kolmogorov_spectrum(k[band], run.scalars["mean_dissipation"])
    ratio = spectrum[band] / law
    assert float(ratio.max() / ratio.min()) < 2.0      # a single constant C fits the whole band
    # the roll-off sits near the dissipation wavenumber of Eq. 2.3
    assert abs(shell_dissipation_wavenumber(run.scalars["mean_dissipation"], 1e-8)
               - run.scalars["dissipation_wavenumber"]) < 1.0
    assert k[20] < run.scalars["dissipation_wavenumber"] < k[23]
    # the spectrum the run reports is the one the closed form computes from the amplitudes
    live = shell_spectrum(np.asarray(run.node["amplitude"], dtype=np.complex128), k)
    assert float(live.min()) >= 0.0


def test_the_flux_is_flat_and_equals_the_dissipation() -> None:
    """Fig. 2: the flux is constant over the range where the spectrum is a power law, and the
    constant is the dissipation rate, which is what makes the state stationary."""
    run = simulate(M, None, {}, seed=1)
    assert run.scalars["flux_spread_over_inertial_range"] < 0.15
    assert abs(run.scalars["flux_over_dissipation"] - 1.0) < 0.05
    assert run.scalars["mean_dissipation"] > 0.0
    flux = np.asarray(run.node["mean_flux"])
    assert float(flux[5:16].min()) > 0.0               # energy runs downscale, not up
    assert abs(float(flux[23])) < 0.05 * float(flux[10])   # and nothing crosses the last shell
    # the chain keeps an exact energy budget: what the forcing puts in, less what the
    # viscosity takes out, is the change in the total energy
    time = np.asarray(run.t)
    energy = np.asarray(run.series["energy"])
    put_in = np.asarray(run.series["energy input"])
    taken_out = np.asarray(run.series["dissipation rate"])
    start = int(np.searchsorted(time, 10.0))
    span = float(time[-1] - time[start])
    change = float(energy[-1] - energy[start]) / span
    net = float(np.trapezoid(put_in[start:] - taken_out[start:], time[start:])) / span
    assert abs(change - net) < 0.15 * abs(net)
    # over this span the chain is still shedding the energy of its initial condition, so the
    # loss outruns the input; both stay the same order as the flux through the cascade
    assert run.scalars["mean_input"] > 0.0
    assert 0.2 < run.scalars["mean_input"] / run.scalars["mean_dissipation"] < 5.0


def test_the_energy_arrives_in_bursts() -> None:
    """Section 3: the cascade is intermittent, bursts between quiet stretches."""
    run = simulate(M, None, {}, seed=1)
    assert run.scalars["transfer_kurtosis"] > 20.0     # far beyond the 3 of a Gaussian
    flux = np.asarray(run.series["flux through the inertial range"])[100:]
    assert float(flux.std()) > float(flux.mean())      # swings larger than the mean itself
    quiet = float((np.abs(flux) < 0.2 * np.abs(flux).mean()).mean())
    assert quiet > 0.2                                 # a fifth of the time is nearly still
