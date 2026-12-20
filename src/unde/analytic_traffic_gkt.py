"""Closed forms for the gas-kinetic-based traffic model of PM-471 (M.
Treiber, A. Hennecke and D. Helbing, 'Derivation, properties, and
simulation of a gas-kinetic-based, non-local traffic model', Physical
Review E 59 (1999) 239-253).

The GKT model is two conservation-law-like equations for the vehicle
density rho(x, t) and the average velocity V(x, t) of a lane of
freeway.  Density is conserved (Eq. 27); the velocity relaxes towards
the drivers' desired velocity and is pushed down by a braking term
that is *non-local*: it is evaluated not where the driver is but at
the interaction point

    x_a = x + gamma (1/rho_max + T V),                        (Sec. II C)

a safe distance and a time headway ahead, which is what the drivers
are looking at.  The strength of the braking depends on how much
faster the driver is than the traffic there, through the Boltzmann
factor of Eq. 19, and on the velocity variance, taken to be a
density-dependent fraction A(rho) of the squared velocity (Eq. 22).

The functions here are everything the model says about homogeneous
traffic, which is where its parameters are calibrated: the variance
prefactor, the correlation factor of Eq. 26, the equilibrium velocity
of Eq. 23 and the flow of Eq. 25, with the capacity of the road read
off them, and the dimensionless desired velocity whose critical value
the source gives for global stability.

Velocities are in km/h, densities in vehicles per km and times in
seconds throughout, which are the units of the source's Table I.
"""

from __future__ import annotations

import math


def gkt_variance_prefactor(density: float, free: float, extra: float, centre: float,
                           width: float) -> float:
    """A(rho) of Eq. 22, the velocity variance as a fraction of the squared velocity.

    A Fermi function rising from ``free`` at low density to ``free +
    2 extra`` in congested traffic, with the crossover at ``centre``
    and width ``width``.
    """
    return float(free + extra * (math.tanh((density - centre) / width) + 1.0))


def gkt_correlation(density: float, desired: float, headway: float, relaxation: float,
                    jam_density: float, jam_prefactor: float) -> float:
    """P(rho) of Eq. 26, the factor by which vehicles' space requirements raise the
    interaction rate.

    It is fixed, not fitted: it is what makes the time headway in
    dense homogeneous traffic come out as ``headway``.
    """
    room = 1.0 - density / jam_density
    if room <= 0.0:
        raise ValueError("the density cannot reach the maximum density")
    hours = relaxation / 3600.0
    return float(desired * density * (headway / 3600.0) ** 2
                 / (hours * jam_prefactor * room * room))


def gkt_equilibrium_velocity(density: float, desired: float, headway: float,
                             relaxation: float, jam_density: float, free: float,
                             extra: float, centre: float, width: float) -> float:
    """V_e(rho) of Eq. 23, the velocity of homogeneous stationary traffic.

    Below the jam density this is the positive root of the quadratic
    the braking term leaves when every gradient vanishes; it falls
    from ``desired`` at an empty road to the time-headway velocity
    ``(1/rho - 1/rho_max)/T`` when the road is full.
    """
    if density <= 0.0:
        return float(desired)
    prefactor = gkt_variance_prefactor(density, free, extra, centre, width)
    jam = gkt_variance_prefactor(jam_density, free, extra, centre, width)
    correlation = gkt_correlation(density, desired, headway, relaxation, jam_density, jam)
    hours = relaxation / 3600.0
    squared = desired / (hours * density * prefactor * correlation)   # Eq. 24
    return float(0.5 * squared / desired
                 * (-1.0 + math.sqrt(1.0 + 4.0 * desired * desired / squared)))


def gkt_equilibrium_flow(density: float, desired: float, headway: float, relaxation: float,
                         jam_density: float, free: float, extra: float, centre: float,
                         width: float) -> float:
    """Q_e(rho) = rho V_e(rho) of Eq. 25, in vehicles an hour and lane."""
    return float(density * gkt_equilibrium_velocity(density, desired, headway, relaxation,
                                                    jam_density, free, extra, centre, width))


def gkt_capacity(desired: float, headway: float, relaxation: float, jam_density: float,
                 free: float, extra: float, centre: float, width: float,
                 steps: int = 2000) -> tuple[float, float]:
    """The largest equilibrium flow the road carries, and the density at which it does."""
    best = (0.0, 0.0)
    for i in range(1, steps):
        density = jam_density * i / steps
        flow = gkt_equilibrium_flow(density, desired, headway, relaxation, jam_density, free,
                                    extra, centre, width)
        if flow > best[0]:
            best = (flow, density)
    return (float(best[0]), float(best[1]))


def gkt_boltzmann(difference: float) -> float:
    """B(delta_V) of Eq. 19, how hard a driver brakes at a given velocity difference.

    One when the traffic ahead moves at the same speed, growing like
    twice the squared difference when it is much slower and vanishing
    when it is much faster: a driver who is dropping behind does not
    brake however small the gap.
    """
    density = math.exp(-0.5 * difference * difference) / math.sqrt(2.0 * math.pi)
    below = 0.5 * (1.0 + math.erf(difference / math.sqrt(2.0)))
    return float(2.0 * (difference * density + (1.0 + difference * difference) * below))


def gkt_interaction_point(position: float, velocity: float, anticipation: float,
                          headway: float, jam_density: float) -> float:
    """x_a = x + gamma (1/rho_max + T V), the point the driver is reacting to, in km."""
    return float(position + anticipation * (1.0 / jam_density
                                            + headway * velocity / 3600.0))


def gkt_scaled_desired(desired: float, relaxation: float, jam_density: float) -> float:
    """V_0' = rho_max V_0 tau of the source's scaled equations (32)-(33).

    At the source's anticipation factor of 1.2, homogeneous traffic is
    stable at every density and every perturbation when this is below
    59, which at the parameters of Table I means a relaxation time of
    about 12 seconds.
    """
    return float(jam_density * desired * relaxation / 3600.0)


def gkt_group_velocity(first_density: float, first_flow: float, second_density: float,
                       second_flow: float) -> float:
    """The velocity of a front between two states, (Q2 - Q1)/(rho2 - rho1), in km/h.

    Taken between the jam and the traffic downstream of it, this is
    the velocity of the jam's own downstream front, which the source
    finds to be nearly independent of how much traffic is flowing in.
    """
    gap = second_density - first_density
    if gap == 0.0:
        raise ValueError("a front needs two different densities")
    return float((second_flow - first_flow) / gap)
