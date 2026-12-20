"""Specification of the gas-kinetic-based traffic model of batch B10
(PM-471, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, TrafficGktRule

_T = "tests/verification/test_b10_traffic_gkt.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "desired", "jam_density", "relaxation", "headway", "anticipation", "free_variance",
    "extra_variance", "variance_centre", "variance_width", "road", "cells", "density",
    "amplitude", "rise", "fall", "offset", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


TRAFFIC_GKT = ModelSpec(
    id="PM-471", name="Gas-kinetic-based traffic model", engine="E4",
    summary="A lane of freeway as a compressible fluid, with one difference from every "
            "earlier fluid model of traffic: drivers react not to the density where they are "
            "but to the density a safe distance and a time headway ahead of them. That one "
            "change keeps the upstream edge of a jam sharp instead of smearing it out, and it "
            "reproduces what freeway traffic actually does: at low and high densities a "
            "disturbance dies away, in between it grows into a single cluster or a whole "
            "cascade of stop-and-go waves, and the flow coming out of a jam is nearly the "
            "same whatever is flowing in.",
    rule=TrafficGktRule(**_R),
    variants={"local_braking": TrafficGktRule(**_R, local_braking=True),
              "constant_variance": TrafficGktRule(**_R, constant_variance=True)},
    substrates=("none",),
    params=(
        _p("desired", "V_0", "velocity drivers aim for on an empty road", 110.0,
           "110 km/h, the Table I fit to the Dutch motorway A9", origin="source", unit="km/h",
           lower=1.0, upper=400.0),
        _p("jam_density", "rho_max", "density of a standing queue", 160.0,
           "160 vehicles a km, the Table I fit: a little over six metres a vehicle",
           origin="source", unit="vehicles/km", lower=1.0, upper=1000.0),
        _p("relaxation", "tau", "time drivers take to reach their desired velocity", 35.0,
           "35 s, the Table I fit; it is also roughly the time a car takes to reach 100 km/h",
           origin="source", unit="s", lower=0.1, upper=600.0),
        _p("headway", "T", "safe time headway to the vehicle in front", 1.8,
           "1.8 s, the Table I fit, which is the German rule of a gap in metres of half the "
           "velocity in km/h", origin="source", unit="s", lower=0.01, upper=60.0),
        _p("anticipation", "gamma", "how far ahead drivers look, in safe distances", 1.2,
           "1.2, the Table I fit: a little beyond the vehicle in front", origin="source",
           lower=0.0, upper=10.0),
        _p("free_variance", "A_0", "velocity variance in free traffic, over the squared "
           "velocity", 0.008, "0.008, the source's fit of Eq. 22 to the same data",
           origin="source", lower=1e-6, upper=1.0),
        _p("extra_variance", "Delta_A", "half the rise of that fraction in congestion", 0.02,
           "2.5 times A_0, the source's fit: the variance prefactor more than triples across "
           "the transition", origin="source", lower=0.0, upper=1.0),
        _p("variance_centre", "rho_c", "density at which that rise is halfway", 43.2,
           "0.27 of the maximum density, the source's fit", origin="source",
           unit="vehicles/km", lower=0.1, upper=1000.0),
        _p("variance_width", "Delta_rho", "width of that rise", 8.0,
           "0.05 of the maximum density, the source's fit", origin="source",
           unit="vehicles/km", lower=0.01, upper=1000.0),
        _p("road", "L", "length of the ring of road", 10.0,
           "10 km, the circumference of the source's ring in Figs. 5-6", origin="source",
           unit="km", lower=0.1, upper=1000.0),
        _p("cells", "n", "cells the road is divided into", 200.0,
           "two hundred, a cell of fifty metres: the source does not say what grid it used, "
           "and at a hundred metres the jam density of a developed cluster comes out too high",
           lower=8.0, upper=20000.0),
        _p("density", "rho", "average density of the traffic", 35.0,
           "35 vehicles a km, the density of the source's Fig. 4(c), where the perturbation "
           "sets off a cascade of stop-and-go waves", origin="source", unit="vehicles/km",
           lower=0.01, upper=1000.0),
        _p("amplitude", "Delta_rho_0", "amplitude of the initial perturbation", 10.0,
           "10 vehicles a km, the amplitude of the source's Fig. 4", origin="source",
           unit="vehicles/km", lower=0.0, upper=1000.0),
        _p("rise", "w_plus", "width of the perturbation's positive peak", 201.25,
           "201.25 m, the source's Eq. 38", origin="source", unit="m", lower=1.0,
           upper=100000.0),
        _p("fall", "w_minus", "width of its negative peak", 805.0,
           "805 m, the source's Eq. 38", origin="source", unit="m", lower=1.0, upper=100000.0),
        _p("offset", "Delta_x_0", "distance from the positive peak to the negative one",
           1006.25, "1006.25 m, the source's Eq. 38", origin="source", unit="m", lower=0.0,
           upper=100000.0),
        _p("step", "dt", "integration step", 0.1,
           "a tenth of a second, which keeps a vehicle well inside a cell", unit="s",
           lower=1e-4, upper=60.0),
        _p("block", "block", "time between recorded rows", 60.0, "a minute", unit="s",
           lower=1e-3, upper=3600.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/PhysRevE.59.239",
        implemented_from="M. Treiber, A. Hennecke and D. Helbing, 'Derivation, properties, "
                         "and simulation of a gas-kinetic-based, non-local traffic model', "
                         "Physical Review E 59 (1999) 239-253, the authors' arXiv preprint",
        url="https://arxiv.org/abs/cond-mat/9901240",
        read="full",
        locations="Section II C for the model as it is summarised there (Eqs. 27-31, with the "
                  "Boltzmann factor of Eq. 19, the variance prefactor of Eq. 22, the "
                  "equilibrium velocity of Eqs. 23-24 and the correlation factor of Eq. 26), "
                  "Section III A for the calibration and the fit of Eq. 37, Section III B for "
                  "the perturbation of Eq. 38 and the stability diagram of Figs. 5-6, and "
                  "Section III C and Table I for the fronts and the parameter values",
        notes="The two field equations are built with the non-local braking term, the Fermi "
              "variance prefactor and the dipole perturbation, on the source's own ring of 10 "
              "km, and the equilibrium relations of Eqs. 22-26 are reproduced exactly: the "
              "capacity of the road comes out at 2160 vehicles an hour and lane at 31 "
              "vehicles a km. The stability diagram of Fig. 5 is reproduced where it matters: "
              "a perturbation of one vehicle a km dies away at 20 and at 55 vehicles a km and "
              "grows into stop-and-go waves between about 26 and 51, against the source's "
              "linearly unstable range of 24 to 51, and the developed jam has the same "
              "density, about 67 vehicles a km, whatever density it grew out of, which is the "
              "property the source asks of a realistic traffic model. Two things are not "
              "reproduced. The lower metastable range of 21 to 24 vehicles a km is not seen "
              "here: a perturbation of 20 vehicles a km at those densities decays rather than "
              "forming a cluster, so the lower bistable branch of Fig. 6 is missing, while "
              "the upper one, from 51 to 55, is there. And the source gives no integration "
              "scheme beyond 'explicit finite-difference methods', so the upwind scheme used "
              "here is a choice; at a grid of 100 m rather than 50 the developed jam density "
              "comes out half as high again, so the figures above are grid-dependent and are "
              "quoted at 50 m. The open-boundary front simulations of Section III C (Figs. "
              "10-12), the on- and off-ramps of Ref. 26 and the scaled equations (32)-(33) "
              "are not built.",
    ),
    analytic=("gkt_variance_prefactor", "gkt_correlation", "gkt_equilibrium_velocity",
              "gkt_equilibrium_flow", "gkt_capacity", "gkt_boltzmann",
              "gkt_interaction_point", "gkt_scaled_desired", "gkt_group_velocity"),
    verification=(
        _T + "test_the_equilibrium_relations_follow_the_fitted_parameters",
        _T + "test_the_braking_factor_has_the_limits_the_source_gives",
        _T + "test_homogeneous_traffic_stays_homogeneous",
        _T + "test_a_small_perturbation_grows_only_between_the_critical_densities",
        _T + "test_the_developed_jam_does_not_remember_where_it_came_from",
        _T + "test_slower_relaxation_is_what_makes_the_traffic_unstable",
        _T + "test_the_non_local_braking_is_what_holds_a_jam_together",
    ),
)

TRAFFIC_GKT_SPECS = (TRAFFIC_GKT,)
