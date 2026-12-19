"""Specification of the developing idiotypic network of batch B09
(PM-484, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import IdiotypicNetworkRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b09_idiotypic.py::"
_KEYS = ("string_length", "threshold", "marrow_clones", "marrow", "proliferation",
         "cell_decay", "antibody_decay", "complex_decay", "secretion", "gearing", "onset",
         "suppression", "least_cells", "least_antibody", "step", "largest_network")
_R: dict[str, Any] = {f"{k}_param": k for k in _KEYS}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


IDIOTYPIC = ModelSpec(
    id="PM-484", name="Idiotypic immune network", engine="E4",
    summary="Antibodies recognise other antibodies whose shape complements their own, so clones "
            "of B cells stimulate and suppress one another in a network of their own making. "
            "New clones arrive from the bone marrow at a steady rate, yet the network settles at "
            "a size of its own: most newcomers fail to establish, and which ones do is a "
            "selection of the repertoire the animal ends up with.",
    rule=IdiotypicNetworkRule(**_R),
    variants={"two-clones": IdiotypicNetworkRule(**_R, two_clones=True)},
    substrates=("none",),
    params=(
        _p("string_length", "L", "bits in the string that stands for an antibody shape", 32.0,
           "the L = 32 of the source", "source", lower=1.0),
        _p("threshold", "T", "adjacent complementary positions needed for an interaction", 8.0,
           "the T = 8 of Figs. 4 to 6, for which P(match) = 0.05", "source", lower=1.0),
        _p("marrow_clones", "M", "novel clones the bone marrow sends per day", 10.0,
           "the M = 10 of Figs. 4 to 6", "source", unit="1/day"),
        _p("marrow", "m", "cells per day the marrow sends to each clone of the two-clone "
           "network", 1.0, "the m = 1 the source uses for its two-clone networks, with m = 0 in "
           "the developing network", "source", unit="1/day"),
        _p("proliferation", "p", "maximum rate of B cell proliferation", 1.0,
           "the p = 1 of the source, which with d_B = 0.5 accounts for a 16-hour cell cycle",
           "source", unit="1/day"),
        _p("cell_decay", "d_B", "rate at which B cells are lost", 0.5,
           "the d_B = 0.5 of the source, a cell lifetime of one to two days", "source",
           unit="1/day"),
        _p("antibody_decay", "d_A", "rate at which free antibody is lost", 0.05,
           "the d_A = 0.05 of the source, a persistence of about twenty days", "source",
           unit="1/day"),
        _p("complex_decay", "d_c", "rate at which antibody is removed by forming idiotypic "
           "complexes, per unit of field", 0.001,
           "the d_c = 10^-3 of Figs. 4 to 6; the source calls this rate largely unknown and "
           "varies it throughout", "source"),
        _p("secretion", "s", "antibody a B cell secretes per day when fully geared up", 1.0,
           "the s = 1 of the source, which normalises the antibody population", "source",
           unit="1/day"),
        _p("gearing", "k", "rate at which a clone gears up to secrete", 0.2,
           "the k = 0.2 of the source, a time scale of about five days", "source",
           unit="1/day"),
        _p("onset", "theta_1", "field at which proliferation sets in", 100.0,
           "the theta_1 = 100 of the source", "source"),
        _p("suppression", "theta_2", "field at which suppression sets in", 10000.0,
           "the theta_2 = 10^4 of the source", "source"),
        _p("least_cells", "-", "cells below which a clone counts as gone", 1.0,
           "the source removes a clone holding less than one cell", "source"),
        _p("least_antibody", "-", "antibody below which a clone counts as gone", 10.0,
           "the 'clones disappear when the antibody population is 10' of Fig. 4", "source"),
        _p("step", "-", "days the clock advances in one step, taken in stable pieces", 1.0,
           "a day, the interval at which the source reports its networks", unit="day"),
        _p("largest_network", "-", "clones the network is capped at", 1200.0,
           "above the 933 clones of the network of Fig. 4, so that the cap does not bind there; "
           "the source has no cap", lower=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0022-5193(05)80313-3",
        implemented_from="R. J. De Boer and A. S. Perelson, 'Size and connectivity as emergent "
                         "properties of a developing immune network', Journal of Theoretical "
                         "Biology 149 (1991) 381-424, the copy in the Utrecht University "
                         "repository",
        url="https://dspace.library.uu.nl/bitstream/handle/1874/8544/boer_91_size_"
            "connectivity.pdf?sequence=1",
        read="full",
        locations="Eqs. 1 to 5 and the parameter values that follow them, the matching rule and "
                  "its P(match) for L = 32, the initial conditions, the two-clone dynamics of "
                  "Figs. 3 and 5, and the network size and connectivity of Figs. 6 and 7 with "
                  "the phenomenological estimate n = log(1 - S) / log(1 - P(match))",
        notes="Eqs. 1 to 5 with the source's parameter values, the bit-string matching rule with "
              "its two affinities, the exact P(match) for a run of T in L trials, the maternal "
              "antibody the network starts from, the removal of clones that fail to expand, the "
              "two-clone network of Fig. 3 and the phenomenological size and connectivity "
              "estimates are built. The Lorenz-like analysis of the chaotic attractor, the "
              "bifurcation diagrams computed with AUTO, and the shape-space geometry of the "
              "discussion are not.",
    ),
    analytic=("unde.analytic_idiotypic.activation",
              "unde.analytic_idiotypic.best_field",
              "unde.analytic_idiotypic.virgin_cells",
              "unde.analytic_idiotypic.match_probability",
              "unde.analytic_idiotypic.expected_size",
              "unde.analytic_idiotypic.expected_connectivity",
              "unde.analytic_idiotypic.affinity"),
    verification=(
        f"{_T}test_the_activation_function_is_bell_shaped",
        f"{_T}test_the_virgin_state_sits_where_the_source_says",
        f"{_T}test_two_clones_oscillate_and_die_at_high_complex_decay",
        f"{_T}test_the_matching_probabilities_match_the_source",
        f"{_T}test_the_network_settles_at_a_size_of_its_own",
        f"{_T}test_connectivity_stays_below_what_chance_would_give",
    ),
)

IDIOTYPIC_SPECS = (IDIOTYPIC,)
