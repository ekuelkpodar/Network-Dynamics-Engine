"""Spec of the q-model of force propagation (PM-320) and the reasons why the
social force model (PM-065) and the floor-field pedestrian automaton (PM-247)
are blocked.

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from ..spec import LoadPropagationRule, ModelSpec, ParamSpec, SourceRef

_V = "tests/verification/test_batch11_crowd.py::"

Q_MODEL = ModelSpec(
    id="PM-320", name="q-model of force propagation", engine="E1",
    summary="Grains sit in layers. Each grain carries its own weight and the load from above, and passes "
            "all of it to the grains it rests on, split in random fractions. Unless a grain always loads "
            "a single grain below, the loads at a given depth spread around their mean with a tail that "
            "falls off exponentially.",
    rule=LoadPropagationRule(lattice="lattice", width="width", depth="depth", fractions="fractions",
                             exponent="r", small="q0", point="point", line="line"),
    params=(
        ParamSpec(name="lattice", symbol="", kind="choice", choices=("fcc", "chain"),
                  meaning="'fcc': layers of width x width sites, each resting on N = 3 sites of the layer "
                          "below; 'chain': layers of width sites in a ring, each resting on N = 2",
                  default="fcc", default_origin="source",
                  default_reason="Sec. II C 1 and III, Figs. 2-4 and 7: a periodically continued fcc lattice "
                                 "with N = 3; the chain is the two-dimensional system of Sec. II E 2 and Fig. 5"),
        ParamSpec(name="width", symbol="L", lower=2.0,
                  meaning="number of sites along one side of a layer (a whole number); the transverse "
                          "directions are periodic",
                  default=128.0, default_origin="chosen",
                  default_reason="the source uses 512 and 1024 (fcc) and 20 000 (chain); 128 gives 16 384 "
                                 "sites per fcc layer and a run of one to two seconds"),
        ParamSpec(name="depth", symbol="D", source_symbol="D", lower=2.0,
                  meaning="the layer at which the run ends, the top layer being 1 (a whole number)",
                  default=1024.0, default_origin="source",
                  default_reason="Sec. III, Fig. 7: the load distribution at depth D = 1024"),
        ParamSpec(name="fractions", symbol="", kind="choice",
                  choices=("uniform", "power", "two-value", "three-piece"),
                  meaning="how the N fractions of a site are drawn: 'uniform' on all sets of N "
                          "non-negative numbers that sum to 1; 'power' with density proportional to the "
                          "product of q^(r - 1); 'two-value': one site below gets 1 - (N - 1) q0, the "
                          "others q0 each; 'three-piece' (fcc only): a mix of everything to one site, a "
                          "uniform split between two, and 'uniform'",
                  default="uniform", default_origin="source",
                  default_reason="Sec. II D 1: the uniform q-distribution, the paper's main case"),
        ParamSpec(name="r", symbol="r", source_symbol="r", lower=0.0,
                  meaning="exponent of 'power': each fraction has density proportional to q^(r - 1) "
                          "(above 0); 1 is the uniform case, larger values give more equal fractions",
                  default=2.0, default_origin="chosen",
                  default_reason="the source treats every whole r and names no value (Sec. II E 2); 2 is "
                                 "the first that differs from the uniform case"),
        ParamSpec(name="q0", symbol="q₀", source_symbol="q_0", lower=0.0,
                  meaning="the small fraction of 'two-value' (at most 1/(N - 1)); 0 is the critical "
                          "case, in which a site passes everything to one site below",
                  default=0.1, default_origin="source",
                  default_reason="Sec. II C 1 and II E 2, Figs. 2, 3 and 5: q_0 = 0.1"),
        ParamSpec(name="point", symbol="p", source_symbol="p", lower=0.0, upper=1.0,
                  meaning="'three-piece': probability that one site below gets everything",
                  default=0.017, default_origin="source",
                  default_reason="Sec. III: p = 0.017 ± 0.0023, from the sphere packings"),
        ParamSpec(name="line", symbol="l", source_symbol="l", lower=0.0, upper=1.0,
                  meaning="'three-piece': probability that one site below gets nothing and the other "
                          "two share uniformly",
                  default=0.1635, default_origin="source",
                  default_reason="Sec. III: l = 0.1635 ± 0.007, from the sphere packings"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.53.4673",
        implemented_from="Coppersmith, Liu, Majumdar, Narayan, Witten, 'A Model for Force Fluctuations in "
                         "Bead Packs', Phys. Rev. E 53, 4673 (1996); read as the authors' preprint "
                         "arXiv:cond-mat/9511105v1 (TeX source and PDF)",
        url="https://arxiv.org/abs/cond-mat/9511105",
        read="full",
        locations="Sec. II A: the model, Eq. 2.1, the fraction density, the equal-split and critical "
                  "limits; Sec. II B: the critical case; Sec. II C 1: the two-value distribution "
                  "(Eq. 2.7) on a 512 x 512 fcc system; Sec. II D 1: the uniform distribution and "
                  "Eq. 2.24; Sec. II E 1 and 2: the mean-field law is exact for the uniform and power "
                  "distributions, the chain of Fig. 5; Sec. III: the three-piece distribution and its "
                  "values, depth 1024; Appendix A",
        notes="The whole preprint was read (text and figure captions; no value was taken from a "
              "figure). The preprint states the power family in two ways that do not agree: as "
              "f(q) = q^r with r = 0 the uniform case and a load density proportional to "
              "v^(r + N - 1) exp(-N r v), and through the transform (1 + s/(N r))^(-N r) with an "
              "identity in x^(r - 1). The second is the one that holds (r = 1 uniform, density "
              "proportional to q^(r - 1), a gamma law of shape N r) and is what is implemented; it "
              "was checked by simulation (REGISTRY_ISSUES 14.B.1). Appendix A also prints the density "
              "of one fraction once as (1/(N - 1))(1 - q)^(N - 2); the correct factor, N - 1, is in the "
              "same appendix. The source says only that the three sites below a site of the fcc "
              "lattice come from staggered triangular layers; the numbering (x, y), (x + 1, y), "
              "(x, y + 1) is ours, and any numbering with three sites below and three above gives the "
              "same lattice. The load law of the source is the limit of large depth: by an exact "
              "recursion for the variance (in the verification tests) the variance falls short of its "
              "limit by about 1.1 / sqrt(depth) on the chain (7% at depth 1000) and by 0.9% at depth "
              "1024 on the fcc lattice. Not "
              "implemented: the randomly rewired lattice of Fig. 5 (the source does not say whether "
              "it is redrawn at every layer) and the sphere-packing simulation of Sec. III, which is "
              "a different model. The registry row claims a static network; the source has a lattice "
              "of layers, which is built in here.",
    ),
    analytic=("qmodel_load_density", "qmodel_load_variance", "qmodel_share_above", "qmodel_unloaded_share"),
    verification=(
        _V + "test_equal_split_loads_every_site_with_its_depth",
        _V + "test_total_load_is_sites_times_depth",
        _V + "test_one_layer_matches_hand_calculation",
        _V + "test_variance_matches_exact_recursion_at_finite_depth",
        _V + "test_uniform_fractions_give_the_gamma_law_of_the_source",
        _V + "test_power_fractions_give_the_gamma_law_of_shape_n_r",
        _V + "test_critical_case_has_whole_loads_and_the_exact_unloaded_share",
        _V + "test_fraction_laws_match_their_definitions",
    ),
    notes="One step of the run is one layer; the time axis is the depth. A single run keeps the load "
          "on every site of the last layer. Loads are compared after division by the mean load of "
          "their layer, which equals the depth.",
)

CROWD_SPECS = (Q_MODEL,)

BLOCKED_CROWD: dict[str, str] = {
    "PM-065": "Social force: the registry's source (Helbing, Molnár, Phys. Rev. E 51, 4282 (1995); read in "
              "full as arXiv:cond-mat/9805244v1) states the equations of motion and their constants in "
              "full, but not the simulation: how many pedestrians enter the walkway and when ('at the "
              "ends at random positions'), where they start, the time step, and how lanes are counted "
              "are not given. A trial of the most literal reading (walkway 50 m x 10 m, 150 pedestrians "
              "for the stated 0.3 per square metre, a pedestrian that reaches its end re-enters at a "
              "random position across the width, or at the same position with periodic ends; Euler "
              "steps of 0.05 s; forces checked against a numerical gradient) did not give the paper's "
              "central result, lanes of uniform walking direction (4 on a 10 m walkway, Fig. 2). "
              "An order parameter over 1 m wide bands along the walkway (the squared imbalance between "
              "the two directions in a band, averaged with the number of pedestrians; 0 mixed, 1 "
              "separated) averaged 0.08 with random re-entry and 0.10 with periodic ends between 500 s "
              "and 1000 s over 5 runs each, against 0.07 at the random start; in 6 runs of 4000 s it "
              "never exceeded 0.22, and the pedestrians stayed spread evenly over the walkway. "
              "Nothing is implemented; see REGISTRY_ISSUES 14.B.2.",
    "PM-247": "Floor-field pedestrian automaton: the registry's source (Burstedde, Klauck, Schadschneider, "
              "Zittartz, Physica A 295, 507 (2001); read in full as arXiv:cond-mat/0102397v1) gives two "
              "variants and leaves inputs of both open. Evacuation with discrete fields: the size of "
              "the room, the number of people, the values of the static field, the door and whether "
              "a pedestrian may stay put are not stated. With a room of 41 x 41 cells and 200 people "
              "(both measured from Fig. 3), a one-cell door and a static field equal to the rounded "
              "distance, the mean evacuation times for decay probabilities 0.1 to 0.9 were, when "
              "staying is allowed, 1973 to 401 steps at J_s = 2 (paper, Fig. 4: 1114 to 209) and 2782 "
              "to 444 falling throughout at J_s = 1/2 (paper, Fig. 5: 1973 to 416 with a minimum of 367 "
              "at 0.7); when a pedestrian must move if it can, no run ended within 200 000 steps for "
              "decay probabilities up to 0.4. The paper's central result, an optimal intermediate "
              "decay, did not appear. Lane formation with a continuous field: the preference matrix of "
              "the 'unhappy' mode and the field threshold that ends it are not given, so that variant "
              "cannot be run without invented values. Nothing is implemented; see REGISTRY_ISSUES 14.B.3.",
}
