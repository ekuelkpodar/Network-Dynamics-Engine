"""Specification of the colliding-cascades model of batch B11 (PM-568, engine
E7).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CollidingCascadesRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_colliding.py::"
_R = wiring("depth", "gamma", "alpha", "transfer", "q", "s", "epsilon", "crack_delay",
            "heal_delay", "heal_children", "dt", "duration")

COLLIDING = ModelSpec(
    id="PM-568", name="Colliding cascades model", engine="E7",
    summary="A hierarchy of blocks, like the Earth's crust broken into ever smaller pieces "
            "by faults, is loaded from the top. Load passes down to smaller and smaller "
            "blocks; the smallest crack first, and failures climb back up the hierarchy as "
            "a block weakened by broken neighbours and sub-blocks gives way. A failing "
            "large block dumps its load onto those below, setting off more failures, while "
            "broken blocks heal after a while. The two opposing cascades produce "
            "earthquake-like sequences: many small events, few large ones, aftershocks, "
            "and a rise of activity before each major event.",
    rule=CollidingCascadesRule(**_R),
    variants={"healing_held_throughout": CollidingCascadesRule(**_R, healing="held_throughout")},
    substrates=("none",),
    params=(
        p("depth", "m_top", "number of levels of the ternary tree", 7.0,
          "seven, the tree simulated in the source (1093 elements)", origin="source",
          lower=2.0, upper=12.0),
        p("gamma", "gamma", "outflow constant of a whole element, beta / v", 0.2,
          "0.2 (Table I)", origin="source", lower=1e-6, upper=1e3),
        p("alpha", "alpha~", "outflow rate of a broken element, alpha theta / v", 27.2,
          "27.2 (Table I)", origin="source", lower=1e-6, upper=1e4),
        p("transfer", "C", "share of an element's inflow that comes from its parent (the "
          "rest from its two siblings)", 0.9, "0.9 (Table I)", origin="source", upper=1.0),
        p("q", "q", "weakening by each broken child", 1.096, "1.096 (Table I)",
          origin="source", lower=1.0, upper=10.0),
        p("s", "s", "weakening by each broken sibling", 1.03, "1.03 (Table I)",
          origin="source", lower=1.0, upper=10.0),
        p("epsilon", "epsilon", "how close to the steady load a bottom element must come "
          "before it can crack", 0.1, "0.1 (Table I)", origin="source", upper=0.8),
        p("crack_delay", "lambda", "mean delay before a loaded bottom element cracks", 3.0,
          "3.0 (Table I)", origin="source", lower=1e-6, upper=1e6),
        p("heal_delay", "L", "mean healing delay", 3.4, "3.4 (Table I)", origin="source",
          lower=1e-6, upper=1e6),
        p("heal_children", "n", "whole children a broken element needs to heal", 2.0,
          "two (Table I)", origin="source", upper=3.0),
        p("dt", "dt", "integration step (in units of theta / v)", 0.002,
          "0.002; a coarser step merges near-simultaneous failures into fewer events "
          "(0.005 gives a fifth fewer)", lower=1e-6, upper=0.5),
        p("duration", "T", "length of the run (in units of theta / v)", 1000.0,
          "1000 time units, about seventy cycles", lower=1.0, upper=1e7),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.62.237",
        implemented_from="A. Gabrielov, V. Keilis-Borok, I. Zaliapin and W. I. Newman, "
                         "'Critical transitions in colliding cascades', Phys. Rev. E 62 "
                         "(2000) 237-249",
        url="https://doi.org/10.1103/physreve.62.237",
        read="full",
        locations="Sec. II A-G for the tree, loading (Eqs. 2.1-2.6), failure (Eq. 2.7), "
                  "juvenile cracking, healing (Eqs. 2.8-2.9) and the dimensionless form "
                  "(Eq. 2.10); Table I for the parameters; Sec. IV and Figs. 2-5 for the "
                  "cycle, energy distribution and aftershocks; Sec. V for premonitory "
                  "patterns; the Appendix for the aftershock definition",
        substitute=False,
        notes="The copy read is a Purdue author copy of the published article. Built: the "
              "seven-level ternary tree, Eq. 2.10 with Table I's parameters, Eq. 2.7, "
              "juvenile cracking and healing. Choices: healing is read as 'the delay starts "
              "at failure, and the element heals once it has passed and the conditions "
              "hold'; the literal reading (conditions held for a whole delay) is the "
              "healing_held_throughout variant, and with it the upper levels never heal "
              "after the first major event. A crack delay is cancelled if the load falls "
              "back. Reproduced: the steady loads 1/(1+gamma) and 1/alpha (Eqs. 2.5-2.6), "
              "load flowing down and failures climbing up (Fig. 3), a Gutenberg-Richter "
              "distribution (Fig. 5; cumulative log10 N falls about 0.5 per magnitude unit "
              "here, the source's slope is not printed), seismic cycles ending in "
              "magnitude-7 events with quiet and a premonitory rise of activity. Gaps: the "
              "cycles here are regular, about 14 time units long, where the source shows "
              "intermittent cycles with long stretches (900-2200) without a magnitude-7 "
              "event; aftershocks are about a third of events here, against 'about half'; "
              "with cycles this short the source's 20-unit D, X and N intervals leave no N "
              "intervals, so Fig. 7's precursor statistics and Fig. 8's Benioff fit are not "
              "reproduced. The loading rate v is scaled out by the dimensionless form "
              "(time unit theta/v; time_unit in the analytic results).",
    ),
    analytic=("whole_steady_load", "broken_steady_load", "failure_threshold",
              "dimensionless_gamma", "dimensionless_alpha", "time_unit", "level_sizes",
              "rupture_area", "ultrametric_distance"),
    verification=(
        _T + "test_loads_settle_at_the_steady_states_and_cannot_fail_unaided",
        _T + "test_load_cascades_down_and_failures_cascade_up",
        _T + "test_event_sizes_follow_a_gutenberg_richter_law",
        _T + "test_seismic_cycles_with_a_premonitory_rise",
    ),
)

COLLIDING_SPECS = (COLLIDING,)
