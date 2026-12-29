"""Specification of randomized work stealing of batch B15 (PM-373, engine E9).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, WorkStealingRule
from ._b15 import p, wiring

_T = "tests/verification/test_b15_work_stealing.py::"
_R = wiring("processors", "depth", "work", "leaf")

WORK_STEALING = ModelSpec(
    id="PM-373", name="Randomized work stealing", engine="E9",
    summary="A program splits into tasks that split again, and several processors share the "
            "work. Each processor keeps its own stack of tasks and works on the newest one. "
            "A processor that runs out of work picks another processor at random and takes "
            "its oldest waiting task. With P processors the program finishes in about its "
            "total work divided by P plus a constant times its longest chain of dependent "
            "steps, and uses at most P times the memory of a one-processor run.",
    rule=WorkStealingRule(**_R),
    variants={"fibonacci": WorkStealingRule(**_R, shape="fibonacci")},
    substrates=("none",),
    params=(
        p("processors", "P", "number of processors", 8.0,
          "eight, enough for the stealing to matter while the computation still has "
          "parallelism T_1/T_inf far above P", lower=1.0, upper=4096.0),
        p("depth", "d", "depth of the spawn tree (fibonacci variant: the n of fib(n))", 10.0,
          "ten levels, 2047 threads in the balanced tree", lower=0.0, upper=40.0),
        p("work", "w", "unit instructions an internal thread runs before its spawns and again "
          "after its join", 2.0, "two, so that threads have some work of their own",
          lower=0.0, upper=1000.0),
        p("leaf", "l", "unit instructions of a leaf thread", 5.0,
          "five, so that most of the work sits in the leaves", lower=1.0, upper=1000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/324133.324234",
        implemented_from="R. D. Blumofe and C. E. Leiserson, 'Scheduling multithreaded "
                         "computations by work stealing', J. ACM 46 (1999) 720-748 (course "
                         "copy of the published article, Univ. of Texas)",
        url="https://doi.org/10.1145/324133.324234",
        read="sections",
        locations="Section 2 (multithreaded computations, work T_1, critical path T_inf, stack "
                  "depth S_1, Theorem 1), Section 4 (the Work-Stealing Algorithm, Lemma 4, "
                  "Theorem 5), Section 5 (atomic access, recycling game), Section 6 (Lemma 7, "
                  "Theorem 13 time bound, Theorem 14 communication)",
        substitute=False,
        notes="Ekue approved reading the course copy on a card (2026-12-29). The source "
              "proves bounds for any fully strict computation; the engine runs fork-join "
              "trees (balanced and Fibonacci-shaped), which are fully strict. Contention for "
              "one victim is resolved by serving one random thief per step instead of the "
              "source's queued atomic access, and the constants of the O(T_inf) terms are "
              "not given in the source (REGISTRY_ISSUES 40.B).",
    ),
    verification=(
        _T + "test_every_instruction_runs_once_and_one_processor_is_serial",
        _T + "test_time_bound_theorem_13",
        _T + "test_steal_attempts_are_order_p_times_critical_path",
        _T + "test_space_at_most_s1_p_theorem_5",
        _T + "test_deques_hold_chains_of_parents_lemma_4",
        _T + "test_greedy_lower_bounds",
    ),
)

WORK_STEALING_SPECS = (WORK_STEALING,)
