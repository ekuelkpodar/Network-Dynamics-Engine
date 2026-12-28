"""PM-536, the push-relabel maximum-flow algorithm.

Checked against A. V. Goldberg and R. E. Tarjan, 'A new approach to the
maximum-flow problem' (J. ACM 35 (1988) 921-940): the result is a flow of
maximum value equal to the minimum cut (Theorem 3.4, the max-flow min-cut
theorem), the labeling stays valid and never decreases (Lemmas 3.1, 3.6,
3.7), the operation counts respect Lemmas 3.8-3.10, the FIFO algorithm
respects Lemma 4.3 and Corollary 4.4, and the minimum-cut variant of
Section 3 gives the value and a minimum cut.
"""

from __future__ import annotations

import pytest

from unde import simulate
from unde.analytic_push_relabel import (
    pr_fifo_nonsaturating_bound,
    pr_fifo_pass_bound,
    pr_label_bound,
    pr_nonsaturating_bound,
    pr_relabel_bound,
    pr_saturating_bound,
    reference_max_flow,
)
from unde.models.catalogue import SPECS
from unde.substrates import directed_random, erdos_renyi, lattice

MODEL = next(spec for spec in SPECS if spec.id == "PM-536")

GRAPHS = [
    (erdos_renyi(30, 4, seed=1), {}),
    (directed_random(40, 5, seed=2), {"max_capacity": 50}),
    (lattice([6, 6], periodic=False), {"sink": 35, "max_capacity": 3}),
    (erdos_renyi(25, 6, seed=7), {"max_capacity": 0}),
]


def _reference(run, params) -> int:  # type: ignore[no-untyped-def]
    ev, n = run.events, run.scalars["n"]
    sink = params.get("sink", -1)
    return reference_max_flow(n, ev["tail"], ev["head"], ev["capacity"], ev["reverse_capacity"],
                              params.get("source", 0), n - 1 if sink < 0 else sink)


@pytest.mark.parametrize("case", range(len(GRAPHS)))
def test_flow_is_maximum_and_equals_the_minimum_cut(case: int) -> None:
    """At termination there are no active vertices, f is a flow (capacity, conservation),
    its value equals an independent maximum-flow solver's and the capacity of the cut of the
    vertices that cannot reach t in the residual graph (Theorem 3.4, Lemma 3.3)."""
    graph, params = GRAPHS[case]
    run = simulate(MODEL, graph, params, seed=4)
    s = run.scalars
    assert s["active_left"] == 0
    assert s["capacity_ok"] and s["conservation_error"] == 0.0
    assert s["flow_value"] == _reference(run, params) == s["cut_capacity"]


@pytest.mark.parametrize("variant", [None, "highest_label", "generic", "exact_labels"])
def test_labeling_stays_valid_and_never_decreases(variant: str | None) -> None:
    """With the audit on, d stays a valid labeling after every step (Lemma 3.1), no label
    ever decreases (Lemma 3.6), and every label stays at most 2n - 1 (Lemma 3.7)."""
    from unde.models import get
    spec = get("PM-536")
    rule = spec.rule_for(variant).model_copy(update={"audit": True})
    audited = spec.model_copy(update={"rule": rule, "variants": {}})
    for graph, params in GRAPHS[:3]:
        run = simulate(audited, graph, params, seed=2)
        assert run.scalars["labeling_valid"] and run.scalars["labels_never_decrease"]
        assert run.scalars["largest_label"] <= pr_label_bound(run.scalars["n"])


@pytest.mark.parametrize("variant", [None, "highest_label", "generic", "discharge_fully"])
def test_operation_counts_respect_the_bounds(variant: str | None) -> None:
    """Relabelings <= (2n - 1)(n - 2) (Lemma 3.8), saturating pushes <= (2n - 1)m (Lemma 3.9),
    non-saturating pushes <= (2n - 1)2nm + (2n - 1)(n - 2) (Lemma 3.10)."""
    for graph, params in GRAPHS:
        s = simulate(MODEL, graph, params, seed=5, variant=variant).scalars
        n, m = s["n"], s["m"]
        assert s["relabelings"] <= pr_relabel_bound(n)
        assert s["saturating_pushes"] <= pr_saturating_bound(n, m)
        assert s["nonsaturating_pushes"] <= pr_nonsaturating_bound(n, m)


def test_fifo_passes_respect_lemma_4_3() -> None:
    """The first-in, first-out algorithm makes at most 4n^2 passes over the queue and at
    most 4n^3 non-saturating pushes (Lemma 4.3, Corollary 4.4), also when each discharge
    runs until the vertex is inactive (the other extreme the text allows)."""
    for variant in (None, "discharge_fully"):
        for graph, params in GRAPHS:
            s = simulate(MODEL, graph, params, seed=6, variant=variant).scalars
            assert 1 <= s["passes"] <= pr_fifo_pass_bound(s["n"])
            assert s["nonsaturating_pushes"] <= pr_fifo_nonsaturating_bound(s["n"])


def test_min_cut_variant_gives_the_value_and_a_minimum_cut() -> None:
    """With vertices active only while d(v) < n, the excess at the sink at termination is the
    maximum-flow value and the vertices that cannot reach t in the residual graph form a
    minimum cut (end of Section 3), though the preflow need not be a flow."""
    for graph, params in GRAPHS:
        run = simulate(MODEL, graph, params, seed=4, variant="min_cut_only")
        s = run.scalars
        assert s["flow_value"] == _reference(run, params) == s["cut_capacity"]
        assert s["active_left"] == 0


def test_every_order_reaches_the_same_value() -> None:
    """The generic algorithm is correct for any order of the basic operations (Theorem 3.4):
    random orders, FIFO, maximum distance and the exact initial labeling all give the same
    maximum-flow value."""
    graph, params = GRAPHS[1]
    values = {simulate(MODEL, graph, params, seed=4, variant=v).scalars["flow_value"]
              for v in (None, "highest_label", "exact_labels", "discharge_fully")}
    values |= {simulate(MODEL, graph, params, seed=k, variant="generic").scalars["flow_value"]
               for k in range(5)}
    assert len(values) == 1
