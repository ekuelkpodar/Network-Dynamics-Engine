"""Verification of belief propagation on trees (PM-289) against Pearl
(1986): the numbers of its Sec. 2.2.1 and of Example 2.2, the exact
posterior probabilities by enumeration on random trees, the time to
equilibrium, and the independence of the result from the order of updates.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e4_beliefs import Tree, tree_parents
from unde.substrates.static import StaticGraph

#: Example 2.1: P(B_j | A_i) = 0.8 if i = j, 0.1 otherwise
M = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
REPORT = np.array([0.80, 0.60, 0.50])


def _normalised(v: np.ndarray) -> np.ndarray:
    out: np.ndarray = v / v.sum()
    return out


def _settle(tree: Tree) -> int:
    steps = 0
    while tree.update_all():
        steps += 1
        assert steps < 1000
    return steps


def test_fusion_numbers_of_section_2_2_1() -> None:
    # one variable B with pi(B) = P(B | D+) = (0.60, 0.30, 0.10) and the laboratory report
    # P(D- | B) = (0.80, 0.60, 0.50):  BEL(B) = alpha (0.48, 0.18, 0.05) = (0.676, 0.254, 0.07)
    one = Tree(np.array([-1]), np.zeros((1, 3, 3)), np.array([0.60, 0.30, 0.10]))
    one.evidence[0] = REPORT
    assert np.allclose(one.lam() * one.pi(), [[0.48, 0.18, 0.05]])
    assert np.allclose(one.beliefs()[0], [0.676, 0.254, 0.070], atol=6e-4)
    # two independent reports: lambda(B) = (0.80, 0.60, 0.50)(0.30, 0.50, 0.90) = (0.24, 0.30, 0.45)
    # and BEL(B) = (0.516, 0.322, 0.161)
    one.evidence[0] = REPORT * np.array([0.30, 0.50, 0.90])
    assert np.allclose(one.lam()[0], [0.24, 0.30, 0.45])
    assert np.allclose(one.beliefs()[0], [0.516, 0.322, 0.161], atol=6e-4)
    # the same through the model: a single node with the report as evidence
    alone = StaticGraph.from_edges(1, [], [])
    run = unde.simulate("PM-289", alone, {"prior": [0.6, 0.3, 0.1]}, initial=[0], seed=1)
    got = [run.node[f"belief_{i}"][0] for i in range(3)]
    assert np.allclose(got, [0.676, 0.254, 0.070], atol=6e-4) and run.stop_reason == "absorbed"


def test_example_2_2_up_to_the_laboratory_report() -> None:
    """The chain A -> B of Example 2.2: A the killer, B the last holder of
    the weapon, pi(A) = (0.8, 0.1, 0.1)."""
    tree = Tree(np.array([-1, 0]), np.broadcast_to(M, (2, 3, 3)).copy(), np.array([0.8, 0.1, 0.1]))
    # before any fingerprint information: lambda(B) = lambda_B(A) = (1, 1, 1), BEL(A) = pi(A),
    # pi(B) = (0.66, 0.17, 0.17) = BEL(B)
    assert np.allclose(tree.lam_up[1], 1.0) and np.allclose(tree.beliefs()[0], [0.8, 0.1, 0.1])
    assert np.allclose(tree.pi()[1], [0.66, 0.17, 0.17]) and np.allclose(tree.beliefs()[1], [0.66, 0.17, 0.17])
    assert _settle(tree) == 0    # this is an equilibrium
    # the laboratory report lambda_C(B) = (0.80, 0.60, 0.50) arrives at B
    tree.evidence[1] = REPORT
    assert np.allclose(tree.beliefs()[1], [0.738, 0.142, 0.119], atol=1e-3)
    assert np.allclose(tree.beliefs()[0], [0.8, 0.1, 0.1])    # A has not heard yet
    assert tree.update_all() == 1    # one message changes: lambda_B(A)
    assert np.allclose(tree.lam_up[1], [0.75, 0.61, 0.54])
    assert np.allclose(tree.beliefs()[0], [0.84, 0.085, 0.076], atol=1e-3)
    assert tree.update_all() == 0
    # through the model
    chain = StaticGraph.from_edges(2, [0], [1], directed=True)
    run = unde.simulate("PM-289", chain, {}, initial=[1], seed=1)
    assert run.scalars["steps_with_changes"] == 1 and run.scalars["converged"] == 1
    assert run.scalars["root"] == 0
    assert np.allclose([run.scalars[f"root_belief_{i}"] for i in range(3)], [0.84, 0.085, 0.076], atol=1e-3)
    assert np.allclose([run.node[f"belief_{i}"][1] for i in range(3)], [0.738, 0.142, 0.119], atol=1e-3)


def test_example_2_2_after_the_alibi() -> None:
    """Suspect A_1 produces an alibi: lambda_E(A) = (0.10, 1.0, 1.0) joins the
    laboratory report.  The source prints lambda(A) = (0.075, 0.61, 0.54),
    pi_B(A) = alpha (0.08, 0.1, 0.1) and pi(B) = (0.30, 0.35, 0.35), which are
    reproduced.  Its two final beliefs, BEL(A) = (0.404, 0.333, 0.263) and
    BEL(B) = (0.423, 0.326, 0.251), are NOT what its rules give, nor the exact
    posterior; see the assertions below for where they come from."""
    alibi = np.array([0.10, 1.0, 1.0])
    prior = np.array([0.8, 0.1, 0.1])
    tree = Tree(np.array([-1, 0]), np.broadcast_to(M, (2, 3, 3)).copy(), prior)
    tree.evidence[1] = REPORT
    _settle(tree)
    tree.evidence[0] = alibi
    assert np.allclose(tree.lam()[0], [0.075, 0.61, 0.54])
    assert _settle(tree) == 1
    assert np.allclose(tree.pi_down[1], _normalised(np.array([0.08, 0.1, 0.1])))
    assert np.allclose(tree.pi()[1], [0.30, 0.35, 0.35])
    bel_a, bel_b = tree.beliefs()
    # the exact posterior, summing the joint distribution of (A, B) with both items of evidence
    joint = prior[None, :] * M * REPORT[:, None] * alibi[None, :]    # [b, a]
    assert np.allclose(bel_a, _normalised(joint.sum(axis=0)))
    assert np.allclose(bel_b, _normalised(joint.sum(axis=1)))
    exact = an.belief_marginals_by_enumeration([-1, 0], np.broadcast_to(M, (2, 3, 3)), prior,
                                               np.array([alibi, REPORT]))
    assert np.allclose([bel_a, bel_b], exact)
    assert np.allclose(bel_a, [0.343, 0.349, 0.309], atol=6e-4)
    assert np.allclose(bel_b, [0.384, 0.336, 0.280], atol=6e-4)
    # the printed BEL(A) multiplies lambda(A) with the earlier BEL(A) = (0.84, 0.085, 0.076)
    # in place of pi(A): the laboratory report is counted twice
    printed_a = _normalised(np.array([0.075, 0.61, 0.54]) * np.array([0.84, 0.085, 0.076]))
    assert np.allclose(printed_a, [0.404, 0.333, 0.263], atol=1e-3)
    assert not np.allclose(printed_a, bel_a, atol=0.03)
    # the printed BEL(B) uses pi(B) = (0.334, 0.343, 0.317), not the (0.30, 0.35, 0.35) just derived
    printed_b = _normalised(REPORT * np.array([0.334, 0.343, 0.317]))
    assert np.allclose(printed_b, [0.423, 0.326, 0.251], atol=1e-3)
    assert not np.allclose(printed_b, bel_b, atol=0.03)


def _random_case(rng: np.random.Generator, n: int, k: int) -> tuple[StaticGraph, np.ndarray, np.ndarray,
                                                                    np.ndarray, list[int]]:
    """A random directed tree with one random matrix per link, a random prior
    and some evidence nodes."""
    parent = np.array([-1] + [int(rng.integers(0, b)) for b in range(1, n)])
    relabel = rng.permutation(n)                      # the root need not be node 0
    par = np.full(n, -1)
    for b in range(1, n):
        par[relabel[b]] = relabel[parent[b]]
    children = np.flatnonzero(par >= 0)
    g = StaticGraph.from_edges(n, par[children], children, directed=True)
    matrices = np.zeros((n, k, k))
    for b in children:
        matrices[b] = rng.dirichlet(np.ones(k), size=k).T     # columns add up to 1
    prior = rng.dirichlet(np.ones(k))
    nodes = sorted(int(v) for v in rng.choice(n, size=int(rng.integers(1, min(n, 3) + 1)), replace=False))
    return g, par, matrices, prior, nodes


@pytest.mark.parametrize("schedule", ["parallel", "random"])
def test_beliefs_are_the_exact_posteriors(schedule: str) -> None:
    """'At equilibrium, each proposition will be accorded a belief measure
    consistent with probability theory': the final beliefs against the sum
    over all value combinations of the joint distribution."""
    rng = np.random.default_rng(17)
    for trial in range(25):
        n, k = int(rng.integers(2, 9)), int(rng.integers(2, 4))
        g, par, matrices, prior, nodes = _random_case(rng, n, k)
        evidence = rng.random(k) + 0.05
        if trial % 5 == 0:    # a value observed for certain
            evidence = np.eye(k)[int(rng.integers(0, k))]
        assert np.array_equal(tree_parents(g, 0), par)
        run = unde.simulate("PM-289", g, {"prior": prior, "link_matrix": matrices[par >= 0].ravel(),
                                          "evidence": evidence, "schedule": schedule},
                            initial=nodes, seed=trial)
        assert run.stop_reason == "absorbed" and run.scalars["converged"] == 1
        got = np.column_stack([run.node[f"belief_{i}"] for i in range(k)])
        every = np.ones((n, k))
        every[nodes] = evidence
        exact = an.belief_marginals_by_enumeration(par, matrices, prior, every)
        assert np.allclose(got, exact, atol=1e-10), (trial, schedule)
        assert np.allclose(got.sum(axis=1), 1.0)
    # an undirected tree rooted at a chosen node gives the same as the directed one
    g, par, matrices, prior, nodes = _random_case(rng, 7, 3)
    root = int(np.flatnonzero(par < 0)[0])
    children = np.flatnonzero(par >= 0)
    plain = StaticGraph.from_edges(7, par[children], children)
    args = {"prior": prior, "link_matrix": matrices[par >= 0].ravel(), "schedule": schedule}
    a = unde.simulate("PM-289", g, args, initial=nodes, seed=1)
    b = unde.simulate("PM-289", plain, {**args, "root": root}, initial=nodes, seed=1)
    assert all(np.allclose(a.node[key], b.node[key]) for key in a.node)


def test_time_to_equilibrium_is_the_longest_path_from_the_evidence() -> None:
    """'Equilibrium is reached in time proportional to the longest path in the
    network': with all nodes updating at once a change crosses one link per
    step, so evidence at one node has reached everything after as many steps
    as the farthest node is links away, and never more than the diameter."""
    rng = np.random.default_rng(5)
    for trial in range(12):
        n = int(rng.integers(3, 14))
        tree = nx.random_labeled_tree(n, seed=int(rng.integers(0, 10**6)))
        g = unde.graphs.from_networkx(tree)
        node = int(rng.integers(0, n))
        run = unde.simulate("PM-289", g, {"root": int(rng.integers(0, n))},
                            initial=[node], seed=1)
        far = nx.eccentricity(tree, node)
        assert run.scalars["steps_with_changes"] == far <= nx.diameter(tree), trial
        assert run.scalars["messages_changed"] == n - 1     # one message per link, none sent back
        assert run.scalars["nodes_whose_belief_moved"] == n
        # the step in which a node's belief first moves is its distance from the evidence
        moved = run.series["nodes whose belief changed in the step"]
        distance = nx.single_source_shortest_path_length(tree, node)
        assert moved[: far + 1].tolist() == [sum(1 for d in distance.values() if d == s) for s in range(far + 1)]
        assert moved[far + 1:].sum() == 0
    # a path of 30 nodes with the evidence at one end: 29 steps
    run = unde.simulate("PM-289", unde.graphs.path(30), {"link_matrix": [0.9, 0.3, 0.1, 0.7], "prior": [0.5, 0.5],
                                                         "evidence": [1.0, 0.0]},
                        initial=[29], seed=1)
    assert run.scalars["steps_with_changes"] == 29 and run.scalars["depth_of_tree"] == 29


def test_final_beliefs_do_not_depend_on_the_schedule() -> None:
    """Sec. 2.2.4, property (2): 'The local computations and the final belief
    distribution are entirely independent of the control mechanism that
    activates the individual operations.'"""
    tree = nx.random_labeled_tree(300, seed=8)
    g = unde.graphs.from_networkx(tree)
    init = [3, 77, 150, 299]
    reference = unde.simulate("PM-289", g, {}, initial=init, seed=1)
    for seed in range(4):
        other = unde.simulate("PM-289", g, {"schedule": "random"}, initial=init, seed=seed)
        assert other.stop_reason == "absorbed"
        for i in range(3):
            assert np.allclose(other.node[f"belief_{i}"], reference.node[f"belief_{i}"], atol=1e-10)
    # updating one after another lets news travel several links within a step
    assert other.scalars["steps_with_changes"] <= reference.scalars["steps_with_changes"]
    # and the result does not depend on which node is called the root either, as long as the
    # link matrices describe the same joint distribution: with the symmetric matrix of
    # Example 2.1 and a uniform prior every rooting is the same distribution
    uniform = {"prior": [1 / 3, 1 / 3, 1 / 3]}
    a = unde.simulate("PM-289", g, {**uniform, "root": 0}, initial=init, seed=1)
    b = unde.simulate("PM-289", g, {**uniform, "root": 123}, initial=init, seed=1)
    assert np.allclose(a.node["belief_0"], b.node["belief_0"], atol=1e-10)


def test_networks_that_are_not_trees_are_refused() -> None:
    with pytest.raises(ValueError, match="a tree of 6 nodes has 5 links"):
        unde.simulate("PM-289", unde.graphs.ring(6), {}, seed=1)
    with pytest.raises(ValueError, match="not connected"):
        unde.simulate("PM-289", StaticGraph.from_edges(5, [0, 1, 2, 3], [1, 2, 0, 4]), {}, seed=1)
    # the head-to-head pattern of the source's Sec. 2.3 (two parents) is not implemented
    with pytest.raises(ValueError, match="more than one parent"):
        unde.simulate("PM-289", StaticGraph.from_edges(3, [0, 2], [1, 1], directed=True), {}, seed=1)
    with pytest.raises(ValueError, match="add up to 1"):
        unde.simulate("PM-289", unde.graphs.path(4), {"link_matrix": [0.5] * 9}, seed=1)
    with pytest.raises(ValueError, match="3 entries"):
        unde.simulate("PM-289", unde.graphs.path(4), {"evidence": [1.0, 0.0]}, seed=1)
    with pytest.raises(ValueError, match="only the nodes 0 to 3"):
        unde.simulate("PM-289", unde.graphs.path(4), {"root": 9}, seed=1)
    # evidence that the model rules out is reported, not hidden
    sure = {"link_matrix": [1.0, 0.0, 0.0, 1.0], "prior": [1.0, 0.0], "evidence": [0.0, 1.0]}
    run = unde.simulate("PM-289", unde.graphs.path(3), sure, initial=[2], seed=1)
    assert run.scalars["impossible_evidence"] == 1
