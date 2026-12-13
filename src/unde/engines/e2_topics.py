"""Topic-aware link strengths for engine E2 (Barbieri, Bonchi, Manco 2013,
Sec. 3).

In the topic-aware independent cascade and linear threshold models every link
(v, u) has one value per topic z, p^z_(v,u), and the item that spreads has a
distribution gamma over the topics.  The item then spreads by the ordinary
(topic-blind) rule with the link values sum_z gamma_z p^z_(v,u) (the
source's Eq. 1 and Observation 1).  :func:`mixed_graph` builds the graph that
carries those values as link weights; :class:`~unde.engines.e2_monotone.
MonotoneActivationEngine` then runs on it unchanged.

The topic-wise values are given in one of two ways:

* a multilayer graph with one layer per topic: p^z_(v,u) is the strength of
  topic z times the weight of link (v, u) in layer z (1 if the layer has no
  weights, 0 if the link is absent from the layer);
* an ordinary graph: every topic uses the same links, and p^z_(v,u) is the
  strength of topic z times the link's weight (1 without weights).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from ..spec import ActivationRule, ModelSpec
from ..substrates.static import StaticGraph


def topic_vectors(spec: ModelSpec, params: dict[str, Any], rule: ActivationRule,
                  n_layers: int | None = None) -> tuple[Any, Any]:
    """The item's topic distribution and the topic strengths, checked."""
    assert rule.topic_mix is not None and rule.topic_strength is not None
    gamma = np.atleast_1d(np.asarray(params[rule.topic_mix], np.float64))
    strength = np.atleast_1d(np.asarray(params[rule.topic_strength], np.float64))
    if gamma.size != strength.size:
        raise ValueError(f"{spec.id}: {rule.topic_mix} and {rule.topic_strength} need one value per "
                         f"topic each (got {gamma.size} and {strength.size})")
    if np.any(gamma < 0.0) or abs(float(gamma.sum()) - 1.0) > 1e-9:
        raise ValueError(f"{spec.id}: {rule.topic_mix} is a distribution over the topics: its values "
                         "must not be negative and must sum to 1")
    if np.any(strength < 0.0):
        raise ValueError(f"{spec.id}: {rule.topic_strength} must not be negative")
    if n_layers is not None and n_layers != gamma.size:
        raise ValueError(f"{spec.id}: the network has {n_layers} layers, one per topic, but "
                         f"{rule.topic_mix} lists {gamma.size} topics")
    return gamma, strength


def mixed_graph(spec: ModelSpec, graph: Any, params: dict[str, Any], rule: ActivationRule) -> StaticGraph:
    """The graph whose link weights are the item's link values of Eq. (1).

    For ``edge-probability`` rules every topic-wise value must be a
    probability; for ``threshold`` rules the topic-wise values that enter a
    node must sum to at most 1 for every topic (the source's conditions).
    """
    layers = list(graph.layers) if graph.kind == "multilayer" else None
    gamma, strength = topic_vectors(spec, params, rule, None if layers is None else len(layers))
    if layers is None:
        layers = [graph] * gamma.size
    n = graph.n_nodes
    total = sp.csr_array((n, n), dtype=np.float64)
    for z, layer in enumerate(layers):
        values = float(strength[z]) * layer.to_scipy()
        if rule.mechanism == "edge-probability":
            if values.nnz and float(values.data.max()) > 1.0 + 1e-12:
                raise ValueError(f"{spec.id}: the link probabilities of topic {z + 1} must lie in [0, 1]")
        elif n and float(values.sum(axis=0).max()) > 1.0 + 1e-9:
            raise ValueError(f"{spec.id}: for topic {z + 1} the weights of the links into some node "
                             "sum to more than 1")
        total = total + float(gamma[z]) * values
    if total.nnz:
        np.clip(total.data, 0.0, 1.0, out=total.data)
    return StaticGraph.from_scipy(total, directed=graph.directed, weighted=True, spec=graph.spec)
