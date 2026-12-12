"""Adaptive substrate: a network that the dynamics running on it rewire.

:class:`ActivityDrivenGraph` is the activity-driven network of Perra et al.
as used by Baumann et al. (Phys. Rev. Lett. 124, 048301 (2020)): there are no
permanent links.  At every time step each node becomes active with its own
probability (its *activity*) and an active node contacts ``m`` distinct other
nodes; the contacts last for that step only.  Whom an active node contacts may
depend on the current state of the dynamics (a preference weight per pair,
supplied by the engine at every step), which is what makes the substrate
adaptive.  With no preference the choice is uniform and the contact sequence
is an ordinary temporal network (:meth:`ActivityDrivenGraph.temporal`).

Everything is drawn from the NumPy generator handed in, in a fixed order, so a
seed determines the whole network history.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from .static import GraphSpec, StaticGraph
from .temporal import TemporalGraph

#: preference weights of the active nodes: called with their indices, returns an
#: array of shape (number of active nodes, n_nodes) of non-negative weights
Preference = Callable[[NDArray[np.int64]], NDArray[np.float64]]


@dataclass(frozen=True, eq=False)
class ActivityDrivenGraph:
    """Nodes with activities; contacts are drawn afresh at every time step."""

    activity: NDArray[np.float64]
    m: int
    spec: GraphSpec | None = None

    kind: ClassVar[str] = "adaptive"
    #: a contact has an initiator and a target
    directed: ClassVar[bool] = True
    #: there are no permanent links
    n_edges: ClassVar[int] = 0

    def __post_init__(self) -> None:
        a = np.asarray(self.activity, np.float64)
        if a.ndim != 1 or a.size < 2:
            raise ValueError("activity must be a list with one value per node (at least two nodes)")
        if not np.all(np.isfinite(a)) or a.min() < 0.0 or a.max() > 1.0:
            raise ValueError("activities are probabilities: each must lie in [0, 1]")
        if int(self.m) != self.m or not 1 <= self.m <= a.size - 1:
            raise ValueError("m must be a whole number between 1 and n_nodes - 1")
        object.__setattr__(self, "activity", a)
        object.__setattr__(self, "m", int(self.m))

    @property
    def n_nodes(self) -> int:
        return int(self.activity.size)

    def draw(self, rng: np.random.Generator, preference: Preference | None = None
             ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """The contacts of one time step: ``(initiator, target)`` arrays.

        Every node is active with probability equal to its activity.  Each
        active node contacts ``m`` distinct other nodes.  Without ``preference``
        every set of ``m`` others is equally likely.  With it, the targets are
        drawn one after another without replacement, each time with probability
        proportional to the weight among the nodes not yet chosen; a weight of
        ``inf`` means "before all finite weights" (several infinite weights are
        taken in uniformly random order) and a node never contacts itself.

        The initiators are in increasing order, ``m`` consecutive entries each.
        """
        n, m = self.n_nodes, self.m
        active = np.flatnonzero(rng.random(n) < self.activity).astype(np.int64)
        if not active.size:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        rows = np.arange(active.size)
        if preference is None:
            keys = rng.random((active.size, n))
        else:
            w = np.asarray(preference(active), np.float64)
            if w.shape != (active.size, n):
                raise ValueError("preference must return one row per active node and one column per node")
            if np.any(np.isnan(w)) or np.any(w < 0):
                raise ValueError("preference weights must be non-negative numbers")
            # Exponential clocks: the item with rate w rings first with probability
            # w / (sum of w), and removing it leaves the same race among the rest,
            # so the m smallest keys are a sequential weighted draw without replacement.
            e = rng.standard_exponential((active.size, n))
            with np.errstate(divide="ignore"):
                keys = np.where(np.isinf(w), -1.0 / e, e / w)
        keys[rows, active] = np.inf
        part = np.argpartition(keys, m - 1, axis=1)[:, :m]
        chosen = np.take_along_axis(keys, part, axis=1)
        if np.any(np.isinf(chosen) & (chosen > 0)):
            raise ValueError("an active node has fewer than m possible targets (zero preference weights)")
        order = np.argsort(chosen, axis=1, kind="stable")
        targets = np.take_along_axis(part, order, axis=1)
        return np.repeat(active, m), targets.ravel().astype(np.int64)

    def temporal(self, n_steps: int, dt: float = 1.0, seed: int = 0) -> TemporalGraph:
        """The plain activity-driven temporal network (uniform choice of targets):
        ``n_steps`` steps, the contacts of step ``k`` stamped ``k * dt``, directed
        from initiator to target."""
        if n_steps < 0 or dt <= 0:
            raise ValueError("n_steps must be non-negative and dt positive")
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        src: list[NDArray[np.int64]] = []
        dst: list[NDArray[np.int64]] = []
        when: list[NDArray[np.float64]] = []
        for k in range(n_steps):
            s, d = self.draw(rng)
            src.append(s)
            dst.append(d)
            when.append(np.full(s.size, k * dt))
        if not src:
            return TemporalGraph.from_contacts(self.n_nodes, [], [], [], directed=True)
        return TemporalGraph.from_contacts(self.n_nodes, np.concatenate(src), np.concatenate(dst),
                                           np.concatenate(when), directed=True)

    def nodes_only(self) -> StaticGraph:
        """The node set with no links, for display and node statistics."""
        return StaticGraph.from_edges(self.n_nodes, np.empty(0, np.int64), np.empty(0, np.int64),
                                      spec=self.spec)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str(("activity-driven", self.n_nodes, self.m)).encode())
        h.update(np.ascontiguousarray(self.activity).tobytes())
        return h.hexdigest()[:16]

    def __repr__(self) -> str:
        return (f"ActivityDrivenGraph({self.n_nodes} nodes, mean activity {self.activity.mean():.3g}, "
                f"m = {self.m})")


def power_law_activities(n: int, gamma: float, epsilon: float,
                         rng: np.random.Generator) -> NDArray[np.float64]:
    """``n`` independent activities with density proportional to a^-gamma on
    [epsilon, 1] (Baumann et al. 2020, Supplemental Material, 'Numerical
    simulations'), by inverting the cumulative distribution."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie strictly between 0 and 1")
    u = rng.random(n)
    if gamma == 1.0:
        return np.asarray(epsilon ** (1.0 - u), np.float64)
    lo = epsilon ** (1.0 - gamma)
    return np.asarray((lo + u * (1.0 - lo)) ** (1.0 / (1.0 - gamma)), np.float64)


def activity_driven(n: int, m: int, gamma: float, epsilon: float,
                    seed: int | None = None) -> ActivityDrivenGraph:
    """An activity-driven network of ``n`` nodes: activities drawn from a power
    law with exponent ``gamma`` on [``epsilon``, 1]; an active node makes ``m``
    contacts.  The seed fixes the activities (the contacts are drawn by the run)."""
    if n < 2:
        raise ValueError("an activity-driven network needs at least two nodes")
    a = power_law_activities(int(n), float(gamma), float(epsilon), np.random.default_rng(seed))
    spec = GraphSpec("activity_driven", {"n": int(n), "m": int(m), "gamma": float(gamma),
                                         "epsilon": float(epsilon)}, seed)
    return ActivityDrivenGraph(a, int(m), spec)
