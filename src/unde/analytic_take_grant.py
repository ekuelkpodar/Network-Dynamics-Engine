"""Results for the take-grant protection system (R. J. Lipton and L. Snyder,
'A linear time algorithm for deciding subject-object security', Yale
University Department of Computer Science Research Report #72, June 1976;
published in J. ACM 24(3), 455-464 (1977); PM-562).

A protection graph has n vertices and arcs labelled with non-empty subsets
of the rights r (read), w (write) and c (call).  Here a graph is a dict that
maps an arc (x, y), x != y, to its label, a string such as ``"rw"``.

The five rewriting rules (Sec. I) are :func:`tg_take`, :func:`tg_grant`,
:func:`tg_create`, :func:`tg_call` and :func:`tg_remove`.  ``p can a q``
holds when some sequence of rules leads to a graph with an arc from p to q
whose label contains a.  The theorem (Sec. II) says this holds exactly when

1. p and q are connected, by a path that ignores the direction and labels
   of the arcs, and
2. some vertex x has an arc to q with label B such that a = r needs
   {r, c} and B to meet, a = w needs w in B, and a = c needs c in B;

:func:`tg_can` decides it that way in linear time (Corollary 1).
:func:`tg_closure` applies the rules themselves, round by round, with a
bounded supply of new vertices; it is what the engine runs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

__all__ = [
    "RIGHTS",
    "tg_arc_count",
    "tg_call",
    "tg_can",
    "tg_can_by_rules",
    "tg_closure",
    "tg_connected",
    "tg_create",
    "tg_grant",
    "tg_label",
    "tg_masks",
    "tg_remove",
    "tg_round",
    "tg_take",
]

RIGHTS = "rwc"
Arcs = dict[tuple[int, int], str]


def tg_label(rights: str | set[str] | frozenset[str]) -> str:
    """A label in the canonical order r, w, c; raises on an empty or unknown label."""
    s = set(rights)
    if not s or not s <= set(RIGHTS):
        raise ValueError(f"a label is a non-empty subset of r, w, c, not {rights!r}")
    return "".join(a for a in RIGHTS if a in s)


def _add(arcs: Arcs, x: int, y: int, label: str) -> None:
    arcs[(x, y)] = tg_label(set(arcs.get((x, y), "")) | set(label))


def _distinct(*v: int) -> None:
    if len(set(v)) != len(v):
        raise ValueError("the rule needs distinct vertices")


def tg_take(arcs: Mapping[tuple[int, int], str], x: int, y: int, z: int, alpha: str) -> Arcs:
    """Rule 1: x -r-> y and y -a-> z (a within the label) give x -a-> z."""
    _distinct(x, y, z)
    if "r" not in arcs.get((x, y), "") or not set(alpha) <= set(arcs.get((y, z), "")):
        raise ValueError("take needs an r arc from x to y and an arc from y to z that holds alpha")
    out = dict(arcs)
    _add(out, x, z, alpha)
    return out


def tg_grant(arcs: Mapping[tuple[int, int], str], x: int, y: int, z: int, alpha: str) -> Arcs:
    """Rule 2: x -w-> y and x -a-> z give y -a-> z."""
    _distinct(x, y, z)
    if "w" not in arcs.get((x, y), "") or not set(alpha) <= set(arcs.get((x, z), "")):
        raise ValueError("grant needs a w arc from x to y and an arc from x to z that holds alpha")
    out = dict(arcs)
    _add(out, y, z, alpha)
    return out


def tg_create(n: int, arcs: Mapping[tuple[int, int], str], x: int) -> tuple[int, Arcs]:
    """Rule 3: a new vertex N = n and the arc x -rwc-> N."""
    if not 0 <= x < n:
        raise ValueError("no such vertex")
    out = dict(arcs)
    out[(x, n)] = "rwc"
    return n + 1, out


def tg_call(n: int, arcs: Mapping[tuple[int, int], str], x: int, y: int, z: int,
            alpha: str) -> tuple[int, Arcs]:
    """Rule 4: x -c-> z (x calls program z) and x -a-> y (the parameters y)
    give a new process N = n with N -a-> y and N -r-> z."""
    _distinct(x, y, z)
    if "c" not in arcs.get((x, z), "") or not set(alpha) <= set(arcs.get((x, y), "")):
        raise ValueError("call needs a c arc from x to z and an arc from x to y that holds alpha")
    out = dict(arcs)
    out[(n, y)] = tg_label(alpha)
    out[(n, z)] = "r"
    return n + 1, out


def tg_remove(arcs: Mapping[tuple[int, int], str], x: int, y: int, alpha: str) -> Arcs:
    """Rule 5: drop the rights alpha from the arc x -> y (the arc goes when empty)."""
    out = dict(arcs)
    left = set(out.get((x, y), "")) - set(alpha)
    if left:
        out[(x, y)] = tg_label(left)
    else:
        out.pop((x, y), None)
    return out


def tg_connected(n: int, arcs: Mapping[tuple[int, int], str], p: int, q: int) -> bool:
    """Condition 1: a path from p to q, ignoring direction and labels."""
    nb: list[list[int]] = [[] for _ in range(n)]
    for (u, v) in arcs:
        nb[u].append(v)
        nb[v].append(u)
    seen = {p}
    todo = deque([p])
    while todo:
        u = todo.popleft()
        if u == q:
            return True
        for v in nb[u]:
            if v not in seen:
                seen.add(v)
                todo.append(v)
    return False


def _enables(alpha: str, beta: str) -> bool:
    if alpha == "r":
        return bool({"r", "c"} & set(beta))
    return alpha in beta


def tg_can(n: int, arcs: Mapping[tuple[int, int], str], p: int, q: int, alpha: str) -> bool:
    """The theorem: p can alpha q iff conditions 1 and 2 hold (p != q)."""
    if alpha not in RIGHTS or len(alpha) != 1:
        raise ValueError("alpha is one of r, w, c")
    if p == q:
        raise ValueError("p and q must be distinct")
    if not any(v == q and _enables(alpha, lab) for (_, v), lab in arcs.items()):
        return False
    return tg_connected(n, arcs, p, q)


def _masks(n: int, arcs: Mapping[tuple[int, int], str]) -> list[list[int]]:
    out = [[0, 0, 0] for _ in range(n)]
    for (u, v), lab in arcs.items():
        if u == v:
            raise ValueError("a protection graph has no loops")
        for k, a in enumerate(RIGHTS):
            if a in lab:
                out[u][k] |= 1 << v
    return out


def _arcs(out: list[list[int]]) -> Arcs:
    arcs: Arcs = {}
    for u, m in enumerate(out):
        allv = m[0] | m[1] | m[2]
        while allv:
            low = allv & -allv
            v = low.bit_length() - 1
            allv ^= low
            arcs[(u, v)] = "".join(a for k, a in enumerate(RIGHTS) if m[k] >> v & 1)
    return arcs


def tg_arc_count(out: list[list[int]]) -> int:
    """Number of arcs of a graph held as right masks (see :func:`tg_round`)."""
    return sum((m[0] | m[1] | m[2]).bit_count() for m in out)


def tg_masks(n: int, arcs: Mapping[tuple[int, int], str]) -> list[list[int]]:
    """The graph as right masks: out[u][k] has bit v set when u -> v holds right RIGHTS[k]."""
    return _masks(n, arcs)


def tg_round(out: list[list[int]], n: int, own: list[int], called: set[tuple[int, int]], first: bool, *,
             create: bool = True, call: bool = True) -> list[list[int]]:
    """One round of :func:`tg_closure` on the right masks ``out``; ``own``
    (the vertices N_v) and ``called`` (the pairs (x, z) already called) are
    updated in place.  Returns the new masks."""
    new = [m[:] for m in out]
    if create and first:
        for v in range(n):
            own.append(len(new))
            new.append([0, 0, 0])
            for k in range(3):
                new[v][k] |= 1 << own[v]
    # take: x -r-> y, y -a-> z  =>  x -a-> z ; grant: x -w-> y, x -a-> z  =>  y -a-> z
    for x, m in enumerate(out):
        ys = m[0]
        while ys:
            low = ys & -ys
            y = low.bit_length() - 1
            ys ^= low
            for k in range(3):
                new[x][k] |= out[y][k] & ~(1 << x)
        ys = m[1]
        while ys:
            low = ys & -ys
            y = low.bit_length() - 1
            ys ^= low
            for k in range(3):
                new[y][k] |= m[k] & ~(1 << y)
    if call and create and not first:
        for x in range(n):
            zs = out[x][2] & ~(1 << own[x])
            while zs:
                low = zs & -zs
                z = low.bit_length() - 1
                zs ^= low
                if (x, z) in called:
                    continue
                called.add((x, z))
                proc = len(new)
                new.append([0, 0, 0])
                for k in range(3):
                    new[proc][k] |= 1 << own[x]
                new[proc][0] |= 1 << z
    return new


def tg_closure(n: int, arcs: Mapping[tuple[int, int], str], *, create: bool = True, call: bool = True,
               max_rounds: int = 10_000) -> tuple[int, Arcs, list[int]]:
    """Apply the rules round by round until nothing changes.

    Each round applies, to the graph at its start, every take and every
    grant at once.  With ``create``, round 1 also lets each of the n given
    vertices v create one new vertex N_v (v -rwc-> N_v); with ``call``, each
    later round lets every given vertex x that holds c to some vertex z call
    z once, passing N_x with all its rights, which creates a process P with
    P -rwc-> N_x and P -r-> z (the moves of Lemmas 2 and 6).  The new
    vertices are numbered from n.  Returns the number of vertices, the final
    arcs and the number of arcs at the start and after each round that
    changed the graph.  Every arc added comes from a rule, so an arc
    p -a-> q in the result proves p can a q.
    """
    out = _masks(n, arcs)
    own: list[int] = []
    called: set[tuple[int, int]] = set()
    history = [tg_arc_count(out)]
    for rnd in range(max_rounds):
        new = tg_round(out, n, own, called, rnd == 0, create=create, call=call)
        changed = len(new) != len(out) or any(a != b for a, b in zip(new, out, strict=False))
        out = new
        if not changed:
            break
        history.append(tg_arc_count(out))
    return len(out), _arcs(out), history


def tg_can_by_rules(n: int, arcs: Mapping[tuple[int, int], str], p: int, q: int, alpha: str, *,
                    create: bool = True, call: bool = True) -> bool:
    """Whether the closure of :func:`tg_closure` puts alpha on the arc p -> q."""
    _, final, _ = tg_closure(n, arcs, create=create, call=call)
    return alpha in final.get((p, q), "")
