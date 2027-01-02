"""End-to-end example of the expansion toolkit.

    uv run python scripts/expansion_example.py [output.json]

1. select a graph fixture (the two connected hubs) and round-trip it through JSON;
2. run the freight experiment under every transfer policy with identical inputs;
3. compare the policies on outstanding work *including transit*, rejecting none because a
   conservation violation would already have raised;
4. export the best run as a replayable result and replay it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from unde.toolkit import freight as fr
from unde.toolkit.result import ToolResult
from unde.toolkit.topology import LabelledGraph, two_hubs


def main(out: Path) -> None:
    graph = LabelledGraph.from_json(two_hubs().to_json())
    print(f"graph {graph.name}: hubs {list(graph.labels)}, lanes {graph.n_edges}, digest {graph.digest()}")
    results = {name: fr.run(fr.FreightConfig.on_graph(graph, capacity=(100.0, 90.0), transfer=pol))
               for name, pol in fr.POLICIES.items()}
    print(f"{'policy':20} {'outstanding':>12} {'of which in transit':>20} {'load-hours':>11}")
    for name, r in results.items():
        v = r.values
        print(f"{name:20} {v['outstanding']:12.3f} {v['final_transit']:20.3f} {v['total_load_hours']:11.3f}")
    best = min(results, key=lambda k: (results[k].values["outstanding"], results[k].values["total_load_hours"]))
    path = results[best].save(out)
    again = fr.rerun(ToolResult.load(path))
    same = again.to_dict()["values"] == ToolResult.load(path).values
    print(f"best by outstanding work, then load-hours: {best}; saved {path}; replay identical: {same}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("freight_run.json"))
