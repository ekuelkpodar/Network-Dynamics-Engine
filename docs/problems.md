# Problems

A problem is a question asked of a model, not a model: which nodes to seed,
whom to immunise, where something started. The registry lists 14; three are
implemented in `unde.problems`, each from its source paper and each with
verification tests (`tests/verification/test_problems.py`, 33 tests).

| Problem | Function | Source |
|---|---|---|
| Influence maximization | `influence_maximization`, `heuristic_seeds` | Kempe, Kleinberg, Tardos, KDD 2003 |
| Immunization | `acquaintance_immunization`, `random_immunization`, `component_sizes`, `acquaintance_immunization_threshold` | Cohen, Havlin, ben-Avraham, Phys. Rev. Lett. 91, 247901 (2003), read as arXiv:cond-mat/0207387 |
| Source detection | `rumor_centrality` | Shah, Zaman, IEEE Trans. Inf. Theory 2011, read as arXiv:0909.4370 |

```python
import unde
from unde import problems

g = unde.graphs.barabasi_albert(2000, 3, seed=1)

# which 10 nodes should start a cascade to reach the most nodes?
best = problems.influence_maximization("Independent Cascade", g, 10, {"p": 0.05},
                                       n_realisations=1000, seed=1)
best.seeds           # (0, 5, 2, 13, 10, 3, 12, 11, 37, 66), in the order they were picked
best.spread[-1]      # expected reach of all ten: 57.6 nodes, standard error 0.34
problems.heuristic_seeds(g, 10, "degree")     # the ten best-connected nodes, for comparison

# immunise people named by randomly asked people, instead of random people
named = problems.acquaintance_immunization(g, p=0.5, seed=1)
random = problems.random_immunization(g, named.fraction, seed=1)
problems.component_sizes(g, named)[0]         # 1110: largest group still connected
problems.component_sizes(g, random)[0]        # 1322 with as many random immunisations
problems.acquaintance_immunization_threshold(g)   # (p_c, f_c) = (1.23, 0.603)

# who started it? given the infected nodes of one SI run that began at node 17
run = unde.simulate("SI", g, beta=1.0, initial=[17], max_steps=60, seed=2)
infected = (run.node["final_state"] == 1).nonzero()[0]
problems.rumor_centrality(g, infected, seed=1).source    # 17
```

From the command line:

```bash
unde influence "Independent Cascade" -g barabasi_albert:n=2000,m=3 -k 10 -n 1000 -p p=0.05
unde immunize -g barabasi_albert:n=2000,m=3 -p 0.5
```

## Influence maximization

Greedy selection: add, one at a time, the node that raises the expected number
of activated nodes the most. The paper proves that this reaches at least
1 − 1/e (about 63 %) of the best possible for the Independent Cascade and
Linear Threshold models, and those two are the only models accepted.

- **One fixed sample.** The paper re-simulates with new random numbers for
  every candidate set. Here one sample of `n_realisations` outcomes of the
  random choices is drawn once and every candidate is evaluated on it (the
  paper's own equivalent description of the two models). `n_realisations` has
  no default; the paper used 10,000.
- **Honest spread.** The spread of the chosen set measured on the sample used
  to choose it is biased upward. `spread` is therefore measured on a second,
  independent sample, with a standard error, for every budget from 1 to k.
- **Lazy evaluation** is a speed-up only: it returns the same nodes as plain
  greedy (tested).
- Ties go to the lowest node number. Memory is 8 × realisations × (nodes + 1)
  bytes.

Checked against exhaustive enumeration on a small graph: the chosen set
reaches 98.5 % of the true optimum for Independent Cascade and 100 % for
Linear Threshold. Not reproduced: the paper's Fig. 3 margins over the
high-degree heuristic, which need its co-authorship network; on the test
graph greedy is better than or equal to high degree.

## Immunization

Acquaintance immunization: ask a random fraction `p` of the nodes to each name
one random neighbour, and immunise the neighbours named. It reaches
well-connected nodes without knowing anyone's degree.

- `round(p × N)` requests, drawn with replacement; `p` may exceed 1.
- `referrals=2` (the paper's "double acquaintance") is available; it is checked
  only against a direct recount, because the paper gives no exact threshold
  for it.
- `acquaintance_immunization_threshold` solves the paper's Eqs. 7–9 for a
  network with the given degrees and no degree correlations.

Checked: the threshold agrees with the measured break-up of the network on
four networks (to within the 10 % grid of the scan). Not reproduced: the
threshold values printed in the paper's footnote 23 (0.81, 0.52, 0.28 for
exponents 2.5, 3, 3.5). The paper does not say which degree distribution and
cutoff it used; see REGISTRY_ISSUES.md, section 8.

## Source detection

Rumor centrality: among the infected nodes, the estimate is the one from which
the infection could have spread in the largest number of orders. Exact on
trees; on other graphs each node is scored on the breadth-first tree rooted at
itself, as in the paper.

Checked against brute-force counts and against the detection probabilities on
regular trees (which tend to 1/4 for degree 3, as the paper's Theorem 3
states). Not implemented: dynamic message passing (a different paper) and the
paper's degree-corrected heuristic.

## Not built

Dismantling by collective influence, and the ten other problems in the
registry. Early warning signals are part of the [extremes toolkit](extremes.md).
The problems are available from Python and the command line; the web
interface does not offer them yet.
