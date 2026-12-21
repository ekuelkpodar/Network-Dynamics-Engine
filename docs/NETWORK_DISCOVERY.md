# Network discovery (D14, D15, D17, D18, D20, and what is not built)

USDE treats dynamics on networks as `dx_i/dt = f(x_i) + sum_j w_ij g(x_i, x_j)`: a node
term `f` and a pairwise coupling term `g`, summed over the neighbours `j` of node `i`
with weights `w_ij` (the convention of `usde.simulation.ode.network_rhs` and of candidate
models of kind `network-ode`, see `docs/CANDIDATE_MODELS.md`). Depending on what is
known, five tasks arise. This document maps each onto an engine and says what is built.

Code: `src/usde/discovery/network/` (`common.py` shared data and graph handling,
`dynamics.py` D14, `reconstruction.py` D15, `nd2.py` the ND2 adapter interface).
Benchmark: `src/usde/benchmarks/network_recovery.py`. Benchmark numbers are not written
in this document; they are produced by running `usde bench --network` (or
`python -m usde.benchmarks.network_recovery [--quick]`).

| # | Network | Dynamics | Engine | Status |
|---|---|---|---|---|
| 1 | known | known form, unknown parameters | D22 model calibration (WP4) | built in WP4, not here |
| 2 | known | unknown `f`, `g` | **D14** network dynamics discovery | implemented |
| 3 | unknown | known form | **D15** network reconstruction | implemented |
| 4 | unknown | unknown | ND2-style foundation model (D35); joint sparse regression | proposed; adapter interface only |
| 5 | partly observed (hidden nodes) | known form | **D20** hidden-node inference | implemented (WP-S10) |

## Data layout (D14 and D15)

- One table with a numeric time column and one column per node and state, named
  `<state>_<node>`: `x_0, x_1, ...` or `theta_0, ...` (the layout `usde.synthetic`
  produces). The name is split at its last underscore. Every state needs columns for
  the same nodes. Nodes are ordered numerically when all labels are integers.
- **Several trajectories** (runs from different initial states) may be stacked in one
  table with a column naming the run (option `trajectory_column`); time restarts in
  each run. Derivatives are estimated within a run, never across two. Without that
  option, repeated time values are refused.
- Rows with a missing value are dropped (warning `rows-dropped`).
- At most `max_nodes` nodes (default 200, at most 2000), because each D15 node
  regression has `n - 1` candidate columns and D14 pools `n_nodes x n_samples` rows.

## Task 2: D14 network dynamics discovery (known network, unknown `f` and `g`)

**Input.** Node time series (the dataset) and the known graph: option `graph_dataset`
(the id of a stored graph dataset, for example the `<id>-graph` edge list the synthetic
factory writes; optional `graph_dataset_version`) or option `edges` (inline
`[[source, target], ...]` or `[[source, target, weight], ...]`, undirected unless
`directed: true`). Graph node labels are matched to the node part of the column names
**as text**, so the graph's own node order does not matter. A stored graph dataset is
resolved through the dataset store at the USDE data root (`USDE_DATA_DIR`), the same
store experiments use by default; a program may pass another store
(`NetworkDynamicsEngine(datasets=store)`) or a graph directly
(`NetworkDynamicsEngine(graph=...)`). Row `i` of the graph lists the nodes acting on `i`
(neighbours if undirected; in-neighbours if directed).

**Library.** Node terms: a constant (option `node_library` may drop it) and the
monomials of the node's own states up to `node_degree` (1 to 3, default 2), optionally
`sin` and `cos` of each state (`fourier`). Coupling terms: by default, for every state
`s`, `s_j - s_i`, `s_j`, `s_i*s_j`, `sin(s_j - s_i)`, `s_j**2`; or the user's
`coupling_terms` (parsed with the safe parser over `<s>_i`, `<s>_j`). Each coupling
column at node `i` is `sum_j w_ij g_k(x_i, x_j)`. A coupling term that does not depend on
the neighbour (`x_i` alone) is refused: summed over neighbours it is `degree_i * x_i`, a
node term scaled by the degree.

**Per-node constants.** `node_intercepts: "per-node"` replaces the shared constant by one
free constant per node (Kuramoto natural frequencies `omega_i` differ per node). They
are projected out of the regression (each node's rows are centred, Frisch-Waugh-Lovell)
and recovered as each node's mean residual; in the candidate model they are one
parameter with a value per node (in the series' node order).

**Fitting and ranking** reuse D12 (`usde.discovery.dynamics.builtin` and the D12
recommendation rule): rows of all nodes and training times are pooled, the D12 STLSQ
threshold path and best-subset refinement give candidate systems, each candidate is
simulated forward on the known graph with `network_rhs` over the validation block
(blocked 60/20/20 split within each trajectory), the Pareto front is taken over
(validation error, active terms) and the recommendation is the simplest front member
within the D12 tolerance of the best error. The test block is scored once. The ranking
rule text is in `RANKING_RULE` and in every result.

**Output.** `details["candidate_model"]`: a `CandidateModel` of kind `network-ode`
(`node_terms`, `coupling_terms`, `parameters`; evidence status `candidate`, never a
verified UNDE model). Also `recommended_terms` (per state, node and coupling term
labels with coefficients), `per_node_constants`, `pareto`, `systems`, `all_systems`,
`graph` (source, matching facts), `library`, `derivative`, `noise_ratio`,
`validation`, `test`. One `CandidateEquation` per state and front system (display form;
`lhs` is `d<s>_i/dt`, the coupling part is summed over `j`).

**Warnings.** `non-identifiable` (nearly collinear library, from D12's check),
`partial-observation` (graph nodes without a time series: their influence is missing
from the sums; or a poor forward simulation), `isolated-nodes`, `few-nodes`,
`few-samples-per-term`, `high-noise`, `uninformative-validation` (the network has
settled, for example reached consensus, before the validation block, so holding the
state constant is as good as any candidate), `derivative`, `rows-dropped`.

**Assumptions.** The graph is correct and complete; `f` and `g` are shared by all nodes
(apart from per-node constants); coupling is additive and pairwise; the true terms are
in the library; derivatives can be estimated from the sampling.

## Task 3: D15 network reconstruction (unknown network, known dynamics form)

**Input.** Node time series, and the dynamics form as expressions: option
`coupling_term` (required, over `<s>_i`, `<s>_j` and parameters), `node_term` (optional,
over the node's own states and parameters), `params` (numbers), `target_state` (when
there are several states). `fit_node_term: true` gives `f(x_i)` a free coefficient per
node instead of subtracting it; `node_intercept: true` adds a free constant per node
(Kuramoto `omega_i`). Parameters that only scale `g` need not be known: they are
absorbed in the weights.

**Method (ARNI-like per-node sparse regression).** For each node `i`: estimate
`dx_i/dt`, subtract `f(x_i)` (or fit it), project out the free per-node columns, and
regress on the `n - 1` candidate columns `g(x_i, x_j)`, `j != i`.

- **Score** of pair `j -> i`: from the all-candidates least-squares fit, sequential
  thresholding is run at a geometric grid of thresholds (`GRID_SIZE` values spanning
  `GRID_SPAN` up to the largest weight magnitude of the run); the score is the largest
  grid threshold at which the pair is still selected (its survival threshold; pairs
  never selected score their all-candidates magnitude, below the grid). It is in weight
  units and independent of the decision threshold, so it ranks pairs for
  precision-recall curves.
- **Decision.** `threshold: "auto"` (default) is Otsu's two-class split of all pooled
  scores; or a number. Each node is fitted by sequential thresholding (STLSQ) at that
  threshold. With `symmetrise: true` the two directions are averaged and undirected
  pairs are kept when the averaged score reaches the threshold.
- A greedy forward selection with a BIC stopping rule (ARNI's search) was tried during
  development and dropped: on nearly collinear columns it entered wrong columns first.

**Output.** Inferred edges are **not observed edges**. Each is an `InferredEdge`
(`usde.schemas`): `source`, `target`, `score`, `weight`, `directed`,
`evidence_status = "inferred"` (the only value the schema allows), `method`,
`assumptions`. They are in `details["inferred_edges"]` (sorted by score) with
`details["threshold"]`, `threshold_rule`, `assumptions`, `method`, `score_definition`,
`candidate_scores` (`[source, target, score]` for every ordered pair, or every
unordered pair when symmetrised), `node_fit` (per node R² and selected count),
`node_intercepts` / `node_term_coefficients`, `noise_ratio`, `evidence_status`,
`observed_graph`. D15 reads no graph and writes none: no dataset is created or changed
(a test checks this), and `candidates` is empty (D15 produces no candidate model).

**Assumptions** (copied into every inferred edge): the dynamics form and parameters as
given; every node acting on the observed nodes is observed; coupling is additive and
pairwise; noise small relative to the signal (the estimated ratio is recorded).

**Warnings.** `inferred-not-observed` (always), `partial-observation` (always, as a
reminder of the full-observation assumption), `non-identifiable` (median condition
number of the candidate columns above `COND_LIMIT`), `few-samples`, `high-noise`,
`poor-fit` (the selected couplings explain little: the form, the parameters or full
observation may be wrong), `derivative`, `rows-dropped`.

**Identifiability.** A single trajectory of a **linear** network such as graph
diffusion does not identify its links: the trajectory stays in a subspace spanned by a
few eigenmodes, so the candidate columns are exactly or nearly collinear (a test checks
that D15 flags this with `non-identifiable`). Several runs from different initial
states (option `trajectory_column`) make the columns independent. Nonlinear coupling
(Kuramoto) is more informative per trajectory, but nodes that synchronise early also
give nearly collinear columns. The benchmark therefore uses several runs for both
systems.

## Task 1: known network and known dynamics

Calibration of the parameters of a known model on a known graph is D22 (WP4,
`src/usde/inference/`), not part of this package. A D14 candidate model can be handed
to it like any other `network-ode` candidate.

## Task 4: unknown network and unknown dynamics (D14 task `network-and-dynamics`, WP-S6)

Only node time series are given. `usde.discovery.network.joint` alternates the two
engines above (CLI `usde discover network-and-dynamics`, job task
`network-and-dynamics` on D14):

1. **Start (D15)** with a generic coupling term (option `initial_coupling`, default the
   diffusive `s_j - s_i`) and a node term with a free coefficient per node (option
   `initial_node_term`, default `s`; `none` for no node term), plus per-node constants
   with `node_intercepts = per-node`.
2. **Terms (D14)** on the edges found, with D14's libraries and its ranking by forward
   simulation.
3. **Edges (D15)** again, now with the D14 node term subtracted and the D14 coupling
   term (with its fitted coefficient) as the column: a true edge has weight 1.
4. Repeat 2-3 until step 3 returns the edge set step 2 used (both engines are
   deterministic, so this is a fixed point), or `max_iterations` rounds (default 10).

Every round is recorded in `details.history`; the edges are `inferred` and the equations
candidates, as for D15 and D14. Warnings: `not-converged`, `non-identifiable` (always:
edge weights and the coupling coefficient trade off, so every edge has weight 1 and the
scale is in `g`), `no-edges`, `no-coupling`, and those of the last D14 and first D15
round. The pair found is self-consistent, not proven unique; another starting coupling
term can lead elsewhere. One state only.

`usde bench --task4` (`usde.benchmarks.task4`) checks it on graph diffusion (n = 15) and
Kuramoto (n = 12, started from the diffusive coupling, not the true sine) on Erdős–Rényi
graphs, seeds 0-2, noise-free (checked) and with 1 % noise (information); see
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md). These are small networks whose true
coupling is in D14's default library; nothing larger or outside the library was tested.

**ND2 (D35)** remains an interface only: `nd2.py` defines `ND2Adapter(checkpoint_path=None)`
with `available()`, `status()`, `load()` and `infer()`; nothing is downloaded and
`available()` is false until an implementation and a checkpoint the owner approved exist.

## D14 backend `gnn-sr`: graph network, then symbolic regression (WP-S6)

`usde.discovery.network.gnn_sr`, after Cranmer et al. (2020), with the optional extra
`gnn` (PyTorch; `unavailable` without it). On the known graph a message-passing network
(edge network `phi_e(s_i, s_j)` with 4 message components, node network `phi_v(s_i,
sum_j w_ij m_ij)`, optional per-node constants; 32 hidden units, 1500 Adam steps, L1
penalty 0.1 on the messages) is trained from scratch to predict `ds_i/dt` on at most 100
training times. The message component with the largest variance is fitted by D11's
templates, its sparse library over `s_i`, `s_j` and gplearn (when installed) over `s_i`,
`s_j` and `s_j - s_i`; the simplest candidate within 0.01 of the best R² is taken. Its
*shape* (no additive constants, no overall factor) joins D14's coupling library, where
STLSQ fits its coefficient beside the standard terms and forward simulation ranks the
systems: the network proposes, D14 decides (`details.gnn_sr.proposal_selected`). With
`backends = ["gnn-sr"]` alone, the proposal is the only coupling term. Training is
seeded, on one thread with deterministic algorithms; the result does not depend on the
thread count before the call. Warnings `messages-not-sparse` (the largest component
carries less than 90 % of the message variance) and `sr-poor-fit` (R² below 0.9).

Tested on noise-free graph diffusion (n = 15, known graph): the proposal is `x_j - x_i`
and D14 recommends it. On Kuramoto (n = 12, seed 0) the messages were not sparse (59 % of the variance in
the largest component) and the fitted shape was a cubic in `theta_j - theta_i` (R² 0.74); D14 then kept the library's `sin(theta_j - theta_i)` when both were offered. The
unwrapped phases span several periods, which a small network with 1500 steps did not
learn as a sine. No benchmark beyond these tests.

## Task 5: hidden nodes and partial observation (D20, WP-S10)

D14 and D15 assume full observation and say so: D14 warns `partial-observation` when graph
nodes have no time series (their influence is missing from the coupling sums) and when the
forward simulation is poor; D15 lists full observation among every edge's assumptions,
because an unobserved node's influence is attributed to observed nodes that correlate with
it (spurious edges). D20 (USDE decision D-30) looks for that missing influence. Given D15's
dynamics form,

    d s_i/dt = f(x_i) + sum_{j observed} w_ij g(x_i, x_j)  [+ sum_h v_ih g(x_i, s_h)]

it asks whether the bracketed terms of unobserved nodes `h` are needed, how many separate
hidden sources there are, which observed nodes each one drives, and which D15 edges may be
proxies for them:

* D15 runs on the observed nodes; every node's support is refitted in D17's integral form
  (two-step Simpson increments), whose noise-free residuals are near the integration error;
* a **hidden source** is a smooth state `s(t)` (a Legendre polynomial of degree
  `latent_degree`, default 8, within each run) entering through the user's coupling term
  with one weight per node; each node's residual and model column are taken after projecting
  out the node's own selected columns, which have already absorbed part of a hidden node's
  influence;
* the number of sources comes from **revised parallel analysis**: the residual a further
  source removes is compared with null data that keep the sources already found and
  re-order the rest of every node's residuals by run, with a random sign per run,
  independently per node (option `n_null`, default 100; `alpha` 0.05; a source must also
  remove at least `min_effect` = 0.25 node residual variances; at most `max_hidden`, default
  3). At least `min_runs` (8) runs are needed;
* a **joint refit** reruns D15's selection with the fitted hidden-state columns free in
  every node's design; D15 edges it drops are reported as **proxy edges**, edges it adds are
  counted;
* a node is **driven** by a source when the source's column lowers its residual more than
  the same state taken from other runs does (999 run permutations, Holm over nodes); a
  source driving one node is `local` (a hidden state of that node or a hidden neighbour of
  it alone), a source driving none is dropped (`weak-source`).

Sources are `InferredHiddenSource` records (driven nodes, loadings, explained residual,
parallel-analysis p-value; evidence status `inferred`); the fitted states are reported only
as a diagnostic. Warnings: `no-hidden-evidence` (info), `merged-sources` (hidden nodes with
the same neighbours appear as one source), `local-source`, `proxy-edges`, `weak-source`,
`max-hidden`, `form-mismatch`, `poor-fit`, `few-samples`, `high-noise`, `non-identifiable`,
`inferred-not-observed`. Run it with `usde discover hidden ID --coupling-term "x_j - x_i"
--trajectory-column run`, or as a job with engine `D20` and task `hidden-node`. The gate is in
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md).

What D20 cannot do: tell a hidden node from a hidden state of a node it alone drives;
separate hidden nodes with the same observed neighbours; reconstruct a hidden node's
equation or trajectory; work without a known dynamics form. When a hidden node's state is
close to its neighbours' states (diffusion), the fitted state is poorly identified within a
run and the joint refit can drop true edges into the driven nodes along with proxies; the
benchmark counts missed edges for this reason.

## Structure fingerprint (WP-S1)

Before any structure model is proposed, a graph's structure is summarised as a set of
tested patterns: `usde.structure.compute_fingerprint` (USDE decision D-21). It covers:

* a degree-tail test: the power law against lognormal, exponential and truncated power
  law, with a stated verdict rule;
* triad and graphlet significance profiles against seeded degree-preserving nulls;
* the NetLSD heat trace;
* the spectral radius, spectral gap and algebraic connectivity;
* the clustering spectrum C(k), assortativity, k-cores and the normalised rich club;
* sampled shortest paths;
* Louvain modularity.

`fingerprint_distance` compares two fingerprints, with each pattern scaled by the spread
of an ensemble. The fingerprint proposes no model; structure model selection (D16,
below) uses it. Use it from the command line with
`usde dataset fingerprint ID`, or over HTTP with
`GET /api/usde/datasets/{id}/fingerprint`.

## Generator fits and ensembles (WP-S2)

`usde.structure.generators.fit_generator` (USDE decision D-22) estimates the arguments of
a generator from an observed graph, with a seeded parametric bootstrap. The generators are
Erdős–Rényi, Barabási–Albert, Watts–Strogatz, random regular, a power-law configuration
model, a stochastic block model with K chosen by ICL, and directed random graphs.
`generator_ensemble` simulates graphs from a fit and places the observed fingerprint among
theirs, giving per-pattern percentiles, 2.5–97.5 % bands and a distance. Fits are
candidates. Choosing between generators is D16 (below). Use it from the command line with
`usde dataset fit-generators ID --ensemble 30`, or over HTTP with
`GET /api/usde/datasets/{id}/generator-fits`.

## Structure model selection (D16, WP-S3)

D16 (USDE decision D-23) asks which generator could have produced an observed network.

1. It fits every generator that applies and simulates 30 graphs from each fit.
2. It checks every fingerprint pattern of the observed graph against the ensemble's
   2.5–97.5 % band. A generator is *accepted* when its failed patterns are no more than a
   binomial count allows.
3. The recommendation is the accepted generator with the fewest free parameters whose
   distance is within 5 % of the best. When none is accepted there is no recommendation
   (warning `no-generator-accepted`).
4. An ABC random forest (Pudlo et al. 2016) gives a second opinion, with a posterior
   probability. It never overrides the recommendation; a different choice raises
   `methods-disagree`.
5. A graph-tool nested SBM is reported when graph-tool is installed (it is not, by
   default).

The accepted generators become `graph-generator` candidate models, which can be stored
(`usde candidates add EXPERIMENT`) and simulated (`usde candidates simulate ID --seed 3`,
which builds one graph and prints its patterns). Run it with
`usde discover structure ID`, or as a job with task `structure-selection`. At 500 nodes a
run takes about 1–6 minutes; the ABC reference table is cached under the data root and
reused. The benchmark is in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md).

## Growth-rule discovery (D16 task `growth-rule-discovery`, WP-S5)

D16's second task (USDE decision D-25) asks which *growth rule* could have produced an
observed network. A rule is a weight w written as an expression tree. Two processes use it:

* `growth`: nodes arrive one by one, as in igraph's Barabási–Albert generator, and each
  adds m edges to existing nodes chosen with probability ∝ w(`deg`, `age`, `dist`);
* `edge`: a fixed set of n nodes; each step joins a uniformly chosen node a to a node b
  chosen with probability ∝ w(`deg_a`, `deg_b`, `dist`) (the form of Menezes & Roth 2014).

For each process a seeded genetic program searches for w. Its fitness is the mean
earth-mover distance between simulated and observed distributions of degree, clustering,
distance and neighbour degree. The best rule of each process is then described by how it
behaves: is it equivalent to a constant, to linear preferential attachment (deg + a), or
to deg^α? It is also checked against the full fingerprint by the D16 pattern rule. The
recommendation is the accepted rule with the fewest nodes within 5 % of the best distance.

The best rules become `growth-rule` candidate models, which can be stored
(`usde candidates add EXPERIMENT --candidate growth`) and simulated
(`usde candidates simulate ID --seed 3`). Run it with `usde discover growth ID --jobs 4`,
or as a job with task `growth-rule-discovery` and engine `D16`. The benchmark is in
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md).

A static graph does not show the order in which its nodes and edges arrived, so the two
processes are hypotheses, and rules that differ only in how they use arrival order can fit
equally well (for example `age`-based and degree-based attachment).

## Laplacian renormalization group (D16 task `laplacian-rg`, WP-S7)

D16's third task (USDE decision D-27) asks whether a network looks the same across scales,
after Villegas, Gili, Caldarelli & Gabrielli (Nature Physics 19, 445, 2023). Diffusion on the
network, `rho(tau) = exp(-tau L) / Z` with the Laplacian `L = D - A`, mixes nearby nodes
first. Two outputs follow from it:

* the **specific heat** `C(tau) = -dS/dlog tau` of the entropy of `rho`. A stretch where C is
  flat means diffusion looks the same over that range of times; a d-dimensional lattice
  has `C = d/2` there. C is computed exactly from all eigenvalues;
* **Kadanoff coarse-graining**: nodes that diffusion has mixed (`rho_ij >= min(rho_ii,
  rho_jj)`) are merged, each node with its strongest partner, at the smallest tau that halves
  the network. The merged network is coarse-grained again, four times by default.

The verdict compares every coarse scale with the original: is the mean degree kept, is the
shape of the degree distribution (k/<k>) kept, and is C flat over at least a decade? The
WP-S1 fingerprint of every scale is reported beside it. Run it with
`usde discover laplacian-rg ID` (`--save-scales` stores each coarse graph as a dataset with
evidence status `inferred`), as a job with task `laplacian-rg` and engine `D16`, or from
Discover's "How does it look across scales?". The gate is in
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md).

Grids and trees grown by preferential attachment (BA, m = 1) keep their shape; Erdős–Rényi,
Watts–Strogatz, block models and BA with m >= 2 densify as they are coarse-grained. Rings,
tori and other vertex-transitive graphs are never coarse-grained: no pair of nodes reaches
the merging threshold. The block rule and the halving step are this implementation's choices;
the paper leaves the grouping open.

## Temporal network inference (D17, WP-S8)

D17 (USDE decision D-28) is D15 for a network that **switches** at unknown times. The
dynamics form is stated as for D15 (`d s_i/dt = f(x_i) + sum_j w_ij(t) g(x_i, x_j)`), but the
weights are only piecewise constant. D17 answers when the network changed and what it was
in each stretch:

* the time range is cut into equal blocks (40 by default); switches sit on block
  boundaries and are shared by all runs (option `trajectory_column`; the runs must share
  the time axis);
* for each candidate segment and node, the residual of the all-candidates fit is computed
  from prefix sums of `Z^T Z`, `Z^T y`, `y^T y`, in **integral form**: the increment of the
  state over two sampling steps against Simpson integrals of the coupling columns, so no
  derivative smoothing reaches across a switch;
* residuals are scaled by a per-node noise variance and an AR(1) autocorrelation factor
  estimated from local fits, with a floor at the data's precision (option `precision`,
  default 1e-6 of the increments' RMS); an exact dynamic programme then picks the switches
  that lower the total cost by more than one segment penalty (`bic`: free coefficients times
  `log` of the number of rows), at most `max_changes` (default 5);
* each segment's network comes from D15 unchanged; edges carry `t_from` and `t_to`, and the
  result lists the edges added and removed at each switch, each switch's `delta_bic` and a
  localisation interval (heuristic: positions within 2 cost units of the best);
* `mode = windows` runs D15 in sliding windows instead, for slow drift; it claims no switch.

Run it with `usde discover temporal-network ID --coupling-term "x_j - x_i"
--trajectory-column run`, or as a job with engine `D17` and task `temporal-network`. The
gate is in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md). Like D15, D17 needs several
runs when the dynamics are linear or settle quickly: each segment must identify its own
network.

## Higher-order interaction inference (D18, WP-S9)

D18 (USDE decision D-29) is D15 with **three-body terms**. The dynamics form is stated as

    d s_i/dt = f(x_i) + sum_j w_ij g(x_i, x_j) + sum_{j<k} w_ijk h(x_i, x_j, x_k)

with the triadic term `h` written over `<state>_i`, `<state>_j` and `<state>_k` (option
`triadic_term`) and symmetric in `j` and `k` (checked on the data; an asymmetric term is
refused). `w_ijk != 0` means that `j` and `k` act **jointly** on `i`. D18 answers which pairs
interact and which triangles do, and whether three-body terms are needed at all:

* each node is regressed on its `n - 1` pairwise columns and its `(n - 1)(n - 2)/2` triadic
  columns (105 columns per node at 15 nodes; at most 30 nodes by default, 40 at most);
  derivatives are estimated as in D15 (option `form = derivative`, the default), or the
  regression is in D17's integral form (`form = integral`, option `steps`);
* pairwise and triadic weights have different units, so each order has its own scale and
  its own threshold: D15's survival scores per order, then Otsu's split of each order's
  pooled scores (or `threshold_pair`, `threshold_triple`); with `symmetrise` (the default) a
  triangle's score is the mean over its three directed terms, and each node is refitted on
  the pairs and triangles kept;
* **order test:** Otsu always splits, so the triangles are kept only when the selected
  model beats the pairwise-only model (fitted the same way) by more than `min_delta_bic`
  (default 10) in a BIC with one noise variance per node and an AR(1) factor. Both
  supports are refitted in integral form for this test, whatever `form` is: derivative
  estimates carry structured errors (strongly negatively autocorrelated on noise-free
  data) that false triangles can absorb. Otherwise the pairwise-only model is reported
  with the info warning `pairwise-suffices`;
* triangles are `InferredHyperedge` (three nodes, `target = None` for a triangle or the
  target node with `symmetrise = false`), evidence status `inferred`; a pairwise edge whose
  two nodes lie in a found triangle is flagged `inside-triangle`, because a three-body term
  projects partly onto pairwise columns.

Run it with `usde discover higher-order ID --coupling-term "sin(theta_j - theta_i)"
--triadic-term "sin(theta_j + theta_k - 2*theta_i)" --node-intercept --trajectory-column run`,
or as a job with engine `D18` and task `higher-order-network`. The gate is in
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md). D18 needs much more data than D15: the
number of columns grows as `n^2` per node, and a system that settles (the contagion model of
the gate) needs many short runs.

## Evidence statuses

- D14: candidate models and equations have `evidence_status = "candidate"` (as D11 and
  D12); they are never added to UNDE.
- D15: edges have `evidence_status = "inferred"`; observed edges live only in graph
  datasets, which D15 never writes. The two are never mixed. Task 4's, D17's and D18's edges are
  `inferred` too (D17's with the interval in which they hold), and so are D18's triangles.
- Networks built from documents (`usde dataset from-documents`, WP-S6) are stored as
  graph datasets with provenance `evidence_status = "extracted"`: their links are
  co-occurrences of names in text, not observed relations; every link keeps the file,
  paragraph or page, and sentence it was seen in (`usde dataset extraction`).

## Benchmarks

`usde.benchmarks.network_recovery` (`cases`, `make_data`, `run_case`, `run`, `summary`,
`to_markdown`, `average_precision`, `edge_metrics`, `score_d14`, `score_d15`) runs
both engines on data from the synthetic factory: reference system `graph-diffusion`
(several runs from independent starts) and UNDE PM-058 Kuramoto (`unde-kuramoto`,
several runs with the same natural frequencies), on seeded Erdős–Rényi and
Barabási–Albert graphs, noise-free and with 1 % noise, seeds 0 to 2; quick mode runs
one small noise-free case per system. D15 is scored by precision, recall and F1 at the
engine's threshold and by PR-AUC (average precision over all ordered pairs, computed
with NumPy; ties count as one step); D14 by exact recovery of the node and coupling
term sets, the relative coefficient error, and for Kuramoto the error of the per-node
constants. The ground truth is read from the synthetic manifests by the benchmark only;
the engines never import `usde.synthetic` (a test checks this).

## Limitations

- Coupling is additive; D14, D15 and D17 take it as pairwise. Three-body terms are D18, for a
  known dynamics form and triangles only (no four-body terms).
  Time-varying links are D17, for piecewise-constant networks with a known dynamics form.
- D14 takes the graph as correct; D15 takes the dynamics form as correct.
- Derivative estimates bias coefficients and weights when sampling is coarse or noise
  high.
- D15 cost grows as `n^2` per node (all pairs); D14 forward simulation of every
  candidate on the graph dominates its run time.
