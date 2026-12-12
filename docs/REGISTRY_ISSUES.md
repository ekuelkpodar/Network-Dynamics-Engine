# Registry issues

Things found in the registry workbook, the survey or the source papers that
block or qualify an implementation. The workbook itself is never edited; this
file is where disagreements are logged. Started 2026-12-11, before any code.

## 1. Missing inputs

- `docs/taxonomy.md` was not in the repository or the upload. Not read.
- `docs/literature-survey.md` was not in the repository; the uploaded Word
  file with the same title was read instead.
- `README.md` contains only the project title.

## 2. Source access (tested 2026-12-11 on 18 papers)

Every `doi.org` link that resolves to a publisher failed from this
environment (HTTP 403 or a bot challenge from APS, Royal Society, ACM,
University of Chicago Press, PNAS, Taylor & Francis, OUP, AIP, Springer,
Project Euclid, IEEE, Elsevier). Full text was reachable only through arXiv,
PubMed Central, institutional repositories and authors' own pages.

Phase 1 models and their registry source:

| ID | Model | Registry source | Full text reachable | Note |
| --- | --- | --- | --- | --- |
| PM-001 | SI | Pastor-Satorras 2015 (review) | Yes, arXiv:1408.2701 | Review, not a primary source |
| PM-002 | SIS | Pastor-Satorras 2015 (review) | Yes, arXiv:1408.2701 | Review, not a primary source |
| PM-003 | SIR | Kermack & McKendrick 1927 | **No** (403) | See 3.1 |
| PM-015 | Independent Cascade | Goldenberg 2001 | **No** (bot challenge) | Kempe 2003 defines it and is readable |
| PM-019 | Linear Threshold | Granovetter 1978 | **No** (403) | See 3.2 |
| PM-020 | Watts Cascade | Watts 2002 | Yes, PubMed Central | |
| PM-045 | Voter | Holley & Liggett 1975 | **No** (bot challenge) | |
| PM-046 | DeGroot | DeGroot 1974 | **No** (403, no open copy found) | |
| PM-027 | Random walk | Masuda 2017 (review) | Yes, arXiv:1612.03281 | |
| PM-029 | Random Walk with Restart | Tong 2006 | Yes, author's page | |
| PM-031 | Graph Laplacian diffusion | Masuda 2017 (review) | Yes, arXiv:1612.03281 | |

Other papers tested: Friedkin & Johnsen 1990 (readable, eScholarship scan),
Gai & Kapadia 2010 (readable as the Bank of England working paper, which may
differ from the journal version), Dodds & Watts 2004 and Castellano 2009
(readable, arXiv), Glauber 1963 (not reachable). Centola & Macy 2007, Morris
2000 and Hawkes 1971 were found only as copies hosted by third parties; the
Hawkes scan has garbled equations.

Update 2026-12-11: the owner approved substitutes for PM-003 (Pastor-Satorras
et al. 2015), PM-015 and PM-019 (Kempe et al. 2003); these are implemented and
marked as using a substitute. **PM-045 Voter and PM-046 DeGroot remain
blocked**: their sources could not be read and no substitute is approved.

## 3. Registry row disagrees with its own source

3.1 **PM-003 SIR.** The row describes a stochastic process on a network
(State: multi-state, Randomness: stochastic, Static graph: yes). Kermack &
McKendrick 1927 is a deterministic, fully mixed integro-differential model.
The source supports the mean-field equation used for verification, not the
network process itself. The registry's own Description check says "Partial".

3.2 **PM-019 Linear Threshold.** The row describes edge weights and node
thresholds. Granovetter 1978 is a threshold model on a fully mixed population
with no edge weights (and the Reclassified tab merges "Granovetter Threshold
Model" into PM-020 Watts, not PM-019). The weighted-edge model with uniformly
random thresholds is defined in Kempe 2003, which is the source of PM-017 and
PM-018.

3.3 **PM-015 Independent Cascade.** Could not be compared with Goldenberg
2001. The one-chance-per-edge process as usually implemented is the Kempe 2003
formulation.

## 4. Engine fit

Counted from the Registry tab. Details in ARCHITECTURE section 10.

4.1 Needs two engines in one loop: PM-081, PM-101, PM-127, PM-128, PM-130,
PM-188, PM-249.

4.2 Fits only under a broader reading of the engine:
- E1 "discrete-state" with continuous node state: PM-132, PM-230, PM-231,
  PM-257, PM-291, PM-313, PM-314, PM-320.
- E1 with a walker or particle rather than node states: PM-154, PM-168,
  PM-233, PM-246, PM-247, PM-286, PM-321, PM-322.
- E1 with structured per-node state: PM-295, PM-299, PM-301, PM-302, PM-303.
- E3 "linear" in another algebra or field: PM-248 (max-plus), PM-300
  (min-plus), PM-148 (complex).
- E3 with a nonlinear term: PM-276 (firing threshold), PM-290 (gradient step).
- E3 on a lifted state space: PM-167 (directed edges).
- E5 "point process" but deterministic hybrid dynamics: PM-062, PM-071, PM-121.

4.3 Engine assignment looks wrong; proposed for review, not changed:
PM-145 (E5), PM-159 (E4, but stochastic counts), PM-164 (E5, discrete-time
renewal), PM-195 (E5), PM-253 (E2), PM-259 (E6).

4.4 E12: 35 models share infrastructure but each needs its own rule code.

## 5. Data quality

- 38 rows have "No" for all five substrates (aggregate models); the engine
  must run them without a graph.
- PM-234 to PM-323 have empty Interaction order, Scale coupling and Causal
  measure.
- 170 rows are "Not checked" and 31 "No abstract" in Description check.
- 7 rows have no DOI: PM-008, PM-016, PM-022, PM-035, PM-049, PM-095, PM-208
  (three of these have no source at all).
- PM-109 Noisy voter cites a 2025 arXiv review, not a primary source.
- State type uses "Categorical" for 16 rows and "Multi-state" for 26 with no
  stated distinction.
- The survey says four models moved to family Z; the Registry tab already
  reflects this.

## 6. Found while implementing Phase 1

6.1 **PM-029 Random Walk with Restart.** Tong et al. 2006 is internally
inconsistent about the symbol c: Eq. 1 is r = c W r + (1 - c) e, which makes c
the probability of *continuing*, while the symbol table calls c the "restart
probability". The implementation avoids the symbol: its parameter `restart` is
the probability of returning to the start, and the fixed point is
restart (I - (1 - restart) W)^-1 e. The paper uses the symmetric normalisation
D^-1/2 W D^-1/2; the registry mechanism ("walk with restart") reads as the
column-stochastic walk. Both are offered (`normalization`), the walk is the
default (my choice, because only it is a probability distribution).

6.2 **PM-047 Friedkin-Johnsen.** The registry lists "susceptibilities λ" as
key parameters, which suggests one value per node. Friedkin and Johnsen 1990
(Eqs. 4-6) has two scalars, alpha and beta. Scalars are implemented; per-node
susceptibilities come from later papers that are not the registry source. Read
from an OCR scan of the 1990 paper.

6.3 **PM-005 SEIR, PM-006 SEIRS.** The registry gives parameters β, σ, γ. The
source read (Pastor-Satorras et al. 2015, Eq. 5) writes E -> I at rate γ and
I -> R at rate μ. The implementation uses the registry's names (sigma for
E -> I, gamma for I -> R); the mapping is stated in the spec.

6.4 **PM-020 Watts.** Read from the PMC HTML, where the equations are images.
The update rule, vulnerability condition and cascade condition are stated in
the text and were taken from there. The paper gives no numerical definition of
a "global" cascade; the verification test uses "more than 10 % of nodes" (my
choice). Synchronous rounds replace Watts' asynchronous updates (DECISIONS
D-025).

6.5 **PM-002 SIS and "threshold = 1/λmax".** The source states 1/Λ1 as the
individual-based mean-field threshold and as a rigorous lower bound (Eqs. 34,
43), not as the exact threshold of a finite sparse graph. The verification
test checks what the source supports: certain extinction below the bound, and
the mean-field endemic level on a complete graph, where mean-field theory is
asymptotically exact.

6.6 **Parameter defaults.** No source gives numerical rates for SI, SIS, SIR,
SIRS, SEIR, SEIRS, the restart walk or Friedkin-Johnsen, so those parameters
have no default and must be supplied. Removal rates default to 1 and the
diffusion constant to 1, marked "chosen" (they set the unit of time).
Defaults taken from sources: Independent Cascade p = 0.1 (Kempe et al.,
experiments use 1 % and 10 %), Linear Threshold weights 1/d_v (Kempe et al.,
experiments), Watts φ = 0.18 (Watts, Fig. 2).

## 7. Found while implementing Phase 4

7.1 **PM-094 Hawkes process: blocked.** The registry source (Hawkes 1971,
Biometrika, doi:10.1093/biomet/58.1.83) returns HTTP 403 and no open copy was
found. Not implemented. Candidate substitute, not used without approval:
Laub, Taimre, Pollett, "Hawkes Processes", arXiv:1507.02822. The registry's
separate row PM-146 (HawkesN) has an open source and is implemented.

7.2 **PM-058 Kuramoto: blocked.** The registry source (Acebrón et al., Rev.
Mod. Phys. 77, 137, 2005) is paywalled and four open copies refused the
request. Not implemented. Candidate substitute, not used without approval:
Rodrigues, Peron, Ji, Kurths, "The Kuramoto model in complex networks",
arXiv:1511.07139.

7.3 **PM-082 Galton–Watson: errors in the 1875 source.** (a) For the first
worked example, (1 + x + x²)/3, Watson prints extinction fractions .64113 and
.67528 for the fourth and fifth generations; exact iteration of his own
formula gives .63242 and .67746. His first three values, and the whole table
for the second example (3 + x)⁵/4⁵, agree with exact iteration. The test
checks the values that agree and records the two that do not. (b) Watson
concludes that every surname eventually dies out. That holds only when the
mean number of offspring is at most 1; the correct statement (smallest fixed
point of the generating function) is what the engine is verified against.

7.4 **PM-024 Bass: the paper's tables disagree with each other.** Peak times
and peak sales computed from the parameters in Table I differ from the
"predicted" columns of Table 2 by up to 0.27 years and 0.15 million units,
more than rounding. The test holds the implementation to the closed form
exactly and to Table 2 only within those margins. Defaults are the
black-and-white television row of Table I; choosing that row out of eleven
products is mine.

7.5 **PM-080 Interdependent networks.** The arXiv v1 abstract gives the
threshold as 2.445/⟨k⟩; the body derives 2.4554/⟨k⟩. The body value is used
and is what simulation reproduces. The Nature text was not read.

7.6 **PM-078 Motter–Lai.** Three conventions the paper does not state had to
be chosen (DECISIONS D-040). The figures could not be read, only captions and
text. One statement in the text is **not confirmed**: that at α = 1 an attack
on the highest-load or highest-degree node of a scale-free network reduces G
by more than 20 %. Measured here on networks in the paper's Fig. 1 setting (γ = 3, mean
degree about 2, largest component of about 5000 nodes), over 5 networks and
the 5 highest-ranked triggers each: G = 0.82 (load) and 0.85 (degree), with a
standard error of 0.04. That is consistent with
"about 20 %" but not with "more than"; the test does not assert it. The
other statements (no cascade on a homogeneous network; random failures
harmless on scale-free networks; attacks at small α destroy most of the
network) are reproduced.

7.7 **PM-074 Bond percolation.** Callaway et al. print the threshold for site
percolation (Eq. 12) only. The bond threshold used in the verification test
follows from their Eqs. (5), (7) and (11); it is derived, not quoted.

7.8 **PM-073 Site percolation.** The registry row covers the paper's general
case. Only uniform occupation is implemented; degree-dependent occupation
(targeted removal, Eq. 13) is not.

7.9 **PM-086 BTW sandpile.** The source (Bak, Tang, Wiesenfeld 1987) was read
from a scan and is clear (a site with z > K loses 4 and each neighbour gains
1; open boundaries). It was not implemented in Phase 4. Correction: an earlier
version of this entry gave its engine as E8; the registry assigns it to E7
(E8 is flow optimization). The Phase 4 load engine handles one overload
cascade after a removal, not repeated grain additions, so the sandpile needed
its own work, done in Phase 5.

7.10 **Temporal substrate.** Built and unit-tested as a data structure, but
no registry model was verified on it in this phase, so nothing in STATUS.md
depends on it.


## 8. Found while implementing Phase 5

Entries 7.1 (Hawkes) and 7.2 (Kuramoto) are resolved: the owner approved the
candidate substitutes and both are implemented from them (DECISIONS D-043).
Each entry below is also recorded in the notes of the model's spec.

### Blocked or not attempted

8.1 **PM-038 Jackson network: blocked.** The DOI returns HTTP 403 at
pubsonline.informs.org and OpenAlex lists no open copy. Nothing implemented.

8.2 **PM-045 Voter, PM-046 DeGroot: still blocked.** Sources not retrievable;
no substitute has been proposed or approved.

8.3 **PM-211 Bornholdt–Rohlf: read, not implemented.** The source leaves
open the value of sgn(0), the initial network, and whether self-links and
duplicate links may be created. Too much to choose without the owner.

8.4 **PM-036 Dynamic network flow: not read.** The same-title RAND
memorandum (Ford and Fulkerson 1957) was retrieved but is 37 scanned pages
without a text layer. **PM-150 AC power flow:** the source read for PM-149
gives the equations but no complete solution procedure. **PM-091
Elliott–Golub–Jackson, PM-048 Deffuant–Weisbuch, PM-115 public goods game:**
not attempted. These stay "not started".

### Registry row disagrees with its source (the source was implemented)

8.5 **PM-107 Majority rule.** The row's DOI is Galam, "Minority opinion
spreading in random geometry" (2002), not Krapivsky and Redner. The row
claims a static network; the paper has groups and no network, so the model
runs on the higher-order substrate only. The row's "group size distribution"
is the network's group sizes, not a parameter.

8.6 **PM-049 Hegselmann–Krause.** The row claims network substrates and
"neighbours"; in the paper every agent hears every other. Runs without a
network.

8.7 **PM-283 Supermarket model.** The row claims a static network; the paper
has none (a customer may sample any server).

8.8 **PM-188 Random fuse network.** The row lists a "threshold distribution"
and an "applied voltage". The paper has neither as a free parameter: all
fuses are identical, the disorder is which links are fuses, and the voltage
is re-adjusted after every burning so that the hottest fuse just burns.

8.9 **PM-086 BTW sandpile.** The row's key parameter is the toppling
threshold; the paper says there are no parameters (shifting the threshold
shifts all values; a test confirms it). The row claims a multilayer
substrate; the paper has a square (and cubic) array. The paper's pile is
prepared by relaxing from far above threshold and then probed, not driven
grain by grain as in later conventions. Only the open two-dimensional square
array is implemented.

8.10 **PM-058 Kuramoto.** The row's phase lag is not defined by the approved
substitute for first-order oscillators and is not implemented. **PM-094
Hawkes.** The row's free influence matrix is implemented only as "own jump
plus a jump per neighbour"; the temporal substrate is not implemented.

8.11 **PM-089 DebtRank.** The row says distress passes "in proportion to
equity loss"; the paper's impact is min(1, exposure / equity) and each node
propagates once. The row is already marked "Partial". **PM-088:** the row
also claims the multilayer substrate; only static is implemented.

8.12 **Problems.** The source-detection row lists "rumor centrality; dynamic
message passing"; the second is a different paper and is not implemented.

### Errors and inconsistencies inside sources (not followed)

8.13 **Galam 2002 (PM-107).** Eq. 5 as printed counts minority outcomes for
odd groups, so Eqs. 4 and 5 do not sum to 1 (P− = 1 − P+ is used). "P+ = 0"
on p. 5 should read 1. Three printed series values (0.41, 0.41, 0.30) differ
from exact iteration of Eq. 4 by about 0.005, just beyond rounding; the
printed tipping point 0.74 is 0.7451.

8.14 **Mitzenmacher 2001 (PM-283).** Table 1 prints the prediction for two
choices at arrival rate 0.80 as 1.9475; Corollary 2 gives 1.94736, and the
table's own relative error for that row matches 1.9473.

8.15 **Rogers–Veraart working paper (PM-134).** Eq. (14) prints bank 2's
payment as a + αγ(1+ε); Definition 2.6 and the paper's own proof of Lemma
5.2 give βa + αγ(1+ε). The definition is implemented; the two agree only for
β = 1. Not checked against the published version.

8.16 **Baumann et al. 2020 (PM-112).** The contact probability in the
Supplemental Material, Eq. (5), uses N where the m targets are drawn among
the N − 1 other agents. Eq. (3) for the critical controversialness replaces
all activities by their mean: the simulation agrees with it for equal
activities, but for the paper's power-law activities the consensus loses
stability near 1.05, not at the formula's 1.60 (our own calculation from the
time-averaged network, confirmed by simulation).

8.17 **de Arcangelis et al. 1985 (PM-188).** P. L-588 says the final
breakdown voltage equals unity at p = 1 and, two sentences later, that it is
considerably smaller than the initial one. The initial voltage is 1.

8.18 **Vicsek et al. 1995 (PM-064).** The text gives a critical noise "for
density 0.4" while every system in Fig. 2a has density 4.

### Statements of sources that were not reproduced (not asserted in any test)

8.19 **Vicsek, Fig. 2a.** The order parameter read from the figure is lower
than the implementation of Eq. 2 gives (for 40 particles at noise 2.7: figure
0.597, implementation 0.713). The figure is matched if the noise is 1.2
times wider than Eq. 2 states. Five variants of the rule do not explain it.
Cause unknown.

8.20 **Random fuse, Fig. 3.** The initial breakdown voltage is about 10 %
above the figure's symbols (0.421 ± 0.010 against 0.38 at p = 0.7), inside
the figure's error bars but beyond ours. The six voltages in the Fig. 2
caption (about 0.1) are not reproduced with the normalisation the text
defines (0.3 to 0.6). The critical exponents were not attempted.

8.21 **BTW sandpile.** The size exponent agrees (1.000 ± 0.006 against the
paper's 0.98) only for the fit window the paper names; it drifts to 1.025 on
a wider window. The lifetime exponent 0.42 is not reproduced (0.49 to 0.52).
The library's unbounded power-law fit gives 1.27 and rejects the fit, as it
should for a distribution cut off by the lattice size.

8.22 **Galam.** "The stable fixed points are always 0 and 1" does not hold
when single seats and pairs dominate (slope a₁ + 2a₂ > 1 at full support);
none of the paper's own examples is affected.

8.23 **Cohen et al. 2003 (immunization).** The thresholds in footnote 23
(0.81, 0.52, 0.28) are not reproduced from Eq. 7 with a pure power law; the
paper does not state the distribution or cutoff used. Eq. 7 as implemented
agrees with simulation on every network tested. **Kempe et al. 2003, Fig.
3:** the margins of greedy over high degree need the paper's co-authorship
network. **Mitzenmacher, Table 3** prediction column and Theorem 6, and
**Bertsekas** Sec. 5 computing times: not checked. **Barabási 2005:** the
exponent is 1.013 ± 0.005, within four standard errors of 1, with a small
excess of the same sign for every seed.

### Engineering findings

8.24 The discrete power-law sampler in `unde.extremes` looped forever when a
draw exceeded 2^53 (exponents near 1). Fixed, with a regression test.

8.25 `power_law_configuration` (rejection to a simple graph) did not finish
in about two minutes for exponent ≤ 3 at 10^5 nodes; the immunization tests
build their networks by stub pairing instead. Not fixed.

8.26 The pre-run check does not see the graph for the sandpile, so a
wrap-around lattice (the builder's default) is refused only when the run
starts.

## 9. Found while implementing batch 6

Entries are numbered by model so that packages built in parallel do not
collide. The source version and the choices are also stated in each spec.

### 9.12 PM-012 Competitive SIR: the row describes a different model from its source

Source read in full: Karrer and Newman, "Competing epidemics on complex
networks", as the authors' preprint arXiv:1105.3424v1 (same paper as the
row's DOI).

- **Registry and source disagree; the source was implemented.** The row says
  continuous time with parameters β1, β2, γ1, γ2. The paper says explicitly
  that it does not use the continuous-time (Kermack–McKendrick) dynamics. Its
  model is a two-disease Reed–Frost model in discrete time: each disease has
  a transmissibility (T_r, T_b), an infected node infects during exactly one
  time step of its disease, and the two diseases have time steps α and 1. The
  three parameters are T_r, T_b and α. The row's four rates do not exist in
  the paper. The row also claims the multilayer substrate; the paper has one
  network and only the static substrate is implemented.
- **Left open by the source, chosen here.** Which disease a susceptible node
  takes when both reach it at the same instant. This happens whenever a
  multiple of α is a whole number, which is true of every α in the paper's
  figures. A choice parameter `tie` decides (fair draw by default, or always
  red, or always blue); the exact tests cover all three.
- **Engine choice.** Tick times that differ by less than one part in 10^9
  count as the same instant, so that rounding (25 × 0.28 = 7.000000000000001)
  does not decide a tie.
- **Not asserted in any test.** Fig. 3 above the growth-rate boundary: at
  α = 1, T_r = 0.6, T_b = 0.8 on 10^5 nodes the dominant blue disease reached
  0.848 ± 0.007 on average against the large-network value 0.879; the paper
  reports slow convergence there and plots networks up to 10^6. Only the
  reversal (blue ahead of red) is tested. With T_b = 1, T_r = 0.37, α = 0.3
  the dominant share was 0.9374 ± 0.0011 against 0.9405, three standard
  errors low, with the slower disease holding 0.3 %. Not attempted: the
  finite-size scaling of Fig. 2 and the scatter plots and box plots of Fig. 5
  (10^6 nodes, 1000 networks per point); the paper's protocol of starting
  both diseases in the giant percolation cluster and discarding runs in which
  one dies out.
- **Reading the figure.** Fig. 2 (top) prints four exponents below 1 for five
  data sets; Eq. 9 gives 0.81 for the unlabelled one (T_r = 0.50). All nine
  printed exponents are reproduced by Eq. 9 to the two digits shown.

### 9.13 PM-013 Cooperative epidemic: the source is a well-mixed rate-equation model

Source read in full: Chen, Ghanbarnejad, Cai and Grassberger, "Outbreaks of
coinfections: the critical role of cooperativity", as the authors' preprint
arXiv:1307.2404v2 (same paper as the row's DOI).

- **Registry and source disagree.** The row says stochastic, on a static (and
  multilayer) network. The paper treats a well-mixed population by
  deterministic rate equations only (its Eq. 4); it mentions a stochastic
  version on lattices and random graphs as work "to be published" and does
  not define it. What is implemented is the individual-level Markov process
  with the paper's nine states and rates, with infection passing along
  network links at the stated rate per infectious neighbour. That is the same
  reading as for PM-001 to PM-006 and it is what the row describes; it is not
  a process the paper itself simulates. It is tied to the paper in two ways:
  the transition rates are those of the paper's Fig. 1, and on a complete
  graph the simulation agrees with the paper's Eq. 4 (tested). **For the
  owner:** the same situation led to an approved substitute for PM-003 (SIR);
  if the per-link reading is not acceptable here, the alternative is the
  rate-equation model alone, on the ODE engine and without a network.
- **Read from the figure, not stated in words.** A node with both diseases
  recovers from each at rate 1, so it leaves state AB at total rate 2. This
  follows from Fig. 1 and is required by Eq. 4.
- **Inside the source.** Eq. (1) as printed, dx_i/dt = Σ μ_ij (x_j − x_i) + …,
  is not a balance equation for the rates it defines; Fig. 1 and Eq. (4) are
  consistent with each other and were followed.
- **Parameter names.** The registry's "β" is the paper's α (infection rate
  of a node that has had neither disease); the paper's β is that rate times
  the cooperativity C. The recovery rate is 1 in the paper and is the
  default of `gamma`. Only the symmetric case the paper analyses is
  implemented, not the general rates of its Fig. 4. Only the static substrate
  is implemented.
- **Engine additions** (general, in the compartmental rule): the initial
  nodes can take several states in turn (here A, B, A, …), and a rate can be
  a product of two parameters. A fixed-seed test shows that existing models
  give the same numbers as before.
- **Reproduced.** Statements (a), (b), (c), (e) and Eq. 5 of the paper's
  Numerical Results, from Eq. 4. Not checked: statement (d) on the end points
  of the jumps, and the limit curve of Eq. 6.

### 9.122 PM-122 Kinouchi–Copelli excitable network

Source read in full: Kinouchi and Copelli, "Optimal dynamical range of
excitable networks at criticality", as the authors' preprint
arXiv:q-bio/0601037v2 (same paper as the row's DOI; the Nature Physics text
was not read).

- **Registry and source.** No disagreement on the model. The row's "number of
  refractory states" is n − 2 in the paper, whose parameter n counts all
  states; n is used. The row's time is discrete, which the continuous-time
  compartmental engine of E1 does not do, so the model runs on a second E1
  implementation (below).
- **Left open by the source, chosen here.** How a run without stimulus is
  started (the chosen nodes are excited at time 0); the mean degree used for
  the largest link probability 2σ/K on a network that is not the paper's
  random graph (the network's own mean degree). The engine's step limit when
  none is given is 10 000 steps; the paper averages over 1000.
- **Approximate statements, tested with a stated allowance rather than a
  statistical one.** The paper's mean-field response (Eq. 3) is called "a
  very good fit". With the paper's parameters (10^5 elements, K = 10, n = 5,
  1000 steps) the simulated response differed from Eq. 3 by at most 4 % over
  twelve points (largest at σ = 1, r = 10^-3: 0.01391 against 0.01449); the
  test allows 10 %. Without stimulus the self-sustained activity was below
  the formula by 3 % at σ = 1.5, 4 % at σ = 1.2 and 10 % at σ = 1.05, so the
  formula is least accurate just above the critical point. The weak-stimulus
  exponents measured over one decade were 0.48 at σ = 1 and 0.95 at σ = 0.4
  (paper: 1/2 and 1, asymptotically).
- **Not attempted.** The simulated dynamic range of Fig. 2D (about 25.6 dB at
  σ = 1): only the mean-field curve is reproduced (16.7 dB at σ = 0, 21.9 dB
  at σ = 1.2 where the figure prints 22 dB, maximum 26.4 dB at σ = 1). The
  collective oscillations of Fig. 1C–D, and the avalanche-size exponent 3/2
  that the paper mentions without showing.

### 9.E1 One-step contagion: a third implementation under engine code E1

PM-012 and PM-122 are both parameterisations of one new rule,
`StepContagionRule` (a node passes on what it carries for exactly one time
step), executed by `engines/e1_step.py` through the existing
`RULE_ENGINES` lookup. With one contagion, no refractory cycle and no drive
it is the Reed–Frost epidemic, whose outbreak is a bond-percolation cluster
(tested exactly). The refractory cycle and the external drive are defined
for a single contagion only; several contagions with different time steps
are defined only without them. Edge weights are ignored and directed graphs
are refused. The web interface runs all three models without change; its
default of one starting node gives only the first disease for PM-012 and
PM-013, which need two or more starting nodes to show both.
