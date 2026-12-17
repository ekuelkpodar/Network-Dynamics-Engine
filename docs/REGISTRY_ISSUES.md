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

## 9. Found while extending the catalogue (batch 6)

Entries are numbered by package: 9.A differential equations, 9.B percolation, 9.C opinion, 9.D voter, 9.E epidemic, 9.F cascade.

## 9.A Differential-equation package (PM-117, PM-053, PM-070)

### Blocked

9.A.1 **PM-070 FitzHugh–Nagumo network: source not read.** The registry cites
FitzHugh, Biophysical Journal 1(6), 445–466 (1961). The DOI leads to
cell.com, which refused automated access (HTTP 403). OpenAlex lists the
publisher's page as the only open copy. PubMed Central has the article
(PMC1366333) as page images only, with no text, behind an automated-access
check; its full-text service returned an empty text. Nothing beyond the
abstract was obtained, so nothing is implemented. Separately, the abstract
describes a model of a single nerve membrane (two variables, "BVP model");
the registry row is a *network* with a coupling parameter. Unless the paper
contains a coupled version, which the abstract does not suggest, the coupling
would need a second source even once the paper is supplied.

### Registry row disagrees with its source (the source was implemented)

9.A.2 **PM-117 Second-order Kuramoto (swing equation): no inertia parameter.**
The registry lists "inertia, damping, power injections, coupling K". The
source (Filatrella, Nielsen, Pedersen 2008, read as arXiv:0705.1305v2) writes
the model in normalised units, Eqs. 16 and 20, in which the inertia is
absorbed into the dissipation α (Eq. 17), the coupling K (Eq. 18) and the
powers (Eq. 19). Implemented with the source's three parameters. The fault
(extra power ΔP absorbed by one node for a time Δt), which all of the
source's numerical results use, is not in the registry row and was added.

9.A.3 **PM-053 Replicator dynamics: scope.** The source (Taylor and Jonker
1978) defines the dynamic for any fitness function and also a
discrete-generation version (Eqs. 3–4). Implemented: the continuous dynamic
(Eq. 2) for a linear game, which is what the registry's parameter (a payoff
matrix) describes. The registry lists no substrate; the model has none.

### What sources leave open

9.A.4 **PM-117.** (a) P^MAX is not printed for Fig. 4. The verification uses
1.5, which two features of the figure fix: the phase difference before the
fault (about −0.73 = −arcsin(1/1.5)) and the amplitude of the delivered power
out of step (3 = 2 P^MAX). (b) The time at which the fault starts (50) is
read from Fig. 4a. (c) How "unstable" is decided in Figs. 5–7 is not stated;
the tests use the spread of the velocities 150 time units after the fault.
(d) Powers and line capacities are given only for the paper's own circuits,
so `power` and `coupling` have no default. (e) The source starts from steady
operation without saying how that state is obtained; the library computes it
by Newton's method from equal phases.

9.A.5 **PM-053.** No initial shares are given (Fig. 2 shows sample
trajectories without their starting points). Default: a mix drawn uniformly
from all possible mixes.

### Errors and inconsistencies inside sources (not followed)

9.A.6 **PM-117, cross-references.** The caption of Fig. 5 refers to the
perturbation as "Fig. 4c" and to "stable (Fig. 4a) to unstable (Fig. 4b)";
the panels are 4a (perturbation), 4b (stable) and 4c (unstable). The text
likewise cites Fig. 4b for the permanent instability. The text calls the
direct connection to the consumer "B" (dashed line) and the link between two
generators "C" (dotted line); the caption of Fig. 3 has the two letters the
other way round. The caption of Fig. 6 calls the six-node circuit of Fig. 3c
a "nine bus system". The delivered power in Fig. 4 is plotted with the sign
opposite to P^MAX[sin(θ₂−θ₁)+sin(θ₃−θ₁)] of Eq. 21 (it rests at −2).

9.A.7 **PM-053, Lyapunov function on p. 156.** The function printed at the end
of Sec. 4, F(x) = Π(1 + xᵢ/pᵢ) / (n + Σ xᵢ/pᵢ)ⁿ, is not monotone along
trajectories when p is not uniform (second example with α = −1, a regular
ESS: it failed to be monotone in 20 of 20 runs from random mixes; α = −5: 18
of 20). Π sᵢ^pᵢ increased in every one of those runs. The statement it is
meant to prove, that a regular ESS of a linear game attracts every mix with
all strategies present, held in every run made.

### Statements of sources that were not reproduced (not asserted in any test)

9.A.8 **PM-117, Fig. 4c: "average slope of about 24 rad/time unit".** With
P^MAX = 1.5 the phase difference θ₁ − θ₂ at time 200 is −4144, which matches
the plotted curve (about −4150). Its slope is then 30 per time unit (the
machine at −20 and the generators at +10, as P/α gives for machines that no
longer exchange power on average), and 27.6 averaged from the start of the
fault. 24 was not obtained. **Figs. 5b, 6 and 7 were not attempted:** the
text does not say which circuit "two machines" in Fig. 5b is with a
consumption of three units, nor which line capacities the horizontal axis of
Fig. 6 scales. Fig. 5a is reproduced at the six points tested.

9.A.9 **PM-053, limit cycle just above α = 3 (p. 151).** The paper states that
at α = 3 the equilibrium "can be shown to be in fact stable by looking at
higher-order terms" and that for α = 3 + ε with small ε > 0 there "must" be
"a stable limit cycle surrounding the unstable equilibrium point". Neither
was seen. At α = 3 a run started 1.4 × 10⁻³ from the equilibrium stayed
between 1.08 × 10⁻³ and 1.45 × 10⁻³ from it for 3000 time units (about 530
turns), with no decay. At α = 3.02, 3.2 and 4 runs started next to the
equilibrium spiralled outwards until they ran along the edges of the
triangle (smallest share below 10⁻⁵), without settling on a cycle inside.
The paper's own last panel of Fig. 2 (α = 4) shows such an outward spiral.
The eigenvalue statements (strictly stable if and only if α < 3; ESS if and
only if α < 0) are reproduced and tested.

### Engineering findings

9.A.10 A run whose mix approaches the edges of the state space (9.A.9) could not
be integrated in the shares themselves: shares below the absolute tolerance
lost their sign and the solver failed. The replicator system is integrated
in the logarithms of the shares. The differential-equation engine also gained
a way to restart the integration at known jumps of the right-hand side (the
fault of PM-117).

9.A.11 As in 8.26, the pre-run check does not see the graph: a grid on which
no phase-locked state exists is refused when the run starts, not by the
check (the check does report nodes whose lines cannot carry their power).
The interface has no input for initial phases or initial shares, nor a
matrix editor: the payoff matrix is typed as a list of n × n numbers.
## 9.B Percolation package (PM-243, PM-075, PM-077)

9.B.1 **PM-243 Core percolation.** The registry's key parameter "degree
distribution" is the input of the paper's theory, not a parameter of the
process: greedy leaf removal has none, and the model is registered with no
parameters. Read as arXiv:1206.2550v2, not the journal text. The paper's
core of a directed network (leaf removal on the bipartite graph of out- and
in-copies, Eqs. 6-10) is not a mode of the model. The node states the run
shows ("leaf or isolated", "neighbour of a leaf") describe the order of
removal used here; they are not the paper's α- and β-removable categories,
which are defined over all orders (its Fig. 1b has a removable node that is
neither). Eqs. 4 and 5 reproduce on Erdős–Rényi graphs (N = 10^5, 20
realisations, mean degree 3, 4, 6) within four standard errors; close to the
threshold c* = e the realisations scatter widely (standard deviation of the
core fraction about 0.01 at mean degree 3).

9.B.2 **PM-075 Directed percolation.** The registry's source is a review
(Hinrichsen 2000, 153 pages; the registry itself notes "Review source"). It
is the cited source, so it was used; only Secs. 3.1, 3.2 (to the contact
process), and parts of 3.3 and 3.4 were read, as arXiv:cond-mat/0001070v2.
The review defines the model on the diagonal square lattice. The registry
row asks for a static substrate, so the same rule (each arc, or each node,
open with probability p; follow open arcs from the start) runs on any
directed graph, and the lattice is offered as a generator. On graphs with
directed cycles the geometric definition is used (a node is reached once).
That extension is the implementers' reading, not a statement of the review.
The registry gives one parameter p; the review gives critical values, not a
default, so p has no default. In the text extracted from the PDF the row
labels of Table 2 are detached from the numbers; the d = 1 column was
assigned in the order β, ν⊥, ν∥, z, δ, θ and checked against the review's
own relations δ = β/ν∥ and θ = d/z − 2δ (Eq. 120), which the six numbers
satisfy. Reproduced at the critical points of Table 1: survival exponent
0.160 ± 0.009 (bonds) and 0.144 to 0.164 (sites) in trial runs of 4000
realisations against δ = 0.159464; the tests use 8000 realisations and four
standard errors. Not checked: every other model and result of the review.

9.B.3 **PM-077 Invasion percolation.** (a) Access: the publisher's page
(iopscience.iop.org, listed as an open copy) refused automated access with
HTTP 403. The article was read in full from a copy of the published pages
on a university course page
(physics.purdue.edu/flow/MMproject/Wilkinson1983.pdf); a second copy
(typeset.io) has the same text. This is a copy that is not the publisher's
page, for the owner to accept or reject as in D-045. The text layer is OCR;
the curves of Figs. 1-5 cannot be read as numbers. (b) The registry row
describes the bond version ("least-resistant boundary edge", key parameter
"edge resistances"). The paper defines, simulates and reports the site
version (random numbers on sites) and mentions the bond version in one
paragraph. The paper wins: the site version is the model, the bond version
is a variant. (c) The registry's "Randomness: Either" and "edge resistances"
suggest resistances supplied by the user. The paper draws them uniformly at
random; supplied resistances are not implemented. (d) The paper is silent
on two points, settled here and stated in the model's notes: whether sites
of the exit face are themselves invaded when the run continues past
breakthrough (here: yes), and how trapping works in the bond version (here:
the bond variant refuses trapping). (e) The paper's geometry (L × 2L,
periodic sides, measurement over the central L × L) is not built into the
model; the tests build it. The sink has no default because the paper leaves
it to the problem. (f) Reproduced on the square lattice with L = 20, 40, 80:
a = 0.108 ± 0.011 without trapping (paper 0.12, "of order 0.02") and
a′ = 0.185 ± 0.010 with trapping (paper 0.18). Not checked: the honeycomb,
triangular and cubic lattices, the exponents μ and τ, the threshold
estimates of Table 2, S_I → 0.66 and r_max in three dimensions.

9.B.4 **Engineering (percolation package).** Engine E10 now has two further
implementations chosen by the kind of rule (cluster growth:
`engines/e10_growth.py`), next to the removal processes. The pre-run check
now also refuses an undirected network for a model that needs a directed one.
A model with a list-valued parameter that may be empty is not expressible
(`resolve_params` rejects empty lists), which is why the invasion sink is
required rather than optional.
## 9.C Opinion package (PM-048, PM-111, PM-106)

Each entry is also recorded in the notes of the model's spec.

### Registry row disagrees with its source (the source was implemented)

9.C.1 **PM-048 Deffuant–Weisbuch.** The row claims static, higher-order and
adaptive substrates. The source (Deffuant, Neau, Amblard, Weisbuch 2000) has
complete mixing (Sec. 2) and a static network, a square lattice (Sec. 3);
those two are implemented and nothing else. The row's "confidence bound ε" is
the source's threshold d. The source's third model, binary opinion vectors
(Sec. 4), is not implemented. Entry 8.4 listed this model as not attempted;
it is now implemented.

9.C.2 **PM-111 Naming game.** The row claims a static network and "no
parameters beyond topology". In the source (Baronchelli et al. 2006) "each
player can in principle play with all the other players, i.e. there is no
specific underlying topology"; the model runs without a network and its only
input is the number of agents.

9.C.3 **PM-106 Sznajd.** The row claims static networks in general. The source
(Sznajd-Weron and Sznajd 2000) defines the rules on a chain with free ends
only, and they do not extend to a general network without a further choice
(a node next to both members of a disagreeing pair would be told two
different things). Only the chain is implemented; any other network is
refused. The row files the interaction as "Group"; in the source a pair of
neighbours acts on its two outer neighbours.

### Left open by a source (chosen, and said so in the spec)

9.C.4 **PM-048.** No stopping rule (runs last a fixed number of meetings):
here a run ends when no pair that can meet is between 1e-9 and ε apart.
"Peaks" and "wings" of Fig. 4 are not defined by formula. A pair "randomly
selected among connected agents" is read as a uniformly random link.

9.C.5 **PM-111.** How the speaker picks a word is not in the rule list; the
text after Eq. (1) gives probability one over the inventory size, which is
what is implemented.

9.C.6 **PM-106.** "Random updating" (read as: a uniformly random neighbouring
pair per update), what happens at a free end (the missing neighbour is
skipped) and the length of a Monte Carlo step (N updates) are not stated.
The information noise of Sec. 4 is not implemented: the source does not say
when the "random decision" is taken or what it is.

### Errors and inconsistencies inside sources (not followed)

9.C.7 **Deffuant et al. 2000 (PM-048).** The captions of Figs. 1 and 2 say
that one time unit is 1000 sampled pairs, on an axis that runs to 50,000;
the convergence drawn (near 20,000 for N = 2000, d = 0.5) is what the update
equations give if the axis counts single pairs (the spread is then
0.29 exp(-t/2N)), not thousands of pairs. Fig. 1's caption has N = 2000
where the text says N = 1000. In the deposited manuscript the two update
equations carry no numbers although Sec. 2.2 calls them equations 1 and 2.

9.C.8 **Sznajd-Weron and Sznajd 2000 (PM-106).** Sec. 5 says that with rule
(r1) alone "there are only two steady states". The alternating configuration
is also unchanged by (r1) alone, since no pair agrees; it cannot be reached
from any other configuration (exact Markov chain, in the tests), so the
statement holds for every other start.

### Statements of sources that were not reproduced (not asserted in any test)

9.C.9 **Baronchelli et al. 2006 (PM-111).** S(t) ≈ 3t/N² holds here within
8 % up to t = 10 N (N = 1000, 150 runs) and the measured rate is 11 to 18 %
below it for t between 15 N and 20 N, where the inset of Fig. 2c draws the
two together. The convergence time is said to grow as N^1.5 "with slight
deviations"; between N = 250 and 1000 the exponent found is 1.32, and 1.36
between N = 500 and 2000, while the time and the height of the peak give
1.50 and 1.44. Not checked: the Weibull form of the time distributions,
Eqs. (2)-(4) and Figs. 3c-d and 4.

9.C.10 **Not checked.** PM-048: the density equation of Sec. 2.1, Fig. 3 (the
overlap of basins) and Fig. 7; Figs. 5-6 are grey-scale pictures, checked
only as an ordering between the two thresholds. PM-106: the decision-time
distribution (exponent 3/2, Fig. 4), the autocorrelation of Fig. 3 and all
of Sec. 4.

### Observation (ours, not in the source)

9.C.11 **PM-106.** Rules (r1) and (r2) together say the same thing whether the
pair agrees or not: site i−1 takes the opinion of site i+1 and site i+2 that
of site i. The odd and the even sites are therefore two voter models, each
ending unanimous, all B with probability equal to its starting share of B
(exact; verified on the full Markov chain of 6 sites). The two are not
independent. This explains the source's 0.25, 0.25, 0.5 for a random start
and its fit 1.02 c_B^2.12 (close to c_B²).
## 9.D Voter package (PM-105, PM-109, PM-174)

Each entry below is also recorded in the notes of the model's spec.

### 9.D.1 PM-174 Zealot voter: the registry row disagrees with its source

The row says "voter dynamics with nodes that never change opinion" and lists
"number and placement of zealots" as parameters. The source (Mobilia 2003,
read as arXiv:cond-mat/0304670v2) has one zealot, and it is not inflexible:
it takes part in the voter dynamics like every other node and can be talked
into −1, and in addition switches from −1 to +1 at rate γ (Eq. 1). The paper
is clear, so the paper was implemented: parameters are the copy rate, γ and
the list of zealots (default: node 0, the paper's single zealot). A zealot
that never changes is the limit of large γ and comes from later papers.
Chosen here, not in the paper: several zealots are allowed (the paper only
remarks that its method covers several inhomogeneities), and on networks
whose nodes differ in degree the voter dynamics is "copy a random neighbour"
(the paper's verbal definition) rather than "rate β per disagreeing
neighbour" (Eq. 1 as written for the lattice); on a lattice the two are the
same with copy rate 2dβ. The paper's results are for an infinite lattice.
What is checked: the simulation against the exact Markov chain and against
Eq. 3 on a finite ring; Eqs. 9 and 11 against the exact solution of Eq. 3 on
a long ring; the four numbers printed after Eq. 19. The two-dimensional
results (Eqs. 13, 15) and the d ≥ 3 decay exponent were not checked.

### 9.D.2 PM-109 Noisy voter: the source is a review

The row's source is the 83-page review of Starnini et al. (arXiv:2507.11521,
read as v2), not a paper that introduces the model; the row itself says
"Review source". The sections that define and analyse the noisy voter were
read (IV.A.1, IV.B.2 with Fig. 9, V.A.2.d, V.B.1 with Table II), not the
whole review. The review states the model twice with different symbols
(all-to-all rates with copy rate 1 and noise rate ε; network rates with copy
rate 1 − 2Q and noise rate Q). They are the same two-parameter model, which
matches the row's "copy rate, noise rate", so this was not treated as an
ambiguity. One difference that matters in small systems: the all-to-all rates
divide by N, while a node of a complete network has N − 1 neighbours; the
all-to-all rates are recovered exactly with copy rate (N − 1)/N, and the
tests of Fig. 9 do that. Eq. 18 (Fokker-Planck) gives the shape of the exact
stationary distribution away from the two ends to within 1 %, but not its
normalisation when ε N < 1, where most of the weight sits at the ends (at
N = 500, ε = 1/2000 the exact probability of the middle value is 14 % below
Eq. 18's). The alias row "Kirman ant recruitment model" points here; Kirman's
paper was not read.

### 9.D.3 PM-105 q-voter: registry claim, misprints, and Fig. 4

The row claims a multilayer substrate; the source (Castellano, Muñoz,
Pastor-Satorras 2009, the published article) has none. Not implemented.

Misprints in the paper, not followed: Sec. III.B says the
directed-percolation transition appears "at ε1" where ε2 is meant; Sec. IV.B
calls the two-dimensional critical point for q = 4 "ε = ε1 = 1/4", while
Eq. 24 gives ε1 = 3/14 and ε2 = 1/4.

Not reproduced as printed: the exit probability of Fig. 4 and Eq. 28 at
small N. Eq. 28 agrees to four decimals with the exact chain of the paper's
own mean-field probabilities (Eqs. 2-3, which take the share of disagreeing
neighbours as n/N, "a simplification which provides valid results in the
limit of large N"). The model as defined in Sec. II, run on a complete
network where a node has N − 1 neighbours, gives different values: at
N = 100, 0.188 against 0.219 from x = 0.3 and 0.337 against 0.357 from
x = 0.4; at N = 1000, 0.230 against 0.240 from x = 0.4; at N = 10 000, 0.068
against 0.070. The simulation agrees with the exact chain for N − 1
neighbours within statistical error, which is what the tests assert. The gap
closes only slowly because ε = 3/14 is the mean-field critical point, where a
shift of order 1/N in the drift is not negligible against the noise. Whether
the paper's own simulations counted the node among its neighbours is not
stated; the symbols of Fig. 4 lie on the lines of Eq. 28 as far as the plot
can be read. The N^1/2 growth of the consensus time at
ε = 3/14, logarithmic growth below and exponential growth above 1/4 (Fig. 3)
are reproduced from the exact chain. The two-dimensional results (Figs. 5-7,
lattices of 5000 × 5000) were not attempted.

### 9.D.4 PM-045 Voter: still blocked

Nothing was implemented for PM-045; its source is still not retrieved. The
q-voter model at q = 1 and the noisy voter at noise rate 0 are voter
dynamics by their own sources' definitions and run as such, on the
random-sequential and the continuous clock respectively.
Entries are numbered by model so that packages built in parallel do not
collide. The source version and the choices are also stated in each spec.

## 9.E Epidemic package (PM-012, PM-013, PM-122)

### 9.E.12 PM-012 Competitive SIR: the row describes a different model from its source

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

### 9.E.13 PM-013 Cooperative epidemic: the source is a well-mixed rate-equation model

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

### 9.E.122 PM-122 Kinouchi–Copelli excitable network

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

### 9.E.E1 One-step contagion: a third implementation under engine code E1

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
## 9.F Cascade package (PM-079, PM-125, PM-090)

### 9.F.1 PM-079 Fiber bundle: the source is a review, a part of it was implemented

Source read: Pradhan, Hansen, Chakrabarti, Rev. Mod. Phys. 82, 499 (2010), as
arXiv:0808.1375v3 (the authors' preprint of the same article; 59 pages, read
in part: Secs. I, II, III.A.1-2, III.A.6, the opening of III.B, IV.A, V.D.1).
The registry row names no rule and its parameters are "threshold
distribution, load sharing". Implemented: a fixed load per fibre, thresholds
uniform or Weibull, equal sharing (Sec. III.A.1) and local sharing on a
network (Sec. V.D.1). Not implemented: quasi-static loading and burst-size
statistics (III.B), a lower cutoff of the thresholds, sharing that decays
with distance or mixes the two rules (IV.A-B), the variants of Secs. IV.C
and V other than V.D.1. Left open by the review and decided here: all fibres
at or above threshold break together in one step under local sharing (the
review says "break iteratively"); a fibre breaks at stress >= threshold
(Eq. 6; Sec. V.D.1 writes strict inequality). The critical loads for local
sharing on networks shown in the review's Fig. 65 were not attempted: the
networks behind the figure are not specified in the review.

### 9.F.2 PM-125 Crucitti–Latora–Marchiori: points the paper leaves open; critical tolerance not reproduced exactly

Source read: Crucitti, Latora, Marchiori, Phys. Rev. E 69, 045104(R) (2004),
as arXiv:cond-mat/0309141v2 (four pages, read in full).

Registry against source. The row says "Randomness: Deterministic" and
"State type: Continuous". The rule is deterministic, but the paper's figures
average over randomly chosen removed nodes, and the state a user sees per
node is congested or not; the continuous quantity is the efficiency of a
link. "tolerance α" is the paper's C_i = α L_i(0) with α >= 1 (not the
1 + α of Motter and Lai).

Left open by the paper and decided here (all stated in the spec):
whether the load of a node counts the paths that start or end at it (a
parameter; "not counted" is the default); what a link between two congested
nodes gets (the product of the two factors C/L); which value is the "final"
efficiency when the dynamics ends in a cycle (the mean over the cycle; runs
stop at the first exact repetition, usually a cycle of two states). The
first two were settled by the paper's own numbers for the scale-free network
of 2000 nodes and 10000 links: efficiency 0.324 before (paper about 0.33),
0.195 to 0.213 after removal of the highest-load node for tolerances 1.01 to
1.2 (paper about 0.2, "lost the 40%"). With end nodes counted the loss is 24%
at 1.01 and 19% at 1.1; with the smaller factor in place of the product 32%.

Not reproduced exactly: the critical tolerance for load-based removal on
that network, 1.3 ± 0.05 in the paper. On the one network generated here
(Barabási–Albert, 2000 nodes, 9985 links) the collapse occurs at 1.2 and not
at 1.25. Not checked: the critical tolerance 1.1 for random removal beyond
the statement that 1.3 leaves the network unaffected; the random-graph,
Internet and power-grid results. None of these is asserted in a test.

### 9.F.3 PM-090 Gai–Kapadia: the paper's equations disagree at a loss equal to the buffer; Charts 3 and 5 reproduced in part

Source read: Bank of England Working Paper No. 383 (March 2010), the
authors' working-paper version of Proc. R. Soc. A 466, 2401 ("forthcoming in
Proceedings of the Royal Society A" on its title page). The Royal Society
page answered HTTP 403. Not compared with the printed article. Summary and
Secs. 1-6 read in full, the appendix in part.

Inconsistency inside the source. Eq. 1 calls a bank solvent only if assets
exceed liabilities strictly, so a loss equal to the buffer is a default.
Eq. 3 calls a bank vulnerable only if its buffer is strictly smaller than
the loss, and Sec. 3.1 lets banks default "if their capital buffer is
insufficient to cover their loss", so the same bank survives. In the
paper's benchmark (interbank assets 20%, buffer 4%) every bank with five
debtors is exactly in this position when one debtor defaults, and with a 5%
buffer every bank with four. The model has a parameter for the reading;
the default is "survive" (Eq. 3 and Sec. 3.1; also the registry's wording
"exceed its buffer").

Reproduction, 1,000 banks, 1,000 draws per point (40 networks, 25 shocks
each): the extent of contagion in Chart 3 is reproduced under both readings
(within 0.02 for average degree 2 to 6), and the frequency curve for a 3%
buffer in Chart 5, where no bank can lose exactly its buffer, is reproduced
(seven average degrees from 3 to 11, within 0.08). The frequency curves for
4% (Chart 3) and 5% buffers (Chart 5) are reproduced by neither reading:
the paper's values lie between the two, near "survive" at low connectivity
and well above it at high. Average degree 6, 4% buffer: paper 0.37, "survive"
0.19, "default" 0.73 (400 draws). Average degree 4, 5% buffer: paper 0.26,
"survive" 0.13, "default" 0.72. The tests assert only that the paper's values
lie between the two readings. A cause was not established; rounding in the
comparison K = A/j in the authors' program would give such a mixture, but
this is a guess. The upper end of the analytic window, Eq. 18 evaluated for
Poisson degrees, is at average degree 5.76 ("survive") or 7.48 ("default");
the paper's Chart 4 (10,000 banks) ends near 6.9, again between the two.

Not implemented: the liquidity channel with falling asset prices (Sec. 4)
and partial recovery from defaulted debtors (Chart 7).

A generator for directed random graphs (`directed_random`) was added for
this model: the paper's networks are directed with independent links.

## 10. Found while extending the catalogue (batch 7)

Entries are numbered by package, in the order the packages were merged: 10.B
point processes, 10.D walks, 10.F spins, 10.C transport, 10.E agents, 10.A
neural.

## 10.B pointprocess package (PM-097, PM-260, PM-083)

All three models of this package are blocked: none of the three source
papers could be read, so nothing was implemented (no rule, no engine change,
no parameters, no verification test). Access was tried on 2026-12-12.

### Blocked

10.B.1 **PM-097 Nonlinear Hawkes: source not read.** The registry cites
Brémaud & Massoulié, "Stability of nonlinear Hawkes processes", Annals of
Probability 24(3), 1563–1588 (1996), doi:10.1214/aop/1065725193. OpenAlex
(and `source_access.json`) lists one open copy, the publisher's PDF at
projecteuclid.org. A request for it returned HTTP 200 with a page of about
1 kB holding only an automated-access check (Incapsula script) and no
article; the page-reading tool saw an empty page at the same address. Web
searches found no author copy, preprint or repository copy; one search result
mentioned a ResearchGate entry, which was not tried. Only the abstract (from
OpenAlex) was seen. It describes a paper on the existence of a stationary
version and convergence to equilibrium for a general class of point
processes containing "nonlinear mutually exciting point processes"; it gives
no intensity formula, link function, kernel or parameter value, so the model
cannot be built from it. Later papers that restate the model (found by the
searches, e.g. arXiv:1304.7531) are different papers and are not approved
substitutes; they were not used.

10.B.2 **PM-260 Self-correcting point process: source not read.** The
registry cites Isham & Westcott, "A self-correcting point process",
Stochastic Processes and their Applications 8(3), 335–347 (1979),
doi:10.1016/0304-4149(79)90008-5. OpenAlex lists the publisher's page as the
only open copy (status "bronze"). sciencedirect.com answered HTTP 403 to both
a direct request and the page-reading tool. Web searches (including CORE)
found bibliographic records only (RePEc, Scilit) and no full text. OpenAlex
holds no abstract for this work; the only description seen is a search
engine's summary of the RePEc abstract, which is second-hand and was not
used. Later papers that restate the usual exponential form of the model are
not approved substitutes and were not used.

10.B.3 **PM-083 Multitype branching: source not read.** The registry cites
Kesten & Stigum, "A limit theorem for multidimensional Galton–Watson
processes", Annals of Mathematical Statistics 37(5), 1211–1223 (1966),
doi:10.1214/aoms/1177699266. OpenAlex lists one open copy, the publisher's
PDF at projecteuclid.org (status "diamond"); as for 10.B.1 the request
returned only an automated-access check, and the older download address of
the same site gave an empty page. Web searches found no other copy; they
found papers that cite and restate the theorem (e.g. Kurtz, Lyons, Pemantle
& Peres), which are different papers and were not used. OpenAlex holds no
abstract.

### Notes for when the sources are supplied (not verified against the papers)

10.B.4 **PM-097, PM-260: the rows claim a static graph.** Both rows list a
static-graph substrate with confidence "Medium". Whether either paper defines
a process on a network could not be checked. The brief for this batch says to
implement what the source defines and not to invent a network version.

10.B.5 **PM-097, PM-083: the sources are theorems, by title and abstract.**
Both cited papers are, by title (and for PM-097 by abstract), papers proving
a stability or limit theorem. They may fix no parameter values and publish no
numerical result; in that case every default would have to be marked as
chosen by the implementer, and verification would rest on exact small cases
and on the papers' closed-form statements. This is an expectation from the
titles, not a finding.

10.B.6 **Engine fit, for planning only.** Engine E5 (`e5_point.py`) samples
the next event exactly for intensities that are a constant plus one decaying
exponential; a link function applied to the excitation (PM-097) or an
intensity that grows between events (PM-260) does not have that form, so
each would need a further sampling scheme in that engine. Engine E6
(`e6_branching.py`) holds one population count; a multitype process
(PM-083) needs a vector of counts and one offspring law per type. No such
code was written.
## 10.D Walks package (PM-169, PM-166, PM-030)

All three sources were read in full, each as the authors' arXiv preprint of
the paper the registry cites. All three models are implemented on engine E3.

### 10.D.1 PM-169 Communicability: a matrix, not a process; one published figure not reproduced

Source read: Estrada & Hatano, arXiv:0707.0756v1 (the only arXiv version, the
copy listed as open for the DOI). The journal text (Phys. Rev. E 77, 036111)
was not accessible, so differences between the preprint and the journal
version, if any, are not known.

The registry row agrees with the source (state: continuous; time: static;
parameter: inverse temperature β). The source defines a matrix,
G(β) = exp(βA), not a process in time. It is computed as the linear flow
dx/ds = βAx from s = 0 to s = 1 started from one unit on a node p; the end
state is the row G_pq(β). The intermediate states are G_pq(sβ). The engine's
time axis therefore has no counterpart in the source other than its reading
of G_pq as "how many particles end up at the qth node if we put particles at
the pth node".

The source's Eq. [10] carries a spring constant K in the exponent (βKλ_j)
that its Eq. [2] and all later text set to 1. K is not a parameter here.

The source restricts itself to simple graphs; directed and weighted networks
are refused rather than given a meaning the source does not state.

Published values, Zachary karate club, β = 1 (paragraph after the source's
Fig. 3): the average over pairs ⟨G⟩ = 17.52, the average ⟨ΔG⟩ = −0.15 and the
minimum ΔG = −20.69 (between nodes 1 and 34) are reproduced to the printed
digits (17.5202, −0.1466, −20.6856) and asserted. The statement in the same
sentence that "most of the pairs (87%) have −2 ≤ ΔG ≤ 2" is **not
reproduced**: 39.8% of the 561 pairs lie in that interval (38.8% of all
matrix entries, diagonal included); 87% of the pairs is only reached at
about ±6. No test asserts it. The cause was not established; since the
other three numbers agree, a misprinted interval or percentage in the
preprint is possible, but that is a guess.

Not implemented: the community-detection procedure built on the sign of ΔG
(cliques of the signed complete graph) and the degree-communicability
classification of networks. ΔG itself is available as an analytic function.

### 10.D.2 PM-166 Maximal entropy random walk: source read as preprint; a misprint; numerical point

Source read: Burda, Duda, Luck, Waclaw, arXiv:0810.4113v2. The open copy
listed in `source_access.json` (a university repository, published version)
answered HTTP 403 to an automated request.

The registry row agrees with the source. Its "key parameter", the leading
eigenvector of the adjacency matrix, is computed from the network and is not
a parameter of the model; the model has none.

Misprint in the preprint: after Eq. (6), "k_min ≤ λ ≤ k_max, where k_min and
k_max are the maximal and minimal node degrees of the graph, respectively"
has the two names in the wrong order.

The source defines the walk for a connected graph with a symmetric 0/1
adjacency matrix. Directed, weighted and disconnected networks are refused.

Numerical point (ours): the source's own examples have stationary
probabilities down to e^-140 of the largest. A standard eigensolver bounds
the absolute error of the eigenvector and returns such entries without a
correct digit or sign, which would give wrong, even negative, transition
weights. The eigenvector is therefore refined by positive iteration until
two-sided bounds on the eigenvalue agree to 10^-10, and the model refuses to
run if they do not within 200,000 iterations (two wells of nearly equal
length). On ladders of 500 sites with 1%, 10% and 20% of the rungs removed
(the setting of the source's Fig. 2, other random draws) this took under a
second and gave ln(π_min/π_max) of −17, −98 and −157, the same orders as the
figure's −25, −80 and −140.

Not reproduced quantitatively, and not asserted: Fig. 3 (ground-state energy
against ln L, averaged over disorder; the source fits an offset) and the
two-dimensional estimates. The one-dimensional prediction for a single well
(ψ ~ sin(iπ/(w+1)), E0 = 2(1 − cos(π/(w+1)))) is tested as the approximation
the source says it is: the exact E0 lies between the predicted values for
wells of w and w + 2 sites.

The "distribution" variant (the master equation, Eq. 1) does not converge on
a bipartite network, where the walk is periodic; this is a property of the
walk, the same as for the ordinary random walk.

### 10.D.3 PM-030 Lévy random walk: no default exponent; size limit

Source read: Riascos & Mateos, arXiv:1206.2898v2 (the copy listed as open;
its header carries the journal reference Phys. Rev. E 86, 056110).

The registry row agrees with the source ("Consistent" in the row's own
description check).

The source names no preferred value of α; its figures use 0, 1, 2, 3, 5 and
10. The parameter has no default and must be given.

The source's end-of-Sec.-II value τ = (N − 1)²/N at α = 0 is reproduced
exactly and by sampled walkers. Figs. 1-3 (N = 5000, read off logarithmic
axes) are not asserted in any test.

Implementation limit (ours): the walk is run as an ordinary random walk on
the complete graph with weight d_ij^-α per pair, which stores N(N − 1)
weights; networks above 5000 nodes (the size used in the source) are
refused. At 5000 nodes the process used about 0.85 GB.

Analytic bug found and fixed while testing (ours): a first version of the
long-range degree gave the diagonal weight 1 at α = 0; the test of
τ = (N − 1)²/N caught it.

### 10.D.4 Engine: additions to the linear rule

`LinearRule` gained, additively: the operator `A-left` (the adjacency matrix
itself), `growth` (a flow with the opposite sign), `horizon` (a natural end
time for a flow, so that no time limit has to be given), `reweight` (run the
walk or the operator on weights derived from the graph: `leading-eigenvector`
or `distance-power`) and `simple_graph` (refuse directed or weighted
networks). No new engine and no new rule kind: PM-166 and PM-030 are the
existing walker and master-equation modes on derived weights, PM-169 is the
existing flow mode. The web front end was not changed; the service reports
`needs_max_time: false` for PM-169.
## 10.F spins package

Models: PM-181 Random-field Ising avalanches, PM-120 Hopfield network (both
implemented), PM-213 Threshold model with spontaneous adoption (blocked).

### 10.F.1 PM-213 Threshold model with spontaneous adoption: blocked, the cited paper defines a different model

Registry source: https://doi.org/10.1098/rsif.2014.0694, which is Karsai,
Iñiguez, Kaski, Kertész, "Complex contagion process in spreading of online
innovation", J. R. Soc. Interface 11, 20140694 (2014). Read: the published
main text in full (PubMed Central, PMC4223898) and the model equations of
the supplement as they appear in the authors' arXiv version 1405.6879v2
(27 pages, main text plus supplement; Eqs. 15, 19-24 and 29 there).

The row describes "fractional-threshold adoption plus a constant rate of
spontaneous adopters and a share of immune nodes", key parameters
"threshold, spontaneous adoption rate, immune fraction", engine E2. The
paper's model has neither a threshold nor immune nodes. It is a
compartmental model with states susceptible, adopter and removed
(Sec. 2.3 and Appendix A): a susceptible node becomes an adopter with
probability p_a + p_p (1 − p_a) n_i per time step, n_i being the fraction of
its neighbours that are adopters (linear in n_i, not a threshold); an
adopter stops temporarily (back to susceptible, p_s) or for good (removed,
p_r). Thresholds appear in the paper only in the introduction, as what
other models assume. A model in which nodes can leave the adopter state is
also not a monotone activation process, so it would not run on E2.

The mechanism the row describes is that of later papers by the same group:
Ruan, Iñiguez, Karsai, Kertész, "Kinetics of social contagion", Phys. Rev.
Lett. 115, 218702 (2015), and Karsai, Iñiguez, Kikas, Kaski, Kertész, "Local
cascades induced global contagion", Sci. Rep. 6, 27178 (2016). Those are
different papers, so they are substitutes and not approved (neither was
fetched or read). Implementing the cited paper's own model under this row
would put a model without a threshold under the name "Threshold model"; that
was not done either. Nothing was implemented. For the owner: correct the
row's source to the paper that defines the threshold model, or change the
row to the susceptible-adopter-removed model of the cited paper (which would
be an E1 rule with a contact rate proportional to the fraction, not the
number, of adopting neighbours).

### 10.F.2 PM-181 Random-field Ising avalanches: what the source leaves open; registry differences

Source read: arXiv cond-mat/9210018v1 (20 October 1992), the authors'
version of Phys. Rev. Lett. 70, 3347, in full. The file contains the figure
captions but not the figures; no value was read off a figure. Not compared
with the printed letter.

- "Half-width R" of the Gaussian random fields is taken as the standard
  deviation. That reading makes the paper's two mean-field statements agree
  (ρ(0) ≥ 1/(2J) for an infinite avalanche, and the constants 12/π and
  12√2/(π^{3/2} R_c) of the cubic equation for the scaling function; both
  give R_c = (2/π)^{1/2} J). The paper never writes the value of R_c in
  mean-field theory.
- The paper does not say in what order spins flip inside an avalanche, nor
  what happens at a local field of exactly zero. Spins destabilised together
  flip together and a field of exactly zero counts as a change of sign. With
  couplings that are not negative the set of flipped spins does not depend on
  the order; the reported duration (number of rounds) does.
- Eq. 1 allows general couplings J_ij; negative ones are refused, because the
  no-passing rule and the adiabatic limit the paper relies on need
  ferromagnetic couplings.
- Boundary conditions of the cubic lattices are not stated in the paper.
- Registry: "Deterministic" holds only after the random fields are drawn;
  the row's "field sweep" parameter is implemented as a choice (up, loop,
  path through listed turning fields). The turning fields have no value in
  the paper; their default is marked as chosen.
- New rule kind `field-sweep` on engine code E1 (a sixth implementation
  under that code). One step is one avalanche; an ensemble returns per-run
  summaries (number of avalanches, largest avalanche), the avalanches
  themselves are events of a single run.

Not re-measured: R_c = 2.21 J and the exponent 1.7 of the avalanche-size
distribution on 60^3 lattices (both called preliminary or "current
estimate" in the paper). Observed here on 60^3 periodic lattices, four runs
each: the largest avalanche flips 91-96% of the spins at R = 2, 44-76% at
R = 2.3 and 2-4% at R = 2.6. The paper says that at R = 2.3 "extremely large
events become common", which is consistent, and puts R_c below 2.3; a largest
avalanche of half the system at R = 2.3 on this size does not contradict
that (the transition is rounded on a finite lattice) but it was not studied
further and no test asserts anything at R = 2.3.

### 10.F.3 PM-120 Hopfield network: what the source leaves open; statements not reproduced; registry differences

Source read: the published article (Proc. Natl. Acad. Sci. USA 79, 2554-2558),
in full, from the copy in Caltech's repository (authors.library.caltech.edu,
record 7427); pnas.org and PubMed Central refused automated access. The file
is a scan with a text layer; equations were read from the page images.

Left open by the source and chosen here (each also in the spec):
- an input exactly equal to the threshold (Eq. 1 has only > and <): the unit
  keeps its state. With thresholds of +0.5 or −0.5 in place of 0, which send
  such units to 0 or to 1, the share of exactly recalled states for N = 100,
  n = 10 is 0.53 and 0.55 against 0.58-0.60, so the choice matters little;
- "readjusts its state randomly in time but with a mean attempt rate W" is
  read as a Poisson stream per unit; W has no value in the paper (1 here);
- on a network that is not complete, Eq. 2 is applied to linked pairs only
  (the paper defines T_ij = 0 for unconnected units and reports runs with
  only one of T_ij, T_ji present, without numbers that could be checked).

Registry: the row lists "temperature" as a key parameter and randomness
"Either". The paper has no temperature; its only randomness is the order
and timing of the examinations. The row's "weight matrix from stored
patterns" is Eq. 2.

Reproduced (asserted in a test): for N = 100 started at a stored state,
n = 5 "almost always stable" (0.987 here) and for n = 10 "the experimental
number was 0.6" for the probability of no error (0.60 here, 1,500 runs on 60
matrices). The paper's own estimate for that number from Eq. 10, 0.40, is
not matched by the paper's simulation or by this one; Eq. 10 as printed
gives 0.0092 per bit (the paper prints 0.0091).

Not reproduced (asserted in no test):
- N = 100, n = 15: the text says "about half of the nominally remembered
  states evolved to stable states with less than 5 errors"; the bars of
  Fig. 2 for 0 to 4 errors add up to about 0.37. Here 0.28 (0.17 with no
  error; 1,000 runs on 40 matrices). The runs that go wrong end mostly 30 or
  more errors away here (bins 10-19, 20-29, 30-39, 40-49, >49: 0.04, 0.09,
  0.20, 0.20, 0.16), in Fig. 2 mostly 20 to 39 away with nothing above 49.
- N = 30, n = 5, random starts: "Approximately 85% of the trials ended in
  assigned memories, and 10% ended in stable states of no obvious meaning.
  An ambiguous 5% landed in stable states very near assigned memories."
  Here 52% end in a stored state or its inverse, 16% within two units of
  one, 32% elsewhere (2,000 runs on 40 matrices).
- N = 30, n = 5, starts near a memory: "For distance ≤ 5, the nearest state
  was reached more than 90% of the time ... dropping to a level of 0.2 ...
  for a distance of 12." Here the stored state started from is recalled
  exactly in 58%, 42%, 34%, 20% and 8% of runs at distances 0, 3, 5, 8 and
  12. A stored state is stable only 58% of the time at this load, which
  already rules out 90%; the paper's own Eq. 10 gives about 0.45 for that
  stability (0.026 per bit, 30 bits).
  An independent plain-NumPy simulation of Eqs. 1-2 written for this
  comparison (not part of the package) gives the same numbers as the engine
  (0.58, 0.35 and 0.09 at distances 0, 5 and 12). The same simulation with
  ±1 units and threshold 0, which the paper mentions as doubling the storage,
  gives 0.93, 0.76 and 0.15: closer, but not the paper's numbers either. No
  cause was established; the paper does not say how many trials or matrices
  its N = 30 figures rest on.

Not implemented: clipped strengths, strengths limited to 0, ±1, ±2, ±3 (the
forgetting scheme), partial storage (Eq. 11) and the sequence terms (Eq. 13).
The M = 25 "entropic measure" for asymmetric random strengths was not
checked.

New rule kind `threshold-unit` on engine code E1. An earlier version of its
kernel kept every unit's input up to date by adding and subtracting
strengths; with strengths that are not whole numbers the rounding left
inputs like −1e-16 where the exact value is 0, which switched units off that
the rule leaves alone. The exact-chain test on a directed network found it.
The input is now summed afresh at every examination.
## 10.C transport package

Three rows of engine E9 (PM-040, PM-039, PM-282). All three were implemented
from the paper the registry cites; none is blocked. One source was read only
in part (10.C.3), which needs a decision.

### 10.C.1 PM-040 TASEP: the source has no network and no hop-rate parameter

Source read: Derrida, Physics Reports 301, 65-83 (1998), the published
article as deposited by the author on HAL (hal-03282986); a request to the
publisher's page returned HTTP 403 in the build environment. Read in full
(Secs. 1-7).

Registry row against source:

- The row lists a static network as substrate (confidence Medium). The
  source defines the process on a one-dimensional line only: a ring with a
  fixed number of particles (Sec. 2) or an open chain with entry rate α and
  exit rate β (Sec. 3). Implemented without a network (`substrates =
  ("none",)`); no network version was invented.
- The row's key parameters are "hop, entry and exit rates". In the source
  the hop rate is 1 and is the unit of time; it is not a parameter here.
- The row says state type Binary, continuous time, stochastic: agrees.

Left open by the source and decided here (stated in the spec): the source
gives steady-state results and no initial condition. Open chains start
empty; a ring starts with its particles on uniformly drawn sites, which by
Eq. 8 is the steady state. Defaults: N = 61 and β = 0.2 are from Fig. 2;
Fig. 2 varies α, so α = 0.8 is chosen (on the line α + β = 1 of Eq. 34);
the source gives no number for the ring, so P = 30 is chosen.

Checked: profile, current and normalisation (Eqs. 27, 30, 35) against the
Markov chain of chains of 1 to 8 sites, to rounding; simulation against the
Markov chain (4 sites) and against Eq. 27 at N = 61, β = 0.2 on both sides
of α = β (Fig. 2); ring velocity (Eq. 10) and tagged-particle diffusion
constant (Eq. 11). Nothing failed to reproduce.

Not checked: the plotted values of Figs. 1-3 were not read off the figures
(the Fig. 2 test compares with Eq. 27 evaluated for the same N, α, β). Not
implemented: Bethe ansatz (Sec. 4), two species (Sec. 5), shock profiles
(Sec. 6).

Eq. 30 as printed is 0/0 at α = β; its limit is used. Misnumberings in the
source, with no effect on the implementation: Sec. 5 refers to "the same
matrices D, E as those of Section 2" (they are in Sec. 3); Sec. 6 cites
"Eq. (71)" and "the algebra (71)" for the algebra printed as Eq. (70).

### 10.C.2 PM-039 Zero-range process: the source is a review; one hop rate and one hopping rule implemented

Source read: Evans and Hanney, J. Phys. A 38, R195 (2005), in the authors'
arXiv version cond-mat/0501338v2. Read: Secs. 1 to 4.5.1. Not read: the rest
of Sec. 4.5 and Secs. 5-7 (heterogeneous rates, generalisations, summary).

The registry row agrees with the source (hop rate depends on the occupancy
of the departure node; the source's Sec. 2.3 covers arbitrary lattices, so
the claimed static substrate is defined by the source).

The source leaves the hop rate u(n) and the matrix W (where a particle
goes) general. Implemented:

- u(n) = 1 + b/n, the source's explicitly solved case (Eqs. 56-60, with its
  β = 1 as in Eq. 60). Other rates (Eqs. 25, 27, 28) are not implemented.
- A particle goes to a uniformly chosen (out-)neighbour. On an undirected
  network this is the "symmetric hopping" of the source's body-centred cubic
  example (node weights proportional to degree, Eqs. 21-24); on a directed
  ring it is the totally asymmetric model of Sec. 2.1. Other W (partial
  asymmetry p, q; link weights) are not implemented. Link weights of the
  network are ignored.
- Initial condition: every particle on a uniformly drawn node ("an initially
  random distribution of particles", Sec. 4.5).

Defaults b = 5 and ρ = 4 are those of Fig. 4 (L = 1000). On a ring of 1000
nodes the condensate takes far longer to form than a short run: after 2,000
time units the fullest node held 114 of 4,000 particles in one run. The
verification of condensation therefore uses 30 nodes.

Checked: the factorised steady state, single-node distribution and mean hop
rate (Eqs. 2, 4, 10-12, 15-16) against the Markov chain of five small
systems, to rounding; simulation against the Markov chain and against the
recursion on a directed ring, on an irregular network and above and below
the critical density; ρ_c = 1/(b − 2) (Eq. 59) against the series of Eq. 38;
Fig. 4 qualitatively (monotone at ρ = 1/4; at ρ = 4 a second maximum at
(ρ − ρ_c)L carrying probability 1/L). The plotted values of Fig. 4 were not
read off the figure. Nothing failed to reproduce.

Note on the text used: in the text extracted from the PDF the numerator of
Eq. 59 is missing; ρ_c = 1/(b − 2) follows from the two expressions printed
just before it and was confirmed numerically.

### 10.C.3 PM-282 Loss network: only Part 1 of the source was read (decision needed)

Registry source: Kelly, "Loss networks", Ann. Appl. Probab. 1(3), 319-378
(1991). `source_access.json` lists the Project Euclid copy as open; it
answered automated requests with an access-check page and was not obtained.
The author's own page (statslab.cam.ac.uk/~frank/PAPERS/loss.html) offers
the Introduction and the References of the article as PostScript. Read:
that Introduction, eight pages numbered 3-10, which is Part 1 of the article
(Secs. 1.1-1.6), rendered to images. Parts 2-6 were not read.

Why it was implemented and not blocked: Part 1 is the same paper, by the
author, and it defines the model completely (Sec. 1.2: links, circuits,
routes, the matrix A, Poisson arrivals, loss when a link is full, holding
times of mean 1) and states its exact stationary distribution and loss
probability (Eqs. 1.2-1.5) and the Erlang fixed point (Eqs. 1.9-1.11).
Everything implemented and every check comes from those pages. The spec
records `read="sections"` and says so. **Open point for the owner:** accept
Part 1 as sufficient, or supply the full article; if neither, the model
should move to BLOCKED.

What follows from reading Part 1 only:

- Part 1 has no numerical example, so the numbers of circuits and the
  arrival rates have no default.
- Not implemented, because defined in the unread Parts: alternative routing,
  trunk reservation, least-busy alternative, the lattice models of Part 5.
  Statements of Parts 2-4 about the accuracy of the Erlang fixed point are
  not used; the one test of its accuracy asserts only what Sec. 1.3 says
  (the error falls as capacities and traffics grow together), on one
  network.
- Implemented with a 0-1 matrix A (one circuit per link of the route). The
  source also allows several circuits per link and call (A_jr any
  non-negative integer). Holding times are exponential; the source states
  that the stationary distribution is the same for any distribution with
  mean 1, which is not tested.

Registry row against source: agrees (capacities, route arrival rates, a call
dropped if any link of its route is full). The row's status is "Candidate"
and its description is "Not checked".

Chosen here (stated in the spec): the source takes the set of routes as
given. The default is one route for every pair of connected nodes along a
shortest path, which is the source's cable example (Sec. 1.5) on a line and
is unique on any tree; on other networks, among several shortest paths the
one found first by a breadth-first search in node order is used. Routes can
instead be listed. Runs start with no call in progress.

Checked: the product form and Eq. 1.5 against the Markov chain of three
small networks, to rounding; simulation against the Markov chain on a single
link (Erlang's formula), on a line of three links with six routes (per route
and per link) and on a triangle with listed routes. Nothing failed to
reproduce.

### 10.C.4 Engineering findings

- One new rule kind, `TransportRule` (kind `transport`, processes
  `exclusion`, `zero-range`, `loss-network`), run by a second E9 engine
  (`engines/e9_transport.py`) found through `RULE_ENGINES`. The existing
  `QueueRule` engine was not extended: it runs without a network only and
  draws its random numbers in blocks per event, while two of the three new
  processes run on a network.
- The experiment check of the service does not see that PM-282 needs an
  undirected network (the check has no per-rule hook for the direction of
  the network); starting such a run is refused with a clear message
  (HTTP 422). PM-039 accepts directed and undirected networks.
- The web front end was not changed. `circuits`, `arrival_rate` and
  `route_nodes` of PM-282 are lists, typed like the other list parameters.
  The three models have no node states, so the live view shows time series
  only; the per-site, per-node, per-route and per-link averages are in the
  stored result of a single run.
## 10.E Agents package (PM-116, PM-173, PM-176)

All three were implemented from the authors' arXiv versions of the registry's
own papers, read in full. Each entry is also recorded in the notes of the
model's spec.

### Registry row disagrees with its source (the source was implemented)

10.E.1 **PM-176 Kinetic exchange opinion model.** The row claims a static
network. The source (Biswas, Chatterjee, Sen 2012, arXiv:1102.0902v4) defines
the model for unrestricted pairs only ("our model is defined on a fully
connected graph") and leaves "various lattices and networks" to future work.
The model runs without a network; no network version was invented. The row's
"randomly positive or negative influence" and "fraction of negative
interactions p" agree with the source.

10.E.2 **PM-173 CODA.** The row's parameter, "likelihood ratio of observing
agreement", is exp(ν) = α/(1 − α) in the source's symbols; the implemented
parameter is the source's α (default 0.7, Sec. 3). The row says agents
"update a continuous belief by Bayes' rule"; the source does so under the
assumption α = β (after Eq. 2), which is kept. The row's static network
agrees with the source, which uses a square lattice.

10.E.3 **PM-116 Minority game.** The row agrees with the source (no network;
M, S, N). Its domains ("Finance, AI agents") and causal measure are not
statements of this paper.

### Left open by a source (chosen, and said so in the spec)

10.E.4 **PM-116.** Which strategy a player takes when several others share
the highest score (here: one of them at random; the source says only that a
player switches when another strategy has more points than the one in use).
How strategies and the first artificial signal are drawn (uniformly). Over
how many rounds success rates were measured. S for Fig. 1 (5 used).

10.E.5 **PM-173.** The choice of an agent whose log-odds are exactly 0 (here
A). How the two starting intervals are mixed (half each). How a pair is
drawn for the Sznajd interaction and what happens to a neighbour of both
members (a random agent and one of its neighbours; moved once): on the
source's square lattice neither matters. What the "updates" of Figs. 3 and 4
count.

10.E.6 **PM-176.** The continuous distribution of μ is not written out
("continuous (within the bound −1 ≤ μ ≤ +1)", negative with probability p);
read as a size uniform on [0, 1] with a negative sign with probability p.
Whether the two agents of a meeting share one μ (read: yes, "a similar
equation for o_j"). The length of the relaxation and of the averages. A
Monte Carlo step is "the simultaneous update of N agent's opinion values",
read as N/2 meetings; the engine's step is N meetings.

### Errors and inconsistencies inside sources (not followed)

10.E.7 **Biswas, Chatterjee, Sen 2012 (PM-176), Eq. (8).** The square root
is printed as √(9x/4 − 3x²) with x = p_c − p. Rewriting Eq. (7) gives
√(9x/4 + 6x² + 4x³). Eqs. (6) and (7) are consistent with the flux balance
stated before them and reduce to O = √(1 − 4p)/(1 − p); Eq. (8) as printed
is not equal to Eq. (7) (it has the same leading behaviour, O ∼ √x). Checked
in `test_kinetic_exchange_formulas_of_the_source`.

10.E.8 **Martins 2008 (PM-173), Sec. 4 and Fig. 4.** The text says that with
Sznajd interactions "six agents have their opinions updated at once". Fig. 4
shows opinions up to about 1000 steps from the middle "after 300,000 of
updates". With six agents moved per agreeing pair an agent inside a domain
moves 6/2500 steps per pair on the 50 × 50 lattice, 720 steps in 300,000
pairs (largest value found: about 800). The figure's scale would fit eight
agents moved per pair (the pair as well), or a different count of updates;
neither is stated. The rule of the text is implemented.

### Statements of sources that were not reproduced (not asserted in any test)

10.E.9 **Challet and Zhang 1997 (PM-116), Fig. 4: not reproduced, and the
payoff N/x − 2 is not implemented.** The text awards "N/x − 2, i.e. these
many (nearest integer values) points" to each of x winners. For N = 1001 that
is 0 whenever the minority has more than 400 members. The game starts with
attendances near 500 ± 16, so no player and no strategy ever scores, nobody
switches, and the attendance stays near 500; Fig. 4 shows two peaks near 350
and 650 with almost nothing between. Tried in a separate script (not in the
package): rounding to nearest, rounding down (both frozen at 500), rounding
up (peaks near 330 and 670 but about a quarter of the rounds between 450 and
550), and no rounding (most rounds near 500, some near 0 and 1000); with and
without keeping the strategy in use on ties. None gives the figure. The
variant was left out rather than guessed.

10.E.10 **Martins 2008 (PM-173), Fig. 4.** See 10.E.8: the shape of the
histogram is reproduced (the two outer bars of ten hold 53 to 64 % in four
runs here, 57 % in the figure) on an axis scaled to the largest opinion; its absolute scale
is not.

10.E.11 **Not checked.** PM-116: Fig. 2 (players with different memories in
one game; not implemented), the best and worst players of Fig. 5, Figs. 6-8,
and the evolutionary versions of Figs. 9-11 (not implemented: the interval
between replacements and the mutation probabilities are not given). PM-173:
the pictures of Figs. 1 and 3 are checked only through the share of
disagreeing links. PM-176: the exponents β, γ, ν of Fig. 3, the quenched
model of Fig. 4 (not implemented) and the distributions mentioned in passing
(μ = 1 or −1/2; μ = ±μ_0 with μ_0 ≥ 2).

### Reproduced

10.E.12 PM-116: widths of the three traces of Fig. 1; Fig. 3 (27 bars read
from the figure: standard deviation 44.6 against 45.0 to 47.7 in three runs
here, central six bars 51 % against 51 %); the average success rates of
Fig. 5 for S = 2 to 9 within 0.01. PM-173: the numbers printed in Secs. 2-3;
the straight-wall drift of Sec. 3; Fig. 2 (outer bars 52 % in the figure,
51 to 57 % in four runs here; side peaks from boundary agents). PM-176:
Eqs. (4), (7), (11) and f_c = 2/3 at N = 4096 within 0.004 away from the
transition; for continuous μ the Binder cumulant at p = 0.3404 is
0.283 ± 0.007 (N = 128) and 0.284 ± 0.010 (N = 512) against the source's
U* = 0.284 ± 0.004, and the share at ±1 above the transition is 0.227
against "≃ 0.22".

### Engineering findings

10.E.13 The three models are rule functions of the existing agent engine
(`engines/e12_collective.py`); no engine hook was added. The minority game's
series have no value before the first round (the service sends null). The
web interface has no input for an initial vector, so CODA starts from the
source's random beliefs there and explicit log-odds are available from
Python only.
## 10.A neural package

Wilson–Cowan (PM-072), Morris–Lecar (PM-187), Hodgkin–Huxley (PM-069); all
three implemented on engine E4. PM-070 FitzHugh–Nagumo was not attempted
(blocked earlier, see D-048).

### 10.A.1 PM-072, PM-187, PM-069: the registry rows ask for a network, the sources define one unit

All three rows claim the substrate "static" and call the interaction
"pairwise additive"; PM-187 and PM-069 are named "… network" and list
"coupling" and "synaptic weights" among their parameters. None of the three
cited papers defines a network, a coupling between units, or a synapse:

- PM-072: Wilson and Cowan (1972) treat one localised population made of an
  excitatory and an inhibitory group ("we may neglect spatial interactions",
  p. 2); the spatial extension is announced as a later paper. The "coupling
  weights" of the row are the four constants c1…c4 between the two groups.
- PM-187: Morris and Lecar (1981) model one patch of muscle membrane at a
  uniform potential. The row's "two-variable" model is the paper's V,
  N-reduced system (Eq. 9); the paper's main model has three variables
  (Eq. 1). Both are implemented; the reduced one is the default.
- PM-069: Hodgkin and Huxley (1952) model the membrane of one axon. The
  "membrane" action potential (Eq. 26, uniform potential) is implemented; the
  propagated action potential (Eqs. 30–31), which needs the conduction
  velocity found by trial, is not.

The papers win: each model runs without a network (substrate "none") and
refuses one. A network version would need a coupling rule from another
source; none was invented.

### 10.A.2 PM-072, PM-187, PM-069: copies read

The publishers' pages and the PubMed Central PDF files refused automated
access; nothing was done to get round that. Read instead, each the published
article itself (same pagination, not a preprint):

- PM-072: a scan with a text layer on a university course page
  (case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf),
  24 pages, read in full; the equations and Figs. 4–12 were checked on the
  page images.
- PM-187: the 21 page images of the article served by PubMed Central
  (PMC1327511); no text layer, every page read as an image.
- PM-069: a scan with a text layer on a university course page
  (its.caltech.edu/~jkenny/nb250c/papers/Hodgkin-1952e.pdf), 45 pages, read in
  full from the text layer; the equations of pp. 518–519 and Tables 3 and 4
  were read from the page images. Tables 2 and 5 and the figures were not
  read as images.

### 10.A.3 PM-072 Wilson–Cowan: period of the limit cycle and the range of P in Figs. 11 and 12 not reproduced

With the values of the caption of Fig. 11 (c1 = 16, c2 = 12, c3 = 15, c4 = 3,
a_e = 1.3, θ_e = 4, a_i = 2, θ_i = 3.7, r_e = r_i = 1, P = 1.25, τ = 8 msec)
the engine and an independent integration give a limit cycle with E between
0.10 and 0.27 and a mean of 0.160, as in Figs. 11b and 12a, but with a period
of 39.97 msec (25.0 Hz). The time axis of Fig. 11b and Fig. 12b show about
50 msec (about 20 Hz at P = 1.25; computed 37.6 Hz at P = 1.5 against about
31 in the figure). The period is proportional to τ, so τ = 10 msec would give
20.0 and 30.1 Hz; the caption's τ = 8 is kept as the default, and the period
is not asserted against the figure.

The cycle exists in the computation for P between about 1.09 and 1.879 (the
steady state is stable above 1.879; at P = 2.0 the activity rings down
slowly). Fig. 12 draws its curves from about 1.07 to about 2.1. The upper end
is not reproduced and not asserted; the tests assert a cycle at P = 1.1,
1.25, 1.5, 1.75 and none at 1.0, 1.06 and 2.25.

Condition (20) of the paper is not met by the parameters of Fig. 11
(20.8 < 24) although their single steady state is unstable. This is not a
contradiction: the paper states the condition as sufficient.

Reproduced and asserted: the three steady states of Fig. 4, the five of
Fig. 8, the hysteresis of Figs. 5 and 6, the single unstable steady state and
the amplitude and mean of the cycle of Figs. 11 and 12a.

### 10.A.4 PM-187 Morris–Lecar: misprints in the source (not followed)

- Caption of Fig. 9: "V2 = −15". With a negative V2 the calcium channels would
  close on depolarisation, and no oscillation exists at any current of the
  figure. With V2 = +15, as in the captions of Figs. 3, 6 and 11, the figure
  is reproduced (settles at I = 100 and 200, oscillates at 300 and 400,
  settles at the largest current). The default is +15.
- Eq. 1 prints the leak current as g_L(V_L); Eqs. 3 and 9 give g_L(V − V_L),
  which is used.
- Eq. 11 (bounds of the voltage) prints V_K where V_L belongs in the leak
  term of the numerator; the bound is computed from Eq. 9 directly.

### 10.A.5 PM-187 Morris–Lecar: Figs. 6, 11 and 12a reproduced only in part

- Fig. 6 (full system) gives every parameter except the current. With I = 50
  both curves are reproduced: the maxima of the sustained curve within 2 msec
  of positions measured on the scan, those of the damped curve within 3 msec
  and 2 mV of values read by eye. But the caption gives g_Ca = 4, g_K = 8 to
  the sustained curve and 6, 12 to the damped one; engine and independent
  integration give the opposite. I = 50 is our inference, not the source's.
- Fig. 11 (caption: I = 50): the computed cycle has the figure's shape and
  nearly its range (−36 to +27 mV against −39 to +25) but a period of 59 msec;
  the figure shows about 145 msec, which I = 35 gives. Not asserted.
- Fig. 12a puts the point g_Ca = 4, g_K = 8 in the region marked "damped
  oscillation", while Fig. 9 of the same paper shows a sustained oscillation
  there at I = 300; computed, the singular point is unstable there by a small
  margin (real part of the eigenvalues +0.004 per msec). The boundary of
  Fig. 12a was not reproduced and is not asserted; Fig. 12b (bistability) is.
- With the default parameters (Fig. 9) and the caption's λ_M = 0.1 the full
  three-variable system does not oscillate; the oscillation of Fig. 9 belongs
  to the reduced system, as the caption says. The full system approaches the
  reduced one as λ_M grows (asserted).

Not implemented: the nonlinear calcium current and calcium accumulation of
Eqs. 6–8.

### 10.A.6 PM-069 Hodgkin–Huxley: Table 3's leak potential and four entries of Table 4

- Table 3 prints V_l = −10.613 mV, "exact value chosen to make the total
  ionic current zero at the resting potential". With the printed rate
  expressions and constants the value that does so is −10.599 mV; with
  −10.613 the membrane rests 0.004 µA/cm² out of balance and settles 0.004 mV
  from zero. The printed value is the default;
  `analytic.hodgkin_huxley_leak_potential` gives the other.
- Table 4, membrane action potentials: of 35 printed entries, 31 are
  reproduced to within one unit of their last printed digit (asserted). Not
  reproduced to that accuracy and not asserted: at 18.5 °C the spike height
  (printed 96.8 mV, computed 96.92), the duration of the positive phase (5.09
  msec, computed 5.10) and the interval from peak potential to peak
  conductance (+0.012 msec, computed +0.004); at 6.3 °C, 15 mV, the duration
  of the positive phase (14.15 msec, computed 14.22). The authors integrated
  by hand (p. 523).
- The row of Table 4 for the propagated action potential is not covered.
- p. 526 gives the factor between 6.3 and 18.5 °C as 3.84; 3^1.22 is 3.82.

### 10.A.7 PM-072, PM-187, PM-069: engineering

Engine E4 records 201 rows per run. A spike about a millisecond wide and the
period of an oscillation cannot be read from them, so `OdeSystem` gained an
optional `track` function, which is handed the solver's own solution at eight
points inside every step it takes. The three systems use it for the height,
time and steepest rise of a spike, the largest conductance, and the size,
period and mean of the last cycle. Maxima found this way agree with a finely
sampled independent integration to 1e-5 of their size. Systems without a
`track` function run as before.

All three models are deterministic: an ensemble repeats one run. Initial
values can be given; otherwise the run starts where the source's figures
start (rest for PM-072; the given potential with channels at their steady
state for PM-187; the resting state displaced by a shock for PM-069).

## 11. Found while extending the catalogue (batch 8)

Entries are numbered by package: 11.A finance, 11.B traffic, 11.C differential equations, 11.D social, 11.E exchange, 11.F structure. The sections appear in the order the packages were merged.

## 11.C ode2 package

Models: PM-217 Active rotators (blocked), PM-256 Bouchaud–Mézard wealth
model (implemented), PM-026 Gompertz (implemented).

### 11.C.1 PM-217 Active rotators: blocked, the source could not be read

The registry's source is Shinomoto and Kuramoto, Progress of Theoretical
Physics 75(5), 1105 (1986), doi 10.1143/ptp.75.1105. The only open copy
OpenAlex lists is the publisher's PDF at academic.oup.com, which answered
with an automated-access check (HTTP 403) and no article. The repository
record OpenAlex also lists (CiteSeerX) gave no response. No other route was
tried: requests that imitate a browser or go through a web archive were not
permitted in the build environment. Not even the abstract was obtained, so
nothing is known here about the equation beyond the registry row. No
substitute is approved. Nothing was implemented.

For the owner: supply the paper, or approve a substitute. The row lists a
noise strength, so the model is a stochastic differential equation; the
fixed-step integrator added for PM-256 (11.C.4) would serve it.

### 11.C.2 PM-026 Gompertz: the row describes growth, the source a law of mortality; misprints

- **Registry and source disagree; the source is clear and was implemented.**
  The row says "asymmetric saturating growth" with parameters a, b, c, in the
  family of aggregate adoption curves. The 1825 paper defines the number
  living at age x, L_x = d·g^(q^x), from a death rate per person a·q^x that
  grows geometrically with age (Art. 5); its constants are d, g and q and its
  curve falls. The growth curve y = a·exp(−b·exp(−c t)) of the row is the same
  function with q < 1 (a = d, b = −ln g, c = −ln q); the model accepts that
  (a negative `log_q`), but the source does not discuss it and gives no
  constants for it. Parameters are the three common logarithms the paper
  prints for each table, λ(d), λ²(g) and λ(q), because the published values
  can only be reproduced from them at their printed precision.
- **Copy read.** The scan of the published paper at the university library of
  Frankfurt (listed in `source_access.json`). Its text layer is OCR and
  garbles the formulas; pp. 518, 521, 525, 528 and 529 were read as page
  images. Chapter I (pp. 513–529) was read; Chapter II (pp. 530–583, the
  valuation of annuities) was not.
- **Reproduced.** The table of Art. 12 (p. 529), column 2, 183 values in four
  columns, from the printed constants: Deparcieux within 1.4 persons (40 of
  41 within 1), Sweden within 1 except at age 50, Carlisle within 1.1,
  Northampton within 4.7 (0.22 %; 34 of 46 within 1). Gompertz computed by
  hand with logarithm tables.
- **Misprints and inconsistencies in the source (not followed).**
  (a) Sweden, age 50: the table prints 3660 with error 0; the formula gives
  3665.9 and Art. 9 gives the Swedish table's own value as λ(L₅₀) = 3,564192,
  i.e. 3666. Read as a misprint of 3666.
  (b) Carlisle: the printed column follows the constants of the first method
  of Art. 10 (λ(d) = 3,88631, λ²(g) = 2̄,75526, λ(q) = ,0126), not the
  constants printed at the foot of the column, which are those of the second
  method and give values up to 44 lower or higher.
  (c) Art. 10 (p. 525): the displayed formula has 2̄,88126 where the
  derivation two lines above gives 2̄,75526; the difference is exactly
  a·λ(q) = ,126, which was not subtracted. The table follows 2̄,75526.
  (d) Art. 7 (p. 521) prints λ(g) = −,130949 = 1̄,8695; the second number is
  −0.1305 and λ²(g) = 1̄,11556 gives −0.130485. Probably ,130494 with two
  digits exchanged.
  (e) Art. 7 prints λ(d) = 3,9264; the table of Art. 12 prints 3,9265 for the
  same constant. The table's value is the default.
  These readings rest on page images of a scan; (a) and (b) are asserted in
  the verification test as facts about the printed numbers.
- **Chosen.** The Northampton constants as defaults, among the four tables
  fitted. The equivalent constants for the "Equitable" experience (p. 528)
  and for the Carlisle table from 60 to 100 are not covered by a test.

### 11.C.3 PM-256 Bouchaud–Mézard: what was implemented, what the source leaves open, Fig. 3

- **Version read.** arXiv:cond-mat/0002374v1 in full (11 pages), the authors'
  preprint of the Physica A article the registry cites. The journal text was
  not seen.
- **Implemented:** Eq. (2) with symmetric J_ij on a static undirected
  network: J/c per link with c the mean degree (p. 7, the default), J/N
  (Eq. 3, meant for all pairs linked) or J times the link weight. **Not
  implemented:** taxes (Eqs. 11–13), the discrete-time variants (Eqs. 8 and
  16, the latter with partners redrawn at every step), asymmetric J_ij
  (Eq. 18), lattices in d dimensions as a separate case.
- **Left open by the source and chosen:** the initial wealths (equal, 1 each);
  the mean return m (0; the source gives no number); the integration scheme
  and step (the source says only "our numerical discretization of Eq. (2)").
  Defaults J = 0.01 per year and σ = 10 % per √year are the source's (p. 6).
- **Registry.** The row's "return variance" is 2σ² in the source's notation.
  The row's substrate (static) and engine (E4) fit; the row does not say the
  equation is stochastic in the Stratonovich sense, which decides the growth
  rate of the average wealth (m + σ², not m).
- **Fig. 3 not reproduced as numbers.** The figure gives tail exponents μ on
  a random graph with c = 4 (read off the plot: about 0.5, 0.6, 0.7, 0.9 at
  J/σ² = 0.01, 0.04, 0.1, 0.25) and the text says ⟨Y2⟩ agrees with 1 − μ.
  Measured here with N = 4000, σ = 1, step 0.02, Y2 averaged over the second
  half of runs to t = 600, six seeds: 0.379 ± 0.010, 0.255 ± 0.005,
  0.153 ± 0.004, 0.062 ± 0.002 at those four ratios, against 1 − μ of about
  0.5, 0.4, 0.3, 0.1 from the plot. The trend and the place where Y2
  vanishes (near 0.3) agree; the values are lower by 0.04 to 0.15. The
  source does not give its N, run length or how μ was fitted, and no
  tail-exponent fit was attempted here. Only the qualitative statement
  (condensation at small J/σ², none at large) is asserted in a test.
- Eqs. (14)–(15) (relaxation of correlations) are used only for the hint
  text; they are not tested.

### 11.C.4 Engineering: a stochastic integrator for E4

`OdeSystem` gained one optional field, `noise`: the amplitude b_i(t, y) of an
independent white noise on each component. A system that sets it is
integrated by the stochastic Heun scheme (`engines/sde.py`) with a fixed step
taken from the model's parameters, instead of DOP853; the scheme converges to
the Stratonovich solution. Verified against geometric Brownian motion, whose
solution is known exactly: on the same Brownian paths the mean absolute error
halves with the step (first order), and the Ito solution is excluded. Systems
without `noise` run as before. Limits: one noise per component (no shared or
correlated noises), no adaptive step, jumps (`breaks`) and `track` are not
used on this path. A run of PM-256 refuses a step longer than 0.5 divided by
the fastest rate of the model. Wealth is not rescaled during a run, so the
average, which grows as exp((m + σ²)t), overflows in very long runs.
## 11.F structure package

Models: PM-193 Cont–Bouchaud herding, PM-277 Limited path percolation,
PM-162 Food-web co-extinction (engine E10; all three implemented).

### 11.F.1 PM-193 Cont–Bouchaud herding: no input network; an inconsistency in the source; one reading

Source read: Cont and Bouchaud, "Herd behavior and aggregate fluctuations in
financial markets", as the authors' arXiv version cond-mat/9712318v2 (the
registry cites the journal, Macroeconomic Dynamics 4, 170 (2000)); all of
it, appendices included.

- **Registry against source.** The row claims a static network and lists
  "link probability, activity rate" as parameters. In the source the network
  is not an input: it is a random graph, drawn by the model, in which every
  pair of traders is linked with probability c / N. The model is implemented
  that way, without an input network. A version on a given network (for
  example a lattice) is in later papers by other authors and was not built.
- **Inconsistency inside the source (not followed).** Eq. (15) gives the
  excess kurtosis as (2c + 1) / (N_order (1 − c/2) A(c) (1 − c)³), with A(c)
  the normalisation of the cluster-size distribution defined in Appendix 2,
  p(s) = A(c) p₁(s) / s. That definition gives A(c) = 1 / (1 − c/2) (the
  number of clusters per trader is 1 − c/2, Appendix 3), so Eq. (15) is
  (2c + 1) / (N_order (1 − c)³). The text says instead that "A(1) is close to
  1/2" and that the kurtosis is "of order 10" for c = 0.9 and N_order = 1000;
  with A = 2 the formula gives 2.8. Checked two ways: 40 000 simulated
  periods at c = 0.5 give 0.83 ± 0.06 against 0.80; cluster sizes of 40
  random graphs with a million traders at c = 0.9 give 2.98 with a standard
  error of about 12 % against 2.80 (a value of 10 is excluded). The displayed
  formula before Eq. (15) also prints μ₂(X) where μ₂(X)² is meant.
- **Finite size.** The formulas are for infinitely many traders. At c = 0.9
  the fourth moment is carried by clusters of several hundred traders; with
  10 000 traders (the default) the same quantity is 1.81, with 100 000 it is
  2.29. The spec and the explanation say so.
- **Reading made here.** The source defines one period and does not say
  whether groups persist between periods. A run of several periods draws a
  new random graph each period. An ensemble of one-period runs does not
  depend on this reading.
- **Defaults.** c = 0.9 and N_order = 1000 are the source's example; the
  number of traders (10 000) and the market depth (1) are chosen, the source
  gives no numbers.

### 11.F.2 PM-277 Limited path percolation: wording settled from the paper; exponents for a > 1 not reproduced

Source read: López, Parshani, Cohen, Carmi, Havlin, "Limited path
percolation in complex networks", as arXiv cond-mat/0702691v1 (the only
arXiv version; the registry cites Phys. Rev. Lett. 99, 188701), all of it.

- **Wording.** The paragraph that introduces the model removes "nodes" and
  asks for a path "shorter than" a·l; the abstract, the derivation, the
  summary and note [18] remove links and ask for l′ ≤ a·l. Links and "at
  most" are implemented (the figure with a = 1.0 is empty otherwise).
- **Left open, chosen here.** Origins are drawn without repetition; an
  origin counts itself; among equally large clusters the one with the
  lowest-numbered node is taken.
- **Reproduced.** The threshold formula and the printed example (mean degree
  3, a = 1.5: q = 0.31, against 0.67 without limit). The exponent of Eq. (1)
  for a = 1 on Erdős–Rényi networks of mean degree 3, N = 1600 to 102 400:
  0.683 ± 0.007 measured against 0.675 at p = 0.7 (the case of Fig. 2(a)),
  0.386 ± 0.011 against 0.369 at p = 0.5. The two phases for a = 1.5: at
  p = 0.85 the share reached stays near 0.82 to 0.86 over a 64-fold change of
  size, at p = 0.55 it falls from 0.18 to 0.065.
- **Not reproduced (no test asserts it).** For a > 1 below the transition the
  measured exponents over the same sizes are larger than Eq. (1): at p = 0.7,
  a = 1.1: 0.84 against 0.743; a = 1.2: 0.87 against 0.810; a = 1.4: 0.97
  against 0.945; at p = 0.55, a = 1.5: 0.746 ± 0.014 against 0.684. The local
  slope is not constant (0.65 to 0.93 for a = 1.1). A likely cause, not
  proved: path lengths are whole numbers of about 7 to 10 at these sizes, so
  a = 1.1 allows no longer path at all until the original one has 10 steps,
  and the curve moves from the a = 1.0 line towards a higher one as N grows.
  The paper's Fig. 2(a) shows these cases up to N = 204 800 and calls the
  agreement good; its points could not be read as numbers from the preprint.
  In the linear phase (p = 0.7, a = 1.7) the fitted exponent is 1.02 because
  the share reached still rises slowly with N.
- **Not implemented.** Targeted removal of the best-connected nodes (Eq. 8
  and the "SF targeted" columns of Table I). Scale-free networks can be
  supplied by the caller, but none of the paper's scale-free results was
  checked.
- **Registry.** No disagreement.

### 11.F.3 PM-162 Food-web co-extinction: copy read; the paper's webs are not in it; points left open

Source read: Dunne, Williams, Martinez, Ecology Letters 5, 558 (2002), the
published article, all of it, from a copy on a university course page
(theodatasci.github.io). The open copy `source_access.json` lists (Zenodo)
is restricted, and the publisher's page was not fetched. For the owner: accept this copy
or supply the article.

- **Not reproducible here.** The 16 food webs are not printed in the paper
  and are not in this repository, so Fig. 1, Fig. 2 and Table 2 were not
  recomputed. The model is checked against the two examples the Results
  describe in words (a Grassland cascade of three secondary extinctions; the
  Scotch Broom collapse with robustness 1/S), against a separate
  set-based implementation of the procedure, against an exact enumeration of
  random removal on a six-species web, and against the stated bounds. The
  fits of the Fig. 2 caption are stored as printed, as a description of the
  paper's webs only.
- **Left open, chosen here.** Which of several species with equally many
  links is removed (one at random). Whether a cannibal link counts as a link
  (this library stores no link from a node to itself, so it does not; the
  paper's rule for a cannibal's extinction, "all prey except itself", is
  what results). Robustness when basal species are protected and the loss
  level is never reached (reported as undefined).
- **Kept as in the paper.** Two species that eat only each other keep each
  other alive.
- **Registry against source.** The row lists an "extinction threshold" as a
  key parameter. The paper has none: a species goes extinct when all its
  prey is gone. The 50 % in the paper is the loss level at which robustness
  is read off; that is the parameter here. The row calls the model
  deterministic; random removal and ties are random.
- **Direction of arrows.** An arrow points from a species to a species that
  eats it. A file that lists "predator prey" pairs must be reversed.

### 11.F.4 Engineering

- Limited path percolation is a sixth process of the existing structural
  rule (it reuses the bond-percolation step and adds a breadth-first
  distance kernel). The other two are new rule kinds with small stepped
  engines found through `RULE_ENGINES`: `co-extinction`
  (`engines/e10_extinction.py`, directed networks only) and `cluster-demand`
  (`engines/e10_clusters.py`, no network; it samples the random graph
  directly, without storing all pairs, so a million traders are possible).
- The three specs are in `models/catalogue_structure.py`, their explanation
  texts in `explain_structure.py`; `catalogue.py` and `explain.py` only
  import them.
- Web interface: no change was needed for the models to run. The order of
  removal of PM-162 is a choice parameter, which the form already supports.
  The interface cannot yet turn an undirected generated network into a food
  web; the "Directed random graph" generator or an uploaded directed edge
  list is needed.
## 11.A finance package

Batch 8: PM-091 Elliott–Golub–Jackson, PM-135 Fire-sale clearing and PM-137
Vulnerable banks. All three are implemented; none is blocked.

### 11.A.1 PM-091 Elliott–Golub–Jackson: the failure cost printed for the simulations does not reproduce Fig. 2

Source read: the published article (Am. Econ. Rev. 104(10), 3115–3153), as
the publisher's PDF in the Caltech repository, and its online appendix.

Sec. III.B describes the simulations behind Figs. 2 and 4: asset values 1,
thresholds θ times the value before the shock, one asset set to 0, and "in
case an organization fails, it loses its full value, so that β_i = v̲_i".
Applied to every organisation, including the one whose asset was set to 0,
that rule does **not reproduce** Fig. 2. For n = 100, c = 0.5, θ = 0.93 it
gives about 86% failing at expected degree 3, 94% at 4.33, 78% at 6.33, 53%
at 8.33 and 27% at 10.33 (300 networks each), where panel A shows a peak of
about 72% near degree 2.7–3, about 45% at 4.3, about 12% at 6.3 and about 0
from 10 on. The literal rule at θ = 0.93 resembles the figure's θ = 0.96
curve.

The figure is reproduced when the organisation whose asset is already
worthless loses nothing more. Two rules do that and cannot be told apart from
the figure: β_i = p_i, the rule of Sec. III.A ("a failing organization has
its proprietary asset completely devalued"; with it the starting organisation
has nothing left to lose), which gave 6.9, 44, 66, 72, 48, 15, 2.7 and 1.0%
at degrees 1, 1.67, 2.33, 3, 4.33, 6.33, 8.33 and 10.33; and β_i = v̲_i with
no cost for the starting organisation (41, 68, 65, 47, 10, 3, 1% from degree
1.67 on, 150 networks). The curves for θ = 0.87, 0.90 and 0.96 of panel B
agree with the first rule in the same way (peaks of about 13, 39 and 95%).

Decision: the default failure cost is β_i = p_i (parameter
`failure_cost_rule = share-of-asset`, `failure_cost = 1`), a rule the paper
states and that reproduces its figure. The rule printed in Sec. III.B is
available as `share-of-threshold`. The curve of Fig. 2A is asserted with the
default (three degrees, bounds stated in the test). Values of the figure were
read from the plot by eye.

### 11.A.2 PM-091: Sec. V (European debt) reproduced only in part

- The dependency matrix A printed in Sec. V is reproduced from the printed
  claims matrix (one third of each country's debt held abroad) in 33 of 36
  entries; three entries (Germany–Germany 0.71 against the printed 0.72,
  Germany–Greece 0.13 against 0.12, Italy–Italy 0.69 against 0.70) differ by
  one unit in the last place. The printed Greek column adds up to 0.99, so
  the printed matrix is not exact to the last digit. Asserted with a bound of
  0.011 and a count of 33 matching entries.
- The printed values v = A p are **not reproduced** from the printed A and p:
  for 2011 the paper prints (12.7, 14.9, 0.8, 9.4, 0.9, 5.4); the printed A
  times the printed GDPs gives 0.87 for Greece (0.67 × 1.3) and the exact A
  gives (12.7, 14.8, 0.93, 9.3, 0.98, 5.6). Not asserted.
- Table 1 (who fails in which wave for θ = 0.9, 0.93, 0.935, 0.94) is **not
  reproduced** exactly. With the exact A, thresholds θ × A p₂₀₀₈ and costs of
  half the threshold (online appendix Sec. 10): θ = 0.9 gives Greece alone, as
  printed; θ = 0.93 gives Greece and Portugal (printed: Greece alone);
  θ = 0.935 gives Greece and Portugal, then Spain, then France, then Germany
  and Italy (printed: the same order with Portugal in a wave of its own);
  θ = 0.94 gives Greece and Portugal, then Spain, then France, Germany and
  Italy (printed: Portugal and Spain second, France and Germany third, Italy
  fourth). Portugal's 2011 value is 0.92 of its 2008 value with the printed
  GDPs (to one decimal), so its failure at θ = 0.93 turns on the rounding of
  the inputs; using the paper's rounded values instead moves the waves again.
  The paper treats Greece as failed from the start. No test asserts Table 1.

### 11.A.3 PM-091: registry and scope

The registry row agrees with the source (continuous values, static,
deterministic; cross-holdings, thresholds, failure costs). Implemented with
one asset per organisation (D = I), which is what all the paper's simulations
and Sec. V use; several assets per organisation (general D) are not
implemented. The best-case equilibrium is computed; the worst-case one
(footnote 38) is not. Sec. IV (core–periphery, segregation, power-law
networks, a common asset) was not read closely and its figures were not
attempted. The paper does not discuss rounding; an organisation fails when
its value is below its threshold by more than 1e-12 of the threshold.

### 11.A.4 PM-135 Fire-sale clearing: working paper read; Sec. 2 implemented, the simulations of Sec. 3 not

Source read: Bank of England Working Paper 264 (2005), the copy listed as
open for the DOI. The journal article (JEEA 3(2-3), 556–566) was not
accessible; it is eleven pages against the working paper's thirty, so the
two texts differ in length at least. Not marked as a substitute (same title,
authors and year; D-038); the owner may want to decide otherwise.

Implemented: the framework of Sec. 2 (clearing payments at a given price,
the capital requirement of Eq. 4, the smallest sale, the price of Eq. 5 and
the step adjustment of Sec. 2.3). Not implemented: the simulation algorithm
of Sec. 3, which is described in words only. It adds deposits, starts from
the "sudden death" of one bank with a given loss, hands a liquidated bank's
interbank claims over to its creditors, liquidates a bank whose equity falls
below r* times its interbank liabilities, and puts a floor on the price;
the text does not fix these steps well enough to code them without guessing.
Charts 2–6 are therefore **not reproduced and not attempted**. The only
statement of Sec. 4 that is checked is that α = 0 is the Eisenberg–Noe case.

So PM-135 has no check against a published number: its tests are exact small
cases worked by hand, scalar equations solved independently, the definition
of the equilibrium, and an independent plain iteration.

Other points:

- Deposits need no parameter in the Sec. 2 framework: they are obligations
  to a node that owes and holds nothing, paid pro rata with interbank
  claims (the paper: "the defaulting bank pays all claimants in proportion").
- The source gives no numerical price impact: its simulations choose α so
  that the price halves when every unit is sold, which depends on the
  holdings. `price_impact` has no default. No default for the holdings
  either; the balance sheet of Sec. 3.2 includes deposits.
- The printed formula for s_i is typeset ambiguously in the PDF text layer;
  it was re-derived from Eq. (4): s = (x − (1 − r*)(receipts + p e) − c) /
  (r* p), which the tests check against Eq. (4) itself.
- Not from the source: the stopping rule of the price iteration (relative
  step below 1e-12) and treating a sale below 1e-12 of a holding as none.
- The registry row agrees with the source.

### 11.A.5 PM-137 Vulnerable banks: 2011 draft read; linear model only; no published number checked

Source read: the draft of November 2011 (IDEI working paper 700), the copy
listed as open for the DOI. The journal article appeared in 2015 and was not
accessible; differences are not known. Not marked as a substitute (D-038).

- The registry lists static and multilayer substrates. The source has no
  network between banks: it has banks, assets and a matrix of holdings.
  Implemented on a static directed network with two kinds of node (bank →
  asset, weight = amount held). No multilayer version was invented.
- Implemented: the linear model, Eqs. (1), (2), (4), (5), (6). Not
  implemented: Eq. (3), which caps a bank's sales at what it holds (used in
  the paper's European application; it is not linear, and the registry files
  the model under the linear engine), and the liquidation rule of Sec. 4.5.
- The paper studies the first round only; the default run is one iteration.
  Further rounds repeat the same matrix and can grow without bound.
- Leverage and price impact have no defaults: the paper takes leverage from
  bank data and uses L = 10⁻¹³ per euro in Europe, which only has a meaning
  with holdings in euros.
- The paper's numerical results (Tables 1–8, AV of 285% for a GIIPS
  write-down) rest on the EBA stress-test data, which are not in the paper;
  they were **not attempted**. Checks are the paper's closed forms for two
  banks and the merger (Sec. 3.3), its worked sentence on leverage targeting,
  its own expansions Eqs. (8), (11), (14), (17), and dense-matrix formulas.
- Eq. (6) is printed as R_t = (M L M′ B A_{t−1}) × S with S "the vector of
  shocks to assets"; Eq. (7) and all later formulas apply the matrix to M S,
  the banks' returns. The implementation follows Eq. (7).
- Sec. 3.3.1 prints the two-bank results as "plugging into equation (6)" and
  Eq. (18) with the labels "Same" and "Segregated" for what the text calls
  identical and unrelated banks; Sec. 3.3.2 prints the leverage-weighted
  forms. All were reproduced as formulas for 1′A R₂ (AV times equity).
- The engine reports node values and their sum, minimum, maximum and
  spread; AV, systemicness and vulnerability are returned by
  `unde.analytic.fire_sale_measures`, not by the run. Showing them in the
  web interface would need a front-end change.

### 11.A.6 Engine changes (finance package)

- `ClearingRule` gained two processes, `cross-holdings` and `fire-sale`,
  with their parameter-name fields. The pass of the default algorithm was
  moved out of the engine class into the function `default_round`, used by
  the payment models and by the fire-sale model's clearing at each price; the
  existing E11 tests pass unchanged.
- `LinearRule` gained the operator `holdings` (a two-sided network, with
  per-node `leverage` and `impact` parameters and a start transformation) and
  `default_steps`, the number of iterations of a run that gives no step
  limit. The runner reads `default_steps` in one place; the service's check
  no longer refuses a holdings network for having nodes without outgoing
  links, and reports a network that is not two-sided.
- Explain text is in `explain_finance.py`, hooked into `explain.py`.
## 11.E exchange package

Models PM-239, PM-257, PM-212 (all engine E1 in the registry).

### 11.E.1 PM-239 Rock-paper-scissors cyclic competition: blocked, the rates cannot be fixed from the source

Source read in full: Reichenbach, Mobilia, Frey, Nature 448, 1046 (2007), as
arXiv:0709.0217v2 (Letter, Methods, figures, Supplementary Information).

The reactions are clear: on a periodic square lattice each site holds A, B, C
or nothing; A removes a neighbouring B, B a C, C an A (rate σ); an individual
puts an offspring on an empty neighbouring site (rate μ); two neighbouring
sites exchange their contents (rate ε). What the source does not say is how
the rates are counted. Methods: "a random individual is chosen to interact
with one of its four nearest neighbours, which is also randomly determined.
Whether selection, reproduction or mobility occurs, as well as the
corresponding waiting time, is computed according to the reaction rates using
... Gillespie", and "we set one generation, i.e. when every individual has
reacted on average once, as unit of time". The mobility is given as
M = 2ε/N, to which the explored area is "proportional". Possible readings
differ in whether a rate is per individual (shared over its four neighbours)
or per pair of neighbours, in whether the unit of time comes from the rates
or from counting events, and each can differ between ε and σ, μ.

The most literal reading was implemented in a general engine (a node acts at
rates σ, μ, ε on one neighbour drawn at random; time from the rates; an
individual among others then moves at rate 2ε, a mean squared displacement
of 2ε/N = M per unit time) and compared with Fig. 2b (extinction probability
after a time t = N, σ = μ = 1; values read from the figure):

| Lattice | M | Fig. 2b | simulated |
|---|---|---|---|
| 20 x 20 | → 0 | 0.26 | 0.33 (1000 runs), 0.38 (2000 runs, other start-up) |
| 30 x 30 | → 0 | 0.12 | 0.13 |
| 40 x 40 | → 0 | 0.012 | 0.018 |
| 20 x 20 | 1e-4, 2e-4, 4e-4 | 0.62, 0.885, 0.99 | 0.40, 0.49, 0.59 |
| 40 x 40 | 5e-5, 1e-4, 2e-4, 4e-4 | 0.23, 0.605, 0.91, 0.98 | 0.017, 0.06, 0.15, 0.47 |

So the reading gives the low-mobility values of two of three lattices but
puts the rise with M at a mobility several times too high. With the exchange
rate multiplied by 4 (ε per pair of neighbours, σ and μ per individual) the
simulated values are 0.49, 0.59, 0.77, 0.97 (20 x 20 at 5e-5 to 4e-4, figure:
0.455, 0.62, 0.885, 0.99) and 0.15, 0.47, 0.87, 0.96 (40 x 40): closer, still
outside the sampling error (600 runs per point), and not a reading the text
supports over others. Halving the time (events counted per generation) gives
0.09, 0.03, 0.005 at low mobility, which is worse.

Because the meaning of ε, and with it the source's central number
(M_c = 4.5 x 10^-4), cannot be fixed without choosing a convention by fit,
nothing was implemented and PM-239 is in `BLOCKED`. The engine written for
the trial is not in the repository. Other papers by the same authors on
the same model may state the convention; they are different papers and were
not consulted.

### 11.E.2 PM-257 Kinetic wealth exchange: the registry's DOI is not the paper its key parameter comes from

The registry cites doi:10.1007/s100510070114. That is Dragulescu and
Yakovenko, "Statistical mechanics of money", Eur. Phys. J. B 17, 723 (2000).
The row's key parameter is the saving propensity, which is the subject of
Chakraborti and Chakrabarti, "Statistical mechanics of money: how saving
propensity affects its distribution", Eur. Phys. J. B 17, 167 (2000),
doi:10.1007/s100510070173, a different paper with a similar title.

The cited paper (read in full as arXiv:cond-mat/0001432v4) does state the
rule with saving, in Sec. VII, with the formula for both agents, and that
its stationary distribution is not exponential for λ ≠ 0. The model is
implemented from that statement. Consequences:

- λ has no value in the cited paper; the default λ = 0 is the implementers'
  choice (the case in which the cited paper's main result, the exponential
  law, holds). N = 500 and M/N = 1000 are those of its Fig. 1.
- The findings of Chakraborti and Chakrabarti (most probable money against λ,
  relaxation times) are not used and not tested. Their paper was read
  (arXiv:cond-mat/0004256v2) to identify the mismatch only.
- The cited paper's own trading rules (a fixed amount, or a random fraction
  of the pair's or the system's average money, from a random loser to a
  random winner), debt, firms, the bank and taxes are not implemented.
- The row claims a static network; the paper has none. The model runs
  without a network and the number of agents is a parameter.

Checks: one trade against the printed formula; conservation; for λ = 0 the
exponential law (Gini 1/2, share below half the mean, variance, and a
Kolmogorov–Smirnov test on 5000 agents); for λ > 0 the stationary variance
(N − 1)(1 − λ)/(N(1 + 2λ) + 1 − λ) in units of the squared mean, an exact
result derived for this package (`analytic.wealth_stationary_variance`, not
in the source), for N = 2, 3, 50, 500.

### 11.E.3 PM-212 Polya urn contagion: what was and was not reproduced

Source read in full: Hayhoe, Alajaji, Gharesifard, IEEE Trans. Control Netw.
Syst. 5, 1998 (2018), as arXiv:1705.02239v3.

- Reproduced exactly (by enumerating every history with the engine's update,
  no sampling): Lemma 4.1, Lemma 4.3 and both formulas of Remark 4.2. The
  formulas hold as printed also when the urns start with unequal numbers of
  balls. Theorem 4.5 (martingale on regular networks) holds to rounding, and
  fails on a star as Eq. (11) implies.
- Not reproduced: Figs. 2-4. The starting numbers of balls for them are
  "randomly assigned" and listed only in an online folder (a link in the
  captions), which is not part of the paper. The defaults R = B = 1 are the
  implementers' choice; Δ_r = Δ_b = 2 are from Fig. 4.
- Implemented with one Δ_r and one Δ_b for the whole run. The source allows
  them to vary by node and time (used in Theorem 4.6); not implemented.
- The registry row gives the state as binary: that is the draw (infected or
  healthy at a step). The urn contents are the model's memory and are
  reported per node.
- Time 0 in the engine is before the first draw; nodes are then shown as
  healthy, which is a display convention and not a statement of the source.
## 11.B traffic package

Three rows of family S, vehicular traffic: PM-154 and PM-246 (engine E1) and
PM-199 (engine E4). All three were implemented from the paper the registry
cites (PM-246 and PM-199 from the authors' arXiv versions of it); none is
blocked.

### 11.B.1 PM-154 Nagel–Schreckenberg: no network in the source; the slowdown probability is not stated in the text

Source read: Nagel and Schreckenberg, J. Phys. I France 2, 2221-2229 (1992),
the published article as deposited on HAL (jpa-00246697). The text layer of
that scan is unusable; the nine pages were read as images, in full.

Registry row against source:

- The row lists a static network as substrate (confidence Medium). The
  source defines the model on a one-dimensional array of sites, closed into a
  ring or open. It runs without a network; no network version was invented.
- The row's parameters are the maximum speed and the slowdown probability.
  The source gives v_max = 5 (Sec. 2). It never states the value of p in its
  text. The label printed inside Fig. 6 reads 'V5/p.5/Xe4/T8e5.d', read here
  as v_max = 5, p = 0.5, 10^4 sites, 8·10^5 time steps; Sec. 5 gives the
  average speed of free traffic as 4.5 sites per time step, which is
  v_max − p for p = 0.5. The default p = 0.5 is marked as chosen, with this
  reasoning; with it the flows of Fig. 6 are reproduced to 0.001 (seven
  densities tried, three in the test).

Left out:

- The open road of Sec. 4 (a car put on the first site whenever it is empty,
  cars deleted on the last six sites). The source does not say at which point
  of the update cars are put in and taken out, and the engine keeps the
  number of vehicles fixed. Its results (density 0.069 ± 0.002, flow
  0.304 ± 0.001) are therefore not checked.
- The random-sequential update behind Eqs. 5-7 (q = ρ(1 − ρ)).

Notes:

- Steps 1 and 2 of the source are worded differently from the usual
  statement of the model (accelerate only 'if the distance to the next car
  ahead is larger than v + 1'). They give the same speed as
  min(v + 1, v_max, empty sites ahead); the test applies the source's wording
  literally and compares.
- The flow without randomization, min(ρ v_max, 1 − ρ), is not in the source
  for v_max above 1. It is used as an exact check (reproduced to rounding)
  and in the hint shown before a run, and is labelled as not from the source.
- The source's Eq. 4 measures the flow at one boundary between sites; the
  engine averages over all boundaries of the ring, which has the same
  long-time mean.

### 11.B.2 PM-246 Biham–Middleton–Levine: no network in the source; Model I and Model II implemented

Source read: Biham, Middleton and Levine, Phys. Rev. A 46, R6124 (1992), the
authors' arXiv version cond-mat/9206001v1, in full (text, notes, four
figures). OpenAlex lists this copy; `source_access.json` has it.

Registry row against source:

- The row lists a static network (confidence Low). The source defines the
  model on an N × N square lattice with periodic boundaries. It runs without
  a network.
- The row gives the randomness as deterministic. That is the rule of the
  source's Model I (the main rule here); the start is random. Model II, the
  variant `model-II`, breaks ties at random.
- The row's only parameter is the car density. The source also has the split
  between the two kinds of arrow (it studies the equal split, the default
  here) and the system size.

Left out: Model III (a right and an up arrow may share a site), which the
source calls preliminary.

Chosen, because the source does not say:

- For how long the velocity is averaged. Here: over the second half of a
  run, and 0 for a run that has jammed.
- The numbers of arrows for a density that does not divide evenly: each kind
  gets density × share × N² rounded (Fig. 2's p = 418/1024 is 209 of each).

Observed, not in the source: on 16 × 16 lattices most runs that do not jam end
with a mean velocity strictly between 0 and 1 and keep it to the end of the
run (2·10^5 or 4·10^5 time steps); on 32 × 32 at p = 0.45 one run in six did
the same (velocity 0.292, unchanged between 10^5 and 3·10^5 steps). The
source speaks of two asymptotic states, v = 1 and v = 0 'with very high
probability', and of a range of densities in small systems where both occur.
Its Fig. 3 nevertheless shows averages below 1 for 16 × 16 at low density
(0.955 at p = 0.30), and the averages computed here agree with the figure at
every point tried (0.958, 0.902, 0.777, 0.456, 0.209 against 0.955, 0.92,
0.82, 0.42, 0.21 read for 16 × 16; 0.986, 0.071, 0.020 against 0.99, 0.05,
0.015 for 32 × 32). The equilibration times of Fig. 4 were not checked: the
engine does not detect that a moving state has become periodic.

### 11.B.3 PM-199 Intelligent driver model: no network in the source; the closed road and the single-vehicle cases implemented

Source read: Treiber, Hennecke and Helbing, Phys. Rev. E 62, 1805 (2000), the
authors' arXiv version cond-mat/0002177v2. Secs. I-III and V, Table I and the
captions of Figs. 1-8 were read in full; Sec. IV (empirical data and their
simulation with measured boundary conditions) was skimmed.

Registry row against source:

- The row lists a static network (confidence Medium). The source defines the
  model for vehicles in a single lane. It runs without a network.
- The row's parameters are four of the source's seven (desired speed, time
  headway, maximum acceleration, comfortable braking). The others are the
  acceleration exponent δ, the jam distances s0 and s1 and the vehicle
  length; all have defaults from Table I.

Implemented: identical vehicles obeying Eqs. 6-7 on a circular road (Sec.
II D) and behind an obstacle moving at constant speed (the situations of
Figs. 2 and 3). Left out: the open road with a bottleneck of Sec. III (Eq. 16,
with inflow and outflow boundaries that the source does not specify fully)
and the simulations of Sec. IV.

Chosen, because the source does not say:

- The number of vehicles and the length of the circular road (100 on 2500 m).
- The form of the perturbation on the circular road ('a very small and a
  large localized perturbation'): one vehicle starts slower by a given
  amount, 1 m/s by default.
- What happens at negative speeds. Eq. 6 as written produces them: in the
  setting of the source's Fig. 2 the vehicle overshoots the jam distance by
  0.11 m and backs up at up to 0.043 m/s before settling at s0; inside a jam
  on the circular road speeds down to −0.5 m/s were seen. Nothing is clipped;
  a run reports its lowest speed. For a negative speed the power in Eq. 6 is
  taken of the absolute value (identical to Eq. 6 for the source's δ = 4) and
  the square root of the s1 term of 0.

Statements of the source against what its equations give here:

- Sec. III: a = 0.73 m/s² 'corresponds to a free-road acceleration from v = 0
  to v = 100 km/h within 45 s'. Integrating the source's equation in closed
  form gives 43.2 s, and so does the run.
- Fig. 3 caption: 40.5 km/h 'corresponding to an equilibrium distance
  s_e = 20 m'. Eq. 8 gives 20.13 m.
- Sec. II C: when braking for a standing obstacle 'the maximum deceleration
  is somewhat lower than b' (1.67 m/s²). Computed: 1.71 m/s², slightly above
  b; the curve of Fig. 2(b) is consistent with either.
- Sec. II D: density inside jams 140 vehicles/km; computed 145 to 148 (the
  jam distance of 2 m and the vehicle length of 5 m give 143; gaps below s0
  occur). Outflow from jams 1689 vehicles/h (Fig. 5 caption); computed as the
  equilibrium flow at the lowest density between jams: 1683 on a 5 km ring
  with 200 vehicles (asserted to 2 %), 1709 and 1721 on a 2.5 km ring with
  100 vehicles after 3000 s and 6000 s. The states were still changing
  slowly when read.
- Sec. II D: jams travel at 'about −15 km/h'. From the source's own formula
  with the computed outflow and densities: −13.5 km/h. Not asserted in a test.
- The critical densities ρc1, ρc2 of Fig. 4 are given only as tick marks and
  were not checked; the test asserts only that a perturbation dies out at 8
  vehicles/km and grows into stop-and-go traffic at 40.

Reproduced from figures: Fig. 1 (maximum of the equilibrium flow, about 1750
vehicles/h near 25 vehicles/km; computed 1743 at 26), Fig. 2 (hardest braking
1.71, 2.06 and 3.54 m/s² at 108, 89 and 105 s for the three parameter sets;
top speed 113 km/h), Fig. 3 (non-oscillatory approach with standard
parameters; overshoot to 22.7 m at 11.8 s and to 41.8 km/h at 16.8 s with
b = 10 m/s²).

### 11.B.4 Engine: what was added

- E1 gained an eighth implementation, `engines/e1_traffic.py`, for a new
  rule kind `VehicleCellRule` ("vehicle-cells"): vehicles on the cells of a
  periodic grid (a ring or a square), one or two streams with fixed
  directions, a maximum speed, a random slowdown, and the streams moving
  together or in turn. PM-154 is one stream on a ring with a maximum speed
  and a slowdown; PM-246 is two streams on a square at maximum speed 1,
  moving in turn (Model I) or together (Model II). None of the seven existing
  E1 rule kinds has moving particles: they update node states in place.
  E9's transport rule moves particles, but in continuous time and one at a
  time; these two models are synchronous cellular automata, and the registry
  files them under E1.
- E4: one more system of the ODE rule, `car-following`
  (`engines/e4_traffic.py`). The ODE engine gained two small general hooks:
  a system may list results per unit under `events` (here: position, speed
  and gap of every vehicle at the end), and the parameters of a system
  without a network are now checked before the run by the same function that
  prepares it, so the service reports a bad value while the user types. The
  second applies to the existing systems without a network too
  (PM-024, PM-053, PM-072, PM-187, PM-069); their tests pass unchanged.
- No front-end change is needed to run the models: they have no network and
  show time series only. The cells and vehicles are not drawn; a space-time
  picture of the road (the source's Figs. 1 and 2 of PM-154) would need a
  new view.
## 11.D social package

PM-052 Bayesian information cascade, PM-238 Civil violence model (Epstein)
and PM-104 Limited-attention meme competition. PM-052 and PM-104 are
implemented as rule functions of the agent engine E12
(`engines/e12_social.py`), and their entries are also recorded in the notes
of their specs. PM-238 is blocked (11.D.3).

### 11.D.1 PM-052: the registry row against its source

The row claims a static network and lists "signal precision, prior" as
parameters. The source (Bikhchandani, Hirshleifer, Welch 1992, the published
article, read in full) has no network: individuals stand in a queue and each
sees every earlier decision. Its specific model (Sec. II.A), the only one with
formulas, fixes the prior at 1/2 and the cost at 1/2; the general model of
Sec. II.B allows any prior but is stated for the proof that cascades start,
with a different tie-breaking rule (an indifferent individual adopts). The
specific model is implemented, without a network and with the signal accuracy
p as its only parameter. The row's "Interaction order: Group" is not a
statement of the paper.

Not implemented: individuals of different accuracy (Sec. II.C), public
releases of information (Sec. III, Table 2 columns 4-9), the change of value
(Sec. V). The paper gives no standard value of p; the default 0.75 is marked
as chosen (it is the value of the worked example of Sec. III.A.3).

### 11.D.2 PM-052: Table 2 against Eq. (3)

Table 2, "no public information", prints the probability of an UP cascade
when V = 1 as .5645, .6950, .8100, .9065, .9724 for p = .55, .65, .75, .85,
.95. Eq. (3) for a long queue, p(p + 1)/(2(1 − p + p²)), gives .5664, .6942,
.8077, .9011, .9724. The text quotes the table as ".81" for p = .75, which
both give. The paper does not say how the table was computed; differences of
this size (up to 0.0054) are what a simulation of about ten thousand queues
would show. Asserted in tests: Eq. (1), Eq. (3), the two-individual values of
Eqs. (1)-(2), "less than 0.1 percent" after 10 individuals, and .81 to two
decimals. The four-decimal entries of Table 2 are not asserted. The body of
Table 2 is printed sideways in the scan and was read from the page image.

### 11.D.3 PM-238: blocked (decision needed)

Nothing is implemented. A rule set was written and tested and then removed,
because the source does not determine the model and the readings tried do
not give the paper's central result. Entries 11.D.4 and 11.D.5 of an earlier
draft are merged into this one; the later numbers are kept.

**The copy read.** The registry's source is Epstein, PNAS 99 (suppl. 3),
7243-7250 (2002). The article could not be downloaded: pnas.org and PubMed
Central (PMC128592, the copy `source_access.json` lists) answered with
automated-access checks, and PubMed's full-text service returns no text for
it. What was read in full is the working-paper version: Epstein, Steinbruner,
Parker, "Modeling Civil Violence: An Agent-Based Computational Approach",
Center on Social and Economic Dynamics Working Paper No. 20, Brookings
Institution, January 2001 (a copy at cs.unm.edu). It has the same title,
abstract, model, runs, figures and table of inputs as the article; **it lists
two more authors**. The PNAS page was also queried through a page-reading
tool that returns paraphrase and quotations of at most a sentence, not the
text: the definition of vision, G = H(1 − L), N = RP, the rules, the
activation order, the table of inputs and the statistics of Run 2 agree with
the working paper; rules A, C and M and the formula for P are images on that
page and could not be compared. Whether the working paper counts as the same
paper is the owner's decision; it is a second open point, not the reason for
the block.

**The registry row.** It claims a static network (confidence "Low"). The
source has none: agents and cops move on a 40 × 40 lattice with wrapped
edges. The row's parameters "legitimacy, vision, police density" are in the
source, with jail term, threshold and k.

**What the source states.** Grievance G = H(1 − L) with hardship H uniform on
(0, 1); estimated arrest probability P = 1 − exp(−k C/A) from the cops C and
actives A within vision (the agent counts itself), k = 2.3 so that P = 0.9
for C = A = 1; net risk N = RP with risk aversion R uniform on (0, 1); rule
A: active if G − N > T, else quiet; rule C: a cop arrests one random active
agent within its vision; rule M: move to a random site within vision; jail
terms from U(0, J_max); agents and cops activated one at a time in random
order.

**Five rules the source leaves open**, with the reading that was tried:

1. The shape of vision. The text: "the number of lattice positions (north,
   south, east, and west of the agent's current position) that the agent is
   able to inspect". The table of inputs gives 1.7 for Runs 1 and 6-8, which
   is not a number of positions and is not explained. Tried: floor(v) sites
   in each of the four directions (1.7 acts as 1).
2. Movement. Rule M does not say whether the site must be empty or what
   happens when none is. Tried: a random empty site within vision; nobody
   moves if there is none.
3. What a jailed agent does and where it is. Tried: it keeps its site, does
   nothing and is not counted as active.
4. The draw of the jail term (periods are whole, the term is "drawn randomly
   from U(0, J_max)"). Tried: a real term; the agent is quiet again from the
   first period that starts after the term has run out.
5. Whether a cop moves to the site of the agent it arrests. Tried: no.

**Measured against published.** The source reports for Run 2 (vision 7,
L = 0.82, J_max = 30, cop density 0.04): long calm punctuated by outbursts of
up to about 250 actives (Figs. 2 and 3); with an outburst defined as more
than 50 actives, a mean waiting time between outbursts of 60 periods
(standard deviation 55) over 100,000 periods, and a mean total activation
per outburst of 708 (standard deviation 230). With the same inputs and the
readings above, 20,000 periods (seed 1) gave: about 40 actives at all times
(mean 40.2, largest 143 at the very start), about 349 agents in jail, 990
crossings above 50 actives with a mean wait of 18.8 periods (standard
deviation 19.7) and a mean total activation of 70 (standard deviation 45).
There is no long calm and no large burst.

**The one alternative tried.** Vision as all sites within Euclidean distance
v (which would explain the value 1.7), run once for 300 periods before the
text's reading was adopted: almost no actives (mean 0.6, largest 11). No
further variants were tried, so as not to fit choices to the figures.

**Why blocked.** Choosing among the open readings until the figures come out
would be guessing; the published dynamics depend on something the text does
not state. What did hold for the removed code: the rules by hand on a few
agents, agreement with a second implementation fed the same random numbers,
and the exact share of actives without cops, 1 − T/(1 − L). These show the
code did what was written down, not that it is Epstein's model.

**Where the removed work is kept** (outside the repository, in the session's
scratch directory, which is not durable):
`/tmp/claude-0/s/749955650634/scratchpad/batch8/social_removed/` holds
`with_pm238.diff` (the whole package with PM-238, against the batch's
starting commit), `e12_social_with_pm238.py` (rule code and kernel),
`test_batch8_social_with_pm238.py` (its verification tests), and the
explain text and service test of that state. The same state is commit
`a60859c` of the package's branch.

To unblock: a statement by the author, or the author's code, on the five
points above; and a decision on the working paper.

### 11.D.6 PM-104: the registry row; what the source leaves open

The row's "memory length" is the source's time window t_w (a time, not a
number of posts; Fig. 5's caption says screen and memory have "limited
size", the text makes that a time). The row's network agrees with the source
(a directed follower network; undirected networks are accepted too, each
link working both ways). Source: Weng, Flammini, Vespignani, Menczer 2012,
the published article, read in full.

Left open by the source and chosen:

1. A post from memory when the memory is empty: nothing is posted. In the
   standard setting this is common (an agent that has not posted for one
   time unit has an empty memory).
2. Whether a post made while the agent goes through its screen can be drawn
   from memory later in the same turn: yes ("the posted meme immediately
   appears at the top of the memory").
3. The order in which the screen is gone through (matters only through 2).

Not computed: users per meme and the entropy of a user's posts (two of the
four quantities of Figs. 4, 6 and 7).

### 11.D.7 PM-104: Table 1 cannot come from the rule as described

Table 1 gives p_r and the resulting "average user activity" (posts per user
per time unit) for four simulations on networks of 10^5 nodes and "about
3 × 10^6 edges": standard (t_w = 1, p_r = 0.016) 2.5; random network
(t_w = 1, p_r = 0.029) 2.1; weak competition (t_w = 5, p_r = 0.205) 2.3;
strong competition (t_w = 0.1, p_r = 0.001) 2.7.

By the rule of the text a selected agent posts a new meme with probability
p_n, or else one post (at most) for each post on its screen that catches its
attention. Without memory the mean activity then solves
a = p_n + (1 − p_n) p_r t_w A a exactly (`analytic.meme_posting_rates`,
checked against simulation). Consequences:

- Random network, 30 followed agents each: a = 0.45/(1 − 0.55 · 0.029 · 30)
  = 0.86, not 2.1. Simulated here on a directed random network with 20,000
  nodes and mean degree 30: 0.861 with p_m = 0 and 0.745 with p_m = 0.4. (If
  the 3 × 10^6 edges were two-way links, 60 followed agents each, the result
  would be 10.5.)
- Strong competition: with p_r = 0.001 and t_w = 0.1 almost nothing is
  reposted and the activity is p_n = 0.45 (simulated: 0.450), not 2.7, on any
  network of that size.
- Weak competition: every agent posts at least p_n per time unit, so a screen
  holds on average at least 0.45 · 30 · 5 = 67.5 posts and an agent that
  reads makes about 0.205 · 67.5 = 14 posts; the activity is above 7 and in
  fact grows without bound (simulated: 2.8, 81 and 173 posts per agent in the
  first three time units, then stopped). Table 1 says 2.3.
- Exchanging the p_r of the weak and strong rows does not help: in the linear
  relation the activity above p_n grows at least in proportion to p_r t_w,
  which the three "sampled network" rows then violate.

So the simulations behind Table 1 differ from the rule in the text in a way
the paper does not state (for instance in what p_r multiplies, or in a limit
on the screen). The text's rule is implemented. The default p_r = 0.016 is
the table's standard value and gives a quiet system on most networks (0.57
posts per agent on the random network above). The authors' sampled Twitter
network is not available, so Figs. 6 and 7 were not attempted.

### 11.D.8 Engineering

- `AgentModel` gained two fields: `directed` (the model accepts directed
  networks; PM-104) and `init_modes` (a model with no free starting
  condition, not even a number of agents: PM-104).
- `SteppedEngine.allows_directed(rule)` is a new per-rule hook beside
  `requires_max_time` and `init_modes_for`; it returns the engine's
  `allow_directed` unless overridden. `compile` and the service's check use
  it. No existing engine changes behaviour.
- PM-104 keeps posts in one log and drops those nobody can see any more; a
  run stops with "size-limit" when more than 200 posts per agent are on
  record at once (reposting that feeds on itself).
- Front end: PM-104 on a directed network needs a directed network built or
  uploaded.

## 12. Found while extending the catalogue (batch 9)

Entries are numbered by package: 12.A contagion, 12.B walks, 12.C opinion, 12.D biology, 12.E oscillators, 12.F overload. The sections appear in the order the packages were merged.

## 12.A contagion package

Models PM-099, PM-014, PM-191 (all engine E1 in the registry).

### 12.A.1 PM-099 Generalized contagion: blocked, the stated dose rule does not give the paper's Eq. 3

Source read in full: Dodds and Watts, Phys. Rev. Lett. 92, 218701 (2004), as
arXiv:cond-mat/0403699v1 (five pages; there is no supplement).

The model is stated in one paragraph: N individuals in states S, I, R; "At
each time step t, each individual i comes into contact with one other
individual j, drawn randomly from the population. If i is susceptible and j
is infected then, with probability p, i receives a positive dose d_i(t) ...
otherwise, d_i(t) = 0"; the doses of the last T steps are summed to D_i(t); a
susceptible becomes infected when D_i ≥ d*_i; "Once infected, individuals may
recover with probability r if D_i(t) falls once more below d*_i", and the
recovered become susceptible with probability ρ. For r = ρ = 1 the paper
gives the fixed-point equation (3), φ* = Σ_k C(T, k)(pφ*)^k (1 − pφ*)^(T−k) P_k,
calls its solutions exact and says they agree with simulations that are
reported in another paper (ref. 20, "in preparation").

Eq. 3 itself is reproduced. With T = 10, lognormal doses of mean 1 and
variance 0.433 and d* = 1.6 (Fig. 2b), P_1 = 0.139 and P_2 = 0.612, and at
p = 0.445 the fixed points are 0.1744 (unstable) and 0.899: the caption says a
start of 0.174 dies out, 0.175 succeeds, and "90% of individuals eventually
infected".

What the text leaves open, and what was measured:

1. Who receives doses. The text says susceptible individuals. Eq. 3 is the
   probability that the doses of T steps add up to d* or more when *every*
   step can bring a dose, which needs infected individuals to go on receiving
   doses. Both readings were simulated (well-mixed, N = 10^5, r = ρ = 1,
   recovery and return to susceptible in the same step, 600 steps, mean of
   the last 200):

   | d* | p | Eq. 3 | only susceptibles receive doses (the text) | everyone receives doses |
   |---|---|---|---|---|
   | 0.5 | 0.2 | 0.718 | 0.384 | 0.717 |
   | 0.5 | 0.4 | 0.985 | 0.697 | 0.985 |
   | 0.5 | 0.8 | 1.000 | 0.850 | 1.000 |
   | 1.6 | 0.8 | 1.000 | 0.660 | 1.000 |
   | 1.6 | 0.5 | 0.956 (upper) | 0.000 | 0.956 |

   (In the last row both runs started with 90% infected and no dose memory;
   see point 2.) The literal reading is far from Eq. 3; the other reading
   reproduces it to three decimals. It is the reading the equation implies,
   but it is not what the text states, and nothing else in the paper settles
   it.
2. The dose memory of the initially infected. With an empty memory they
   recover in the first step when r = 1 (a start of 90% infected at d* = 3,
   p = 0.8 died out under both readings, where Eq. 3 has a stable state at
   0.996). The critical-mass result of Fig. 2b depends on this rule and the
   paper does not give it.
3. The order of recovery (probability r) and return to susceptibility
   (probability ρ) inside a time step, and whether individuals in R receive
   doses. For r = ρ = 1 Eq. 3 needs both to happen at once.

The rule that fits (everyone receives doses; state decided by D_i alone when
r = ρ = 1) would have been chosen by fit to Eq. 3, and points 2 and 3 would
still be ours. Under the line of D-050 nothing was implemented and PM-099 is
in `BLOCKED`. The trial code is kept outside the repository. The authors'
longer paper (J. Theor. Biol. 2005) probably states the simulation rule; it
is a different paper and was not consulted.

Registry against source: the row lists a static network; the source has
random mixing only. The row's "memory length, dose threshold, recovery" match
the source's T, d*, r and ρ.

### 12.A.2 PM-014 Awareness–epidemic coupled: preprint read; one network recipe; what is asserted

Source: Granell, Gomez, Arenas, Phys. Rev. Lett. 111, 128701 (2013), read in
full as arXiv:1306.4136v2 (dated 19 Sep 2013, after publication; differences
from the journal text unknown). The Supplemental Material was not obtained.

- The rule is stated in full by the probability trees of Fig. 2 and by Eq. 2:
  per time step awareness first (forget with δ; told with λ per aware
  neighbour), then infection (β if unaware after the first stage, γβ if
  aware), then recovery (μ) of those infected before the step; all nodes at
  once. Chosen by us: at the start every node that is not infected is unaware
  (the source gives only the infected fraction, 0.2).
- Registry against source: the row lists static, multilayer and adaptive
  substrates. The source defines a two-layer multiplex only; that is what is
  implemented (`substrates=("multilayer",)`). The row's parameters (β, μ, λ,
  δ, attenuation factor) are the source's.
- Fig. 3 uses one random multiplex that is not published (power-law degrees
  with exponent 2.5, 1000 nodes, wired by the configuration model, plus 400
  random links in the talk layer); smallest and largest degree are not
  given. The tests use another draw with degrees from 2 to sqrt(1000). On it:
  onset by Eq. 5 at β = 0.085 (figure: about 0.09); simulated infected
  fraction 0.158, 0.282, 0.429, 0.530, 0.562 at β = 0.2, 0.3, 0.5, 0.8, 1.0
  against 0.196, 0.317, 0.451, 0.539, 0.568 from Eq. 2; the figure shows the
  same order of gap just above the onset. The source's "relative error
  ≈ 1.6%" for the whole phase diagram is not defined precisely enough to
  check and is not asserted; Fig. 4 and Fig. 5 were not reproduced.
- The web interface can build a two-layer network only as "Two
  interdependent random graphs" (two independent random layers). A multiplex
  like the source's, where the talk layer contains the contact layer, has to
  be built in Python.

### 12.A.3 PM-191 Spontaneous recovery: copy read; discrete time; lifetimes of Fig. 2d not reproduced

Source: Majdandzic, Podobnik, Buldyrev, Kenett, Havlin, Stanley, Nature
Physics 10, 34 (2014). The journal's page is closed and no preprint was
found. The article was read in full from the copy of the published pages on
H. E. Stanley's pages at Boston University
(polymer.bu.edu/hes/articles/mpbkhs14.pdf), and the Supplementary Information
from the publisher's site (open). Whether that copy is an acceptable source
is the same question as O-9.

- Registry against source: the row says continuous time. The main text
  writes probabilities "p dt" and "r dt", but the Supplementary Information
  (B) works in discrete time steps, "at any moment t, each node has a
  probability p ≪ 1 to experience a new internal failure", and the mean-field
  equation (the probability of external failure of a node in a damaged
  neighbourhood is r) holds only if an external failure is drawn once per
  step and lasts one step (τ' = 1). Discrete time is implemented. The row
  also lists multilayer networks; the source has none.
- Our reading where the source is silent: all nodes are updated at once and
  the active neighbours counted are those of the previous step. Only τ' = 1
  is implemented. How a run starts is not stated; the chosen nodes start
  internally failed.
- Reproduced with that reading (random regular network, k = 10, m = 4,
  τ = 100): the mean-field levels of Eq. 1 away from the jumps (within 0.004
  at N = 20,000); the simulated spinodals of Fig. 1b read from the figure
  (left line between r = 0.72 and 0.73 at p* = 0.28, figure 0.725; between
  p* = 0.15 and 0.17 at r = 0.78, figure 0.16; right line between p* = 0.33
  and 0.34 at r = 0.8, figure 0.335; between 0.28 and 0.29 at r = 1, figure
  0.28; N = 40,000); for N = 100 at point A flipping between levels 0.71 and
  0.15 (source: about 0.7 and 0.14).
- **Not reproduced: the lifetimes of Fig. 2d.** At point A the mean time in
  the high state is close to the figure, the mean time in the low state is
  not and grows faster with N (300,000 steps on each of four networks;
  figure values read by eye):

  | N | ln T_up, here | figure | ln T_down, here | figure |
  |---|---|---|---|---|
  | 26 (figure: 25) | 5.8 | 5.2 | 6.4 | 5.1 |
  | 50 | 6.0 | 5.6 | 7.6 | 5.6 |
  | 100 | 6.5 | 6.2 | 10.1 | 6.9 |
  | 200 | no flip seen | 7.4 | no flip seen | 10.3 |

  So at N = 100 the network here spends 2 to 4% of the time in the high
  state, where Fig. 2a and 2b show the two states about equally often.
  Counting this step's internal failures before the external draw made no
  difference (ln T_down = 10.5). The times depend exponentially on details
  the source does not give (the network drawn, how a visit is counted); no
  test asserts them, and the test of Fig. 2a asserts the two levels and
  repeated visits only.
- The default probability of internal failure, 0.003285, is computed from
  the source's p* = 0.28 and τ = 100 by its definition p* = 1 − exp(−pτ);
  the source does not print p.

### 12.A.4 Engineering

- Two rule kinds on engine E1, each with a stepped engine found through
  `RULE_ENGINES`: `awareness-epidemic` (`engines/e1_awareness.py`, on a
  two-layer multilayer graph)
  and `failure-recovery` (`engines/e1_recovery.py`). Each step is a pure
  function of the old state and the uniform numbers, which the tests drive
  directly. No existing engine or test was changed.
- `analytic.py` gained the Markov chain equations, the two onsets and the
  awareness fixed point of PM-014, and the mean-field equation and p* of
  PM-191. Specs are in `models/catalogue_contagion.py`, explain text in
  `explain_contagion.py`.
## 12.E oscillators package

Models PM-206 (engine E4), PM-185 (engine E4) and PM-184 (engine E12). All
three are implemented, each from the authors' arXiv preprint of the paper the
registry cites, read in full. Nothing is blocked.

### 12.E.1 PM-206 Tipping-element network: the source contradicts itself in three places

Source: Krönke et al., Phys. Rev. E 101, 042311 (2020), read as
arXiv:1905.05476v2.

1. **Direction of a link.** Eq. 3 defines a_ij = 1 "if there is a directed
   link from element i to j". With Eq. 2 (dx_i/dt = ... + d Σ_j a_ij x_j) that
   would make a node feel the nodes it points *to*. The text after Fig. 1 says
   the opposite: "a_21 = 1 and a_12 = 0 which means that element 1 has an
   effect on element 2", written X1 → X2. The engine follows Eq. 2 and the
   text: a link from j to i adds d x_j to the equation of x_i. The wording of
   Eq. 3 is taken to be a slip.
2. **r_crit = 0.183.** Sec. II C: "The parameters of the equation are chosen
   such that r_crit = 0.183 ... The resulting parameters are a = 4, b = 1 and
   x0 = 0.5." For a = 4, b = 1 the fold of Eq. 1 is at
   r_crit = (2b/3) sqrt(b/(3a)) = 0.19245, not 0.183. The engine uses a = 4,
   b = 1 (with which the resting states at r = 0 are 0 and 1, as the source
   says). The number 0.183 is reproduced as something else: the critical
   coupling of two elements under the source's own procedure. The start node
   tips when its control parameter reaches 0.20 and then rests at x = 1.0799;
   the second element is declared at rest unless it moves faster than
   ε = 0.005, so it follows only if 1.0799 d − 0.19245 > 0.005, d > 0.18284.
   Bisection on the engine gives 0.1828. The source's "d_c ≈ r_crit = 0.183"
   (Fig. 3 caption) therefore holds for d_c and not for r_crit. This is our
   explanation, not a statement of the source.
3. **Mean degree.** Sec. II B defines ⟨k⟩ = ⟨k_in + k_out⟩ and in the next
   paragraph says the random network with link probability p has
   ⟨k⟩ ≈ p(N − 1), which is the mean in-degree alone (half of the first
   definition). Measured on 100 random networks with N = 100, one cascade
   each, mean cascade size ⟨L⟩:

   | d | Fig. 6 caption: cascades occur in ... of runs | p = 5/(N−1) | p = 2.5/(N−1) |
   |---|---|---|---|
   | 0.14 | almost none | 0.010 | 0.000 |
   | 0.16 | about half | 0.446 | 0.008 |
   | 0.18 | almost all | 0.929 | 0.311 |

   So the figures use p = ⟨k⟩/(N − 1). This concerns the network, not the
   model; the verification test builds its networks that way.

Further notes.

- **Misprint.** The third panel of the first row of Fig. 6 is labelled
  d = 0.14 like the first; the other rows step evenly, so it is read as 0.18.
  The text of Sec. III A says Fig. 3 uses ⟨k⟩ ≈ 10, its caption ⟨k⟩ ≈ 5.
- **Open details, and what was done.** (a) The source does not say how often
  its integration tests the rest condition. The engine tests every 0.5 time
  units (a parameter); mean cascade sizes for 0.1, 0.5 and 2 were 0.446, 0.446
  and 0.456 on the same 100 networks at d = 0.16. (b) It does not say when an
  element counts as tipped. The engine uses x > x0; at rest no state can lie
  between x0 ± sqrt(b/(3a)), so the count does not depend on the threshold.
  (c) "ẋ_i < ε" is applied to |ẋ_i|. (d) The cascade size is undefined when no
  node can be reached from the start node; the engine reports 0.
- **A consequence of the procedure taken literally.** A node whose effective
  control parameter exceeds r_crit by less than ε passes the bottleneck slower
  than ε, is taken to be at rest, and the run ends with that node untipped.
  The engine keeps this, because it is what the source describes and because
  it is what reproduces 0.183 and Fig. 6. A test documents it.
- **Not implemented**: the source's directed small-world and scale-free
  generators, networks of tunable reciprocity or clustering, the directed
  configuration and block models, and the Amazon moisture-recycling network
  (data not in the paper). The library's `directed_random` is the source's ER
  model. Figs. 3-5 and 7-12 were not reproduced.
- **Registry.** The row lists a multilayer substrate as well; the source has a
  single network. Engine E4 fits, but a run is not an integration to a given
  end time: it is a ramp-and-settle experiment with its own end, so the model
  has its own rule kind and engine module under code E4.

### 12.E.2 PM-185 Quadratic integrate-and-fire network: no network in the source; a misprint in the preprint

Source: Montbrió, Pazó, Roxin, Phys. Rev. X 5, 021028 (2015), read as
arXiv:1506.06581v1 (main text and Appendices A-E).

- **Substrate.** The registry lists a static network. The source's population
  is coupled all-to-all through its mean synaptic activation (Eqs. 2-3); there
  are no links. The model runs without a network.
- **Misprint in Appendix A of the preprint.** The inputs are printed as
  η_j = η̄ + Δ arctan[π/2 (2j − N − 1)/(N + 1)]. The sentence says they
  generate the Lorentzian of Eq. 11 deterministically; its quantiles are
  η̄ + Δ tan[...]. With arctan all inputs would lie within 1.57 Δ of η̄. The
  engine uses tan. The journal version was not available to compare.
- **What 'exact' means at N = 10^4.** The rate equations (Eq. 12) are exact
  for N → ∞. With the source's N = 10^4 and its Appendix A scheme the network
  differs measurably: low-activity rate 0.0784 against 0.0811 (−3.3%; −1.7%
  at N = 4 × 10^4), plateau during the step of Fig. 2 1.366 against 1.373, and
  the bursts after the step arrive about 0.05 time units late. The
  root-mean-square distance between the two firing-rate curves over the
  protocol of Fig. 2 is 0.19, 0.10 and 0.06 for N = 2500, 10^4 and 4 × 10^4.
  The verification test asserts the convergence and the plateaus, not
  pointwise equality. The source's Fig. 2 shows the two curves as
  indistinguishable at the scale of the figure; our differences would be
  visible only around the first burst.
- **Chosen, not from the source**: the state the population starts from (all
  cells at V0 = −2, which corresponds exactly to r = 0, v = V0 in Eq. 12), and
  the start time of the stimulus (10).
- **Not implemented**: Appendices C (other input distributions), D (noise) and
  E (distributed weights, excitatory-inhibitory pair). The chaos of Fig. 3 was
  not checked (its Lyapunov exponent 0.183 is not asserted).
- **Engine.** The differential-equation engine gained an `advance` hook for a
  system that integrates itself with a fixed-step scheme and resets.

### 12.E.3 PM-184 Swarmalators: implemented scope and what was compared

Source: O'Keeffe, Hong, Strogatz, Nat. Commun. 8, 1504 (2017), read as
arXiv:1701.05670v2 (main text and Methods; the Supplementary Notes are a
separate file and were not read).

- **Registry.** The row claims no substrate; the model indeed has none.
- **Scope.** Implemented: Eqs. 3-4 with A = B = 1, identical units, two
  dimensions, no noise; and the linear attraction kernel of Fig. 3. Not
  implemented: Eqs. 19-20 (noise, distributed frequencies), 21-22 (three
  dimensions), 25-27 (alignment), and the order parameter γ, whose counting
  rule ("executed at least one full cycle in phase and position, after
  transients have been discarded") is not specified further.
- **Integrator.** The source used an adaptive solver for Figs. 2-5 and Heun's
  method for Figs. 6 and 8-10. The engine uses Heun's method with a fixed
  step throughout (default 0.1, the 'stepsize' of Figs. 2-5).
- **Box.** "A box of length 2" is centred on the origin by the engine. The
  centre of mass is conserved and the order parameter of Eq. 12 measures
  angles about the origin, so any other placement would make S meaningless.
- **Compared with the source and reproduced** (in the verification tests):
  radii of the static sync and async discs (Eqs. 7-8) and of the static phase
  wave annulus (Eqs. 10-11) with 800 units, to the spacing between units; the
  three stationary states of Fig. 2.
- **Compared outside the tests** (too slow for a test; one realisation each,
  J = 0.5, Heun step 0.05, 1000 time units, S averaged over the second half):
  N = 400: S = 0.999, 0.980, 0.898, 0.590, 0.002, 0.003, 0.003 at
  K = 0, −0.1, −0.3, −0.45, −0.55, −0.65, −0.8; N = 800: S = 0.636 and 0.002 at
  K = −0.45 and −0.6. The source's Fig. 6 (N = 800, step 0.01, 100 realisations) has S
  leave zero at K ≈ −0.53. Consistent; not asserted. The dip of S in the
  splintered phase wave and the red γ curve of Fig. 6 were not examined.
- **A doubt about Eq. 49.** With g2(r) = 1 − Γ_J/r and the radii of
  Eqs. 10-11, ∫ g2(r) r dr over the annulus is 1/2 (checked numerically for
  J = 0.5), while a density over the plane should integrate to 1 (as the
  uniform disc densities of the sync and async states do). Only the normalisation is affected; the radii and the
  shape 1 − Γ_J/r agree with simulation (mean radius to 1%).
## 12.F overload package

Models: PM-124 Explosive percolation (engine E10), PM-189 Overload breakdown
in evolving networks (engine E7), PM-156 Congestion-aware routing (engine
E9). All three are implemented. Each entry is also in the notes of the
model's spec. Trial scripts and their outputs are kept outside the
repository.

### 12.F.1 PM-124 Explosive percolation: copy read; no input network; points left open

Source read: Achlioptas, D'Souza, Spencer, "Explosive percolation in random
networks", Science 323, 1453 (2009). The registry's DOI is closed at the
publisher and no open copy is listed in `source_access.json`. The published
article (three pages) is on the second author's university page
(mae.engr.ucdavis.edu/dsouza/Pubs/EPScience.pdf) and the galley proof on the
third author's page; both were read in full, text, captions and figures. The
supporting online material was not obtained.

- **Registry against source.** The row claims a static network. The source
  has no input network: the process starts from n isolated nodes and builds
  the network. Implemented without an input network; n is a parameter.
- **Points the report leaves open, and the reading made.** (1) A candidate
  link joins two different nodes chosen uniformly at random; pairs can
  repeat, and a link inside a cluster is added like any other. (2) For a
  candidate with both ends in the same cluster the product (sum) is taken of
  that cluster's size with itself. (3) "Breaking ties arbitrarily": the first
  candidate drawn is kept. (4) A run ends when one cluster holds every node.
- **Reproduced** (trial runs; n up to 4 million; the tests repeat the first
  three at n = 64 000 and 512 000 with 50 runs, the report's ensemble size).
  Product rule: t1/n = 0.8885 at n = 512 000 (report: 0.888…, and its fit in
  Fig. 2C gives 0.8887 at this n); t0/n = 0.8725 (fit: 0.8734); Δ / n^(2/3) =
  1.36, 1.28, 1.20 at n = 64 000, 512 000, 4 096 000 (report: below 2, and
  1.2 to 1.45 at these sizes in Fig. 2B). Random links: Δ/n = 0.225 ± 0.003
  at n = 10^6 and 0.213 ± 0.001 at 4 × 10^6 (Fig. 2A: 0.2235 and 0.2147),
  above the report's bound 0.193. Fig. 1C: the Bohman–Frieze curve leaves
  zero near r = 0.59 and passes one half near r = 0.74, as here.
- **Not confirmed.** The report expects Δ / n^(2/3) → 1; at four million
  nodes it is still 1.20 and falling slowly. The scaling relation
  γ + 1.2 β = 1.3 (Fig. 2D) was not tested.

### 12.F.2 PM-124: the Bohman–Frieze points of Fig. 2A do not reproduce

The rule is stated in full ("If e1 connects two components of size 1, it is
selected; otherwise, e2 is selected") and is implemented as stated. For it,
Δ/n measured here is 0.182 ± 0.003 at n = 10^6, 0.177 ± 0.002 at 4 × 10^6 and
0.173 ± 0.001 at 1.6 × 10^7 (12 runs each); Fig. 2A shows about 0.204, 0.196
and 0.190 at these sizes, about 0.02 higher throughout. t1/n is 0.7429 here
at all three sizes and t0/n rises from 0.561 to 0.570, towards the known
threshold of this rule near 0.588. The random-link points of the same panel
do agree (12.F.1), and Fig. 1C agrees for Bohman–Frieze, so the difference is
confined to this curve; its cause was not found. The number is not asserted
in any test. The rule is kept because it is stated in full and its exact
small-case distribution is verified.

### 12.F.3 PM-189 Overload breakdown: what the paper leaves open; what reproduces and what does not

Source read: Holme and Kim, "Vertex overload breakdown in evolving
networks", as arXiv cond-mat/0204120v1 (the only arXiv version; the registry
cites Phys. Rev. E 65, 066109), all of it, figures included.

- **Registry against source.** The row claims static and adaptive networks;
  the paper's model grows its own network from m0 unlinked nodes. Implemented
  without an input network. The row's "capacity rule, growth rule" are the
  load limit (fixed, or proportional to the number of nodes) and the
  attachment rule (preferential or random).
- **Readings.** (1) Loads are checked after every added link. The paper does
  not say when; it counts time in links and speaks of a node overloaded "when
  it attaches its last edge". Checked both ways for Fig. 1 (limit 700,
  m0/2 = m = 12): checking after every link gives S_max = 164 ± 11 and
  L_max = 1156 ± 75 over 40 runs (paper's typical run: 159 and 1133);
  checking only after each node's last link gives 206, 207 and 1335, 1437 in
  two runs. Counting each pair once in the betweenness (limit effectively
  1400) gives 287 and 1983. (2) Betweenness over ordered pairs, as the
  paper's own examples m(m − 1) and s²/2 require. (3) "Exceeds" is strict.
  (4) All nodes above the limit lose their links together, then loads are
  recalculated; see below. (5) A new node chooses among nodes it is not
  linked to, itself excluded; a node that broke keeps attaching its remaining
  links. (6) ICA limit c (m0 + t/m) with the paper's N(t), not rounded.
- **Reproduced.** Fig. 1 (40 runs to t = 7000): first breakdown at 937 ± 99
  (paper: ≈ 840), the largest component peaks at t = 2071 ± 237 (paper:
  break-up around 2200), late largest component 18 ± 7 (figure: 11 to 32).
  Fig. 3, random attachment (16 runs): S_max = 196 ± 11, L_max = 1932 ± 108
  (paper: 207 and 2030); the decay of S from 0.8 to 0.2 of its maximum takes
  350 to 450 steps against 9 to 120 with preferential attachment (paper:
  ≈ 550 and ≈ 190). Fig. 9, share of ICA runs (c = 5, m0 = 2m) that form a
  giant component by Eq. (10), 200 runs each: 0.875 at m = 6 and 0.945 at
  m = 8 (figure: 0.90 and 0.94); 0 at m = 14 (figure: 0). With random
  attachment 0.295 at m = 6 (figure: 0.29), and far fewer giant components
  than with preferential attachment at every m, as the paper says.
- **Not reproduced.** (a) After the break-up, Fig. 1 shows the number of
  links rising smoothly from about 110 at t = 2500 to about 290 at t = 7000,
  and the text gives a mean time of 5.8 between breakdowns for
  6000 ≤ t ≤ 7000. Here the links at t = 7000 are 76 to 147 in six runs (mean
  111), and the mean time between broken nodes is 6.3 to 7.5 (between steps
  with a breakdown: 11 to 22). (b) Fig. 9 at m = 10, 11, 12: 0.65, 0.40,
  0.135 here against about 0.80, 0.55, 0.20 (with the interval of the Fig. 7
  caption instead of Eq. (10): 0.715, 0.435, 0.145); with random attachment
  0.505, 0.09, 0.005 at m = 5, 7, 8 against about 0.40, 0.18, 0.06. The
  standard error of each share here is at most 0.035. (c) The printed maxima
  of the mean inverse distance, 0.2914 (Fig. 1) and 0.2929 (Fig. 3): Eq. (7)
  as printed gives 0.592 ± 0.016 and 0.6236 ± 0.0008; half of these, 0.296
  and 0.312, is close to the first printed value but not to the second.
  None of these numbers is asserted in a test.
- **A different reading of the removal that fits (a) better; not
  implemented.** If only the most loaded node above the limit loses its
  links and loads are recalculated before the next removal, three runs give
  S_max = 166, 164, 150, L_max = 1149, 1191, 1284, links at t = 7000 of 229,
  252, 248 and a mean time between breakdowns of 5.75, 5.49, 5.59; Fig. 9 is
  unchanged within error (0.71 at m = 10, 0.435 at m = 11, 0.165 at m = 12).
  The paper's wording ("remove edges of newly overloaded vertices") describes
  removal in rounds, which is what is implemented; "most loaded first" is not
  in the paper, so it was not added. **Decision for the owner:** keep the
  rounds as implemented, or add the one-at-a-time removal as an option
  marked as chosen here.
- **Inconsistencies in the paper.** Eq. (10) with N(t) = m0 + t/m gives, for
  m = 12, the interval 576 ≤ t ≤ 1440; the caption of Fig. 7 gives
  864 ≤ t ≤ 1728 for the same criterion. "Limiting S to m − 1" (Sec. III): a
  node with m − 1 links to unlinked nodes is in a component of m nodes.
- **Defaults.** m0 = 24, m = 12, limit 700, preferential attachment: Fig. 1.
  The per-node part of the limit defaults to 0 (the ECA case of Fig. 1); the
  ICA case of Figs. 5 to 9 is limit 0 and per-node limit 5.
- **Cost.** The load of every node is recomputed after every link and every
  round of removals. The Fig. 1 run (7000 links, about 600 nodes) takes about
  6 seconds; the ICA run of Fig. 6 (30 000 links, 2500 nodes) was not
  attempted.

### 12.F.4 PM-156 Congestion-aware routing: version read; points left open

Source read: Echenique, Gómez-Gardeñes, Moreno, "Dynamics of jamming
transitions in complex networks", as arXiv cond-mat/0412053v1 (the only
arXiv version; the registry cites Europhys. Lett. 71, 325 (2005), whose page
at the publisher was not tried), all five pages, figures included.

- **Registry against source.** Consistent: a static network, the
  traffic-awareness parameter h and the packet creation rate p.
- **Points the paper leaves open, and the reading made.** (1) Source and
  destination are two different nodes, each uniform. (2) Which packet a node
  sends: the one that has waited longest. (3) Order of events: the step's
  packets are created, then all nodes choose from the same queue lengths, then
  all packets move. (4) Equal neighbours: one at random. (5) Eq. (1) is
  applied to the destination as to any other neighbour (d = 0), so a packet
  can pass by a congested destination when h < 1. (6) A packet is removed on
  arrival. (7) p is a whole number. (8) The order parameter is Eq. (2) over
  the second half of the run; the paper gives no observation time.
- **Own remark, used in the tests.** For h = 1 the node that has to send the
  largest share b of all packets (as creator or relay) congests when p b > 1,
  and just above that ρ = b − 1/p. The shares are computed exactly for this
  rule (`analytic.routing_sending_shares`).
- **Defaults.** p = 13 and h = 0.85 are the paper's congested example
  (Figs. 1, 3, 4) on its network of 11 174 nodes; on another network the same
  p can be far above or below the critical rate. The explanation gives the
  h = 1 threshold of the network at hand (up to 2000 nodes).

### 12.F.5 PM-156: runs on the paper's network (not part of the tests)

The paper uses the autonomous-system map of the Oregon route server of
25 May 2001 (11 174 nodes). The SNAP collection has the map of 26 May 2001
with the same number of nodes (oregon1_010526: 11 174 nodes, 23 409 links).
It is not part of this library, so the runs below were made once, by hand,
and no test depends on them. One run per entry, seed 1.

| h | p | steps | ρ over the second half | paper |
|---|---|---|---|---|
| 1 | 3 | 6000 | 0.001 (stationary, about 20 packets) | p_c = 3 |
| 1 | 4 | 6000 | 0.072 | Fig. 1(b): about 1000 packets at t = 4000; here 1000 at t = 3000 |
| 1 | 5 | 6000 | 0.117 | Fig. 2: about 0.10 |
| 1 | 10 | 6000 | 0.269 | about 0.26 |
| 1 | 20 | 6000 | 0.459 | about 0.45 |
| 1 | 30 | 6000 | 0.592 | about 0.60 |
| 0.85 | 8 | 40 000 | 0.000 (stationary, about 70 packets) | below p_c ≈ 9 |
| 0.85 | 9 | 40 000 | 0.054, rising (0.095 over the last quarter) | p_c ≈ 9 |
| 0.85 | 10 | 40 000 | 0.746 | jump to about 0.6 at p_c |
| 0.85 | 13 | 40 000 | 0.792 | Fig. 2 (h = 0.75, 0.95): about 0.7 |
| 0.85 | 20 | 10 000 | 0.875 | about 0.8 |
| 0.85 | 30 | 10 000 | 0.918 | about 0.88 |
| 0.5 | 7 | 40 000 | 0.000 | below p_c |
| 0.5 | 8 | 20 000 | 0.660 (congestion sets in near t = 10 000) | p_c ≈ 9 |
| 0.95 | 8 | 20 000 | 0.000 | below p_c |
| 0.95 | 9 | 40 000 | 0.013 (packets grow steadily, 1150 to 4900) | p_c ≈ 9 |
| 0.95 | 10 | 20 000 | 0.109, rising | above p_c |
| 0.95 | 20 | 20 000 | 0.861 | about 0.8 |

- The h = 1 threshold computed for this network is 3.11 packets per step
  (the busiest node sends a share 0.322 of all packets); 0.322 − 1/4 = 0.072
  is the measured ρ at p = 4.
- **Agreement.** p_c = 3 for h = 1 and the whole h = 1 curve of Fig. 2; a
  critical rate between 8 and 10 with an abrupt rise for h = 0.85 and 0.95.
- **Differences.** For h = 0.5 congestion appears at p = 8 here (not at 7),
  where the paper states p_c ≈ 9 for every h ≠ 1; its Fig. 2 shows the jumps
  between about 8 and 9. Above the jump ρ is 0.05 to 0.1 higher here than in
  Fig. 2. Near the critical rate congestion sets in only after thousands of
  steps, so the rate found depends on the length of the run, which the paper
  does not give.
- **Misprints or inconsistencies in the paper.** Fig. 1(c) labels its axis
  A × 10^5 and reaches 3 at t = 6000 with p = 13, but only 78 000 packets
  have been created by then; here A(6000) = 35 100, which matches the panel
  if the factor is 10^4, and matches Fig. 1(d). Fig. 4 (stated for h = 0.85
  and p = 13) shows A turning steep near t = 25 000; Fig. 1(c), for the same
  parameters, near t = 3000. Here p = 13 turns steep near t = 2000 and p = 9
  after t = 30 000.

### 12.F.6 Engineering

- Three rule kinds and three stepped engines, found through `RULE_ENGINES`:
  `EdgeChoiceRule` / `engines/e10_choice.py` (union-find; one step adds a
  block of links), `GrowthOverloadRule` / `engines/e7_growth.py` (its own
  serial load kernel, which also returns the sum of inverse distances and the
  largest component from the same searches; checked against the shared
  parallel kernel's convention in the tests through networkx),
  `PacketRoutingRule` / `engines/e9_routing.py` (a table of hop distances
  between all pairs, one byte each, so at most 20 000 nodes; queues as linked
  lists in arrays).
- Specs in `models/catalogue_overload.py`, explanations in
  `explain_overload.py`, analytic functions appended to `analytic.py`.
- Front end: nothing was changed. PM-124 and PM-189 run without a network
  and PM-189 and PM-156 need a time limit, which the existing form supports.
## 12.D biology package

Three rows run by engine E4: PM-163 and PM-265 (family A) and PM-312
(family L). All three were implemented from the paper the registry cites
(PM-265 from the authors' manuscript of it); none is blocked. None of the
three sources has a network, so all three run without one.

### 12.D.1 PM-163 Ross–Macdonald: the source says there is no single model

Source read: Smith, Battle, Hay, Barker, Scott, McKenzie, PLoS Pathogens
8(4), e1002588 (2012), the published open-access article, in full (text,
boxes, tables, both figures; not the bibliography or the supplement Text S1).

Registry row against source:

- The row names one model. The source is a historical review and states: "it
  would be useful to present 'The' Ross-Macdonald Model, but no canonical
  mathematical formulation exists". Its Box 7 lists four models "published as
  a Ross-Macdonald model". All four share the human equation
  dx/dt = m a b z (1 − x) − r x and differ in the mosquito equation.
- Implemented: the three that are ordinary differential equations, selected
  by the parameter `form`: Smith–McKenzie, dz/dt = a c x (e^(−g v) − z) − g z;
  Aron–May (first form), dz/dt = a x (1 − z) − g z; Anderson–May,
  dz/dt = a c x (1 − z) − g z.
- The default form is our choice and is marked as chosen. The reasons: its
  threshold is the R0 formula of the source's main text,
  R0 = m a² b c e^(−g v) / (g r); the source's equation for the inoculation
  rate, (1/g) dE/dt = c x (V − S E) − E, is this form rewritten; and its
  steady states fit the source's Fig. 1 (below). The owner may prefer another
  default or to treat the row as ambiguous.
- Not implemented: the delay differential equation of Aron and May, which the
  source calls "perhaps the best simple implementation". Engine E4 has no
  equations with delay. Its steady state is that of the Smith–McKenzie form
  with c = 1. The historical models of Boxes 3-6 are not implemented either.
- The row lists static and multilayer networks as substrates and "Aggregate"
  as interaction order. Every model in the source is one well-mixed
  population of humans and one of mosquitoes. No network version was invented.

Parameter values: the source gives none except the latent period v = 10, 15
and 20 days (Table 2) and R0 = 5 (Fig. 1). All other defaults are marked as
chosen. What fixes them:

- Table 2 (factor by which R0 falls when a parameter changes by 50% to 200%)
  is reproduced to the printed digits, all twenty entries, with the mosquito
  death rate g = 1/15 per day, which the table does not state. Its columns for
  g follow Box 8, where the number of mosquitoes per human is m = λ/g for a
  fixed emergence rate λ: the factor is (1 + change)² e^(change · g v), not the
  (1 + change) e^(change · g v) of the formula with m held fixed. Both are
  checked in the test.
- Fig. 1, read off the plots to about 0.01: for R0 = 5 the steady state is
  0.68 of the humans infected and 0.14 of the mosquitoes infectious; at
  R0 = 10 it is 0.83 and 0.155. In the Smith–McKenzie form the steady state
  depends on R0, a c / g and e^(−g v). The first pair fixes a c / g ≈ 0.9 and
  e^(−g v) ≈ 0.37 (g v = 1, so v = 15 days with g = 1/15); the second pair
  then comes out as 0.827 and 0.155. With the Anderson–May mosquito equation
  no choice gives both pairs (fitted to the first, it gives 0.88 at R0 = 10).
- The defaults a = 0.3 per day, b = 0.5, c = 0.2, r = 0.005 per day, m = 0.5
  and the start x(0) = 0.001 are ours within those constraints (R0 = 4.97).
  With them the epidemic of Fig. 1 (top left) is over after about two years,
  as in the figure; the time axis of the figure was not fitted further.

### 12.D.2 PM-265 Vaccination game: the source's game is static

Source read: Bauch and Earn, PNAS 101, 13391-13394 (2004), as the authors'
manuscript "revised for Proceedings of the National Academy of Sciences,
16 July 2004" (17 pages) from the repository of the University of Guelph
(hdl.handle.net/10214/14336), in full. The publisher's page answered with an
automated-access check, and PubMed Central (PMC516577) does not give out the
text. Equation numbers are the manuscript's; the printed article was not
compared.

Registry row against source:

- The row describes a continuous-time deterministic model on engine E4 with
  a static network. The source has two parts: a game with a closed-form
  solution (the uptake P* at which vaccinating and not vaccinating pay the
  same, Eq. 17) and an epidemic model (SIR with births, deaths and a share p
  of newborns vaccinated, Eqs. 7-11) used only at its steady state. Uptake
  never changes in time in the source. What runs on E4 is the epidemic model
  at a fixed uptake, by default P*; the game (Eqs. 6, 12, 15-18, Table 1) is
  in `unde.analytic`. Dynamics of uptake (imitation of better-paid
  strategies) are in later papers by the first author and were not used.
- The row's substrate is a static network. The source treats one well-mixed
  population and lists spread of risk perception "through social networks"
  as future work. No network version was invented.
- The row's parameters (perceived vaccine risk, R0) match: r and R0.

Choices that are ours, marked as such:

- The start of a run: the endemic state without vaccination, as if
  vaccination at the chosen uptake began at time 0. The source analyses
  steady states and gives no initial condition.
- f = 0.001: the source gives only "for childhood diseases, f < 0.001".
- R0 = 10 among the four values of the figures (2, 5, 10, 20).

Misprint in the manuscript: the dimensionless time is defined as τ = t/γ.
Eqs. 10-11 follow from Eqs. 7-8 with τ = γ t (time in mean infectious
periods, as the text says), which is what is used; the test compares the run
with Eqs. 7-9 in days.

Table 1 (payoff gain and change of uptake after a change of perceived risk,
four cases) was read from a text layer that scrambles the fractions. The four
closed forms as reconstructed agree with Eq. 6 evaluated directly, for all
combinations tried (test).

### 12.D.3 PM-312 Kinase cascade: the source gives no rate constants

Source read: Huang and Ferrell, PNAS 93, 10078-10083 (1996), the published
article, from the six page images held by PubMed Central (PMC38339), in
full. The publisher's PDF and PubMed Central's PDF answered with
automated-access checks; the page images are served without one. There is no
text layer, so every equation and number was read from the images.

Registry row against source:

- The row's substrate is a static network. The source's model is a set of
  22 well-mixed chemical species and ten enzyme reactions; it runs without a
  network.
- The row's parameters (enzyme concentrations, saturation constants) match:
  seven total concentrations and ten Michaelis constants.

What the source leaves open, and how it was settled:

- Rate constants. The source gives Km = (d + k)/a = 300 nM for every reaction
  and says that for steady states "it is the Km values rather than the
  individual rate constants that are pertinent". The steady state also
  depends on the ratios of the ten catalytic rates k, which the paper does
  not state (its "annotated copy of the Mathematica code" was not available).
  The most literal reading, all k equal, was tried first and reproduces the
  paper's central result, so the model is kept: Hill coefficients 1.003, 1.72
  and 4.87 against the printed 1.0, 1.7 and 4.9. The default k = 1 for all
  reactions is marked as chosen. The ratio d/k has no effect on the steady
  state (test); its default 1 is chosen.
- What "response" means. The coefficients above are for the free active
  forms (KKK*, KK-PP, K-PP). Counting the active forms bound in complexes as
  well gives 0.79, 1.52 and 4.82, which does not match; the free forms are
  what the model reports.
- The input. E1_tot is "varied over a wide range" with no single value; the
  default 0.01 nM is chosen.

Reproduced, with all k equal (tests assert the starred ones):

- Fig. 2 / Results: n_H = 1.0, 1.7, 4.9 (*); 13-fold and 2.5-fold rise of
  the input from 10% to 90% response for MAPKK and MAPK: 12.9 and 2.47 (*).
- Table 1, ends of the ranges: MAPKKK 0.6 and 15 nM give (0.94, 1.57, 3.78)
  and (1.02, 1.74, 5.07) against 0.9-1.0, 1.6-1.7, 3.8-5.1 (*); MAPKK 0.24
  and 6 µM give (1.00, 1.36, 2.38) and (1.00, 1.92, 9.06) against 1.0,
  1.4-1.9, 2.4-9.1 (*); MAPK 0.24 and 6 µM give MAPK 3.84 and 5.08 against
  3.8-5.1 (*); E2 gives 1.0, 1.7, 4.9 at both ends, as printed.
- Table 2, Km of one reaction at 60 and 1500 nM: rows 1, 2, 4 (*), 6, 7, 8,
  9 (*) and 10 agree with the printed ranges to 0.1 or better.

Not reproduced to the printed digit (not asserted in tests):

- "An 81-fold increase in stimulus is needed to drive the MAPKKK response
  from 10% maximal to 90% maximal": the rate equations give 79.9-fold
  (n_H = 1.003). 81 is the value of an exact Michaelis-Menten response.
- Table 1, row MAPKK P'ase (0.06-1.5 nM), column MAPKKK: printed 1.0-1.1;
  computed 1.00 at 0.06 nM falling to 0.95 at 1.5 nM. The other two columns
  of that row agree (1.57-1.74 and 3.79-5.07 against 1.6-1.7 and 3.8-5.1).
- Table 1, row MAPK P'ase (24-600 nM), column MAPK: printed 2.5-5.1;
  computed 2.50 at 600 nM, 4.56 at 24 nM and at most 4.93 in between (at
  80 nM).
- Table 2, row 3, column MAPK: printed 4.0-5.1, computed 3.89 at 60 nM and
  5.08 at 1500 nM. Row 5, column MAPKK: printed 1.3-2.4, computed 1.33 and
  2.33.
- Fig. 2B, absolute position of the curves: read off the figure, the inputs
  at 10% and 90% response are about 1.7 times those computed, for all three
  kinases alike (for example MAPK about 4.5·10⁻⁶ and 1.2·10⁻⁵ on the
  figure's axis against 3.0·10⁻⁶ and 7.3·10⁻⁶ µM computed). The figure does
  not print the unit of its axis and was read at low resolution. A common
  factor would follow if the catalytic rate of E1 were lower than the others;
  this was not pursued, since it does not change any Hill coefficient.
- Table 3 (one-step, processive phosphorylation) was not attempted: the
  source describes those variants in words only.

Misprints in the source: Eq. 2 writes the complex of KKK* and E2 as
"KKK·E2"; Eq. 10 writes "KK-PP·K P'ase" for the complex of K-PP and its
phosphatase; Eq. 29 lists "KKK*·K" and "KKK*·K-P" where the rate equations
have KKK*·KK and KKK*·KK-P. The rate equations Eqs. 11-28 themselves are
consistent with the reactions; the test compares the engine with them term
by term.

### 12.D.4 Engineering

- `OdeSystem` gained two optional fields: `method` (the method of SciPy's
  `solve_ivp`, default DOP853 as before) and `jac`. The kinase cascade is
  stiff and uses Radau. No existing system changes behaviour.
- Near a steady state the computed rates of the kinase cascade are rounding
  noise, and implicit solvers asked to follow it to the engine's tolerances
  took an unbounded number of steps in trials (LSODA, BDF and Radau all did
  at some inputs). The system therefore returns exactly zero rates once
  every rate is below 10⁻¹³ of the reaction rates it is the balance of. A run
  then stays exactly constant; changes slower than that are not followed.
- The vaccination model integrates the logarithm of the infectious share,
  which falls by orders of magnitude between outbreaks.
- Front end: none of the three needs a change to be usable. The parameters
  `Km` and `kcat` of PM-312 are lists of ten numbers; `form` (PM-163) and
  `uptake` (PM-265) are choices.
## 12.C opinion2 package

Three models of family H, all implemented: PM-313, PM-314, PM-236. The trial
scripts and their outputs are kept outside the repository.

### 12.C.1 PM-313 Attraction-repulsion: no network in the source; arXiv version read; what was reproduced

- **Source read.** The journal page (pnas.org) refused automated access
  (HTTP 403) and the PubMed Central copy that `source_access.json` lists
  answered with an automated-access check. The model was read from the
  authors' arXiv version, arXiv:2103.06492v2 (14 June 2021), which contains
  the Supplementary Materials with the formal specification. Differences from
  the journal text are unknown.
- **Registry against source.** The row claims a static network. The source
  has none: "a random actor selects another actor uniformly at random". The
  model is implemented without a network. (The source names a grid of
  locations only as a possible extension.) The row's engine is E1 with a
  continuous state; a new rule kind on E1 carries it (12.C.4).
- **Scope.** One ideological dimension, with the self-interest intervention
  (probability P). Not implemented: several dimensions with one exposure
  each, the external shock, survey-based starting positions, the stochastic
  repulsion rule of the supplement.
- **Reproduced** (defaults of Table 1; 20 runs per value, kernel-level trial):
  mean polarization after 10^6 turns 0.234, 0.248, 0.236, 0.026, 0.007, 0, 0, 0
  for T = 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.95 (after 2.5 x 10^6
  turns 0.243, 0.250, 0.246, 0.029, 0.008, 0, 0, 0). This is the picture of
  Figs. 1 and 3: extreme polarization for T <= 0.25, small but non-zero for
  0.35 and 0.45, convergence from 0.55. At T = 0.25 single runs differ in
  speed (after 10^6 turns between 0.11 and 0.25), as the source's "boundary"
  remark says. Self-interest (Fig. 7, T = 0.25, 2 x 10^6 turns): 0.246, 0.111,
  0.049, 0.039 for P = 0, 1%, 5%, 10%: "roughly halved" at 1% and near the
  starting variance (about 0.036) from 4%. Exposure at T = 0.25: 0.019, 0.047,
  0.246, 0.247 for E = 0.02, 0.05, 0.1, 0.3. The verification tests assert the
  tolerance regimes and the self-interest statements with wide margins; no
  number is read from a figure.
- **Not attempted.** Figs. 4-6, 8, 9 as figures (parameter sweeps, two
  dimensions, shocks).
- **Detail.** Convergence at high tolerance is geometric, so positions agree
  only to rounding and the run does not end by itself; the engine's exact
  end test covers the cases all-identical and all-at-0-or-1.

### 12.C.2 PM-314 Weighted median: arXiv version read; the rule is complete; Fig. 4 and the Fig. 3 caption

- **Source read.** The publisher's PDF (link.aps.org) was refused (HTTP 403).
  Read: the authors' arXiv version arXiv:1909.06474v9 (17 December 2022,
  under the title "Rethinking the Micro-Foundation of Opinion Dynamics: Rich
  Consequences of the Weighted-Median Mechanism"), main text, methods and
  supplement. It is dated after the journal article; differences from the
  journal text are unknown.
- **Registry against source.** The row fits: a node adopts the weighted
  median of the opinions it listens to; one random node per time step. The
  row's "stochastic" is the random choice of the node; the update itself is
  deterministic.
- **The rule is complete.** Definition 2 of the supplement settles the only
  open case (a non-unique median: the one closest to the node's own opinion).
  Implemented with link weights taken from the network (1 without weights)
  and a self weight per node (default 1: Fig. 3, "uniformly assigns weights
  to all their neighbors including themself").
- **Not implemented: the random link weights of Sec. 3.3.** "Each link is
  assigned a weight independently randomly sampled from the uniform
  distribution on [0, 1]", then rows are normalised. For a bilateral link the
  text does not say whether its two directions get one weight or two. This is
  set-up of the paper's experiments, not part of the rule, so it is left to
  the user's network; the model accepts weighted directed networks and a
  self weight per node.
- **Fig. 4 not reproduced exactly; not asserted.** Trial (1000 runs per
  point; Watts-Strogatz networks from the library's generator, rewiring
  probability 1, k links per node before rewiring, an independent uniform
  weight for each direction of each link and for each self loop; exact
  equilibrium test): share of runs ending in consensus

  | k | n = 10 | 20 | 30 | 50 | 100 |
  |---|---|---|---|---|---|
  | 4 | 0.231 | 0.005 | 0 | 0 | 0 |
  | 6 | 0.789 | 0.301 | 0.111 | 0.016 | 0 |
  | 8 | 0.991 | 0.731 | 0.561 | 0.359 | 0.123 |

  The figure labels its curves "average degree = 3, 5, 7, 9", odd numbers
  that a Watts-Strogatz network cannot have unless the self loop is counted.
  Read that way (degree 9 = k 8) the curve of Fig. 4(a) is close: about 0.5,
  0.3, 0.13 at n = 30, 50, 100 read from the figure against 0.56, 0.36, 0.12.
  Fig. 4(d) (n = 30, rewiring probability 1) shows about 0.29, 0.63, 0.80 for
  "average degree" 9, 11, 13; the trial gives 0.56, 0.86, 0.94 for k = 8, 10,
  12, and the figure's own two panels disagree at degree 9, n = 30 (about 0.5
  in panel a, 0.29 in panel d). For rewiring probability 0, 0.3, 0.6, 1 and
  k = 8 the trial gives 0.007, 0.49, 0.55, 0.56. The qualitative statements
  (consensus rarer in larger and in more clustered networks) hold; the test
  asserts the first with k = 8 and n = 10, 30, 100.
- **Fig. 3 caption.** "After 5000 time steps, the evolution reaches an
  equilibrium" on a 30 x 30 lattice. With one node updated per time step, 20
  trial runs needed between 7,700 and 16,200 turns (mean 11,400) until every
  node held its weighted median; about 220 distinct opinions remained. After
  5,000 turns a 900-node lattice has not yet given every node a turn. Not
  asserted.
- **Not attempted.** Figs. 5 and 6 (scale-free networks of 2,000 to 5,000
  nodes, degree distributions by opinion class), the empirical analysis of
  Sec. 2.2, the comparison models.

### 12.C.3 PM-236 Argument exchange: no network in the source; Fig. 3A and 3B reproduced, 3C in part; the measure of Fig. 3B

- **Source read.** The published open-access article (PLoS ONE), Secs. 1.1
  to 1.3 including the formal model with Eqs. 1-3 (read from the page
  images, since the text layer drops the equations) and Figs. 2-3. Not read:
  the laboratory experiment (Sec. 2 onwards) and Supporting Information S1
  (the comparison models of Fig. 1).
- **Registry against source.** The row claims a static network; the source
  has none: the partner is drawn from all other agents with probability
  proportional to similarity^h. Implemented without a network. The row's key
  parameters (homophily strength, argument memory) are h and S.
- **Left open by the source, and what was chosen.** (1) The order in which an
  agent's starting arguments count as heard: random here. (2) h = 0 with a
  partner at similarity 0 (0^0): every partner equally likely, the meaning of
  "no homophily". (3) An agent all of whose possible partners are at
  similarity 0 (Eq. 3 is 0/0): the agent does nothing; this can only happen
  once all agents sit at -1 or +1. None of these changes the results below.
- **When a run ends.** The source iterates "until the system reaches
  equilibrium" and defines the split equilibrium as two groups whose members
  "agree on opinions and arguments". Opinions can no longer change much
  earlier, as soon as every agent holds arguments of one sign only. Both
  moments are reported. With the earlier moment as the end, the event counts
  of Fig. 3C would be off by a factor of about 150 (2,800 against 430,000 at
  h = 8); with the source's definition they agree at h = 8 and 7 (below).
- **Fig. 3A and 3B reproduced** (N = 20, P = C = 20, S = 6, uniform start; trial
  kernel written separately from the engine, with the source's recency
  vector; runs to the source's equilibrium):

  | h | runs | share split | Fig. 3A | events to equilibrium, split runs | Fig. 3C | largest variance of pairwise distances | Fig. 3B |
  |---|---|---|---|---|---|---|---|
  | 8 | 300 | 0.720 | 0.72 | 454,000 | 430,000 | 0.886 | 0.88 |
  | 7 | 300 | 0.577 | 0.58 | 534,000 | 570,000 | 0.785 | 0.79 |
  | 6 | 120 | 0.325 | 0.365 | 572,000 | 750,000 | 0.641 | 0.66 |
  | 5 | 120 | 0.133 | 0.12 | 491,000 | 1,470,000 | 0.483 | 0.51 |
  | 4 | 120 | 0.067 | 0.025 | 214,000 | 2,900,000 | 0.407 | 0.41 |
  | 3 | 120 | 0 | 0.002 (1 of 500) | - | - | 0.339 | 0.36 |
  | 1 | 120 | 0 | 0 | - | - | 0.307 | 0.33 |

  Figure values were read from the bars and are good to about two digits.
  The share of split runs (Fig. 3A) and the largest bi-polarization (Fig. 3B)
  agree for every h within sampling error, except that 8 of 120 runs split at
  h = 4 where the figure shows about 2.5% (chance of 8 or more: about 1%).
- **Fig. 3C reproduced for h = 7 and 8 only.** The mean number of events
  until equilibrium in runs that split agrees at h = 8 and 7, and is below
  the figure at h = 6 (by a quarter), h = 5 (a third of it) and h = 4 (a
  fourteenth). In the trial every split formed early (opinions were fixed
  after 1,600 to 2,800 events on average, at every h), and the time afterwards,
  spent agreeing on arguments inside each camp, does not depend on h. The
  figure's rise towards small h would need some runs that split late, after
  millions of events; none occurred in the 39, 16 and 8 split runs of the
  trial at h = 6, 5, 4, against roughly 180, 60 and 12 in the source. Whether
  such late splits exist at a rate too low for the trial to see, or the
  source's program differs in a detail, is not known. Nothing about Fig. 3C
  is asserted in a test.
  The default set-up (Fig. 2: N = 100, P = C = 30, S = 10, h = 9, five
  arguments of each sign) gave a full split after 30,600 events in the first
  run tried; the source says "after about 30,000 events".
- **Text against figure: the measure of bi-polarization.** Sec. 1.3.4 defines
  it as "the standard deviation of the distribution of pairwise opinion
  distances" with maximum one. The starting level in Fig. 3B is about 0.32.
  For the uniform start the standard deviation is 0.547 and the variance
  0.303 (300 trial runs); the largest values per run likewise match the
  figure as variances (table above; as standard deviations they would be
  0.934 and 0.871). Both have maximum 1. So Fig. 3B plots the variance, or
  the text misnames it. The engine reports the standard deviation, as the
  text says; its square is the figure's quantity.
- **Not implemented.** The version without forgetting (used for the
  laboratory setting) and the comparison models.

### 12.C.4 Engineering

- New rule kind `OpinionUpdateRule` ("opinion-update") on E1 with the engine
  `e1_opinion.py`, found through `RULE_ENGINES`: continuous opinions, one
  randomly chosen agent updated per turn; `update` selects
  attraction-repulsion (no network) or weighted-median (static network,
  directed and weighted accepted). One step is N turns. E1 now has
  implementations for eleven rule kinds.
- PM-236 is a rule set of the agent engine (`e12_argument.py`, model
  "argument-exchange" of `AgentRule`); no engine change.
- Specs are in `models/catalogue_opinion2.py`, explain text in
  `explain_opinion2.py`, analytic helpers at the end of `analytic.py`.
- A run of PM-236 to the source's equilibrium can take 10^7 events (agreement
  on arguments inside a camp is slow drift); the agent engine's default limit
  of 1,000 steps ends it earlier, with the split or consensus of opinions
  already reported.
- Front end: nothing is required. PM-314's self weight per node and weighted
  directed networks need an uploaded network or Python; starting opinions as
  a list are Python only.
## 12.B walks2 package

Three rows about walks: PM-204 and PM-033 (engine E3) and PM-168 (engine E1).
All three were implemented from the authors' arXiv versions of the papers the
registry cites; none is blocked. The copies are the ones listed in
`source_access.json`; each was read in full.

### 12.B.1 PM-204 Extreme events of random walkers: fixed number of walkers only; start and run length not in the source

Source read: Kishore, Santhanam, Amritkar, Phys. Rev. Lett. 106, 188701
(2011), as arXiv:1102.1789v1 (the only arXiv version; five pages, all read).

Registry row against source: consistent. The row's parameters (number of
walkers, threshold in standard deviations) are the source's W and m. The row
files the model under engine E3 (linear operator); the state is a count of
walkers per node moved by sampling, so it runs on a stepped engine registered
under E3 for a new rule kind (`walker-load`), not on the matrix code.

Implemented: W independent walkers doing the standard random walk (transition
probability A_ij / K_i), and for every node the events 'load above
q = <f> + m σ' with <f> = W K / 2E and σ² = W (K / 2E)(1 − K / 2E) (Eqs. 2–4,
8–9 with Δ = 0).

Not implemented, because the source does not state the rules:

- A fluctuating number of walkers (Eqs. 5–7, Fig. 1b–c). The source says the
  total is uniformly distributed on [W − Δ, W + Δ]; it does not say when it
  is redrawn or where walkers are added and removed.
- Walkers on shortest paths (Fig. 4, β ≈ 0.94). How source–destination pairs
  are drawn, how many walkers travel at once and what happens on arrival is
  not stated.
- The scaling collapse of Eq. 10 is an empirical fit; it is not used.

Left open by the source, and what is done:

- Initial positions ('a new set of randomly chosen initial conditions'). A
  choice parameter: `stationary` (each walker on a node drawn with probability
  K / 2E; the default, marked as chosen) or `uniform`. With the stationary
  start Eq. 9 holds at every step exactly.
- Length of a run and any discarded transient: not stated. A run stops at the
  step limit (1000 steps unless set); events are counted from step 1.
- The parameter is the number of walkers per link, W/E, so that the source's
  W = 2E (Fig. 1 caption) can be the default on any network; W is rounded.

Misprint: Eq. 9 writes the incomplete Beta function as
I_p(⌊q⌋ + 1, w − ⌊q⌋); the second argument is W − ⌊q⌋ (the test compares
with that form). The sentence after Eq. 9 refers to 'Eq. 1' where Eq. 9 is
meant.

Reproduced: the event probability by degree on a Barabási–Albert network
(3000 nodes, W = 2E, m = 4) agrees with Eq. 9 within sampling error; the
central result (nodes with K < 20 have events more often than nodes with
K > 100) holds in the formula with the figure's numbers (E = 19815) and in
the simulation; mean recurrence time 1 / F(K) at m = 2. On a
Barabási–Albert network with the source's size (5000 nodes, W = 39 980) one
run of 1000 steps gave an event rate of 0.000598 per node and step. Not
reproduced because not attempted: the source's own network (degree exponent
2.2, N = 5000, E = 19815) could not be built with the package's
`power_law_configuration` generator, which did not return for exponent 2.2
(see 12.B.4); Figs. 2–4 as figures.

### 12.B.2 PM-033 Fractional diffusion: arXiv copy posted after the journal article; which of the paper's processes is the model

Source read: Riascos, Mateos, Phys. Rev. E 90, 032809 (2014), as
arXiv:1506.06167v1 (the only arXiv version, dated 19 June 2015, after the
journal article; eight pages, all read; the Supplementary Material it cites
was not available and not needed).

Registry row against source: the row describes a deterministic,
continuous-time, continuous-state model with one parameter γ; that is the
source's Eq. 3, dψ/dt = −L^γ ψ, which is the main rule. The source spends
most of its length on the random walk the fractional Laplacian defines
(Eq. 6), which is offered as the variants `walker` (sampled, the source's
Fig. 2) and `distribution` (its master equation iterated). The
continuous-time walk of Eq. 18, whose generator is I − W^(γ) and not L^γ, is
not a variant; its return probability (Eq. 19) and the global time (Eq. 23)
are functions in `unde.analytic`.

Default: the source prefers no value of γ. 0.5 is marked as chosen (one of
the values of Figs. 2–3, and the one with a closed form below Eq. 20). γ = 1
is allowed although Eq. 3 states 0 < γ < 1, because the source itself uses it
as the reference case.

Checked against the source: Eq. 13 (ring, exact to rounding), Eqs. 12 and 15,
Eq. 16 (approached as the ring grows: largest relative difference over
distances 1–5 below 1 % at 601 nodes), the exponent −(1 + 2γ) of Eq. 17,
Eq. 7, the closed forms below Eq. 20 (exp(−t) I0(t) at γ = 1 and
I0(πt/2) − L0(πt/2) at γ = 1/2, on a ring of 601 nodes), Eq. 23 as Kemeny's
constant. Not reproduced because not attempted: Figs. 3 and 4 at their size of
5000 nodes (only the direction of the effect is asserted, on 300 nodes; on a
ring of 2001 nodes the global time falls from 333.5 at γ = 1 to 1.25 at
γ = 0.25).

Engineering: L^γ needs a full eigendecomposition (O(N³)) and a weight for
every pair of nodes; the rule is limited to 5000 nodes, as PM-030 is.

### 12.B.3 PM-168 Self-avoiding walk: two walks in the source; its formulas reproduce only with a fixed degree sequence

Source read: Herrero, Phys. Rev. E 71, 016103 (2005), as
arXiv:cond-mat/0412658v1 (the only arXiv version; nine pages, all read).

Registry row against source: the row ('walk that never revisits a node', no
parameters) fits both growing walks of the source's Sec. II. The kinetic
growth walk is the main rule and the non-reversal walk a variant. The row is
filed under E1 with a walker instead of node states (already noted in 4.2); it
runs on a stepped engine registered under E1 for a new rule kind.

Left open by the source, and what is done:

- Whether the self-intersection length counts the step that fails. The length
  reported is the number of steps made (one less than the other reading).
- What a non-reversal walker does on a node with a single neighbour. The
  source's networks have a smallest degree of at least 3, so the case does not
  arise there; such networks are refused for that variant.
- How the degree sequence of the networks is fixed. The source says 'once
  defined the number of nodes N_k with degree k' and gives no cut-off. This
  matters for its formulas, not for the walk. With N_k = N P(k) rounded
  (largest degree 87 at N = 26 000, γ = 3, k0 = 3) the source's results are
  reproduced: mean self-intersection length 167.4 against 165.4 from Eq. 17,
  relative spread 0.525 against the stated 0.52; mean attrition length 1348
  against 1309 from Eq. 23 (k0 = 3, N = 26 000), 370 against 375
  (N = 3300), 932 against 919 (k0 = 5, N = 3300). With degrees drawn
  independently from P(k) with no cut-off (largest degrees 370 to 1300 at the
  same size) the simulated means were 3 to 15 % above Eq. 17 and 11 to 58 %
  above Eq. 23, as expected when a few very large hubs break the assumption of
  uncorrelated degrees. The tests use the fixed sequence and say so.
- For k0 = 9 simulated attrition lengths were 7 % (N = 3300) and 17 %
  (N = 26 000) above Eq. 23; the source reports the same direction
  ('increases with N slightly faster than the analytical result') and this is
  not asserted.

Not implemented: enumeration of all self-avoiding walks of a given length
(s_n, Eq. 5; available as the connective constant of Eq. 6 only), and the
end-to-end separation of Fig. 2 as an ensemble average (a single run reports
the separation along its walk).

### 12.B.4 Engineering

- New rule kinds `walker-load` (engine code E3, `engines/e3_walkers.py`) and
  `self-avoiding-walk` (engine code E1, `engines/e1_avoid.py`), both stepped
  engines found through `RULE_ENGINES`. The linear rule gained the reweighting
  `fractional-laplacian` (`engines/walk_weights.py`); nothing else in the E3
  engine changed.
- `substrates.power_law_configuration` did not return within 60 s for
  (n = 400, γ = 3, k_min = 3), (n = 3300, γ = 3, k_min = 3) and (n = 1500,
  γ = 2.2, k_min = 3). It uses igraph's `configuration_simple` method, which
  redraws the whole graph until it has no double link or self-link. Not
  changed here; the tests of PM-168 build their networks with igraph's
  Viger–Latapy method instead, and those of PM-204 use Barabási–Albert
  networks.
- On a machine shared with other processes the dense eigendecomposition was
  two hundred times slower with the default number of BLAS threads than with
  one thread (601 nodes: 11 s against 0.05 s). The tests were timed with
  `OPENBLAS_NUM_THREADS=1`.
- The web interface needs no change to run the three models. It shows the
  self-avoiding walk through node states (unvisited, visited, walker) and the
  walker loads as two node states; it has no display of the load itself.

## 13. Found while extending the catalogue (batch 10)

Entries are numbered by package: 13.A epidemic, 13.B transients, 13.C activity, 13.D social, 13.E mobility, 13.F bistable. The sections appear in the order the packages were merged.

## 13.C activity package

Three rows filed under engine E5: PM-195, PM-228 and PM-242. All three were
implemented from the authors' arXiv versions of the papers the registry cites;
none is blocked. None of the three is listed in `source_access.json`; the
arXiv copies were found by title search on arXiv. The publisher's texts of the
two PNAS papers could not be fetched (PubMed Central gave no full text for
PMC2077036; Europe PMC answered HTTP 403 to the request for the PDF of
PMC2077036 and of PMC2587567 and HTTP 500 to the request for the XML of the
former; the publisher's site was not tried), so the preprints were not
compared with the journal versions.

### 13.C.1 PM-195 Novelty-decay attention model: Eq. 3 of the source does not follow from its model; kept, for the owner to decide

Source read: Wu and Huberman, Proc. Natl. Acad. Sci. USA 104, 17599 (2007),
as arXiv:0704.1158v1 (the only arXiv version; nine pages, all read).

Registry row against source: consistent in substance. The row lists 'novelty
decay function, growth noise', which are the source's r_t and X_t. The row
files the model under engine E5 (point processes) with a count state in
discrete time; the source's model is a multiplicative recursion for one real
number with no events and no network (section 4.3 already questions the
engine). It runs on a stepped engine registered under E5 for a new rule kind
(`discounted-growth`), without a network, as the source defines it.

Implemented: N_t = (1 + r_t X_t) N_(t-1), X_t independent and positive with
mean μ and variance σ², r_t = exp(−a (t^b − 1)) with the source's fitted
a = b = 0.4 (the source prints r_t ∼ exp(−0.4 t^0.4) 'up to a constant scale'
with r_1 normalised to 1).

Error in the source (preprint): Eq. 3 gives the variance of
log N_t − log N_0 = Σ r_s X_s as σ² Σ r_s. For independent X_s it is
σ² Σ r_s². Consequences:

- The source's test of the model, 'a straight line passing through the origin
  with slope μ/σ²' when the mean of the log growth is plotted against its
  variance (Fig. 2, slope 6.947), does not follow from the model as stated.
  The exact ratio mean / variance is (μ/σ²) Σ r_s / Σ r_s²: it equals μ/σ² at
  t = 1 and, with the fitted decay, is 1.35 times that at t = 10, 2.17 times
  at t = 60, 2.66 times at t = 120 and 3.93 times at t = 1440. The plot is a
  curve that steepens, for any distribution of X.
- Simulated with the defaults (4000 runs of 1440 steps): mean log growth 2.80,
  variance 0.090, ratio 31.1, against the 6.947 the source's Eq. 3 would give.
  No test asserts the source's line.
- The default `mean_to_variance = 6.947` is the source's statement that the
  slope of Fig. 2 is μ/σ². Given the above, whether the data's slope is μ/σ²
  is uncertain; the value is kept as the source's and the spec says so.
- A different model would make Eq. 3 exact: one in which the discount scales
  the mean and the variance of each step's term by r_t (for instance a
  process with independent increments run on the clock Σ r_s). That is not
  what the source writes (it writes r_t X_t with i.i.d. X_t), and it was not
  implemented.

Why the model was kept: the recursion is stated in full, the failure is an
algebra slip that no reading of the open points changes, and the model's
other statement (log growth approximately normal, so N_t approximately
log-normal) holds. This is the case of PM-104 in D-050 (rule stated in full,
a published result does not follow from it), not that of PM-239 or PM-238
(open rules, reading chosen by fit). If the owner reads D-050 more strictly,
because the distribution of X is open and Fig. 2 is not reproduced, the model
should be blocked; the decision is the owner's.

Left open by the source, and what is done:

- The distribution of X ('positive i.i.d. random variables with mean μ and
  variance σ²'). A choice parameter: `gamma` (default, marked as chosen) or
  `lognormal`.
- μ itself: only μ/σ² is given. Default 0.06, marked as chosen: with the
  fitted decay it gives a mean log growth of about 2.9 over 1440 steps, the
  range of the vertical axis of Fig. 2. An estimate from a figure axis.
- N_0: not given; default 1, marked as chosen.

Reproduced: the half-life of Eq. 5, 69.0 minutes for a = b = 0.4 (the source:
'τ = 69 minutes').

Measured, not asserted: with the defaults the log growth after 1440 steps is
only roughly normal: skewness 0.31 and excess kurtosis 0.24 with gamma noise
(Kolmogorov–Smirnov p = 0.03 for 4000 runs), skewness 0.71 and excess kurtosis
1.66 with log-normal noise (p < 10⁻⁷). The sum is dominated by the first few
dozen terms, in which the novelty is still large. The source reports p-values
of 0.09 and 0.56 for its data.

Not implemented: nothing of the source's data analysis (the digg.com data are
not available); the estimate of r_t from data (Eq. 4) is a property of data,
not of the model.

### 13.C.2 PM-228 Cascading Poisson activity model: the profiles are data-fitted and shown only as figures

Source read: Malmgren, Stouffer, Motter, Amaral, Proc. Natl. Acad. Sci. USA
105, 18153 (2008), as arXiv:0901.0585v1 (the only arXiv version; main text,
methods and figure captions, all read). The Supporting Information, to which
the text refers for preprocessing, the null model, the hypothesis test and
the fitting heuristics, is not part of the arXiv file and was not read.

Registry row against source: consistent. 'A slow periodic Poisson process
starts sessions of rapid activity' is the source's model; the row's
parameters (session rate profile, in-session rate, session length) are
p_w(t), p_d(t) and N_w; ρ_a; p(N_a). The row has no network and neither has
the source.

Implemented: the cascading non-homogeneous Poisson process of the section
'Model': primary rate ρ(t) = N_w p_d(t) p_w(t) with a period of one week
(Eq. 1); each primary event starts an active interval of N_a further events
at rate ρ_a, N_a drawn from p(N_a); the primary process is off during an
active interval (the source: 'the active intervals are non-overlapping' and
'once the N_a events have occurred ... the activity of the individual is
again governed by the primary process').

Parameters:

- N_w = 15.0 per week and ρ_a = 3.8 per hour are the source's values for
  User 2650 (Fig. 3).
- p_w(t), p_d(t) and p(N_a) are fitted by the source to each user without a
  functional form and shown only as histograms (Fig. 3 A–C); no numbers are
  printed. The defaults are marked as chosen: equal weekdays and an empty
  weekend; a flat day from 9:00 to 17:00 (the source expects 'the same 8-hour
  periods of the day'); and p(N_a) = (0.4, 0.4, 0.2), the make-up of the five
  active intervals drawn in the schematic Fig. 1E. They are not the source's
  fitted values.
- The rate is constant within each division of the day, as in the source's
  binned p_d(t); the number of divisions is the length of the list given.

Not reproduced, because it needs the e-mail records (394 users, not
available) and the Supporting Information: the agreement between model and
data (Fig. 4), the p-values (Fig. 5: rejected for 1 user of 394, the
power-law null model for 344), and the fitting by simulated annealing, which
is a procedure for data and not part of the model. No test asserts any of
these.

Measured, not asserted: with the default profiles the distribution of gaps
between events of a run of 3000 weeks spans 10⁻³ to 10² hours; between 0.25
and 100 hours the log-binned density falls with a fitted slope of −1.36 (the
source reports an approximate τ⁻¹ decay for the data). The box-shaped default
profile gives separate humps for gaps within a day, overnight and over the
weekend.

Note on N_w: the source's footnote says that calling N_w the number of active
intervals per week assumes that little time is spent in them. With the
defaults an active interval lasts 0.8 / 3.8 = 0.21 hours on average against a
mean wait of 2.7 working hours, and a run has 13.97 active intervals per week,
not 15 (three runs of 1000 weeks: 13.995, 13.949, 14.024).

### 13.C.3 PM-242 Galves–Löcherbach neuron network: the source defines a class; one member is implemented

Source read: Galves and Löcherbach, J. Stat. Phys. 151, 896–921 (2013), as
arXiv:1212.5505v3 (the third arXiv version, 19 February 2013; 29 pages).
Sections 1 to 3 (the model, the conditions, the three theorems, the remarks
and the example) were read in full; the proofs (Sections 4 to 6) in part.

Registry row against source: consistent. 'Each neuron spikes at a rate set by
the inputs received since its own last spike', binary state, discrete time,
synaptic weights and a spiking function are the source's Eqs. 2.1–2.4. The
row files the model under E5; it is a discrete-time chain with all neurons
updated at once, and runs on a stepped engine registered under E5 for a new
rule kind (`spike-chain`).

The source is a mathematical paper. It fixes the form
P(X_t(i) = 1 | past) = φ_i(Σ_j W_(j→i) Σ_(s = L..t−1) g_j(t − s) X_s(j), t − L)
and leaves the functions φ_i and g_j free, subject to conditions
(Lipschitz φ, a lower bound δ, summability). It gives no numerical example and
no simulation. Implemented, and marked as the implementers' choice in the
spec:

- φ the same for all neurons and a function of the accumulated input only (as
  in the source's Section 3 and Theorem 2): φ(u) = min(1, max(δ, δ + γ u)).
  It is Lipschitz with constant γ (condition 2.5) and bounded below by δ
  (condition 2.6).
- g the same for all neurons: g(s) = leak^(s−1). leak = 1 is the source's
  g ≡ 1 (Remark 1, Example 1) and is the default; values below 1 give the
  summable kernels of Theorem 2.
- Defaults δ = 0.1 and γ = 0.2: arbitrary, there being no numbers in the
  source.
- Start of a run: the source's chain is stationary on all of ℤ. A run starts
  at step 0 with every neuron's memory empty, as if all had just spiked.

Not implemented: φ depending on the time since the last spike (the second
argument in Eq. 2.4), neuron-specific φ_i and g_j, a countably infinite set of
neurons, the perfect simulation of Remark 2.

Checked against the source: Theorem 3 (covariance of successive inter-spike
intervals at most (3/δ²) N (1 − δ)^√N on a critical directed random graph).
For N = 100, ϑ = 1, δ = 0.6, γ = 0.4 the bound is 0.087; the largest measured
covariance of any neuron over 60 000 steps is 0.017 and the mean over neurons
0.0006, which is the size of the measurement error. The check is weak: on such a graph most neurons get
their input from neurons whose spike trains are independent of the neuron's
own past, so their successive intervals are independent and the true
covariance is 0; and the bound is informative only for large δ (for the
default δ = 0.1 and N = 100 it is 10⁴). Whether the graph used is in the
theorem's 'good' set cannot be checked; the theorem bounds the probability of
the complement by e^(2ϑ)/√N, which is 0.74 here. The model's main checks are
the recomputation of Eq. 2.4 from the recorded spike trains and an exact
Markov-chain calculation for a driven neuron.

### 13.C.4 Engineering

- Three new rule kinds, all stepped engines in `engines/e5_activity.py` found
  through `RULE_ENGINES`: `discounted-growth`, `cascading-poisson` and
  `spike-chain`. The existing point-process engine is unchanged. The first
  two run without a network; the third on a static graph, directed or not,
  with or without weights.
- The web interface needs no change to run the three models. It shows PM-195
  and PM-228 as time series only (the event list of PM-228 is in the stored
  result, not drawn), and PM-242 through two node states. The weekly and
  daily profiles and the burst sizes of PM-228 are list parameters, for which
  the interface has an input field; it was not tried in a browser here.
## 13.D social2 package

Models PM-315 (engine E12 in the registry), PM-270 (E1), PM-269 (E2). One was
implemented (PM-270) and two are blocked.
(Note of 2026-12-12: PM-315 was implemented later; see 14.G.)

### 13.D.1 PM-270 Cultural market model: implemented; the paper's numbers could not be attempted

Source read in full: Krumme, Cebrian, Pickard, Pentland, PLoS ONE 7(5), e33785
(2012), the published open-access article (six pages). Its supporting figures
S1 to S4 were not obtained; their captions are in the article.

- The rule is stated in full in "Model Description: Pólya Urn": a listen
  picks song i with probability V_i (D_i + α A_i) / Σ_j V_j (D_j + α A_j) and
  downloads it with probability q_i; in the independent condition the
  probability is V_i A_i / Σ_j V_j A_j. That is what is implemented, with the
  two measures of "Inequality and Unpredictability".
- **The paper's numbers were not attempted.** Table 1 (inequality 0.52 and
  unpredictability 0.012 at α = 200; 0.22 and 0.005 without social signal),
  Figs. 4 and 5 and the long-run values (51 downloads per 100 listens after
  100 000 listens) were computed with the appeals A_i, qualities q_i and
  availabilities V of the 48 songs of the MusicLab experiment. The paper does
  not print them: they appear as points in Fig. 1 and bars in Fig. 2. The data
  archive the paper names (opr.princeton.edu/archive/cm) answered plain
  requests with an automated-access check (HTTP 403). No test asserts any of
  these numbers. For the record, with the defaults below (all songs equal) one
  run of 8 worlds gave inequality 0.28 and unpredictability 0.012 with social
  signal, and 0.12 and 0.005 without; these are not the paper's inputs, so
  the agreement of the two unpredictability values means little, and the
  inequality values differ from the paper's.
- Defaults from the source: α = 200, 48 songs, 8 worlds, 2500 listens (all
  Experiment 2), the social condition. Defaults chosen here, because the
  source does not print the values: appeal equal for all songs; quality 0.4
  for all songs (the source's overall ratio, about 1000 downloads in 2500
  listens); availability equal for all places. Each is marked as chosen in
  the spec. With these defaults the model shows the reinforcement of early
  leaders but not the paper's interplay of appeal, quality and position; a
  user has to supply the three lists for that.
- Left open by the source and decided here: (1) how songs with equal download
  counts are ordered: they keep their order, a song moves up only past songs
  with fewer downloads; (2) the order before the first download: random, per
  world; (3) in the independent condition "songs were shown in random order":
  the order is drawn anew for every listen, since the model has listens and
  no listeners. None of the three has any effect while every place is equally
  available, which is the default.
- Not implemented: Experiment 1 (songs in a 16 × 3 grid, α = 900). The source
  does not say how songs are placed in the grid in the model.
- Registry against source: the row lists a static network; the source has
  none, and the model runs without a network. The row's parameters (item
  appeal, item quality, strength of the popularity signal) are the source's
  A_i, q_i and α; the source also has the availability of screen positions,
  which the row does not mention.
- Verification (`tests/verification/test_batch10_social2.py`): the exact
  distribution of the download counts of a three-song market with unequal
  appeal, quality and availability, enumerated with fractions, against 60 000
  simulated worlds, for the social condition (five listens, ranking included)
  and the independent one (six listens); the Dirichlet-multinomial law of a
  Pólya urn when every listen downloads (mean, variance, and the probability
  that one song takes everything); the binomial law without social signal;
  the two measures against hand calculations; and the direction of Table 1
  (both measures higher with social signal) at the defaults.
- Engineering: new rule kind `PopularityMarketRule` ("popularity-market") on
  E1 with the engine `engines/e1_market.py`, found through `RULE_ENGINES`.
  The spec is in `models/catalogue_social2.py`, explain text in
  `explain_social2.py`, exact results in `analytic_social2.py`. One run at
  the defaults (8 worlds of 2500 listens) takes about 0.02 s. The web
  interface needs no change to run the model with its defaults; whether its
  parameter form accepts a list of 48 numbers conveniently was not checked.

### 13.D.2 PM-315 Collaborative edit-conflict model: blocked, the stated start does not give the stated groups

Source read in full: Török, Iñiguez, Yasseri, San Miguel, Kaski, Kertész,
Phys. Rev. Lett. 110, 088701 (2013), as arXiv:1207.4914v2 (22 Nov 2012), four
pages and the Supplementary Material appended to it.

The interaction rules are stated: two agents with |x_i − x_j| < ε_T move the
fraction μ_T of their difference towards each other (Eq. 1); an agent with
|x_i − A| > ε_A moves the medium, A → A + μ_A (x_i − A), and an agent within
ε_A of the medium moves itself, x_i → x_i + μ_A (A − x_i). "All opinions are
first initialized uniformly at random and the original BC algorithm is run
until opinion groups are formed. Then N pairs of agent-agent and agent-medium
interactions are performed in each time step." ε_T = 0.2 and μ_T = 0.5 are
fixed, "leading in general to one large mainstream and two small extremist
groups". The whole analysis (regimes I to III of Figs. 2 and 3, Eqs. 3 and 4)
assumes a mainstream at 1/2 and extremists at a distance 1/2 from it.

What was measured (trial code outside the repository; N = 300, 1000, 3000; 10
seeds each; the medium starts uniformly at random as in the supplement; one
time step is N times one random pair followed by one random agent meeting the
medium; the start is 2000 × N pair interactions):

1. The start. Bounded confidence with ε_T = 0.2 and μ_T = 0.5 from uniformly
   random opinions does not give one mainstream and two small extremist
   groups. It gives two large groups of nearly equal size at about 0.27 and
   0.73 (in one draw with N = 3000: 1491 and 1501 agents) and a handful of
   agents near 0, 0.5 and 1. (The paper's own estimate of the number of
   groups, 1/(2 ε_T), is 2.5.)
2. The central result from that start. At (ε_A, μ_A) = (0.075, 0.2), the
   paper's regime I with a relaxation time "astronomical" and growing
   exponentially with N, 28 of 30 runs reached consensus within 5000 steps,
   with median times 247, 227 and 260 steps for N = 300, 1000, 3000. At
   (0.075, 0.45), regime II, all 30 did, with medians 61, 60 and 69 steps;
   at (0.15, 0.7), regime III, medians 22, 26 and 36. The three cases differ
   in speed only; the qualitative difference between regimes I and II, which
   is the paper's symmetry-breaking transition, does not appear.
3. With ε_T = 0.3 the start is one group with at most about fifteen agents
   elsewhere, and consensus comes after 4 to 60 steps (medians) in all three
   cases; 2 of the 90 runs did not finish within 5000 steps.
4. A hand-built start (a fraction f of the agents at 0, f at 1, the rest at
   0.5; f = 0.05 and 0.15; 6 seeds for each N) with the same interaction
   rules does give the paper's picture: at (0.075, 0.2) none of 36 runs
   reached consensus within 20 000 steps and the mainstream stayed at 0.5; at
   (0.075, 0.45) all 36 did (between 431 and 3813 steps, not growing with N)
   and the mainstream ended near 0.2 or 0.8; at (0.15, 0.7) all did within
   800 steps. So the interaction rules as read here appear to be the paper's;
   the start is what cannot be reproduced.

The sizes and positions of the three groups are not in the paper (only the
distance 1/2 and, for Fig. 3a, a 25% difference between the two extremist
groups), so a start that works would be our construction, chosen by fit.
Also open in the text: whether the two kinds of interaction alternate within
a time step or come in two blocks, and when the groups count as formed.
Under the line of D-050 nothing is implemented and PM-315 is in `BLOCKED`.

If the owner accepts a three-group start given as parameters (group sizes
and positions marked as chosen), the model could be built on the existing
agent engine (E12), reusing the pair meeting of the Deffuant–Weisbuch rule
set; the closed forms available as checks are the limit of oscillation
ε_A* = 1/(2 − μ_A) and the regime III boundary μ_A = 1 − ε_A/(1/2 − ε_A).

Note of 2026-12-12: the owner accepted this (DECISIONS D-054, O-33). PM-315
is now implemented with a three-group start given as parameters marked as
chosen, and is no longer in `BLOCKED`; see 14.G.1. The measurements above
were repeated with the new code and came out the same (14.G.1, item 1).
The agent-replacement part (Fig. 4, Eq. 5 with one fitted constant) was not
tried.

Registry against source: the row lists a static network; the source has none
(any two agents can meet) and names networks as future work. The row's
parameters (tolerance, convergence rate, editor turnover) are the source's
ε_T and ε_A, μ_T and μ_A, and p_new.

### 13.D.3 PM-269 Structural-diversity contagion: blocked, the source could not be read in full

Source: Ugander, Backstrom, Marlow, Kleinberg, PNAS 109(16), 5962–5966
(2012), doi:10.1073/pnas.1116502109.

- Access. pnas.org answered the request for the PDF and for the article page
  with HTTP 403. PubMed Central (PMC3341012), the open copy listed in
  `source_access.json`, answered a plain request with an automated-access
  check; its text interfaces return the abstract only ("The publisher of
  this article does not allow downloading of the full text in XML form").
  Europe PMC answered 403 and 500. No arXiv version was found (title search
  and author search). Guessed addresses on two authors' university pages
  gave 404 and 403; the link on one author's publication list points to
  pnas.org. The paper's text was therefore not read.
- What was seen: the abstract, and the answers of a page reader that fetched
  the PubMed Central page and summarised it. That is not a reading of the
  paper and nothing is built on it. According to both, the paper is an
  analysis of Facebook data (about 54 million invitation e-mails; about 10
  million new users) and defines no simulation rule: it measures how often
  an invited person joins as a function of the number of connected
  components among the contacts who are already members, and the rates are
  shown in figures, relative to the one-contact rate, without numbers in the
  text; its discussion only suggests that such diversity "could be naturally
  incorporated" into models.
- Consequence if confirmed by a reading of the paper: the registry row's
  mechanism (adoption probability by number of adopter components, run as a
  dynamic on a network) has no rule and no parameter values in this source.
  A model would need a rule from elsewhere, which would be a substitute.

Nothing is implemented and PM-269 is in `BLOCKED`.
## 13.A epidemic2 package

Models PM-010 (engine E1), PM-101 (engine E1) and PM-266 (engine E4). All
three are implemented; none is blocked.

### 13.A.1 PM-010 Non-Markovian contagion: version read; what the source leaves open

Source read in full: Van Mieghem and van de Bovenkamp, Phys. Rev. Lett. 110,
108701 (2013), the five published pages as deposited in the repository of
Delft University of Technology (the copy `source_access.json` lists as a
"submitted version" is the journal's typeset article).

The source defines its process in words and refers to two earlier papers
(its refs. 4 and 8) for the simulator; those were not read. Two points are
left open, and this is what was done:

1. How the Weibull time enters. The source says the infection process "at
   each node infects direct neighbors in a time T that is Weibullean", that
   "many short infection attempts are fired to neighboring nodes, interchanged
   with a relatively long inactive time", and that an infection time "is only
   logged if it ... is smaller than the current curing time of the infected
   node". Implemented: on every link of an infected node, a renewal process of
   attempts that starts when the node becomes infected, with independent
   Weibull waiting times, until the node is cured. For α = 1 this is the
   Markovian process of the source's first page.
2. The restart ("At the precise moment that the last infected node is cured,
   that same node is reinfected"): the node begins a new infectious period.

With these readings the published numbers are reproduced on the source's grid
(22 x 22 nodes, 924 links), and are asserted in the tests: the thresholds
τ_c(0.5) ≈ 0.11, τ_c(1) ≈ 0.41, τ_c(1.5) ≈ 0.56 (the steady infected share is
below 0.03 at 0.85 τ_c and above 0.10 at 1.25 τ_c; measured in prototype runs:
0.025-0.028 at τ = 0.11, 0.023-0.026 at 0.41 and 0.027-0.031 at 0.56, rising
steeply just above), and values read from Fig. 3 (0.70 at α = 1, τ = 1;
0.65 at α = 1.5, τ = 1; 0.61 at α = 0.5, τ = 0.4; measured 0.70, 0.66, 0.62).

Not checked: the thresholds of the random and scale-free graphs (Figs. 1, 2,
5, 6) and the scaling law Eq. (4). The source's procedure for deciding that
the steady state is reached (two runs compared after 100 000 events) is not
built in; a run reports the time average over its second half.

Registry against source: the row lists a temporal network as substrate; the
source has static networks only. The row's key parameters are "infection and
recovery waiting-time distributions"; in the source only the infection time
is non-exponential (Weibull) and recovery stays exponential.

### 13.A.2 PM-101 Traffic-driven epidemic: version read; what the source leaves open; what is not implemented

Source read in full: Meloni, Arenas, Moreno, Proc. Natl. Acad. Sci. USA 106,
16897 (2009), as the authors' arXiv version 0909.4279v1 (nine pages; the only
arXiv version). The journal text was not compared.

Implemented: unbounded delivery with shortest-path routing. The routing step
is the kernel of PM-156 (engine E9) with distance alone; the registry's
finding 4.1 ("needs two engines in one loop") is met in that way.

The simulation is stated in a few sentences. Points left open, and what was
done:

1. Order of recovery and infection within a time step. The text says "if at
   time t node i is infected and a packet is traveling from node i to one of
   its neighbors node j, then at the next time step, node j will be infected
   with probability β" and sets the recovery rate µ = 1; the Methods say "a
   susceptible node has a probability β of becoming infected every time it
   receives a packet from an infected neighbor". With µ = 1 every infected
   node recovers in every step. Implemented: a node that receives an
   infecting packet is infected at the next step whatever its state was (a
   node can recover and be infected again in one step). The other order,
   where only a node that is susceptible at the start of the step can be
   infected, limits the infected share to one half when µ = 1 (a trial on a
   Barabási-Albert network of 1000 nodes at λ = 4, β = 1 gave 0.50 against
   0.996), while Figs. 1 and 3 of the source show up to 0.9. This choice is
   made from the source's figures, not from its words alone.
2. A packet moves one hop per step from the step of its creation; origin and
   destination are different uniform nodes; among next hops on shortest paths
   one is drawn at random; the hop into the destination can infect; each
   packet infects independently.
3. λN must be a whole number (the source does not say what happens
   otherwise). The service's check before a run cannot test this without the
   network; the run request itself is refused with the reason.
4. The betweenness b of Eqs. (6) and (8) has no formula in the source ("the
   fraction of paths traversing a node"). Here b is the expected number of
   arrivals of one packet at the node, the destination included. Leaving out
   arrivals at the destination changes the constant of Eq. (8) by about 12%
   on the network below (0.040 against 0.045).

Central result (Eq. 8, β_c = <b>/(<b²> λN)), measured on a random scale-free
network built for the purpose (configuration model, degree exponent 2.7,
degrees 2 to 31, largest connected part: 1000 nodes, 1719 links; 8 runs of
2000 steps from all nodes infected):

| λ | Eq. (8) | all runs die out up to β = | all runs persist from β = | Fig. 6 of the source (read, η = 1.7) |
|---|---|---|---|---|
| 1 | 0.0452 | 0.050 | 0.060 (4 of 8 at 0.055) | about 0.045 |
| 4 | 0.0113 | 0.0125 | 0.015 (6 of 8 at 0.01375) | about 0.011 |

The threshold falls as 1/λ, as the source says, and lies 10 to 20% above its
mean-field formula. The test asserts extinction at 0.6 of Eq. (8) and
persistence at twice Eq. (8) for both flows. On a Barabási-Albert network
(1000 nodes, 2 links per new node) the formula is further off: Eq. (8) gives
0.024/λ and the infection persisted from about 0.045/λ (prototype runs, not
among the tests).

Not implemented, and why:
- Greedy routing in a hidden metric space (Figs. 1 and 2, including the
  constant 0.154 of Fig. 2): the network model of the source's refs. 19-20
  is not in this library.
- Bounded delivery (Sec. II.B, Figs. 4-6: nodes deliver at most
  ⌈1 + k^η⌉ packets per step): the source does not say which packets a node
  delivers first, and its statement that the model is then "equivalent to
  assume a finite length for the queues" was not understood well enough to
  build it without guessing. The onset λ_c ≈ 0.150 of Fig. 6 is therefore not
  checked.

Registry against source: the row's key parameters include a "routing rule";
the source has two (shortest path, greedy) and one is implemented. The row
gives no network restriction; the source's results are for scale-free
networks, and the model runs on any connected undirected network.

Possible slips in the source (preprint): the caption of Fig. 6 says "the
onset of congestion determines the value of β above which congestion starts",
where λ is meant; the text before Eq. (9) refers to Eq. (8) and then
substitutes "(9) in (6)", which is the same formula with the other
betweenness.

### 13.A.3 PM-266 Multi-strain cross-immunity: how the source was read; Fig. 2a not reproduced

Source: Gog and Grenfell, Proc. Natl. Acad. Sci. USA 99, 17209 (2002), the
published article at PubMed Central (PMC139294).

How it was read. A plain download of the article page, of its PDF and of the
publisher's page was answered with an automated-access check, and PubMed
Central does not release the article's text as XML. The eight displayed
equations and the four figures are separate image files, which were fetched
and read directly. The running text was read only through a fetch tool that
passes the page to a language model and returns that model's restatement
with short quotations: the sections "Derivation of the Model" and "Wave
Speeds" and the captions of Figs. 2-4 were gone through sentence by sentence
in that way; the rest was seen in summary. The spec records this as
`read="sections"`. The equations implemented are those of the images
(Eqs. 1-2 and the appendix's Eqs. 3-8) and σ_ij = exp(-((i - j)/d)²) is
printed inside Fig. 1. **For the owner to accept or reject:** whether a text
read through such a tool counts as read.

Left open by the source, and what was done: the ends of the line of strains
(a strain at an end mutates only to its one neighbour) and the start of the
runs of Fig. 2 (everybody susceptible, one host in a million infectious with
strain 1; both are parameters marked as chosen).

Reproduced and asserted: the curve of Fig. 3a (C_min: 23.3, 38.5 and 46.6
strains per year at m = 0.1, 1, 2 for ν = 52, β = 3ν, μ = 1/80, against 23,
38.5 and 46 read from the figure); the measured drift speed without
cross-immunity lies 0.5 to 0.7% below C_min (23.21 against 23.31; 46.26
against 46.59); Fig. 2b with the caption's values: one cluster at a time, a
new one every 0.73 years and about 17 strains further on (the figure: about
0.75 years and 18 strains).

Not reproduced: Fig. 2a. Its caption gives "μ = 1, ν = 0.5, m = 0.02" with
"d = 10, β = 3ν" for both panels, so β = 1.5 = ν + μ: one case causes exactly
one further case in a fully susceptible population and nothing can grow (a
run with these values keeps the infectious share at its starting value and
below), while the panel shows infectious shares up to 0.6 and clusters that
persist. Either a value in the caption is misprinted or β is meant as
3(ν + μ) (a guess; for panel b the two differ by 0.03%). A run with
β = 4.5 did spread along the line (linear wave speed 1.0 strains per year)
but showed the first strain persisting at 0.25 and a broad low level over
the other strains after 100 years, not the panel's five separate clusters.
No test asserts anything about panel a, and the defaults are those of panel b.

Not implemented: the two-dimensional strain space of Fig. 4 (50 x 15 strains,
β varying across it); strains with different β_i, ν_i; other cross-immunity
matrices. Fig. 3b (time between clusters against d and m) was not checked
beyond the one point of Fig. 2b.

Registry against source: the row lists a static network as substrate; the
source has a well-mixed host population and strains in a line, so the model
runs without a network. The row's engine (E4) and parameters ("cross-immunity
kernel, mutation rate") agree with the source.

### 13.A.4 Other notes

- `docs/STATUS.md`, `docs/models.md` and `verification.json` were not
  regenerated; `triage.py` still lists PM-101 among the rows that need two
  engines in one loop.
- The web interface needs no change to run the three models. For PM-266 it
  shows the five series but has no picture of the infectious share per strain
  over time (the source's Fig. 2); a single run returns the final shares per
  strain only.
## 13.F bistable package

Models: PM-316 Collective-attention competition (engine E4), PM-278 Metabolic
flux cascade (engine E8), PM-291 Self-organized bistability (engine E1). All
three are implemented. Each entry is also in the notes of the model's spec
(`src/unde/models/catalogue_bistable.py`). Downloaded sources, trial scripts
and their outputs are kept outside the repository.

### 13.F.1 PM-316 Collective-attention competition: copy read; no network; misprint in Eq. 13

Source read: Lorenz-Spreen, Mønsted, Hövel, Lehmann, "Accelerating dynamics
of collective attention", Nature Communications 10, 1759 (2019), the
published open-access article (the registry's DOI). Read in full: the model
section of the Results (Eq. 1), the caption of Fig. 3, and the Methods
sections "Reducing dimensionality" (Eqs. 2-3, parameter values, initial
condition, transient) and "Analytic solutions for a single topic"
(Eqs. 4-14). The empirical sections were not read closely. The
Supplementary Information was not read.

- **Registry against source.** The row claims a static network (confidence
  low). The model has no network: every topic competes with every other with
  the same strength c ("a well-mixed modeling approach"). Implemented
  without an input network; the number of topics N is a parameter.
- **Misprint.** Eq. (13) prints the largest volume of a single topic as
  2 K r_p / r_c. Eq. (12), from which it is derived and which satisfies the
  differential equation, has its maximum at K r_p / (2 r_c), a quarter of
  that. The implementation and the tests use the value that follows from
  Eq. (12); a numerical integration of Eq. (1) for one topic agrees with it.
- **Default of r.** The source varies r_p = r_c = r over {9, 10, 11, 12} and
  singles none out; the default is 12.
- **Form integrated.** Eqs. (2)-(3) with ln L_i as the state instead of L_i:
  between two peaks a volume falls below the smallest positive double.
- **Not reproduced, not tested.** The distributions of Fig. 3e-h (averages
  over 100 realisations of 300 topics, fitted to data; the time resolution at
  which the relative gains are measured is not stated in the parts read).
  Supplementary Table 11 and Supplementary Figs. 8-12 were not used.

### 13.F.2 PM-278 Metabolic flux cascade: copy read; engine code; conventions

Source read: Smart, Amaral, Ottino, "Cascading failure and robustness in
metabolic networks", PNAS 105, 13223 (2008), as the published article
deposited in PubMed Central (PMC2533172): text in full, Fig. 1, Table 1 and
the images of Eqs. (1)-(15). The publisher's PDF and the supporting
information (one figure) were answered with an automated-access check and
were not fetched; the supporting information was not read.

- **Registry against source.** The row files the model under E8 (flow
  optimization). Nothing is optimized: the rule is a removal cascade on the
  topology of a directed metabolite-reaction graph. It is kept under code E8
  with a rule kind and engine of its own (`flux-cascade`).
- **Conventions of this library, not of the source.** Metabolites are the
  first N_m nodes of the directed network and all other nodes are reactions;
  N_m has no default and must be given. The two halves of a reversible
  reaction are recognised as two reaction nodes whose arrows are exact mirror
  images. External metabolites, which the source takes from the compartments
  of each reconstruction, have to be listed as reservoirs; metabolites that
  nothing produces or nothing consumes in the intact network are always
  treated as reservoirs.
- **Open point.** The source says that before any deletion all metabolites
  meet the criterion, and does not say when the directions of reversible
  reactions are first fixed. Here the two stages of the algorithm are applied
  once to the intact network before the removal, so that the damage counts
  only what the removal causes.
- **Damage.** d counts reactions, the removed one included, a reversible
  reaction once; a reversible reaction that loses only one half is not
  counted.
- **Not implemented.** The degree-preserving rewiring of the null model and
  the supernode decomposition (Eqs. 4, 11-15). Eqs. (1)-(3) and the
  metabolite classes are in `analytic_bistable`.

### 13.F.3 PM-278: Fig. 1 of the source does not follow its written algorithm

Step 3 of the algorithm deletes "any reaction node that shares an edge with
a nonoperational metabolite", and the criterion says a reaction is viable
"if and only if each of its reactants and products are viable". In Fig. 1,
panels C-E, reaction 2 survives the deletion of its product f. Applied to
the network of Fig. 1A the written algorithm gives, for the removal of
reactions 1, 2, 3, 4, 5, 6 (forward half), 7, 8, 9, damages of 1, 9, 1, 4,
9, 4, 9, 9, 4 reactions (computed by hand and asserted in a test); the
figure shows three reactions lost for its example. Panel A also does not
show reaction 6 as fixed in direction although metabolite k has only the
forward half of 6 as a producer. The caption swaps metabolites i and j in
places. The text is followed: it states the rule twice and the section on
branched metabolites relies on it.

Plausibility check outside the tests, on the reconstructions as distributed
by the BiGG database in 2026 (iAF692, iSB619, iND750, iAF1260; not the 2008
files; extracellular and dead-end metabolites as reservoirs, exchange and
biomass reactions dropped): with the written rule the share of cascades with
d ≤ 10 was 0.80, 0.83, 0.895 and 0.923 and the largest cascades 105, 233, 68
and 158 reactions (source: "about 90%", largest 50 to 80). A rule shaped
like the figure (a reaction survives the loss of a product) gave largest
cascades of 4 to 5 reactions and was rejected. The metabolite classes of
Table 1 were matched only roughly (S. aureus: 214 / 72 / 97 here against
223 / 70 / 113 in the table). None of these numbers is asserted in a test:
the input files are not those of the source.

### 13.F.4 PM-291 Self-organized bistability: copy read; which of the source's three models; points left open

Source read: di Santo, Burioni, Vezzani, Muñoz, "Self-organized bistability
associated with first-order phase transitions", as the authors' arXiv
version 1605.05161 (same paper as the registry's Phys. Rev. Lett. 116,
240601; LaTeX source and the three figures, in full). The journal text was
not read. The integration scheme the source names was read in Dornic, Chaté,
Muñoz, arXiv cond-mat/0404105v2, Eqs. (2)-(6); it is used for the scheme
only.

- **Registry against source.** The row claims a static network and names "a
  driving rate, a dissipation rate" as key parameters. The source presents a
  sandpile with facilitation (Fig. 1), a mean-field equation with rates h
  and ε (Fig. 2) and a pair of Langevin equations on a lattice (Eq. 2,
  Fig. 3). The Langevin equations are implemented: they are the theory the
  source proposes and the only one whose parameters it prints. They have no
  driving or dissipation rate (driving is infinitely slow, loss happens at
  the open edges) and no input network; the engine builds the L × L lattice.
- **Not implemented.** The facilitated sandpile (its rule is given by
  examples only) and the mean-field equations as a model of their own
  (integrated literally they leave the quiet state late, at an energy well
  above the one drawn in Fig. 2B, because nothing restarts the activity).
  The mean-field stationary activity and its bistable range are in
  `analytic_bistable` and are used in a test.
- **Points the source leaves open, and the reading made.** (1) The step Δt:
  default 0.01, marked chosen (13.F.5). (2) The scheme for the nonlinear
  terms: the cited scheme integrates its own −bρ² exactly; here −bρ² − cρ³
  takes one Runge-Kutta step of order 4 and the energy an Euler step. (3)
  Which site is driven ("a given point"): a site chosen uniformly at random
  each time. (4) The open boundary: no activity beyond the edge, so what
  diffuses out is lost, energy included. (5) The size of an avalanche, not
  defined for the Langevin equations: activity summed over sites and
  integrated over time; duration: time until no activity is left. (6) The
  starting energy and, in the fixed-energy ensemble, the starting activity
  (defaults 0.5 and 1.5, marked chosen).

### 13.F.5 PM-291: what reproduces, what does not, and the dependence on the step

- **Step.** The scheme is of first order. At b = −2 and mean energy 0.6 on
  64 × 64 sites the stationary activity of the fixed-energy ensemble was
  1.485, 1.383, 1.306, 1.276 and 1.260 for Δt = 0.1, 0.05, 0.02, 0.01 and
  0.005 (about 1.25 read from Fig. 3). A symmetric (Strang) splitting did
  not help (1.44 and 1.36 at 0.1 and 0.05).
- **Reproduced in trial runs** (64 × 64 sites, Δt = 0.02, 100 000
  avalanches). b = −2: regular avalanches up to a size of about 10³ and five
  system-wide ones above 10⁵, with empty bins between; mean energy between
  0.457 and 0.723, average 0.587 (source: about 0.45 to 0.82, coexistence
  about 0.6). b = −0.1: sizes in every bin up to 3 × 10⁴, no gap; mean
  energy between 1.348 and 1.397 (source: about 1.39 to 1.42). The tests
  repeat both cases on 32 × 32 sites at the default step 0.01.
- **Not reproduced, not asserted.** The exponents τ and τ_t: a rough
  estimate at b = −0.1 on 64 × 64 sites gave τ about 1.4 where the source
  reports 1.26 (the size is not defined by the source and the lattice is
  small). The size distributions for larger lattices were not run.

### 13.F.6 Engineering

- `OdeRule.system` gained `attention-competition`
  (`engines/e4_attention.py`). New rule kinds `flux-cascade` (engine code
  E8, `engines/e8_cascade.py`) and `activity-energy` (engine code E1,
  `engines/e1_bistable.py`), both stepped engines found through
  `RULE_ENGINES`. `engines/variates.py` holds normal, gamma and Poisson
  variates drawn from the library's explicit generator state.
- New generator `reaction_network` (metabolites first, then reactions, a
  share of them reversible as mirror pairs), used by the tests and offered
  by the service.
- The service's check of an experiment does not build the network, so a
  wrong number of metabolites for PM-278 is caught when the run starts, not
  by the check; the hints warn when the arrows do not all join a metabolite
  and a reaction.
- The web interface needs no change to run the three models. PM-278 needs
  the number of metabolites typed in and reservoirs as a list of node
  numbers; it has no display that tells metabolites from reactions.
## 13.E mobility package

Models: PM-250 Exploration and preferential return (engine E9), PM-255
Payment-system gridlock (engine E9), PM-211 Bornholdt–Rohlf adaptive
threshold network (engine E1). All three are implemented. Each entry is also
in the notes of the model's spec. Trial scripts and their outputs are kept
outside the repository.

### 13.E.1 PM-250 Exploration and preferential return: copy read; no network; points left open

Source read: Song, Koren, Wang, Barabási, "Modelling the scaling properties
of human mobility", Nature Physics 6, 818 (2010), as the authors' arXiv
version 1010.0436v1 (15 pages, all read; the open copy `source_access.json`
lists). The Supplementary Material the text cites (S1, S3, S4, S6, S7) is not
in the arXiv file and was not read.

- **Registry against source.** The row claims static and temporal networks
  and files the model under E9. The source's model is one individual moving
  in the plane; it has no network. Implemented without an input network (one
  run is one individual); nothing network-based was invented. The row's key
  parameters ("exploration exponents, waiting-time and jump distributions")
  are ρ, γ and the two exponents α and β.
- **Points the main text leaves open, and the reading made.** (1) The
  waiting-time and jump-length laws are given by their tail exponents only.
  Pure power laws above 1 are used, with no upper cut-off. (2) A returning
  move may choose the location where the individual already is (Eq. 4 is
  applied to all S locations). (3) The first location counts as one visit.
  Results (5) and (6) of the source do not depend on (1).
- **Reproduced.** S after n moves follows the exact chain of Eq. (3)
  (chi-square over 6000 individuals) and S ≈ ((1 + γ) ρ n)^(1/(1+γ)).
  Eq. (5), μ = β/(1+γ): measured from the medians of 120 individuals at two
  times, 0.494 ± 0.012 for β = 0.6 (predicted 0.5). Eq. (6): rank exponent
  of the visits 1.16 ± 0.015 over ranks 30 to 1000 for γ = 0.2, ρ = 0.1
  (predicted 1.2; see the next point), and 1 - ρ for γ = 0.
- **Slow approach to Eq. (6), and to Eq. (5) for β near 1.** The source's
  argument for ζ = 1 + γ drops the factor 1 - ρ S^-γ. Keeping it gives a
  local slope -(1 + γ)(1 - ρ k^-γ) at rank k (own remark); this is what the
  runs show, and the test compares with it. With the measured ρ = 0.6 of the
  source's Fig. 3(c) and 10^6 moves the rank exponent was 0.9 to 1.0 rather
  than 1.2; the source's own simulations use ρ = 0.1, which is the default
  here. For β = 0.8 the exponent of S(t) between t = 10^4 and 10^7 was
  0.645 ± 0.009 against 0.667 from Eq. (5), 2.3 standard errors low; this
  case is not among the tests (β = 0.6 and 0.4 are).
- **Symbol.** The exponent of Eq. (2) is called δ in the text and ζ in
  Eq. (6) and the Fig. 1 caption of the preprint.
- **Not implemented.** The mean square displacement of Eq. (7) (derived in
  the supplement), the 'democratic' model of Fig. 1(e), periodic modulation.

### 13.E.2 PM-255 Payment-system gridlock: copy read; what is implemented; numbers on another network

Source read: Beyeler, Glass, Bech, Soramäki, "Congestion and cascades in
payment systems", Physica A 384, 693 (2007), as the authors' working-paper
version, Federal Reserve Bank of New York Staff Report no. 259 (September
2006; 39 pages, all read). The open copy `source_access.json` lists
(econstor.eu, the same staff report) answered with an automated-access check
instead of the file; the report was fetched from the Federal Reserve Bank of
New York's own site. The journal text was not obtained, so differences
between the two versions are not known.

- **Registry against source.** The row gives time as continuous and the
  state as continuous; in the source balances, deposits and queues are whole
  numbers of unit payments in the model without a market. The row's
  "payment arrival rate" is not a free parameter in the source: it is set by
  the deposits (p_e d0 = 1). The parameters are l and d0.
- **Implemented:** the primitive payment system (Secs. 2.1, 2.3, Appendix B
  steps 2a, 2b, 2d, 2e), simulated exactly. **Not implemented:** the
  diffusive liquidity market (Sec. 2.2; Appendix B outlines its
  semi-implicit time stepping without the step control), and the source's
  network generator (Appendix B step 1 samples a "number of initial
  connections" from a distribution it does not give).
- **Inconsistency in the source.** Eq. (16) gives the mean cascade length
  1/P(E) - 1; Eq. (18), a geometric law on lengths h > 0, has mean 1/P(E).
  Eq. (16), which is the balance of queued and released instructions, is
  used: the mean is over all instructions paid on arrival, those releasing
  nothing included.
- **Appendix A.** Eq. (A.1) gives Poisson deposits (variance D_i(0)). With
  no queueing the units of deposit move independently, so the exact law is
  multinomial, variance D_i(0)(1 - k_i/2M) (own remark, tested); for the
  two-bank example of Fig. A.1 that is half the Poisson variance. Eq. (A.1)
  is the limit of a bank holding a small share of the links.
- **Numbers on a different network (not asserted).** Barabási–Albert network,
  200 banks, 594 links, d0 = 10 000, second half of 40 000 time units, one
  run per value. Mean cascade length 220, 66, 46, 10.6, 4.8, 1.96, 0.81,
  0.26 for l = 0.1, 0.5, 1, 5, 10, 25, 50, 100; each within 2 % of
  1/P(E) - 1 with P(E) from Eq. (14) (the source: "conforms closely").
  Log-log slope against l: -0.90 for l up to 50 (the source: "approximately
  -5/6" below l = 100). Share of deposits queued: 1.4 % at l = 0.1 and
  0.67 % at l = 5 (the source: 2.7 % at its lowest liquidity, "nearly 1 %"
  at l = 5); the instruction rate falls by the same share, as the source
  says. Correlation of instructions and payments per unit of time: 0.04 at
  l = 0.1, 0.81 at l = 100, 0.998 at l = 250 (the source uses intervals of
  10 time units). The source's network (200 banks, 580 links, degree
  exponent about 2.5) could not be rebuilt, so the differences in level
  cannot be attributed.

### 13.E.3 PM-211 Bornholdt–Rohlf: copy read; no input network; the sign of a zero sum

Source read: Bornholdt and Rohlf, "Topological evolution of dynamical
networks: global criticality from local dynamics", Phys. Rev. Lett. 84, 6114
(2000), as the authors' arXiv version cond-mat/0003215v2 (four pages, all
read).

- **Registry against source.** The row claims static and adaptive networks
  and gives randomness as deterministic. The model starts from its own
  random network and rewires it; the update of the states is deterministic,
  the initial states, the node chosen and the links added or removed are
  random. Implemented without an input network; N and K_ini are parameters.
  The row's "observation window" is T_max.
- **The sign of a zero sum is not stated.** Eq. (1) is σ_i(t+1) = sgn(f_i)
  with h = 0, and f_i = 0 for every node without incoming links and for
  balanced inputs. Two readings were run. sgn(0) = +1 (by symmetry the same
  as -1): the frozen component of random networks follows the source's fit
  (Eqs. 5-7) at N = 64 and 256 for K from 1 to 4 (for instance 0.516 ± 0.017
  against 0.501 at N = 256, K = 2.5), and the evolved connectivity is
  4.23 ± 0.02, 3.65 ± 0.02, 3.20 ± 0.01, 2.887 ± 0.007 at N = 32, 64, 128,
  256 (Eq. 4 with its stated errors: 4.26 to 4.62, 3.62 to 3.90, 3.16 to
  3.39, 2.83 to 3.01) and 2.53 and 2.56 in two runs at N = 1024 (the source:
  2.55 ± 0.04). A node left unchanged at f_i = 0: more than 10 links per
  node at N = 64 after 20 000 steps, against 3.76. The first reading is
  implemented.
- **Small networks sit at the lower edge of Eq. (4).** The values at N = 32
  and 64 are 0.2 and 0.1 below the centre of the fit, and N = 32 is just
  below its error range; from N = 64 to 256 the exponent measured here is
  0.45 against 0.47 ± 0.01. The tests assert N = 64 and 256 within the
  range of the fit. Details the source does not state and that matter at
  order 1/N (whether a new link may come from the node itself or repeat an
  existing link; how the start network is drawn) may account for it; this
  was not explored.
- **Other readings.** New links come from a uniformly drawn other node not
  yet linked to the receiver; the start network has round(K_ini N) links on
  distinct ordered pairs; when no attractor is found the last T_max/2
  updates are used (as stated).
- **Not implemented.** The variants the source mentions without detail.

### 13.E.4 Engineering

- New rule kinds `exploration-return` (`engines/e9_mobility.py`),
  `payment-queue` (`engines/e9_payments.py`) and `activity-rewiring`
  (`engines/e1_rewire.py`), stepped engines found through `RULE_ENGINES`.
  No existing rule kind covers them: the queueing and routing rules of E9
  move work, not funds, and no E1 rule changes the network by node activity.
- Specs in `models/catalogue_mobility.py`, explain text in
  `explain_mobility.py`, closed forms in `analytic_mobility.py`.
- The web interface needs no change to run the three models. It has no
  display for the locations of PM-250 (they are in the events of a single
  run) or for the evolving network of PM-211 (only the incoming links per
  node at the end are reported).
## 13.B transients package

Models PM-241, PM-205 and PM-190 (all engine E4 in the registry). PM-241 is
implemented; PM-205 and PM-190 were tried and are blocked under the line of
D-050. The trial code for the two is kept outside the repository.

### 13.B.1 PM-241 Fire-diffuse-fire: implemented; no network in the source; two statements of the source that do not agree with its equation

Source read in full (four pages): Ponce Dawson, Keizer, Pearson, Proc. Natl.
Acad. Sci. USA 96, 6060-6063 (1999), the published article. The copies the
registry's metadata lists (PubMed Central, Europe PMC) and the publisher's
page answered with an automated-access check; the article was fetched plainly
from the digital library of the Faculty of Exact and Natural Sciences of the
University of Buenos Aires, the first author's institution
(bibliotecadigital.exactas.uba.ar, paper_00278424_v96_n11_p6060_Dawson). It
is a scan with a text layer; the equations were read from the page images'
text and checked against each other (Eqs. 1, 2, 9 and the captions).

The model is stated in full in Eq. 9 and the paragraph after it: point
sources at x_i = i d on a line, diffusion with coefficient D, a site releases
σ at a constant rate during τ from the first time the concentration at it
takes the threshold value. The engine uses the exact solution between
firings (a sum of integrated heat kernels), so there is no grid.

- **Registry against source.** The row lists a static network. The source
  has a regular array of sites in a continuous medium; the model runs without
  a network and the number of sites is a parameter. The row's "site spacing,
  threshold, diffusion constant" are the source's d, [Ca]T and D.
- **Left open by the source, and what was done.** How a wave is started and
  how long the array is. The engine has a finite array on an unbounded line
  and starts the wave at its first sites, either all at time 0 or at the pace
  of the steady wave (parameters `sites`, `initial_sites`, `start`, marked as
  ours). A block of sites firing together cannot start a wave for Γ ≤ 2 (it
  raises the next site to less than Γ/2 of the rise it needs).
- **Fig. 2a: caption and text differ in the second digit.** The caption's
  values (d = 3.9 µm, τ = 0.05 s, D = 25 µm²/s, [Ca]T = 0.25, [Ca]b = 0.05 µM,
  σ = 3.5e-14 µmol) give Γ = 2.950 and β = 0.0822, a concentration behind the
  front of 0.640 µM and a wave of 19.31 µm/s. The text says Γ = 3.05,
  β = 0.08, 0.66 µM and 20 µm/s. With Γ = 3.05 and β = 0.08 the engine gives
  0.660 µM and 20.10 µm/s. One of the caption's values is rounded (d = 3.857
  would give 3.05). The defaults are the caption's values; the test of the
  printed speed uses the text's two ratios.
- **Reproduced and asserted.** 20 µm/s (Fig. 2a, from the text's ratios);
  5.2 µm/s for the caption of Fig. 2b (engine: 5.206); 0.66 µM behind the
  front; Luther's formula within "a few percent" for Fig. 2b (1.2%) and far
  off for Fig. 2a (39 against 20 µm/s); one site open at a time in Fig. 2a
  and 16 or 17 in Fig. 2b (1 + vτ/d = 16.6); no wave for Γ < 1.
- **Not confirmed, not asserted.** "Decreasing τ by a factor of 50 in Fig. 2a
  results in a change in v of only a few percent": the engine and the
  steady-wave condition both give 20.10 → 21.70 µm/s, 8%. The values quoted
  next to it (√(D/τ) = 22 and 160 µm/s) are reproduced by arithmetic.
- **Approximate statements, not asserted.** Myocytes in overload: "Γ ≈ 5 ...
  velocity of about 65 µm/s ... β ≈ 0.1". With D = 30 µm²/s, d = 2 µm,
  τ = 15 ms (β = 0.1125) and Γ = 5 the steady wave is 66.8 µm/s; with β = 0.1
  it is 68.4.
- **The steady-wave condition is ours.** The source gives Γ = F(η, ζ)
  (Eq. 3) only as a contour plot and refers to its ref. 25 for the form of F;
  that is a different paper and was not consulted. `fdf_wave_condition` is
  derived from Eq. 9: in a steady wave the level at a site equals the
  threshold when it fires, a time k/η after the k-th site behind it. The
  engine's waves settle on it to 1e-9. Two things follow that the source
  states only in words ("bifurcations and crises ... as propagation failure
  is approached"): for instantaneous release the solution of the condition is
  not a wave below a Γ between 1.75 and 1.8 (the next site would reach the
  threshold earlier than assumed), and from there to a Γ between 1.9 and 2.0
  the steady wave is unstable: started on it at Γ = 1.9, the run alternates between intervals of
  0.430 and 0.970 d²/D (steady value 0.681); at Γ = 2.0 it stays steady.
  These are measurements of the model, not statements of the source, and are
  not asserted in tests.
- **Typography.** "v ≈ 4D/d log Γ" is read as (4D/d) ln Γ: the leading term
  of the condition for large Γ. For Γ = 100 the condition gives 19.3 D/d
  against 18.4.
- **Not implemented.** Sites in two or three dimensions, irregular spacing,
  reuptake by pumps (left out by the source too), sites that can fire again.

### 13.B.2 PM-205 Dragon-king coupled chaos: blocked, a parameter value of the source cannot be right and no reading gives the paper's numbers

Source read in full: Cavalcante, Oriá, Sornette, Ott, Gauthier, Phys. Rev.
Lett. 111, 198701 (2013), as arXiv:1301.0244 (the TeX source of the Letter
and of its Supplementary Material, dated September 2013).

The model is two chaotic circuits, a master and a slave driven by it (Eqs.
3-6 of the Letter): dV1/dt = V1/R1 − g(V1 − V2), dV2/dt = g(V1 − V2) − I
+ c (V2M − V2S) for the slave, dI/dt = V2 − R4 I, with
g(V) = V/R2 + I_r (exp(αf V) − exp(−αr V)). The supplement gives R1 = 1.30,
R2 = 3.44, R4 = 0.193, αf = αr = 11.6 and "I_r = 22.5 µA", currents being
"normalized to I_d = V_d/R = 0.25 mA", and a second set with 1% differences
for the slave (Fig. S3 caption, I_r = 22.4 µA), with c = 4.6.

1. **The printed I_r is impossible.** 22.5 µA / I_d = 0.091. Then g'(0) = 2.40
   and the origin has the exponents 0.042 ± 0.542i and −4.31. The supplement
   prints 0.517 and −0.261 ± 0.970i for the master and 0.491, −0.422, −4.47
   for the slave. With 0.091 the solution of a single circuit spirals outward
   without bound (|x| = 5e7 at time 240, where the stiff solver stops). The
   printed exponents need g'(0) ≈ 1/R2, that is a scaled I_r of 1e-4 or less:

   | scaled I_r | master exponents | slave exponents (c = 4.4) |
   |---|---|---|
   | printed in the supplement | 0.517, −0.261 ± 0.970i | 0.491, −0.422, −4.47 |
   | 0.091 (22.5 µA / I_d) | 0.042 ± 0.542i, −4.31 | −0.499 ± 0.316i, −7.63 |
   | 22.5e-6 | 0.516, −0.261 ± 0.970i | 0.491, −0.422, −4.47 |
   | 9.1e-5 (22.5 nA / I_d) | 0.515, −0.262 ± 0.970i | 0.489, −0.422, −4.48 |
   | 9.1e-8 (22.5 pA / I_d) | 0.517, −0.261 ± 0.970i | 0.491, −0.422, −4.47 |

   (R1 = 1.30; the slave exponents are those of the master's parameters with
   c = 4.4, the experiment's coupling.) The exponents exclude the printed
   value but do not tell the others apart.
2. **No reading gives the paper's sizes.** The three small values were
   simulated with the two parameter sets of Fig. S3, c = 4.6, for 20000 time
   units (DOP853, relative tolerance 1e-9), |x⊥| = |x_M − x_S|/2 sampled every
   0.05, local maxima taken as events:

   | scaled I_r | max \|x_M\| | largest event | events above 1 | exponent on 0.04-1.8 (max. likelihood) | share of time with \|x_M\| < 0.5 |
   |---|---|---|---|---|---|
   | paper | "∼ 4" | dragon-kings above 2.4, peak near 2.7 (Figs. 2, S3, S4) | about 10 in 7000 time units (Fig. S3B) | −2.0 ± 0.1 | feedback on 1.5% of the time |
   | 22.5e-6 | 2.52 | 1.02 | 10 | −1.85 (341 events) | 11% |
   | 9.1e-5 | 2.09 | 0.86 | 0 | −1.92 (349 events) | 20% |
   | 9.1e-8 | 4.18 | 1.64 | 18 | −1.96 (499 events) | 1.9% |

   Every reading shows the phenomenon: long stretches of synchrony, bursts
   with a power-law range of exponent near −2 and a pile-up of events at the
   largest size. In each the pile-up sits at about 0.4 of max |x_M|; the paper
   has it at about 0.67. No value of I_r gives both "∼ 4" and 2.7.
3. **Other inconsistencies in the source.** The circuit figure's caption gives
   a negative resistance of 2,814 Ω, which is 1.20 in units of R = 2,345 Ω,
   while the text and Fig. S3 give R1 = 1.30 and 1.298 (the other resistances
   of the caption do match the text). The caption of Fig. S3 refers to "Eqs.
   (1-3)" for what are Eqs. 3-5.

The Letter says "the values of the parameters and other details are given in"
the supplement and in Gauthier and Bienfang (1996). That is a different
paper and was not consulted. A value of I_r chosen by fit to the figures, or
a different definition of |x⊥| chosen the same way, would be a guess, and the
paper's central numbers would still not be reproduced. Under the line of
D-050 nothing was implemented and PM-205 is in `BLOCKED`.

Registry against source: the row's "coupling strength" is the source's c;
"unit equations" are fixed by the source (one circuit). The row lists a
static network; the source has two units, one driving the other.

### 13.B.3 PM-190 Flow-transient cascade: blocked, the source leaves open what its results depend on

Source read in full: Simonsen, Buzna, Peters, Bornholdt, Helbing, Phys. Rev.
Lett. 100, 218701 (2008), as arXiv:0704.1952 (the TeX source, a version dated
April 2008, and the PDF for the figures). There is no supplement.

What the Letter states: weights W_ij on the links, T_ij = W_ij / w_i with w
the total weight at a node, the map c(t+1) = T c(t) + j±, currents
C_ij = W_ij c_j, loads L_ij = C_ij + C_ji, capacities (1 + α) times the
stationary loads of the intact network, a link fails when its load has
exceeded its capacity for a time τ (τ = 0: at once; the static model: only
the stationary loads of the damaged network are compared).

What it leaves open:

1. **The source strength.** The equation has j±; the captions give
   "|n_i±/N| = 2.5e-4" and "1e-8" and n is never defined. If j_i = n_i at the
   chosen nodes, the weighted sum Σ w_i j_i is not zero (random nodes have
   different weights) and the map has no stationary state. If n_i is the
   inflow and j_i = n_i / w_i, it has one.
2. **The uniform part of c.** "c_i^(0)(∞) ∼ 1/√N": a proportionality. Loads
   are sums W_ij (c_i + c_j), so the uniform part is in every load and every
   capacity, and its size against the source strength decides how large any
   overload can be. The results depend on it directly.
3. **What a failure does to the flow.** Whether c is kept when a link is
   removed (the flow then held at the two ends is not conserved, since the
   node weights change), and what happens in a part of the network that is
   cut off with unbalanced sources, where no stationary state exists. On the
   power grid 86 of 300 sampled links are such bridges.
4. **When a cascade is over** in the dynamic model, and whether overloaded
   links fail together or one at a time in the static one.
5. A misprint: "T_ij = W_ij / w_i ... where w_j = Σ_i W_ij"; read as
   T_ij = W_ij / w_i, the only reading for which "the stationary solution ...
   is a constant vector" holds. The UK grid of Fig. 2 is not available (the
   Letter says it was digitized from a purchased map).

The literal reading was tried on the network of Fig. 3, the Western US power
grid of Watts and Strogatz (4941 nodes, 6594 links, from M. Newman's network
data page), with the caption's settings: weights uniform on [1, 10], 100
source and 100 sink nodes of strength 1e-8 N, uniform level 1/√N.

- j_i = ±1e-8 N: Σ w_i j_i = 0.0117, c grows by 1.6e-7 per step, 1.1e-5 of
  the uniform level, for ever. Every load passes every capacity in the end.
- j_i = n_i / w_i: a stationary state exists (residual 5e-18). c ranges from
  0.01406 to 0.01444 around the uniform 0.01423, so the sources change the
  loads by 1.5% at most. After the removal of one link (214 sampled removals that
  leave the network connected), with no further failures allowed, the largest
  relative overload of any link was: static model (new stationary state)
  median 5.9e-5, maximum 0.0069; dynamic model (largest value during 3000
  steps) median 6.3e-5, maximum 0.0068.

So with a tolerance α of 1% or more no second link can fail, in either model,
and G(α) = 1. Fig. 3 of the Letter has G ≈ 0.75 at α = 0.03 and 0.92 at
α = 0.1 for the static model, and G ≈ 0.13 at α = 0.1, 0.35 at α = 0.2 and
0.82 at α = 0.4 for the dynamic one (read from the figure). The difference
between the two models, which is the paper's result, does not appear: it
would need load changes of tens of percent, that is a much smaller uniform
level or much stronger sources than the literal reading gives, and either
would be chosen by fit. Under the line of D-050 nothing was implemented and
PM-190 is in `BLOCKED`.

Registry against source: the row says continuous time and "relaxation rate";
the source's model is a map in discrete time steps with no rate parameter
(its two time scales are the exposure time τ and the transient time τ0 of T).
The row's "link capacities" are the source's (1 + α) L_ij.

### 13.B.4 Engineering

- One new system of the differential-equation engine, `fire-diffuse-fire`
  (`engines/e4_transients.py`), using the engine's existing `advance` hook (a
  system that steps itself) and `events` output. No change to the engine.
  `OdeRule.system` gained the name.
- Closed forms in `analytic_transients.py`, explain text in
  `explain_transients.py`, the spec and the two blocked entries in
  `models/catalogue_transients.py`, each hooked in by one or two lines.
- The web interface needs no change to run the model. It has no view of the
  per-site results (firing times, final concentrations), which a single run
  stores, so the concentration profile of the source's Fig. 2 can be drawn
  from Python only.

## 14. Found while extending the catalogue (batch 11)

Entries are numbered by package: 14.A walks, 14.B crowd, 14.C popularity, 14.D evolution, 14.E markets, 14.F spatial, 14.G edit conflicts (PM-315, built after the owner's answer to O-33). The sections appear in the order the packages were merged.

## 14.G editwar package

Model PM-315 (engine E12). Implemented, with a start chosen by the
implementers as the owner decided (DECISIONS D-054, O-33).

### 14.G.1 PM-315 Collaborative edit-conflict model: implemented with a chosen three-group start

Source read in full, with its figures: Török, Iñiguez, Yasseri, San Miguel,
Kaski, Kertész, Phys. Rev. Lett. 110, 088701 (2013), as the TeX source and
PDF of arXiv:1207.4914v2 (22 Nov 2012), which has the Supplementary Material
appended. The model was blocked in batch 10 (13.D.2, kept as written).

What is from the source: the pair rule (Eq. 1, strict condition
|x_i − x_j| < ε_T), the medium rule (the medium moves if |x_i − A| > ε_A,
the agent moves if |x_i − A| ≤ ε_A), N of each interaction per time step,
consensus as the end, the conflict measure S (Eq. 2), ε_T = 0.2, μ_T = 0.5,
the three parameter pairs of Fig. 2, replacement with probability p_new
"before the interactions", and the medium's uniformly random start
(Supplementary Material).

What is chosen, and marked so in the spec:

- The start: a share of the agents at 0, a share at 1 and the rest at 1/2
  (parameters `share_low`, `share_high`, `position_low`,
  `position_mainstream`, `position_high`; defaults 0.15, 0.15, 0, 1/2, 1).
  The positions follow the source's analysis (mainstream at 1/2, extremists
  at a distance 1/2); the shares are ours. The source's own start is not
  implemented.
- The order within a time step: N times one random pair followed by one
  random agent meeting the medium. The source says "N pairs of agent-agent
  and agent-medium interactions".
- Consensus is tested at the end of a time step.
- Replacement: every agent independently at the start of every time step;
  the newcomer's "random opinion" is read as uniform on [0, 1].
- A conflict period (for the count reported with replacement) is a run of
  consecutive time steps in which the medium moved. The source defines a
  conflict as "the period between two plateaus of S" and does not say how
  long a plateau must be.

Measured (scripts and outputs outside the repository, under
`scratchpad/batch11/editwar/scripts/`; all runs with ε_T = 0.2, μ_T = 0.5):

1. The source's own start, again. Bounded confidence alone for 2000 time
   steps from uniform opinions, then the full model, 10 runs for each of
   N = 300, 1000, 3000: the start is two groups of about half the agents at
   about 0.26 and 0.74 (N = 3000, one draw: 1474 and 1512 agents, 14
   elsewhere). At (ε_A, μ_A) = (0.075, 0.2), regime I, 27 of 30 runs reached
   consensus within 5000 steps (medians 210, 223, 262 steps); at
   (0.075, 0.45) all 30 (medians 55, 65, 70); at (0.15, 0.7) all 30 (medians
   18, 47, 66). This agrees with 13.D.2.
2. The three regimes with the chosen start, 10 runs for each of N = 100,
   300, 1000, 3000 and for equal shares 0.05, 0.1, 0.15, 0.2, limit 20 000
   steps:
   - Regime I (0.075, 0.2): none of the 160 runs reached consensus; the
     median opinion ended between 0.43 and 0.58 (0.49 to 0.53 at share
     0.15). The source: the mainstream "fluctuates for a long time around a
     stable value", relaxation time "astronomical". Agrees.
   - The source also says that in regime I the relaxation time "grows
     exponentially with the number of agents". This could not be measured:
     with shares 0.15, none of 20 runs reached consensus within 200 000
     steps for any of N = 10, 20, 30, 40, 60, 80. Not asserted, not refuted.
   - Regime II (0.075, 0.45): all 160 runs reached consensus, and all ended
     with the median opinion more than 0.2 from 1/2 (near 0.2 or 0.8). The
     source's Fig. 2: consensus near 0.82 after about 370 steps (its N is
     not given). Median relaxation times for N = 100, 300, 1000, 3000: share
     0.05: 686, 1130, 1887, 2118; share 0.1: 722, 877, 1142, 1135; share
     0.15: 490, 537, 558, 697; share 0.2: 488, 431, 498, 514. The source:
     "τ independent of N". With shares 0.15 and 0.2 the dependence is weak
     (a factor 1.4 and 1.05 over a factor 30 in N); with 0.05 it is not
     (a factor 3). The default share 0.15 was chosen with this in view.
   - Regime III (0.15, 0.7): all 160 runs reached consensus; at share 0.15
     the medians are 94, 183, 235, 391 steps and the median opinion ends
     between 0.31 and 0.69. The source's Fig. 2: consensus near 0.3 after
     about 340 steps. The source makes no statement on N for this pair.
3. Not attempted: the phase diagram of Fig. 3(b) and the order parameter of
   Fig. 3(c) (they need the source's start and its N), the velocity of
   Fig. 3(a) (a calculation from the master equation, not a simulation), and
   the relaxation-time formula of the Supplementary Material (Eq. 4 of the
   Letter), which assumes agents spread evenly over [0, 1] and has a fitted
   constant.
4. Agent replacement, μ_A = 0.1, p_new = 0.01 (Fig. 4, inset), from the
   chosen start, conflict periods per time step over steps 1000 to 11 000,
   4 runs for each ε_A from 0.32 to 0.53 in steps of 0.01:

   | N | largest r here, at ε_A | Fig. 4 inset (read by eye) |
   |---|---|---|
   | 80 | 0.145 at 0.38 | about 0.11 at 0.40 |
   | 360 | 0.190 at 0.45 | about 0.20 at 0.45 |
   | 1280 | 0.217 at 0.49 | about 0.38 at 0.48 |

   The place of the maximum agrees within 0.02 and moves up with N as the
   source says; r is below 0.001 from ε_A = 0.52 on, as in the figure (the
   limit 1/(2 − μ_A) is 0.526). The height agrees for N = 360 and not for
   N = 80 and 1280. The height depends on the definition of a plateau,
   which the source does not give; with ours r cannot exceed 1/2. Only the
   place of the maximum is tested (for N = 360). With N p_new = 4 (N = 400
   and p_new = 0.01, or N = 100 and p_new = 0.04) the maximum is at 0.45 to
   0.46 in both cases, as the source's statement that curves fall on each
   other in N p_new requires; its Fig. 1 insets use 0.47, 0.46 and 0.44
   for the three regimes at N p_new = 4.

Checks that do not depend on the start (tests in
`tests/verification/test_batch11_editwar.py`): single meetings by hand; 20
time steps against a second implementation; agents of one opinion, for which
the number of moves of the medium, its final opinion and S are exact; the
source's limit of oscillation ε_A* = 1/(2 − μ_A), both as a two-meeting case
and as whole runs in which S equals the net distance the medium travelled;
the source's boundary of regime III; conservation of the sum of opinions when
the medium cannot move agents; consensus as an end state; the replacement
count against its binomial law.

Registry against source: the row claims a static network; the source has
none. The row's "editor turnover" is the source's replacement probability
p_new.

No misprint was found. One remark on the source: its estimate
n_c ~ 1/(2 ε_T) gives 2.5 groups for ε_T = 0.2, which fits the two large
groups found in item 1 better than the "one large mainstream and two small
extremist groups" of its text.

### 14.G.2 Engineering

- One new rule set of the agent engine, `shared-medium`
  (`engines/e12_medium.py`); `AgentRule.model` gained the name. Its pair
  meeting is the kernel of the Deffuant–Weisbuch rule set
  (`e12_pairwise._dw_meetings`), called for one pair at a time. No change to
  the engine.
- Spec in `models/catalogue_editwar.py`, closed forms in
  `analytic_editwar.py`, explain text in `explain_editwar.py`, each hooked in
  by one to three lines. PM-315 was removed from `BLOCKED_SOCIAL2`, and the
  case for it in `tests/unit/test_api_batch10_social2.py`, which asserted
  that it is blocked, was removed.
- One run of 300 agents at the defaults (regime II, 621 time steps) takes
  0.04 s; 1000 time steps of regime I with 300 agents 0.03 s.
- In regime I and with replacement a run ends at the step limit (1000 steps
  unless set); the explain text says so. With 3000 agents the default
  regime II often needs somewhat more than 1000 steps.
- The web interface needs no change to run the model. It shows the series
  (medium, S, share of dissatisfied agents, median opinion); it has no view
  of the opinions of all agents over time (the source's Fig. 2), which a run
  does not record.
## 14.C popularity package

Three rows filed under engine E5: PM-164, PM-144 and PM-196. All three are
implemented and none is blocked; PM-144 and PM-196 rest on readings that the
owner may want to rule on (14.C.2, 14.C.5). None of the three is listed in
`source_access.json`.

### 14.C.1 PM-164 Renewal-equation epidemic: implemented; continuous time, not discrete; household half of the source not built

Source read in full: Fraser, PLoS ONE 2(8), e758 (2007), the published
open-access article (printable PDF and article XML from the publisher).
Appendix S1, which describes the household simulations of Figs. 2 and 4, was
not fetched.

Implemented: the source's first model (Methods, first section). 'Transmission
is defined by a Poisson infection process such that the probability that,
between time t and t+δ, someone infected a time τ ago successfully infects
someone else is β(t, τ)δ', with β(t, τ) = R(t) w(τ) (Eq. 6), w a gamma density
(the source's choice for influenza and measles) and no depletion of
susceptibles ('the infinite population limit'). R(t) is constant, or changes
once by a factor at a set time (the source's example of transmission 'abruptly
reduced at a time t = t_I'; it gives no numbers for it, so the default factor
is 1 and both parameters are marked as chosen). The estimators of Eqs. 9 and
10 and the relations of Eqs. 8 and 12 are functions in `analytic_popularity`.

Registry row against source:

- The row says discrete time with a count state. The source's model is in
  continuous time; only its estimators (Eqs. 9-11) are written for incidence
  counted per reporting interval, with the generation time 'appropriately
  discretised' (no rule given). The events here have continuous times and the
  estimators take any interval. Section 4.3 already questions the engine
  assignment because of the row's 'discrete-time renewal'; with the source's
  own formulation the model is a point process and E5 fits.
- The row lists no network and the source has none.

Not implemented: the second half of the article, transmission within and
between households (Eqs. 13-39) and the household reproduction number R*.
The registry row describes the renewal equation only. The published values
R* = 2.26 and R_G = 1.21 belong to that part and were not checked.

Reproduced: R = 1.74 for r = 0.20 per day with the gamma generation time of
mean 2.85 and standard deviation 0.93 days (Eq. 12 gives 1.739). The simulated
incidence grows at 0.2002 ± 0.0005 per day (the source's own simulations, of
the household model, gave 0.19 against 0.20).

Chosen, not from the source: one index case at time 0; the step change's
factor (1) and time (30 days); the limit of 100,000 infections for a run
without a time limit.

### 14.C.2 PM-144 SEISMIC: implemented with constant infectiousness and equal follower counts; for the owner to decide

Source read in full: Zhao, Erdogdu, He, Rajaraman, Leskovec, KDD 2015, as
arXiv:1506.02594v1 (the only arXiv version; PDF and TeX source, ten pages).
The ACM text was not fetched, so differences are unknown.

The source is a method for predicting observed cascades. Its process, Eq. 1,
λ_t = p_t Σ n_i φ(t − t_i), is stated in full given two inputs that it leaves
to the data:

- the infectiousness p_t: 'a stochastic process', modelled 'in a nonparametric
  way' and estimated per tweet; no law is given;
- the follower counts n_i: 'independent and identically distributed with mean
  n*'; no distribution and no value of n* is given (only γ n* = 20 with γ < 1).

To simulate, both must be fixed. Here p is constant, which is the assumption
of the source's Proposition 4.1 ('the infectiousness parameter p_s is a
constant p for s ≥ t'), and every resharer has exactly n* followers, the
original poster n_0. These are assumptions of the implementation, marked as
chosen with p = 0.005, n_0 = 20,000 and n* = 100 (a mean of 200 reshares, the
scale of the source's training set, mean 209.8). With a constant p the
simulated cascades cannot show what the source stresses about real tweets,
the changing infectiousness; the estimator and predictor are the source's and
do not depend on that assumption.

Why the model was kept: the rule (Eq. 1), the estimators (Eqs. 3, 5, 6) and
the predictor (Eqs. 7, 8) are stated in full; the predictor and estimator
reproduce the source's central result on the authors' data (14.C.4); and the
simulated process is the special case the source's own proposition treats. If
the owner reads the missing law of p_t and of n_i as rules left open (D-050),
the simulation part should go and only the estimator functions remain, or
the model be blocked.

Registry row against source: the row claims a static-graph substrate with
medium confidence. The source uses no network ('the data set lacks Twitter
network information. The only piece of network information available to us
is the number of followers of a node') and assumes the followers of different
resharers are disjoint. The model runs without a network.

Chosen, not from the source: p, n_0, n*; the observation time (one hour, the
time of the source's validation plot and headline number); α = γ = 1 as
defaults, which give the unbiased predictor of Proposition 4.1 rather than the
source's shrunk one (its α_t of Table 2 and γ n* = 20 are fitted to Twitter and
would bias the prediction for the simulated process; they can be set).

### 14.C.3 PM-144: the printed kernel constant does not normalise the kernel

Sec. 5.2 of the source: s0 = 5 minutes, θ = 0.242 'and chose c = 6.27 × 10^-4
to make ∫ φ(s) ds = 1'. The integral of Eq. 9 is c s0 (1 + 1/θ), which for
c = 6.27e-4, s0 = 300 s and θ = 0.242 is 0.965; the constant that gives 1 is
6.495e-4. The printed c would be exact for θ = 0.2317. Which of the three
printed numbers is rounded or misprinted cannot be told from the source. The
implementation normalises the kernel (c = θ / ((1 + θ) s0)), as the source
says it intends; no test asserts 6.27e-4. On the authors' data the two
constants give the same errors to within 0.01 (14.C.4).

### 14.C.4 PM-144: the source's accuracy on Twitter data, checked outside the test suite

The source's 'Data and Software' section points to snap.stanford.edu/seismic,
where the authors publish the data of Sec. 5 (166,076 tweets with at least 50
retweets; index.csv 8 MB, data.csv 299 MB; retweet times and follower counts
only). The page says the published set keeps tweets without a hashtag whose
poster's language is English, a filter the paper does not mention. The files
were fetched on 2026-12-12 and the package's functions `seismic_infectiousness`
and `seismic_final_size` were applied to the test set as Sec. 5 describes
(tweets posted on days 8-15, 94,256 of them; final count = retweets within 14
days; prediction at time t for tweets with at least 50 retweets by then; α_t
of Table 2; γ n* = 20). Percentiles of the absolute percentage error:

| after | tweets | 50th | 75th | 95th | source |
|---|---|---|---|---|---|
| 5 min | 27,333 | 0.380 | 0.574 | 0.782 | |
| 10 min | 37,340 | 0.250 | 0.441 | 0.714 | 'less than 71%, 44%, and 25%' (95th, 75th, 50th) |
| 15 min | 43,059 | 0.226 | 0.407 | 0.689 | |
| 20 min | 47,105 | 0.211 | 0.388 | 0.676 | |
| 30 min | 52,763 | 0.189 | 0.356 | 0.658 | |
| 60 min | 61,967 | 0.152 | 0.304 | 0.629 | '62%, 30% and 15%' |
| 120 min | 70,507 | 0.118 | 0.256 | 0.593 | |
| 180 min | 74,759 | 0.101 | 0.231 | 0.573 | |
| 240 min | 77,643 | 0.090 | 0.209 | 0.550 | |
| 360 min | 81,285 | 0.075 | 0.179 | 0.517 | |

So the source's two printed sets of percentiles are reproduced to the printed
figure, and its abstract's '15% relative error ... after observing it for just
one hour' with them. Between 0.00% and 0.04% of the predictions are infinite
(estimated p times 20 at or above 1). With the printed constant 6.27e-4 in
place of the normalising one the percentiles differ by at most 0.009.

Other figures from the data: the training set (days 1-7; 71,820 tweets) has a
mean of 205.5 and a median of 109 retweets within 14 days, against the
source's 209.8 and 110; the difference is probably the web page's extra
filter. Not checked: the comparison with the four baseline methods, the rank
correlation, the breakout coverage (Figs. 6-10), and the fit of θ and α_t.
The mean follower count of the retweeters in the published data is about
1,290; it is not a number of the paper and was not used as a default.

This check is not a test: the data are too large for the repository and
their licence is not stated. The script is `scripts/seismic_twitter_check.py`
(about 75 seconds once the files are present). The tests in the repository
check the same functions against numerical integration and against exact
properties of the simulated process.

### 14.C.5 PM-196 Long-term citation impact model: implemented from the main text; the supplement was not read; Eq. 2 and Eq. 3 differ by m; for the owner to decide

Source read: Wang, Song, Barabási, Science 342, 127 (2013), as
arXiv:1306.3293v2 (17 pages: the main text, references and figures; all
read). Not read: the supplementary materials. The publisher answered the
request for them with HTTP 403; the arXiv version does not include them; the
copy on the last author's site (barabasi.com, the published article, 7 pages)
does not either. The main text refers to the supplement for the derivation
of its Eq. 3 ('Solving the associated master equation', S2.2), for the
definition of the constants β and A, and for the statistical tests.

What the main text fixes: the cumulative citations of a paper,
c(t) = m (exp(λ Φ((ln t − μ)/σ)) − 1) (Eq. 3), with m = 30. Differentiating,
dc/dt = λ (c + m) P(t) with P the log-normal density of Eq. 1; no other rate
gives Eq. 3. The implementation is the counting process with that rate: one
citation at a time, at rate λ (c + m) P(t). Its mean is Eq. 3 exactly (the
rate is linear in c), and the count at any age is negative binomial (shown in
the tests; not in the source).

Open points:

- Eq. 2 of the main text prints the citation probability as proportional to
  η c P(t), without m. Taken literally a paper with no citations is never
  cited and Eq. 3 does not follow. The m must enter in the supplement (a
  published comment, arXiv:1405.1574, disputes the supplement's derivation;
  it was seen only as a search result and not used). The rule here is the one
  Eq. 3 implies, not Eq. 2 as printed.
- Whether the supplement defines the random process as a single paper's
  counting process, or only through a growing population of citing papers of
  which Eq. 3 is the average, was not checked. The registry row ('citation
  rate combines fitness, preferential attachment and log-normal ageing';
  count state, continuous time, stochastic, no network) matches the
  single-paper process.
- The unit of time is not named in the main text. μ = 7.38 with the curve of
  Fig. 1E (axis in years, about 420 citations at 30 years) fixes it as days:
  Eq. 3 gives 422 at 10,957 days.

Why the model was kept: the central result of the source, Eq. 3 and what
follows from it (Eqs. 5-7), holds exactly for the implemented rule, and the
printed numbers that depend only on the main text are reproduced. If the
owner requires the supplement to have been read (it is part of the cited
paper and holds the derivation), the model should be blocked until it can be.

Reproduced: c∞ = 51.5 for λ = 1 (Eq. 6 gives 51.55); the bound c∞ < 8.5 for
λ < 0.25 (8.52); C∞ = 300 for Λ = 2.4 (300.7); the curve of Fig. 1E (422
at 30 years, about 231 at 10 years, against about 420 and 225 read from the
figure). C∞ = 812 for Λ = 3.33: Eq. 6 gives 808.15; 812 needs Λ = 3.3346, so the
two printed numbers agree only within the rounding of Λ, and the test asserts
no more than that. C∞ = 366 and 573 for Cell are printed without their Λ and
cannot be checked. Not checked (they need the citation data or the
supplement): the collapse of real papers (Fig. 1F), Eq. 8 for the impact
factor (its symbols are garbled in the text extracted from the PDF and it
was not implemented), the prediction envelopes and the model comparison
(Fig. 4), and the solution λ < 0.25 of Eq. 9 itself.

### 14.C.6 Engineering

- Two new rule kinds of engine E5, each with its engine in
  `engines/e5_popularity.py`: `delayed-offspring` (every event causes a
  Poisson number of later events at random delays; gamma or
  plateau-and-power-law delays; optional weights, one step change of the
  rate, and the SEISMIC forecast) runs both PM-164 and PM-144;
  `ageing-attachment` runs PM-196. Both are exact (no time step).
- A growing process is bounded three ways: the time limit, the step limit
  (100,000 events by default) and a cap of 2,000,000 waiting events, at which
  the run ends with 'size-limit'. None of the three models needs a time
  limit.
- Closed forms in `analytic_popularity.py`, explain text in
  `explain_popularity.py`, specs in `models/catalogue_popularity.py`, hooked
  in by one or two lines each.
- The web interface needs no change to run the models. It has no input for
  an observed cascade, so the SEISMIC estimator can be applied to real data
  from Python only (`analytic.seismic_infectiousness`,
  `analytic.seismic_final_size`).
## 14.F spatial package

Models: PM-159 Metapopulation reaction–diffusion (engine E4, implemented),
PM-311 Lateral inhibition (Delta-Notch) (engine E4, implemented), PM-215
Airport delay propagation (engine E12, blocked). Each entry is also in the
notes of the model's spec or in its blocking reason. Trial scripts and the
downloaded papers are kept outside the repository.

### 14.F.1 PM-215 Airport delay propagation: blocked, the model is a replay of flight data that are not available

Source read: Fleurquin, Ramasco, Eguiluz, "Systemic delay propagation in the
US airport network", Scientific Reports 3, 1159 (2013), the publisher's
open-access PDF (9 pages, all read) and its Supplementary Information
(23 pages: Sections 1 and 2 read in full, Section 3 read as text without its
tables and figures).

- **What the model is.** An agent-based replay of one day of US flight
  operations, minute by minute. Aircraft follow the day's schedule (rotation);
  a flight waits for connecting flights of the same airline that were
  scheduled to arrive within the three hours before its departure, each
  chosen with probability α times the airport's share of connecting
  passengers; arriving aircraft queue at an airport whose hourly capacity is
  β times the number of arrivals scheduled in that hour, and are then served
  for 30 minutes. The measured quantity is the largest connected cluster of
  airports whose mean departure delay exceeds 29 minutes.
- **Why nothing was implemented.** (1) Every input is data that the paper
  does not contain: the schedule of all flights of a day in 2010 with tail
  numbers and airlines (6 450 129 flights of the Bureau of Transportation
  Statistics on-time database), the connecting-passenger share of each of 305
  airports (derived from two further data sets, T100 and DB1B; the supplement
  prints ten of them, Table S3), and the primary delays of the day. Without a
  schedule the model defines nothing: rotations, connections and capacities
  all come from it. A made-up schedule would be invented data. (2) The
  library has no substrate for a timetable (flights with aircraft, airline
  and scheduled times); the registry's "static, temporal" does not describe
  one. (3) The supplement leaves the airport queue open: how an hourly
  capacity decides which aircraft of a first-in-first-served queue may start
  service (the flowchart tests "the aircraft position at the airport queue is
  less than airport capacity"), what happens in an hour with no scheduled
  arrival, and how the initial delay of a rotation is read from the data
  ("replicate exactly the situation of the first flights").
  (4) Every published result is for named days of 2010 (largest cluster hour
  by hour on March 12, April 19 and others; fitted α = 0.19, 0.02, 0.265,
  0.075, 0.263; β = 1) and can only be checked with those data. No download
  of the data was attempted: it is a third-party data set of several million
  records, not the source paper.
- **Registry against source.** The row's "connection probability, airport
  capacity" are the source's α and β; "schedule" is the data input. The row
  says continuous state and discrete time, which matches (delays in minutes,
  one-minute steps).
- **What would unblock it.** The owner supplying the flight records of a day
  and the airport connectivity table, a decision on a timetable substrate,
  and answers to the three open points of the queue.

### 14.F.2 PM-159 Metapopulation reaction–diffusion: preprint read; rule stated in full; µ and β not given separately

Source read: Colizza, Pastor-Satorras, Vespignani, "Reaction-diffusion
processes and meta-population models in heterogeneous networks", Nature
Physics 3, 276 (2007), as the authors' arXiv version cond-mat/0703129v1
(22 pages, all read; the open copy `source_access.json` lists). The online
supplementary information (solution of the stationary equations) is not in
the arXiv file and was not read; nothing implemented depends on it.

- **Engine.** The registry files the model under E4 (differential
  equations), but the process is stochastic with whole numbers of particles
  per node (already noted in section 4). It is implemented as its own stepped
  engine behind code E4, chosen by rule kind (`reaction-diffusion`), with
  every particle followed individually as in the source's Methods. The
  source's rate equations (7)-(10) are a mean-field description; only their
  thresholds are used, in the hints.
- **Registry against source.** The row lists static, temporal and multilayer
  substrates; the source has static networks only, and only those are
  offered. "Reaction rates, mobility rates": the source fixes the hopping
  rate of B at 1 and that of A at 1 or 0; other rates "will be reported
  elsewhere" and are not offered.
- **Not stated in the source.** (1) The probabilities µτ and βτ: only the
  ratio µ/β = 2 (caption of Fig. 2). The defaults µ = 0.5, β = 0.25 are
  marked as chosen. They were chosen because they reproduce the heights of
  the published curves; this is a fit to the figures and is said so in the
  spec. (2) The initial ratio of B to A (the source says it does not matter):
  a parameter, default one half. (3) The length of the runs and the
  averaging: a run reports the mean share of B over its second half. (4) A
  particle on a node without links: it stays.
- **Reproduced.** Exact: the distribution of the number of B particles after
  five steps for three particles on a four-node graph, against the full
  Markov chain of 512 states computed independently (chi-square over 20 000
  runs, all four combinations of reaction type and A moving or not); the
  degree-proportional occupation without reactions. From the source: type I
  with A at rest is absorbed at ρ = 1.2 and 1.5 and active at ρ = 3
  (threshold µ/β = 2); with A moving it is active at ρ = 1.2 and 1.5 on a
  Barabási-Albert network with <k>²/<k²> = 0.43 and absorbed at half the
  threshold of Eq. (6); type II is absorbed at β/µ = 0.8 and active at 1.5
  for both settings of A, at ρ = 20 and 80; A per node is flat in the degree
  with A at rest near the threshold (level 2.2, the figure shows about 2.3)
  and both kinds are proportional to the degree otherwise. Heights read from
  Figs. 2 and 3 (to about ±0.02): 0.22 and 0.37 at ρ = 3 and 4 (measured 0.23
  and 0.37), 0.23 and 0.35 at β/µ = 1.5 and 1.9 (measured 0.22 and 0.35),
  with the chosen µ = 0.5.
- **Mean-field statements that the simulation does not follow exactly**
  (recorded, not asserted). (a) The stationary shares 1 − µ/(βρ) and 1 − µ/β
  lie well above the simulated ones (0.33 against 0.23 at ρ = 3), in the
  source's figures as here: the simulation converts an A particle with
  probability 1 − (1 − β)^b, less than βb. (b) "ρA,k = µ/β" for A at rest
  holds only near the threshold; at ρ = 3 the hubs hold 3.7 A particles
  against 2.2 on nodes of degree 2. (c) The type II threshold "is not
  affected by changes in the total density": measured on 2000 nodes it is
  below β/µ = 1.1 at ρ = 80, near 1.1 at ρ = 20 and between 1.2 and 1.5 at
  ρ = 5. (d) Eq. (6) is a mean-field value: the source's own Fig. 2 shows
  first activity near ρ = 0.5 for V = 10⁴ against 0.64 from Eq. (6); the
  tests bracket the threshold and do not assert its value.
- **Not implemented.** The data-driven metapopulation model of 500 US urban
  areas (Fig. 4): it needs air-travel and census data. The source's networks
  (uncorrelated configuration model with a degree cut-off at sqrt(V)): the
  library's `power_law_configuration` generator was not used, so the curves
  for diffusing A in Fig. 2, which depend on the network, were not compared
  point by point.

### 14.F.3 PM-311 Lateral inhibition (Delta-Notch): journal pages read; implemented as written

Source read: Collier, Monk, Maini, Lewis, "Pattern formation by lateral
inhibition with feedback: a mathematical model of Delta-Notch intercellular
signalling", J. theor. Biol. 183, 429-446 (1996): the journal's 18 pages as
deposited in the Oxford University Research Archive (the open copy
`source_access.json` lists; it calls it a submitted version, the file is the
typeset article), all read, appendices included.

- **Registry against source.** The row's key parameters "feedback strength,
  activation thresholds" are not parameters of the source. Its parameters are
  a, b, k, h (the shapes of f and g) and v (ratio of decay rates); the
  feedback strength f'(d*) g'(n*) follows from them and is given in the
  hints. Engine E4, continuous state and time, deterministic: all match.
- **Network.** The source has lines and hexagonal arrays of cells. The model
  is defined through "the mean of the levels of Delta activity in the cells
  adjacent to cell P", which is taken over the neighbours of a node on any
  undirected, unweighted network. The source's zero boundary condition (no
  Delta outside the array) is the parameter `contacts`: with a fixed number
  of contacts per cell, a cell with fewer neighbours averages over missing
  ones with zero Delta. The default, 0, is the plain mean (the periodic
  case); the default is marked as chosen.
- **Choice of this library.** The source ties fate to "low" or "high" Notch
  without a number. The reported counts of low-Notch cells use the Notch
  level of the homogeneous steady state as the dividing line (with
  `contacts` set, still that of cells whose every contact is a neighbour).
- **Reproduced.** The right-hand side written out by hand; the steady states
  of two cells (Appendix A) by independent root finding, to 8 digits; the
  growth rates of Appendix B on a ring (v = 0.3, 1, 4) and on a hexagonal
  array to 4 digits; stability for −2 < f'g' < −1 on the hexagonal array and
  instability on the ring; Fig. 3 (cell 1 ends low, levels 0.0029 and 0.9615,
  the cells staying as close as at the start until the mean is within 0.03
  of the homogeneous level); no two adjacent low-Notch cells in ten lines of
  70 cells, with adjacent high-Notch pairs occurring; the period-three
  pattern on a 6 × 6 periodic hexagonal array from five random starts.
- **Not compared.** Fig. 4 cell by cell (its initial values are given only
  as a plot); Fig. 6(a), 8 × 8 with zero boundary, and Fig. 6(b), 7 × 7
  periodic, whose final patterns depend on the random start; on the 7 × 7
  periodic array the run had not settled by time 100. The limits of very
  small and very large v (Fig. A2).
- **Own derivation, marked as such.** The hint for a general network (the
  homogeneous state is unstable when the smallest eigenvalue of the
  neighbour-averaging matrix times f'g' exceeds 1) is Appendix B applied to
  a general network; it reduces to the source's two conditions.

### 14.F.4 Engineering

- `OdeSystem` gained an optional `check` (parameter checks of a system on a
  graph that need no graph), so that the service's check before the run can
  refuse them; used by `lateral-inhibition`.
- The reaction-diffusion engine does a fixed amount of work per step,
  proportional to the number of particles, which is limited to 20 million
  and checked before any array is made.
- The web front end needs no change for either model. The hexagonal arrays
  of the source are not among the network generators; the tests build them.
## 14.A walks3 package

Three rows about walks: PM-148 and PM-167 (engine E3) and PM-321 (engine E1).
All three were implemented from the authors' arXiv versions of the papers the
registry cites (the copies listed in `source_access.json`; each is the only
arXiv version and carries the registry's DOI); none is blocked.

### 14.A.1 PM-148 Continuous-time quantum walk: start on one node only; misprints in the source's examples

Source read: Mülken, Blumen, Physics Reports 502, 37–87 (2011), as
arXiv:1101.2572v1 (12 January 2011; TeX source, 39 pages in print). Read in
full: Secs. 1–3 (introduction, definitions, efficiency), the star and
complete-graph parts of Sec. 4.1 and the opening of Sec. 6 (absorption). The
rest of this review (other networks, long-range couplings, disorder, traps,
phase space, master equations) applies or extends the same definition and
was looked at by its headings only; the spec says `read="sections"`.

Registry row against source: consistent ("Hamiltonian from the Laplacian" is
the source's H = γA, with A the connectivity matrix). The row files the model
under engine E3 with a note in `triage.py` that it needs complex amplitudes
on the linear engine; that is how it is done (see 14.A.4).

Implemented: the walk of Sec. 2.3, α_kj(t) = <k|exp(−iγAt)|j>,
π_kj(t) = |α_kj(t)|², started on one node; and, as the variant `classical`,
the random walk of Sec. 2.2, p_kj(t) = <k|exp(−γAt)|j>, which the source
compares it with throughout. γ defaults to 1, the value all the source's
closed forms are written with.

Left open by the source, and what is done:

- The source says "the initial state can be any distribution involving all
  the nodes" but defines only the start on one node; a quantum state spread
  over several nodes also needs relative phases, which the source does not
  give. The main rule refuses any start but a single node.

Not implemented: long-range couplings (Sec. 5.1), disorder (Sec. 5.2),
absorption at trap nodes (Sec. 6, H − iΓ), coupling to an environment
(Sec. 7.2).

Misprints and slips in the source (arXiv v1), each checked numerically:

1. **Star, average return probabilities (Sec. 3.1).** Printed:
   p̄(t) = [1 + (N−2) e^(−t) + e^(−(N−2)t)] / N and
   |ᾱ(t)|² = |1 + (N−2) e^(−it) + e^(−i(N−2)t)|² / N². The source gives the
   eigenvalues 0, 1 (N−2 times) and N one sentence earlier, so the last
   exponents are Nt. For N = 7, t = 0.7: exact 0.49862 and 0.61467; printed
   formulas 0.50187 and 0.47660. The test asserts the corrected forms.
2. **Ring, long-time averages (end of Sec. 2.4).** Printed: χ_kj = 1/N² for
   k ≠ j and 1/N for k = j (odd N); 1/N² for k ≠ j and 1/2N for k = j and
   k = j + N/2 (even N). These do not sum to 1 over k. The exact values, from
   the source's own definition of χ and confirmed by the time average of the
   engine's run, are (2N−1)/N² at k = j and (N−1)/N² elsewhere (odd N), and
   (2N−2)/N² at k = j and k = j + N/2 and (N−2)/N² elsewhere (even N). For
   N = 5: 0.36 and 0.16 against the printed 0.20 and 0.04. **The printed
   values do not reproduce and are not asserted**; the exact ones are.
3. **Star, start on the core (Sec. 4.1.2).** "for t = (2r+1)π/N all the
   probability is distributed over all but the core node": the source's own
   π_11(t) gives (N−2)²/N² on the core at that time, zero only for N = 2. The
   formula is right (the engine reproduces it to 1e-10); the sentence is not.
4. The uniform eigenstate is printed as (1/N) Σ|l> instead of (1/√N) Σ|l>
   (Sec. 2.2), and the long-time average χ̄ of the average return probability
   is printed without the sum over nodes j (Sec. 3). Neither affects a number.

Reproduced from the source: the star's π_11(t) and π_22(t) and its four
long-time averages χ_11, χ_21, χ_22, χ_32; the complete graph's π_kj(t); the
ring's amplitudes and energies E = 2 − 2 cos θ; π̄(t) ≥ |ᾱ(t)|² with equality
on the ring; the classical limit 1/N.

### 14.A.2 PM-167 Non-backtracking random walk: runs on non-regular networks too; nodes with one neighbour refused

Source read: Alon, Benjamini, Lubetzky, Sodin, Commun. Contemp. Math. 9,
585–603 (2007), as arXiv:math/0610550v1 (18 October 2006; TeX source, 18
pages, all read). Equation and theorem numbers below are the preprint's.

Registry row against source: consistent ("walk that never returns along the
edge it just used", no parameters). `triage.py` notes "a state space of
directed edges on the linear engine"; the exact-distribution variant does
exactly that (14.A.4).

Implemented: the Markov chain of Sec. 1.2: first step to any neighbour of the
start with probability 1/deg(w_0), then from (u, v) to (v, w), w ≠ u, with
probability 1/(deg(v) − 1). The main rule samples a walker; the variant
`distribution` iterates the exact probabilities.

Left open by the source, and what is done:

- The definition is stated for "an undirected graph G"; all results are for
  d-regular graphs, d ≥ 3, connected and not bipartite. The walk is run on
  any undirected, unweighted network without self-loops whose nodes all have
  at least two neighbours. At a node with one neighbour 1/(deg(v) − 1) is
  undefined and the source does not say what happens; such networks are
  refused.

Not asserted: Theorem 1.3 (largest number of visits over n steps is
(1 + o(1)) log n / log log n on regular expanders of girth at least
10 log_(d−1) log n) is an asymptotic statement. Measured on one random
3-regular graph with n = 4000 over n steps: mean largest number of visits
6.0 for the non-backtracking walk (200 walks) against 14.8 for the simple
walk (40 walks); log n / log log n = 3.9, log n = 8.3. The test asserts only
the order (non-backtracking below log n below simple, gap above ten standard
errors).

Reproduced from the source: Eq. (10) (number of non-backtracking walks)
against direct counting; Eqs. (11)–(12) (Chebyshev form); Eq. (13); Claim 2.2
at every step up to the precision of double numbers; Theorem 1.1 on the
Petersen graph, a prism, a random 4-regular graph and K_6 (Remark 2.6:
1/√(n−2) against 1/(n−1)); Corollary 1.2. No misprint found.

### 14.A.3 PM-321 Rotor-router walk: link order and where walkers are added are settings; Fig. 3's count not reproduced

Source read: Priezzhev, Dhar, Dhar, Krishnamurthy, Phys. Rev. Lett. 77, 5079
(1996), as arXiv:cond-mat/9611019v1 (4 November 1996; TeX source, 8 pages,
all read; the figures' captions read, the figures themselves not decoded).

Registry row against source: the row's name is the later common one; the
source calls the model "Eulerian walkers". Mechanism and parameters (rotor
order, initial rotor states) agree with the source's bond labels and arrows.

Implemented: rules (i) n_j → n_j + 1 (mod τ_j) and (ii) move along the new
arrow; the closed graph (main rule) and the graph with sink nodes (variant
`open`), where a walker that reaches a sink leaves and a new one is added.

Left open by the source, and what is done:

- **Labels of the bonds.** Any fixed numbering 1…τ_j. Here: by the numbers
  of the neighbouring nodes. A network carries no geometry, so the clockwise
  order of the source's square-lattice simulation (Fig. 3) is not available;
  on the generated lattice the order is up, left, right, down. The exact
  results (Euler circuit, group of the addition operators, Det(Δ), G = Δ⁻¹)
  hold for any order and are verified.
- **Where a walker is added.** "with probability p_i (Σp_i = 1)", left
  general. Here: every node that is not a sink with equal probability.
- **Which nodes are sinks.** The source's sink is the boundary of a lattice.
  Here a parameter; node 0 unless set (our choice).
- **End of a run on a closed graph.** The source's walker goes on for ever.
  The run is ended when the last Σ τ_j moves used pairwise different link
  directions, i.e. after one full Euler circuit (our choice; the dynamics is
  not changed).

Not reproduced (rule stated in full, so the model stays; nothing asserted):

- **Fig. 3 caption**: after 10⁵ steps on a square lattice with random arrows
  and clockwise turns, "the cluster of approximately 12500 sites visited
  exactly four times in the last 50,000 steps". 12500 = 50000 / 4 is the
  largest number possible and would leave no step for the "grey sites at the
  boundary ... visited less than four times" of the same caption. Measured
  with a separate script, clockwise order, four random starts: 5537, 6044,
  6058, 7901 such sites out of 10 300 to 11 500 visited. With the engine's
  order: 9347 to 10 326 out of 15 300 to 17 000. The script is kept outside
  the repository (scratch directory `batch11/walks3_scripts/fig3_clockwise.py`).
- **R ~ t^(1/3) on the square lattice** (so the number of visited sites
  S ~ t^(2/3)): measured exponents of S between 10⁵ and 10⁶ steps and
  between 10⁶ and 10⁷ steps, means over six starts: 0.73 and 0.69
  (clockwise), 0.74 and 0.70 (engine's order). Approaching 2/3 from above;
  consistent with the source, not asserted. On a line the source's
  S ~ t^(1/2) is asserted (measured: 199, 400, 801 sites after 10⁴, 4·10⁴,
  16·10⁴ steps).

Not implemented: the generalisation with r walkers waiting at a node
(r = τ_j is the sandpile model; Fig. 4); the arrow correlation function
(Eq. 5); the durations of cyclic intervals (exponent 1.75, a private
communication cited by the source). Diffusive motion in three dimensions is
stated by the source without numbers and was not checked. No misprint found.

### 14.A.4 Engineering

- `LinearRule` gained two fields. `coherent` turns a flow into the evolution
  of complex amplitudes (the engine keeps the amplitudes and reports
  |ψ|²); `no_return` makes the walker non-backtracking and, in `iterate`
  mode, moves exact probabilities on the directed links (a lift, a step and
  a projection matrix, `engines/e3_arcs.py`). Both are handled inside the
  existing E3 engine by a few branches; no new engine for E3.
- One new rule kind and stepped engine for E1: `rotor-walk`
  (`engines/e1_rotor.py`), registered in `RULE_ENGINES`. A run makes at most
  2,000,000 moves and then ends with "size-limit": a single run keeps one
  row of its series per move.
- The quantum walk is computed with the action of the matrix exponential,
  as all flows of the engine are; the work grows with γ × time × the largest
  degree, and nothing caps it (the same holds for the existing flows).
- `api/app.py`: a coherent flow is offered a single start node.
  `api/checks.py`: one more message (a non-backtracking walk needs two
  neighbours everywhere).
- The web interface needs no change to run the three models. It has no view
  of the rotor walk's arrows (stored per node in a single run), and for the
  quantum walk it shows the node probabilities like any other node value;
  the return probability is not a series of its own.
## 14.B crowd package

Models PM-065 (engine E12 in the registry), PM-247 (E1), PM-320 (E1). One was
implemented (PM-320) and two are blocked after trials. None of the three is
listed in `source_access.json`; each was read as the authors' arXiv version of
the paper the registry cites (TeX source and PDF from arxiv.org).

### 14.B.1 PM-320 q-model of force propagation: implemented; two misprints in the preprint

Source read in full: Coppersmith, Liu, Majumdar, Narayan, Witten, Phys. Rev. E
53, 4673 (1996), as arXiv:cond-mat/9511105v1 (21 Nov 1995), 37 pages: text,
appendix, notes and figure captions. No value was taken from a figure. The
published version was not seen, so whether it corrects the misprints below is
not known.

- The rule is stated in full (Sec. II A, Eq. 2.1): w(D + 1, j) = 1 + Σ_i
  q_ij(D) w(D, i), the N fractions of a site summing to 1 and independent
  between sites. Implemented with the four fraction laws the paper uses:
  uniform (Sec. II D 1), the power family (Sec. II E 2), the two-value law of
  Eq. 2.7 (q₀ = 0 is the critical case of Sec. II B, q₀ = 1/N the equal
  split), and the three-piece law fitted to the sphere packings (Sec. III),
  on the two lattices the paper simulates: the fcc lattice with N = 3 and the
  two-dimensional system with N = 2 ("chain").
- **Misprint 1 (Sec. II E 2).** The preprint introduces the power family as
  "f(q_ij) = q^r, for all integer r (the uniform distribution is r = 0)" with
  a load law "P_r(v) ∝ v^(r+N−1) e^(−Nrv)", and in the same paragraph gives
  its transform (1 + s/(Nr))^(−Nr) and proves it with an identity in
  x^(r−1). The two do not agree (at r = 0 the transform is undefined). The
  transform and the identity are the consistent pair: density of a fraction
  proportional to q^(r−1), r = 1 uniform, load law a gamma law of shape N r,
  which at r = 1 is Eq. 2.24. Simulated on the fcc lattice at depth 1024
  (16 384 sites) with r = 2 and r = 3, a Kolmogorov–Smirnov test accepts the
  gamma law of shape N r (p > 0.01) and rejects shapes N (r + 1) and r + N
  (p < 10⁻⁶). The parameter r of the spec follows the transform.
- **Misprint 2 (Appendix A).** The density of one fraction of the uniform law
  is printed first as (1/(N−1)) (1−q)^(N−2); the normalised form, (N−1)
  (1−q)^(N−2), is at the end of the same appendix and in Sec. II D 1.
- **Finite depth.** The paper's load law is the limit of large depth. An
  exact recursion for the two-point function of the loads on a finite
  periodic lattice (derived in the verification file from Eq. 2.1; it holds
  for every fraction law) gives the variance of load / depth at any depth.
  With uniform fractions it is below the limit 1/N by 0.9% at depth 1024 on
  a 128 × 128 fcc lattice (the paper's Fig. 7 depth), and by about
  1.1/√D on the chain: 7% at depth 1000, 3.5% at depth 4000. So the paper's
  law cannot be tested on the chain at any depth a test can afford; the
  chain is checked through the recursion instead. Nothing in the paper
  contradicts this (its N = 2 figure compares two simulations).
- Not attempted: Figs. 2 to 5, 7 and 8 as curves (no numbers are printed for
  them); the exponents of the critical case (c = 4/3 for N = 2, 3/2 for
  N ≥ 3), which are quoted from other papers and would need a scaling
  analysis over depth. For the record, the three-piece law at the paper's
  p = 0.017 and l = 0.1635 gave a variance of 0.44 against 0.33 for uniform
  fractions (one run, 16 384 sites, depth 1024); the paper says that the
  change "has little effect on P(v)" and shows it only as Fig. 8. No test
  asserts either.
- Left open by the source and decided here: (1) which three sites of the
  layer below a site of the fcc lattice rests on, in coordinates: (x, y),
  (x + 1, y), (x, y + 1) on a periodic width × width layer; (2) in the
  two-value law, which site below gets the large fraction: one chosen
  uniformly at random, as the induced density of Eq. 2.7 implies; (3) in
  the "line" piece which site gets nothing: one chosen uniformly at random.
- Not implemented: the randomly rewired lattice the paper uses to simulate
  mean-field theory (Fig. 5; it does not say whether the permutations are
  redrawn at every layer); the molecular-dynamics sphere packing of Sec. III,
  which is a different model.
- Defaults from the source: fcc lattice, depth 1024, uniform fractions,
  q₀ = 0.1, p = 0.017, l = 0.1635. Chosen here: width 128 (the paper uses 512
  and 1024; 128 keeps a run to one or two seconds) and r = 2 (the paper names
  no value).
- Registry against source: the row lists a static network (confidence low);
  the source has a regular lattice of layers, which is built into the model,
  and the model runs without a network. The row files a continuous load on
  the discrete-state engine, as section 4.2 already notes.
- Verification (`tests/verification/test_batch11_crowd.py`, 19 tests): the
  equal split loads every site with exactly its depth; the total load is
  sites × depth for all four laws; one layer from given loads against the
  eight outcomes worked out by hand; the variance at finite depth against the
  exact recursion for eight combinations of lattice and law (400 runs each,
  4 standard errors); Eq. 2.24 by a Kolmogorov–Smirnov test, tail shares and
  the absence of correlation between neighbours at the model's defaults; the
  gamma law of the power family and the rejection of the misprinted
  readings; the critical case (whole-number loads, and the exact share
  ((N−1)/N)^N of sites that carry only themselves); the four fraction laws
  against their definitions.
- Engineering: new rule kind `LoadPropagationRule` ("load-propagation") on E1
  with the engine `engines/e1_layers.py`, found through `RULE_ENGINES`. Spec
  and blocked entries in `models/catalogue_crowd.py`, explain text in
  `explain_crowd.py`, closed forms in `analytic_crowd.py`. A layer may have
  at most 4 × 10⁶ sites. One run at the defaults (16 384 sites, 1023 layers)
  took 1.6 to 2.0 s on the shared test machine. The web interface needs no
  change to run the model; it has no view of the per-site loads of the last
  layer, so the load histogram can be drawn from Python only.

### 14.B.2 PM-065 Social force: blocked, the stated forces do not give lanes in a literal simulation

Source read in full: Helbing, Molnár, Phys. Rev. E 51, 4282 (1995), as
arXiv:cond-mat/9805244v1 (TeX source, 18 pages with the four result figures).

The equations of motion are stated in full with their constants: acceleration
towards the desired velocity (v⁰ e − v)/τ with τ = 0.5 s; repulsion from other
pedestrians −∇V(b) with V = 2.1 m²s⁻² e^(−b/0.3 m) and b the semi-minor axis of
an ellipse of step length v_β Δt, Δt = 2 s (Eq. 4); repulsion from borders
with U = 10 m²s⁻² e^(−r/0.2 m); a weight c = 0.5 for forces from outside a
200° angle of sight; desired speeds Gaussian with mean 1.34 m/s and standard
deviation 0.26 m/s; speed capped at 1.3 v⁰.

What the paper leaves open about its simulations: the inflow ("pedestrians
enter the walkway at the ends at random positions": no rate, no rule for the
velocity of an entering pedestrian), the initial condition, the integration
scheme and time step, and how the number of lanes of Figs. 2 and 3 is counted.

What was measured (trial code outside the repository; the analytic force was
checked against a numerical gradient of V(b) to 8 digits). Walkway 50 m × 10 m
with walls on the long sides; 150 pedestrians, 75 per direction, for the
0.3 m⁻² of Fig. 3, placed uniformly at random; explicit Euler steps of 0.05 s;
a pedestrian that reaches its far end re-enters at its near end at a random
position across the width with its desired velocity ("random"), or at the
same position with periodic interaction along the walkway ("periodic", the
variation the paper says would stabilise the lanes). Lanes were measured by an
order parameter over ten 1 m wide bands along the walkway: the sum over bands
of (n₊ − n₋)²/(n₊ + n₋), divided by the number of pedestrians; it is about
1/15 for 150 pedestrians mixed at random and 1 for separated lanes.

1. Random re-entry, 5 runs of 1000 s: order parameter 0.073 at the start,
   0.083 averaged from 500 s to 1000 s. Periodic, 5 runs: 0.073 and 0.099.
2. Six runs of 4000 s (three of each kind): averages after 500 s between 0.08
   and 0.12; the largest value at any of 41 sampled times was 0.22.
3. A local measure (the share of same-direction pedestrians among those
   within 5 m along and 0.75 m across, rescaled to 0 for mixed and 1 for
   separated): 0.07 and 0.09 after 500 s, against 0.02 at the start.
4. The pedestrians walk at 0.93 of their desired speed on average and stay
   spread evenly over the walkway; a snapshot shows no lanes. The paper's
   Fig. 2 shows four lanes over the whole 50 m, with pedestrians of one lane
   walking in file about 1.3 m apart.

A possible reason, from the formulas as printed (not established): with
Δt = 2 s the ellipse of a pedestrian β reaches v_β Δt ≈ 2.7 m ahead of it, and
b = 0 on the whole segment between β and that point. Close to that segment
|∇b| is at least 1, so a pedestrian walking in file within 2.7 m in front of
β is pushed sideways with c V⁰/σ = 3.5 m/s² or more, which is more than the
2.7 m/s² (v⁰/τ) with which a pedestrian at rest starts walking. Files as close
as those of Fig. 2 would then not be stable under Eq. 4 as printed. Whether
the authors' program used the relative velocity, a different step length or
a different weight is not in the paper.

Under the line of D-050 (open simulation rules, and the literal reading does
not give the central result) nothing is implemented and PM-065 is in
`BLOCKED`. The second result of the paper (oscillating flow through a narrow
door, Figs. 4 and 5) was not tried; the paper gives no door width, room size
or number of pedestrians for it.

If the owner wants the force law as a model without the claim of lanes, it
fits the agent engine (E12) as a new rule set with the existing neighbour
search; exact checks would be the relaxation v(t) = v⁰(1 − e^(−t/τ)) of a
single pedestrian, the force against the gradient of V(b), and the speed cap.

Registry against source: the row lists no substrate, which agrees with the
source (pedestrians in continuous space). Its parameters (desired speed,
relaxation time, interaction strengths) are the source's v⁰, τ, V⁰ and U⁰;
the source also has the ranges σ and R, the step time Δt, the angle of sight
and the weight c. The row says randomness "either"; the paper's simulations
are deterministic apart from the desired speeds and the entry positions
(fluctuations are in the equations but were left out of the simulations).

### 14.B.3 PM-247 Floor-field pedestrian automaton: blocked, inputs of both variants are missing and the central result did not appear

Source read in full: Burstedde, Klauck, Schadschneider, Zittartz, Physica A
295, 507 (2001), as arXiv:cond-mat/0102397v1 (TeX source and the ten figure
files, 22 pages).

The paper presents a general scheme (transition probabilities proportional to
a matrix of preferences times a static and a dynamic floor field, parallel
update, conflicts resolved at random) and two concrete variants.

**Variant 1: discrete fields ("bosons"), evacuation of a room (Sec. 2.3,
3.1).** Stated: moves to the four nearest cells; the probability of a move
proportional to exp(β J_s Δ_s) exp(β J_d Δ_d) (1 − n) d_ij, with the two
corrections d_ij for a pedestrian's own trace and for inertia (J_0); a moving
pedestrian leaves one dynamic boson; after the moves the oldest boson of every
cell is destroyed with probability α if it is older than one step; conflicts
won with probability 1/m. Figs. 4 and 5 give the mean evacuation time against
α for J_s = 2 and J_s = 1/2 with J_d = J_0 = 1, β = 10. Not stated: the size
of the room, the number of people, the values of the static field ("decreases
radially from a maximum value at the door to zero at the corners opposite":
the maximum is not given), the width of the door and how a pedestrian leaves
through it, the number of runs, and whether staying put is one of the
choices (the probability is written for jumps to neighbour cells, but the
matrix of Sec. 3.1 has a centre element M_0).

Trial (code outside the repository). Room of 41 × 41 cells and 200 people:
both measured from the first panel of Fig. 3 (cell pitch and number of
symbols), not stated in the paper. Door: one cell in the middle of one wall;
a pedestrian that steps onto it is removed. Static field: the largest
distance to the door minus the distance, rounded to a whole number. The
paper's values below were read from the plotting commands inside its figure
files; times are in steps, for α = 0.1, 0.2, ..., 0.9.

| | α = 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| paper, J_s = 2 (Fig. 4) | 1114 | 527 | 371 | 301 | 262 | 240 | 227 | 217 | 209 |
| trial, must move if it can, J_s = 2 | none ended | none | none | none | 6 of 10 ended | 405 | 405 | 405 | 406 |
| trial, may stay, J_s = 2 | 1973 | 956 | 680 | 548 | 450 | 417 | 408 | 402 | 401 |
| paper, J_s = 1/2 (Fig. 5) | 1973 | 799 | 536 | 439 | 389 | 370 | 367 | 379 | 416 |
| trial, must move if it can, J_s = 1/2 | none ended | none | none | none | none | 472 | 450 | 448 | 434 |
| trial, may stay, J_s = 1/2 | 2782 | 1277 | 908 | 694 | 607 | 544 | 500 | 477 | 444 |

"Must move if it can": 10 runs per point, limit 200 000 steps. "May stay"
(staying has weight 1): 6 runs per point, all ended. (That 1973 appears in two
rows is a coincidence.) With staying allowed the trial follows the shape of
Fig. 4 at about 1.8 times the paper's times, which a smaller crowd or a wider
door would change; but for J_s = 1/2 the trial's times fall throughout,
where the paper's central finding is a minimum at an intermediate α (367 at
α = 0.7, rising to 416 at 0.9). With a one-cell door the trial cannot go
below two steps per person (the cell in front of the door is refilled only
every other step), while the paper's 209 steps for a crowd of about 200 need
nearly one person per step. So the door, at least, is not as read here, and
the paper does not describe it.

**Variant 2: continuous field, lane formation in a corridor (Sec. 2.4, 3.2,
Appendix B).** Stated: the field equation with D = 0.01875 and δ = 0.005, the
probability (M_ij + b_2) exp((F_ij − F_avg) b_1) with b_1 = b_2 = 0.15, the
field increment min((1 − F) g_1, g_2) with g_1 = 0.23, g_2 = 0.10, three
blocked steps to become "unhappy" and four free ones to become "happy"; the
screen picture of Fig. 6 shows the happy matrix (velocity 1, both standard
deviations 0). Not stated: the matrix of preferences of the unhappy mode
("greater standard deviations and a reduced velocity", no numbers), the field
threshold above which an unhappy pedestrian becomes happy at once, whether
the field is raised at every move after the third or at every third move,
the initial condition, and the factor r of the velocity profiles. Without
the unhappy matrix the variant cannot be run at all, so no trial was made;
any values would be ours.

Under the line of D-050 nothing is implemented and PM-247 is in `BLOCKED`.
The paper cites the first author's diploma thesis for details; it is a
different document and was not used.

If the owner accepts a room, a crowd, a door and a static field given as
parameters and marked as chosen, variant 1 could be built as a stepped engine
under E1 (it needs per-cell boson counts with ages, and the parallel conflict
step); what it would be checked against is open, since Figs. 4 and 5 are the
only numbers in the paper.

Registry against source: the row lists a static network (confidence low); the
source has a grid of cells. The row's parameters (static and dynamic field
couplings, trace decay) are J_s, J_d and α of variant 1; variant 2 has b_1,
b_2, g_1, g_2, D and δ instead. The row says "binary" state; a cell is empty
or occupied, but the fields are integers (variant 1) or reals (variant 2).
## 14.E markets package

Three models: PM-136 Overlapping-portfolio contagion, PM-226 Product-space
diffusion and PM-192 Log-periodic power law. All three are implemented. Each
source was fetched from arxiv.org as a PDF and read as text, with the figures
that are used below read as page images.

### 14.E.1 PM-136 Overlapping-portfolio contagion: copy read; three of the paper's figures match a market-impact constant of 1, not the stated 1.0536

Source read: Caccioli, Shrestha, Moore, Farmer, "Stability analysis of
financial contagion due to overlapping portfolios", arXiv:1210.5987v1 (the
only arXiv version, 25 pages), the authors' preprint of the article the
registry cites (doi 10.1016/j.jbankfin.2014.05.021). Read in full (text, appendices, captions; Figs. 2, 3 and 4 read
as images). The journal version was not compared.

What is implemented (Secs. 3.1 to 3.3 and 4.1): banks and assets as the two
sides of a network; a bank fails when its loss at current prices exceeds its
equity (holdings over leverage λ); a failed bank sells all it holds; an asset
of which the share x has been sold is worth exp(-α x). Rounds are synchronous.
The rule is monotone, so the final set of failed banks does not depend on the
order. A bank whose loss equals its equity survives (Eq. 5 has a strict
inequality); a relative tolerance of 1e-12 decides the tie.

Defaults from the source: λ = 20 and α = 1.0536 (Sec. 3.3: "a 10% price drop
when 10% of the asset is liquidated"), shock 35% of the price of one random
asset (caption of Fig. 2). `banks` is bookkeeping (which nodes are banks).

**The stated α does not give Figs. 2, 3 and 4 (left).** Trial runs of the
literal rule (N = M = 10,000, 1,000 runs per point for the asset shock, 400
or 500 otherwise; probability of a cascade above 5% of banks; figure values
read off the plots, about ±0.02):

| case | paper | α = 1.0536 | α = 1 |
|---|---|---|---|
| Fig. 2, asset shock, μ_b = 1.5 | 0.58 | 0.573 | 0.566 |
| μ_b = 5 | 0.97 | 0.951 | 0.956 |
| μ_b = 7 | 0.68 | 0.757 | 0.656 |
| μ_b = 8 | 0.235 | 0.313 | 0.218 |
| μ_b = 8.5 | 0.085 | 0.127 | 0.038 |
| μ_b = 9 | 0.01 | 0.031 | 0.010 |
| Fig. 3, one failed bank, μ_b = 5 | 0.87 | 0.9225 | 0.862 |
| μ_b = 6 | 0.57 | 0.6275 | 0.528 |
| μ_b = 7 | 0.26 | 0.305 | 0.234 |
| μ_b = 8 | 0.03 | 0.06 | 0.034 |
| Fig. 4 left, μ_b = 3, λ = 10 | 0.345 | 0.445 | 0.352 |
| μ_b = 3, λ = 11 | 0.62 | 0.7175 | 0.61 |
| μ_b = 5, λ = 13 | 0.10 | 0.1975 | 0.11 |
| μ_b = 5, λ = 14 | 0.285 | 0.3775 | 0.252 |
| μ_b = 5, λ = 18 | 0.745 | 0.8275 | 0.752 |

Counting a tie as a failure moves the α = 1.0536 column further from the
paper (0.789, 0.342, 0.137, 0.033 at μ_b = 7 to 9). With α = 1 all points
agree with the figures within reading and sampling error except μ_b = 8.5 of
Fig. 2 (0.038 against 0.085). Fig. 4 (right), where α is on the axis, agrees
as stated: (μ_b, α) = (3, 0.5) 0.5725 against 0.57; (3, 0.6) 0.84 against
0.845; (5, 0.6) 0.065 against 0.07; (5, 0.7) 0.4025 against 0.39; (5, 0.8)
0.6075 against 0.64; (5, 1.0) 0.8575 against 0.865. Eq. 19 of the paper (the
largest overlap l* for the general case) is also printed without α, which is
right for α = 1 only; Eq. 18 carries it. So the figures were most likely
made with α = 1. The default stays the stated 1.0536, the comparison with
Figs. 2, 3 and 4 (left) is not asserted in a test, and Fig. 4 (right) is.
The central result (no global cascades at low and at high diversification,
nearly complete ones between; the size of a global cascade stays near 1 up
to the edge of the window) reproduces with either value and is tested.

Not reproduced, not attempted: Figs. 5 to 8 (heterogeneous degrees, the
dependence on crowding in full, the policy experiments of Sec. 5). Fig. 2
(right, crowding 2 and 0.5) was tried loosely and looked consistent; it is
not asserted.

The branching-number result (Eq. 18, for banks of equal degree) is checked
through its first step: the number of banks that fail in round 1 after one
bank's failure, on networks where every bank holds exactly k assets, against
(k - 1) μ_a P(Poisson(μ_a) ≤ l* - 2): k = 4: 3.846 ± 0.034 against 3.810;
k = 3: 7.349 ± 0.035 against 7.337 (N = M = 4,000). At k = 6 the measured
0.1197 ± 0.005 exceeds the formula's 0.0892; the excess is of the size
expected from pairs of banks sharing two assets, which the tree argument
leaves out, and k = 6 is not in the test.

Registry against source: the row lists a multilayer substrate. The source's
network has one kind of link (bank holds asset) between two kinds of node; it
is run here as a directed single-layer network with arrows from banks to
assets, as PM-135 and PM-137 are. A generator of the source's random
two-sided network (`bank_asset_random`) was added.

### 14.E.2 PM-226 Product-space diffusion: copy read; the trade data are not available, so no result of the paper is checked

Source read: Hidalgo, Klinger, Barabási, Hausmann, "The Product Space
Conditions the Development of Nations", arXiv:0708.2090v1 (13 pages), read
in full. The arXiv page says this version is "slightly different from the
one published in Science" (317, 482 (2007)); the Science version and its
supporting material were not read.

The paper's results (Figs. 1 to 4) are all computed on a network of 775
products built from world trade data, which is not in the paper and was not
obtained. No data were invented. What the source defines without the data is
implemented:

- the diffusion: a country repeatedly moves "to all products with
  proximities greater than a certain φ0" from those it has; 20 iterations
  "in our exercise". Run on any weighted network whose link weights are the
  proximities. "Greater than" is taken strictly. The run stops after 20
  rounds unless a limit is given, or earlier when nothing new is reached.
- as functions, the proximity φ_ij = min{P(x_i | x_j), P(x_j | x_i)} from a
  table of which country exports what, and the density ω_j around a product.
  The source does not say whether the sum in ω_j includes i = j; the function
  uses the matrix it is given, so the caller decides by its diagonal.

The default threshold 0.6 is chosen: the middle of the three values of
Fig. 4 (0.55, 0.6, 0.65); the paper has no single value.

Verification is therefore of the rule only (hand computation; the reached
set against the connected components of the thresholded network; the round
of arrival against the distance in it; proximity and density by hand). The
paper's statements about countries (Fig. 4) are untested here and cannot be
tested without the data. The revealed-comparative-advantage step that turns
trade values into the export table is not implemented (it needs the data).

Engine: one new mechanism of the existing activation rule
(`edge-weight-cutoff`: a link carries when its weight exceeds a parameter)
and an optional default number of rounds on that rule.

### 14.E.3 PM-192 Log-periodic power law: copy read; no network; inconsistencies in the source

Source read: Johansen, Ledoit, Sornette, "Crashes as Critical Points",
arXiv:cond-mat/9810071v2 (19 October 1998), the preprint of Int. J. Theor.
Applied Finance, Vol 3 No 1 (January 2000). Text, appendices and captions read in full;
Tables 1 to 6 only glanced at; Fig. 3 read as an image. The journal version
was not compared.

The model has no network and nothing random, as the registry row says. What
is run is the paper's growth law d(log p)/dt = κ h(t) with the hazard rate
of Eq. 17, written in the constants of the fits (Sec. 4.2), integrated up to
a time limit that must end before the critical time; the closed form is
Eq. 18, y = A + B τ^m + C τ^m cos(ω ln τ + φ), τ = t_c − t. A run without a
time limit, or with one that reaches t_c, is refused.

Defaults are the caption of Fig. 3 (S&P 500 before October 1987): A = 412,
B = −165, C = 12, t_c = 87.74, m = 0.33, ω = 7.4, φ = −2.0, start 85.5.

Inconsistencies of the source:

- The caption of Fig. 3 gives the exponent as "α ≈ 0.33" while the text
  gives "β = 0.57" for the same fit. The curve of the figure is reproduced
  with 0.33 as the exponent of τ (start value 186.1; figure about 187) and
  not with 0.57 (148.5) or 0.67 (126.4).
- The caption prints the phase as 2.0 in "cos(ω ln(t_c − t) + ...)"
  form. With +2.0 the maxima fall at 86.10, 87.04 and 87.44; the figure has
  them near 86.5, 87.2 and 87.5, where −2.0 puts them (86.534, 87.224,
  87.519). The default is −2.0, marked as from the figure.
- Figs. 3 and 4 fit the index itself, not its logarithm as the model
  (Eq. 18) has it. The run does not care which; the labels say "level".
- The fitted curve of Fig. 3 falls between its maxima and minima, which
  means a negative hazard rate under the model's own Eq. 3. The run reports
  the lowest growth rate; a helper returns the hazard constants of a fit and
  says whether the hazard stays positive.
- Eq. 18 is said to follow from Eq. 17 by integration with amplitude
  κ B1 / β for the oscillating term. The exact integral has amplitude
  κ B1 / √(β² + ω²) and a phase shifted by atan2(ω, β). The form is the
  same, so the fitting formula is unaffected; only the relation between the
  constants of Eq. 17 and those of Eq. 18 is not as printed.

Verified: the integration against Eq. 18; the ratio of successive intervals
between maxima against Eq. 19, λ = exp(2π/ω) = 2.3375; the positions and
heights of the extremes of the curve of Fig. 3 (within reading error); the
pure power law of Eq. 14. Not implemented: the fitting procedure itself, the
second-order formula (Eq. 22) and the price data of the figures and tables,
which are not in the paper.

### 14.E.4 Engineering

- New rule kind `portfolio-contagion` with its engine
  (`engines/e2_portfolio.py`). The existing models on a bank-to-asset
  network are a clearing computation (PM-135) and a linear operator
  (PM-137); neither rule kind has a failure threshold with a non-linear
  price response, round by round.
- `ActivationRule` gained the mechanism `edge-weight-cutoff` and the field
  `default_steps`; the round kernel of `e2_monotone.py` gained one branch.
- One new system of the differential-equation engine, `log-periodic`
  (`engines/e4_markets.py`). No change to the engine.
- Generator `bank_asset_random`, also offered by the service.
- The service's check (`api/checks.py`) gained one line that asks
  `explain_markets.blocking` for what would stop a run of these models
  (network of the wrong shape, missing link weights, a time limit beyond the
  critical time), so that these are errors before a run and not only at its
  start.
- `web/` was not touched and not examined. The models run through the
  service's existing routes (tested); the generator appears in the service's
  generator list with its three fields. Whether the interface lays out a
  two-sided network usefully was not looked at.
## 14.D evolution package

Models: PM-286 Bouchaud trap model (engine E1), PM-210 Jain–Krishna
autocatalytic network (engine E12), PM-209 Tangled Nature (engine E12). All
three are implemented; PM-286 without the magnetisation of the source's
Eqs. (9)–(12), see 14.D.1. Each entry is also in the notes of the model's
spec. Trial scripts and their outputs are kept outside the repository.

### 14.D.1 PM-286 Bouchaud trap model: magnetisation formulas not reproduced by the literal reading; misprint; no network

Source read: J. P. Bouchaud, "Weak ergodicity breaking and aging in
disordered systems", J. Phys. I France 2, 1705 (1992), as the scan of the
journal pages on HAL (jpa-00246652; all 9 pages read as page images, the
scan has no usable text layer).

- **What the source is.** A phenomenological argument, not a simulation. It
  states the ingredients (S traps, lifetimes with the density
  ψ(τ) ∝ τ0^x τ^-(1+x) of its Eq. 2, "simple exponential decay from single
  states") and derives scaling forms. It reports no simulation and no
  parameter values other than the fit of its Fig. 2 (x = 0.76, γ = 0.062).
  Implemented: the hopping process those ingredients define, with every
  other trap equally likely as the next one.
- **Not reproduced, and so left out: the magnetisation, Eqs. (9)–(12).** The
  source lets the magnetisation relax with probability p "when leaving a
  τ-trap, rather than continue aging among magnetized states" and derives
  m(t) = m0 exp[-γ/(1-x) (t/t_w)^(1-x)] for t << t_w and m ∝ (t/t_w)^-γ for
  t >> t_w, γ = p Γ(x)/A. The most literal rule at the level of single hops
  (each hop out of a trap relaxes the magnetisation with probability p) was
  simulated. Measured with x = 0.76, p = 1/3, t_w = 10^4 τ0, 4000 systems:
  m/m0 = 0.7897, 0.5447, 0.2397, 0.0548 at t/t_w = 0.01, 0.1, 1, 10. The
  source's formula with its step form of r gives 0.8748, 0.7933, 0.6773,
  0.5505 (γ = 0.0970); with the exact prefactor of this process
  (γ = 0.0726) 0.9047, 0.8408, 0.7469, 0.6395. The share of systems still
  in the trap held at t_w was 0.7658, 0.5380, 0.2390, 0.0548 in the same
  runs: once a system leaves that trap it passes through many short-lived
  traps and the magnetisation is lost almost at once, so the measured m(t)
  decays as (t/t_w)^-x at long times, not as (t/t_w)^-γ. The derivation
  counts only departures from the trap held when the field is cut; which
  hops count as "leaving a τ-trap" is not said at the level of single hops,
  and a rule chosen to give Eq. (12) would be chosen by fit. The model
  therefore has no magnetisation and no parameter p. The hopping process
  itself is stated in full and its aging results (Eqs. 7, 8, the scaling
  with t/t_w and the short-time stretched form) do reproduce, which is why
  the model was kept and not blocked under D-050. **For the owner:** if the
  magnetisation law is taken to be the model's central result, the other
  consistent decision is to block PM-286; the trial numbers above are the
  record either way.
- **Misprint.** Eq. (8) is printed with A = ∫ r(u) u^-x du as a factor;
  normalising P(τ, t_w) needs 1/A, and γ = p Γ(x)/A below Eq. (11) uses it
  that way. With the step form of r the source assumes, 1/A = 1 - x. The
  exact value for the process, for τ0 << t_w << τ0 S^(1/x), is
  sin(πx)/(π Γ(x)) (renewal theory for waiting times of infinite mean; not
  in the source); the simulation agrees with the exact value.
- **Finite waiting times.** Corrections to the scaling forms fall as
  (τ0/t_w)^(1-x), slowly at x = 0.76: at t_w = 10^4 τ0 the share still in
  the trap is 0.7658, 0.5380, 0.2390, 0.0548 against the limit law's
  0.6999, 0.4871, 0.2091, 0.0478. The tests compare against the limit law
  at smaller x, where the corrections are small, and test the t/t_w
  scaling itself at two waiting times.
- **Registry against source.** The row claims a static network; the source
  defines none (it says only that the "geometry" of phase space would
  change a slowly varying function). Implemented without an input network.
  The row's key parameters (trap-depth distribution, temperature) enter
  through x = T/T_g alone, as in the source.
- **Left open by the source, and what is done.** The starting state (a
  trap picked uniformly at random); whether a hop may return to the trap
  it leaves (it goes to one of the other S - 1); the normalisation of
  Eq. (2) (ψ = x τ0^x τ^-(1+x) for τ >= τ0, zero below). Defaults: x = 0.76
  is the source's fit; S = 10^6, τ0 = 1 and t_w = 1000 τ0 are chosen and
  marked so.

### 14.D.2 PM-210 Jain–Krishna autocatalytic network: one open point; measured time scales; a figure axis

Source read: Jain and Krishna, "Autocatalytic sets and the growth of
complexity in an evolutionary model", Phys. Rev. Lett. 81, 5684 (1998), as
the authors' arXiv version adap-org/9809003 (text read in full, with the
TeX source; the four figures viewed).

- **Open point: the starting populations of Eq. (2).** The source says
  that for the cases met in its simulations the set of least fit species
  depends only on the graph. That holds whenever some species has X = 0.
  When every species has a positive share and λ1 is degenerate (no links
  at all; several separate cycles that together reach every species) the
  smallest X depends on the start. Here Eq. (2) is always started from
  equal populations; the attractor is computed exactly from the strongly
  connected parts of the graph, not by integration (a test compares it
  with direct integration).
- **Measured against the source's numbers** (s = 100, m = 0.25, 30 runs of
  7000 updates). First cycle after 1026 ± 239 updates on average (the
  source's order of magnitude s/m² = 1600; its own run 1643). From there
  to a set that spans the graph: 1620 updates on average in the 29 runs
  that got there, one run did not within 7000 (the source's run: 946; its
  growth rate summed over set sizes gives 1654). Mean links late in the
  runs 88, against m s = 25 without selection. These are recorded, not
  asserted: the source gives single-run values and orders of magnitude.
- **After the set spans the graph.** In 3 of 6 runs looked at closely the
  set was later destroyed completely and λ1 returned to 0 for 319, 1529
  and 1173 updates. The letter describes the growth up to spanning; the
  tests assert the monotone λ1 only between the first cycle and spanning.
- **Fig. 4 not reproduced, and an inconsistency in it.** The text says m
  was varied "from 0.05 to 2.0"; the axis of Fig. 4, labelled ln(m), runs
  from about -6.2 to -1.4, that is m from 0.002 to 0.25. The scaling of
  the two time scales with m was not run (hours at small m).
- **Registry against source.** The row lists static and adaptive
  networks; the model builds and changes its own directed graph and takes
  no input network. The row's "catalytic-link density" is m/s per pair;
  "node replacement" is the replacement of a least fit species.
  The `selection` choice "random" is the source's own "random run", its
  comparison case without selection.

### 14.D.3 PM-209 Tangled Nature: rules left open and the reading made; trials; extinction; scope

Source read: Christensen, di Collobiano, Hall, Jensen, "Tangled Nature: a
model of evolutionary ecology", J. Theor. Biol. 216, 73 (2002), as the
authors' arXiv version cond-mat/0104116 (the TeX source read in full, the
PDF's figures viewed).

- **Scope.** Implemented: asexual reproduction only. The source treats
  sexual reproduction and a mixed population briefly and defers their
  details to a later paper; they are not implemented.
- **Left open, and the reading made** (the most literal one). (1)
  J(S^a, S^b) has one component per gene; each component is taken as an
  independent uniform number on [-c, c]. A second reading, one number used
  for all genes of a pair, was tried outside the repository: the
  population then stays near 4000, twice that of the source's Fig. 3
  (quantiles 3947 to 4092 between 5 % and 95 % over 30,000 generations,
  one brief collapse), with no alternation of quiet and hectic periods.
  (2) "This coupling is non-zero with probability Θ" is one draw per pair
  of positions; the two directions of a coupled pair are drawn
  separately. (3) Reproduction "with a probability per time unit
  proportional to" p_off is probability p_off in the reproduction attempt
  of a time step. (4) Each gene of each of the two copies mutates with
  probability p_mut. (5) The individual of the annihilation attempt and
  the one of the reproduction attempt are picked independently and
  uniformly from the population at that moment. (6) The full table of
  couplings (2^L × 2^L × L numbers) cannot be stored; each coupling is a
  fixed pseudo-random function of the run's seed and the two genomes,
  computed when needed. A test checks its law.
- **Central result reproduces.** Trial with the defaults (L = 20,
  μ = 0.1375, p_kill = 0.2, p_mut = 0.01, c = 100, θ = 0.25, N(0) = 500),
  one run of 500,000 generations (4.35 × 10^9 time steps, 1295 s): hectic
  to generation 70,000, quiet near N = 1550 to 135,000, hectic to 210,000,
  quiet near N = 2100 from 213,000 to the end, as in the source's Fig. 3.
  Two runs of 30,000 generations: N quantiles (min, 5 %, 25 %, median,
  75 %, 95 %, max) 199, 442, 593, 1025, 1422, 1535, 1862 and 228, 481,
  706, 1294, 1873, 1992, 2109.
- **Not checked.** The exponents of the lifetime distributions of the
  source's Fig. 5 (-2.3 and -1.8): the source does not say how a quiet
  period is delimited, and they need many runs of the full length. The tests check the kernel against exact Markov chains for one and
  two positions, the coupling law, the balance of births and deaths and
  the presence of both regimes in a run of moderate length.
- **Extinction.** With the defaults, 5 of 400 runs died out between
  generations 6.4 and 7.6 (the starting population of 500 first falls
  to about 10 before mutants with helpful couplings appear). The source
  does not mention extinction. A run
  that dies out ends there and reports it.
- **Registry against source.** The row's substrate claims do not apply as
  an input: the interaction network is the model's own coupling matrix
  over genome space, so the model takes no input network.

### 14.D.4 Engineering

- Three new rule kinds, each with an engine built on the stepped-engine
  base: `trap-hopping` (`engines/e1_traps.py`), `catalytic-network` and
  `tangled-nature` (`engines/e12_evolution.py`). No existing rule kind
  describes a process on a model-built state space without an input
  network; no change to an existing engine.
- These are the first rules under E12 that are not agent rules, so the
  check in `tests/unit/test_e12_unit.py` that every E12 spec has an agent
  rule now skips the two new kinds (one condition added; what it checks
  for agent rules is unchanged).
- Limits: PM-286 needs a time limit (said in its explain text) and stops
  at the step limit; PM-209 caps individuals (2,000,000), occupied
  positions (8192) and time steps per generation (50,000,000) and ends
  with "size-limit" beyond them; PM-210 is limited to 2000 species.
- Closed forms in `analytic_evolution.py`, explain text in
  `explain_evolution.py`, specs in `models/catalogue_evolution.py`, each
  hooked in by one or two lines.
- The web interface needs no change to run the models. It has no view of
  per-run event tables (the traps visited, the final graph, the occupied
  genome positions), which a single run stores.

## 15. Found while extending the catalogue (batch 12)

Entries are numbered by package: 15.A learning, 15.B cooperation, 15.C biology, 15.D intensity, 15.E banking, 15.F growth and flow. The sections appear in the order the packages were merged.

## 15.B cooperation package

Models: PM-102 Independent Cascade with negative opinions (engine E2),
PM-305 Local public goods game (engine E1), PM-273 Tag-based cooperation
(engine E1). All three are implemented. Each entry is also in the notes of
the model's spec. Downloaded sources, trial scripts and their outputs are
kept outside the repository.

### 15.B.1 PM-102 Independent Cascade with negative opinions: propagation model only; figures on data sets not checked

Source read: W. Chen et al., "Influence maximization in social networks when
negative opinions may emerge and propagate", Microsoft Research Technical
Report MSR-TR-2010-137 (October 2010, 17 pages), the authors' full version
of the SDM 2011 paper (its title page: "This version is a revision following
the SDM camera-ready version"), from the repository copy listed for the
registry (hdl.handle.net/2117/11184). Read in full: Secs. 1, 2, 2.1, 2.2, 6
and 7. Read in less detail: Sec. 3 (quality sensitivity ratio), Secs. 4 and
5 (the tree algorithm and the MIA-N heuristic) and the appendix proofs.

- **What is implemented.** The IC-N propagation model of Sec. 2 and
  Algorithm 1, which is stated in full. What the paper is about beyond the
  model, choosing the seed set that maximises the expected number of
  positive nodes (greedy algorithm, MIA-N, quality sensitivity ratio), is
  not implemented: a run takes its starting nodes as given.
- **Order of the attempts on one target.** Algorithm 1 (line 9) orders the
  nodes that try to activate a target uniformly at random, separately for
  every target, and stops at the first success. The engine draws every
  attempt of a round and then picks, per target, one successful attempt
  uniformly at random. This is the same process, because the attempts
  succeed independently of the order. A test distinguishes it from one
  order shared by all targets (which would give the same expected number of
  positive nodes but a different joint distribution).
- **Defaults.** q = 0.9 (Figs. 4 and 5); edge probabilities 1 / in-degree
  (Sec. 6.1, "weighted cascade"); the uniform probability, used only on
  request, 1 (the setting of Lemma 2.1 and Table 2). The source uses no
  other uniform probability.
- **Not checked.** The figures of Sec. 6 (positive spread against the number
  of seeds on NetHEPT, WikiVote and Epinions with seeds from the greedy
  algorithm; "when q doubles from 0.5 to 1, the influence spread increases
  about 7.2 times" on NetHEPT; Table 2). They need the three data sets and
  the seed selection. The data sets were not fetched. The paper's networks
  have multiple edges between some pairs (NetHEPT: "we allow multiple edges
  between a pair of nodes"); graphs here are simple.
- **Checked instead.** Lemma 2.1 node by node on a grid with many shortest
  paths; exact enumeration over the carrying edges with Lemma 2.2 on a
  directed graph of 9 edges, for given probabilities and for 1 / in-degree;
  the per-target order; the reduction to PM-015 at q = 1.
- **Registry against source.** Consistent. The registry lists "edge
  probabilities p, quality factor q"; both are parameters.
- **Engineering.** New rule kind `signed-cascade` with a stepped engine
  (`engines/e2_signed.py`). The main E2 kernel was not extended: it has one
  active state and its frontier acts in a fixed order, which is harmless
  for PM-015 but not here, and changing it would change the random numbers
  of the existing E2 models.

### 15.B.2 PM-305 Local public goods game: the source is a static game; its only dynamic alternates from most starting profiles

Source read: Y. Bramoullé and R. Kranton, "Public goods in networks",
Journal of Economic Theory 135, 478–494 (2007), the published article, all
17 pages including the appendix. The repository copy listed for the
registry (hdl.handle.net/10161/1943) answers with an automated-access check
and was not fetched; the same published article was read from a copy on a
university course page (immorlica.com/socNet/bramoulleKranton.pdf; the PDF
carries the journal's own title page and DOI).

- **What the source is.** A static game and its Nash equilibria. The only
  dynamic it defines is the one used to say which equilibria are stable
  (Sec. 3.3, "Nash tâtonnement"): e(n+1) = f(e(n)), f_i(e) = max(e* − sum of
  the neighbours' efforts, 0), all agents at once. That sequence is what is
  implemented, with the substitutability δ of Sec. 6 (footnote 17). The
  registry describes the model as discrete-time and deterministic with a
  continuous state, which fits this sequence.
- **Behaviour away from equilibria (measured, not in the source).** The
  source applies the sequence only next to an equilibrium. Started from
  other profiles it did not settle in any trial: of 200 runs each on four
  networks of 900 to 1000 nodes (Barabási–Albert m = 3, random graph of mean
  degree 6, ring, 30 x 30 grid), from a random number of random full
  contributors, with ε = 0 and with ε = 0.3, all 1600 ended alternating
  between two profiles (after 3 steps with ε = 0, a median of 14 to 17 and at
  most 49 steps with ε = 0.3). None reached an equilibrium. This is what
  simultaneous best replies do when efforts are substitutes, and it is why
  the engine detects a cycle of two profiles and ends the run there
  (reported as period 2). A sequential version (one agent at a time) is not
  defined in the source and is not implemented.
- **Theorems checked.** Theorem 1 and Proposition 2 by enumeration: for
  seven small graphs and every non-empty set of nodes, the specialised
  profile is left unchanged by a step exactly when the set is a maximal
  independent set of the required order (δ = 1, 0.5, 0.4). Theorem 2: every
  specialised equilibrium of order 2 or more returns exactly, within 2
  steps, from disturbances below e*/n², as in the proof; for every
  equilibrium of order 1 at least one of 20 random disturbances does not
  return (in the trial: between 18 and 20 of 20). Examples 1, 3 and 5 and
  Lemma A1.
- **A wording point in the theorem.** Instability in Theorem 2 means that
  some small disturbance does not return, not that none does: a disturbance
  that only raises the specialists' efforts is undone in one step. The
  first version of the test assumed that no random disturbance returns and
  was wrong; it now asserts what the theorem says.
- **Defaults.** e* = 1 (Sec. 3.1: "in many figures we set e* = 1");
  δ = 1 (the main model); ε = 0, chosen (no disturbance). The source's
  stability definition allows any disturbance with entries of size at most
  ε; drawing them uniformly is a choice made here.
- **Registry against source.** The registry's key parameters are "target
  level of the good, contribution cost". The cost c enters the best reply
  only through e* (b'(e*) = c), and the benefit function b is left general
  by the source, so there is no separate cost parameter, and payoffs and
  welfare are not computed. Reported instead: the sum of k_i e_i, which by
  Proposition 1 orders the welfare of equilibria when the benefit function
  is steep above e*. The registry files the model under evolutionary games;
  the source has no evolution or imitation.
- **Not implemented.** Convex costs and heterogeneous agents (Sec. 6);
  efficient profiles and welfare (Secs. 4 and 5), which need b.
- **Engineering.** New rule kind `best-response` with a stepped engine
  (`engines/e1_cooperation.py`). Link weights are ignored (the source's
  links are present or absent). The run ends at an unchanged profile or at
  an exact return to the profile of two steps before; otherwise at the step
  limit (100,000 by default; each step is one sparse matrix product).

### 15.B.3 PM-273 Tag-based cooperation: no network; two points read from the text; both tables reproduced

Source read: R. L. Riolo, M. D. Cohen and R. Axelrod, "Evolution of
cooperation without reciprocity", Nature 414, 441–443 (2001), the published
letter, all three pages, from the third author's university page
(public.websites.umich.edu/~axe/research/EC_wo_reciprocity.pdf). The
repository copy listed for the registry (hdl.handle.net/2027.42/62686)
answers with an automated-access check and was not fetched.

- **No network.** The source pairs agents at random from the whole
  population. The registry claims a static network; the source defines
  none. The model is implemented without a network, as the source has it.
- **Two points the text does not spell out.** (1) Equal scores when an agent
  is compared with another: the reproduction sentence gives the offspring
  "to the one with the higher score"; the learning interpretation in the
  next sentence says the agent adopts the other's traits "if the other's
  score is higher than its own". Read together: with equal scores the agent
  keeps its own traits. (2) Whether the "other" agent of a pairing or a
  comparison can be the agent itself: here it cannot.
- **Reproduction of the tables.** With this reading, 4 runs of 30,000
  generations per condition (the source: 30 runs), donation rate in % and
  average tolerance, measured against published:

  | pairings P (c = 0.1) | measured | published |
  |---|---|---|
  | 1 | 2.1, 0.0090 | 2.1, 0.009 |
  | 2 | 4.9, 0.0070 | 4.3, 0.007 |
  | 3 | 73.6, 0.0184 | 73.6, 0.019 |
  | 4 | 76.8, 0.0209 | 76.8, 0.021 |
  | 6 | 78.6, 0.0235 | 78.7, 0.024 |
  | 8 | 79.2, 0.0240 | 79.2, 0.025 |
  | 10 | 79.4, 0.0259 | 79.2, 0.024 |

  | cost c (P = 3) | measured | published |
  |---|---|---|
  | 0.05 | 73.6, 0.0184 | 73.7, 0.019 |
  | 0.1 | 73.6, 0.0184 | 73.6, 0.019 |
  | 0.2 | 73.6, 0.0184 | 73.6, 0.018 |
  | 0.3 | 73.6, 0.0184 | 73.5, 0.018 |
  | 0.4 | 60.4, 0.0106 | 60.1, 0.011 |
  | 0.5 | 21.1, 0.0064 | 24.7, 0.007 |
  | 0.6 | 2.3, 0.0054 | 2.2, 0.005 |

  Run-to-run standard deviation of the rate over the 4 runs: 0.02 to 0.5
  points, except 3.6 points at P = 2 and 5.2 points at c = 0.5, the two
  conditions on the edge of the collapse; the differences from the paper
  there (0.6 and 3.6 points) are within that scatter. At P = 10 the
  measured 79.4 is 0.2 points above the published 79.2 with a scatter of
  0.04 points over 4 runs: a small difference that is not explained. The
  four costs from 0.05 to 0.3 gave identical runs: with these values no
  comparison of two scores changes its outcome. The tests assert the rows
  P = 3 and P = 1 of Table 1 and c = 0.3 and c = 0.6 of Table 2.
- **Also checked.** The starting donation rate, 2/3 exactly (the source:
  "about 67%"), and the exact outcome probabilities of one generation of
  two agents.
- **Not implemented.** The variant in which an agent adopts "with
  probability proportional to how much better the other agent is" (the
  constant of proportionality is not given; the source reports 49% at
  P = 1 for it); the other starting tolerances the source mentions (all
  0.5, all 0.005). Not measured: the statistics of dominant clusters
  (relatedness 79% and 97%, tolerance 0.010 at the start and 0.027 at the
  end of a cluster's dominance), for which the source does not define when
  a cluster "first becomes dominant".
- **Registry against source.** The registry lists "tolerance" as a key
  parameter; in the source tolerance is an evolving trait of each agent, not
  a parameter. Cost, benefit and mutation rate are parameters, as listed.
- **Engineering.** New rule kind `tag-donation` with a stepped engine
  (`engines/e1_cooperation.py`), substrate "none". A run has no end of its
  own and lasts for the step limit, 30,000 generations by default (said in
  the explain text). At most 1,000,000 agents and 20,000,000 pairings per
  generation.

### 15.B.4 Engineering

- Three rule kinds added to `spec.py` (`signed-cascade`, `best-response`,
  `tag-donation`), registered in `RULE_ENGINES`; specs in
  `models/catalogue_cooperation.py`, explain text in
  `explain_cooperation.py`, closed forms in `analytic_cooperation.py`, each
  hooked in by one to three lines. No existing engine or test was changed.
- The web interface needs no change to run the models. For PM-305 a way to
  pick the starting nodes by hand (for example a maximal independent set)
  is what makes the model instructive; the service accepts a list of nodes.
  The per-agent tags and tolerances that a single run of PM-273 stores have
  no view.
## 15.D intensity package

Three rows: PM-143 and PM-145 (engine E5) are implemented; PM-084 (engine
E6) is blocked because its source could not be fetched.

### 15.D.1 PM-143 Reinforced Poisson process: implemented on the rule of PM-196; accuracy on citation data not checked

Source read in full: Shen, Wang, Song, Barabási, AAAI 2014, the published
open-access PDF from the AAAI proceedings (7 pages), with the TeX source of
the authors' arXiv version (arXiv:1401.0778v1) read next to it for the exact
formulas. Equation numbers below are the published ones.

Implemented: the process of Eqs. 1 and 2, rate λ f(t) (m + i) after i
events, with the log-normal relaxation function of Eq. 16, the only one the
source uses. The source states that the model of Wang, Song, Barabási 2013
'is equivalent to the proposed RPP model without prior when the log-normal
relaxation function is adopted'; that model is PM-196, so PM-143 runs on the
same rule kind (`ageing-attachment`) and engine, and equal parameters and
seed give the same events. What PM-143 adds is the source's own content: the
likelihood (Eq. 5), the fitness estimate (Eq. 6), the prediction (Eq. 8),
the gamma prior, posterior and Bayesian prediction (Eqs. 9-11), and the
fitting of the prior (Eqs. 12-15). A run reports the estimate and both
predictions from its own events up to the observation time.

Registry row against source: no disagreement. The row lists no network and
the source has none.

Differences between the two versions read: the arXiv preprint prints the
variance of the Bayesian prediction (its Eq. 12), which the published text
leaves out, so the numbering differs from there on. The variance is reported
(as a standard deviation) and is marked as coming from the preprint. In
Eq. 13 the sum over items is printed with the index i and the summand λ_d;
it is read as a sum over d.

Not from the source:

- μ_d and σ_d of the relaxation function. The source fits them to every
  paper and prints no value. The defaults (1.479 and 1.2, time in years) are
  the fit printed in Wang et al. 2013 (μ = 7.38 for days, σ = 1.2),
  converted; they are marked as chosen.
- The unit of time, which the source does not name; years are assumed (the
  training period is '10 years').
- A run takes μ and σ as known and estimates the fitness only. The source
  also estimates μ_d and σ_d by gradient ascent on the likelihood; the
  likelihood and its gradients (Eqs. 5, 17, 18) are functions in
  `analytic_intensity` and were checked against numerical derivatives, but
  no optimiser for them is run.
- The default fitness, 1.072, is the mean of the prior printed for Reviews of
  Modern Physics papers of the 1960s (Table 3), not the fitness of an item;
  the source prints none.

Not checked: every accuracy figure of the source (MAPE and accuracy in
Fig. 4, Fig. 5, the last columns of Tables 2 and 3, and the fitted prior
parameters themselves). They are measured on the American Physical Society
citation data set, which is not public and was not used. What was checked
instead is that each formula does what the source says of it on histories
simulated from the model: Eq. 6 recovers the fitness, Eq. 8 with the true
fitness is the conditional mean, Eq. 11 is unbiased when the fitness is drawn
from the prior (z = 0.1 over 5000 items; with a wrong prior shape the same
test gives z = -10), and maximising Eq. 12 returns the prior (4.73, 4.36
against 4.759, 4.440 from 4000 items). On the same 5000 simulated items the
prediction of Eq. 8 with the estimated fitness was low by 0.25 events on
average (z = -2.6) and had a slightly larger error than Eq. 11 (root mean
square 6.91 against 6.75); the source's claim that the prior improves the
prediction is in that direction, but the size it reports on real data was
not tested.

### 15.D.2 PM-145 Hawkes intensity process: implemented; one of two printed endogenous responses not reproduced; engine assignment

Source: Rizoiu, Xie, Sanner, Cebrian, Yu, Van Hentenryck, WWW 2017, read as
the authors' arXiv version arXiv:1602.06033v8 (the paper in the publisher's
format with the online appendix attached, 29 pages). The publisher's page
answered the plain request with HTTP 403, so differences from the ACM text
are unknown. Read: the main text in full; appendix Sections 1 and 2.1-2.3.
Not read: appendix Sections 2.4 to 5.

Implemented: the Hawkes intensity process, Eqs. 4 and 5 (written out as
Eq. 34 of the appendix): ξ[0] = γ + μ s̄[0] and
ξ[t] = η + μ s̄[t] + C Σ_(τ=1..t) ξ[t−τ] (τ + c)^−(1+θ). It is
deterministic. The promotion series s̄ is an input (a list; 0 beyond its
end). Also: the impulse response (Eq. 7), the endogenous response A summed
over 10,000 steps (Sec. 2.5), and the branching factor n = C / (θ c^θ)
(appendix Eq. 31).

Not implemented: the marked Hawkes point process of Eqs. 1 and 2 of which
the recursion is the expectation (Theorem 2.1 was not tested by simulation),
and the fitting of the six parameters to observed views (Eq. 6: L-BFGS with
random restarts and an L2 regulariser tuned per video). The forecasting
results (Fig. 5c: mean percentile error 4.96 % against 6.94 %) are measured
on the source's data set of tweeted videos and were not checked; the data set
is public but was not downloaded.

Misprint: Eq. 7 prints the impulse response as
ξ̂[t] = 1[t] + C Σ_(t=0..T) ξ̂[t−τ] (τ + c)^−(1+θ), with the sum over t from
0 to T. It is read as Eq. 4 with a unit impulse as the drive (sum over
τ = 1..t). The printed value of A for the default video confirms that
reading (below); including the lag τ = 0 gives a different, mostly divergent
recursion.

Printed numbers:

- Fig. 2(a), video WKJoBeeSWhc: θ = 0.41, c = 3.26, C = 0.95 and
  A = 1.72 × 10^19. Reproduced: the printed parameters give 1.68 × 10^19
  (10,000 terms, t = 0 to 9999). The process is above its critical point
  there, so A depends very strongly on the parameters: over the range that
  the rounding of the three printed values allows, A runs from 3.2 × 10^16 to
  1.4 × 10^22. The test asserts that the printed value lies in that range.
  These are the defaults.
- Fig. 2(a), video bUORBT9iFKc: θ = 5.37, c = 0.46, C = 0.008 and A = 1.88.
  Not reproduced: the printed parameters give A = 1.0007 (kernel sum
  0.00075); the continuous-time value 1 / (1 − n) with n = 0.096 is 1.107;
  with the kernel taken at lag τ − 1 the sum is 1.126 and A diverges; no
  value within the rounding of the three parameters gives 1.88 under any of
  these readings. Recorded and not asserted. Which of the printed numbers of
  that panel is wrong cannot be told from the paper.
- Fig. 5: A = 6.94 × 10^72 for video 1PuvXpv0yDM is printed without its
  kernel parameters and cannot be checked; the other panel prints θ = 0.066,
  c = 0.174, C = 0.167 without A (they give 777).

Registry row against source: the row files the model under E5 (point
processes); Section 4.3 already questions that, and reading the source
confirms it: what the row describes ('models view volume directly') is a
deterministic linear recursion in discrete time, with no events. It is kept
under the registry's engine code with a rule kind and engine of its own
(`intensity-recursion`), which shares nothing with the event-driven E5
engines. The owner may prefer to move it. The row's 'Randomness: Either'
does not apply to what was built: the recursion has no random part.

Chosen, not from the source: the default promotion series (one unit at step
0), since the source's series are data and are not printed; the default of
120 steps for a run (the span of the source's data); the limit of 100,000
steps of history.

### 15.D.3 PM-084 Continuous-time branching: blocked, source not accessible

Registry source: Bellman, Harris, 'On the theory of age-dependent stochastic
branching processes', Proc. Natl. Acad. Sci. 34, 601-604 (1948),
doi 10.1073/pnas.34.12.601. `source_access.json` lists an open copy at PubMed
Central (PMC1079176).

What was tried, all with plain requests:

- the PubMed Central PDF and article page: an automated-access challenge
  page instead of the article;
- Europe PMC (render and full-text interfaces) and the publisher's PDF:
  HTTP 403 with a challenge page, or an error;
- PubMed Central's open-access interfaces (OAI-PMH, the open-data bucket,
  BioC) and the PubMed full-text connector: no text for this article, which
  is a scanned back issue and not in the open-access subset;
- a copy of the PubMed Central PDF held by the Internet Archive's Wayback
  Machine (snapshot of 23 April 2024) exists; fetching it was refused by this
  session's permission system and was not retried another way.

One text could be read: RAND paper P-38 by the same authors with the same
title ('Revised 14 July 1950', 47 pages, held by the Internet Archive as
DTIC AD0603805). Its first footnote calls it an 'expansion of results
announced in' the 1948 note: a later and much longer paper, not the
registry's source (the note has four pages). Under the rule on substitutes
it is not approved, so nothing was implemented from it. Its first three
pages were read, to identify it, and no more.

To unblock: the four-page PNAS note itself, fetched by the owner (PubMed
Central serves it to a browser that passes its check), or the owner's approval of the 1950
RAND paper as a substitute. The existing E6 engine runs branching in
generations only; an age-dependent process (random lifetimes, then offspring)
would need lifetimes added to it.

### 15.D.4 Engineering

- PM-143: no new rule kind. `AgeingAttachmentRule` gained four optional
  fields (`observe_at`, `predict_at`, `prior_shape`, `prior_rate`, all or
  none), and `AgeingAttachmentEngine` reports the forecast when they are
  set. PM-196 is unchanged. `explain_popularity.hints` now leaves a rule with
  a forecast to `explain_intensity` (one condition added), so that PM-143 is
  not described with the equation numbers of the other paper.
- PM-145: a new rule kind `intensity-recursion` with its engine in
  `engines/e5_intensity.py`. One step costs as many multiplications as there
  are earlier steps; a run holds at most 100,000 steps (about 3.5 s) and ends
  with 'size-limit' beyond that or when the intensity passes 1e300. Neither
  model needs a time limit.
- Closed forms in `analytic_intensity.py`, explain text in
  `explain_intensity.py`, specs in `models/catalogue_intensity.py`, hooked in
  by one to three lines each.
- An ensemble of PM-145 runs is a set of identical runs. When the endogenous
  response is infinite in floating point the service shows it as empty, and
  the ensemble summary of that one scalar raises a NumPy warning.
- The web interface needs no change to run the models: the promotion series
  is a list parameter, which it already edits. It has no input for an observed
  event history, so the estimators of PM-143 can be applied to real data from
  Python only (`analytic.rpp_forecast`, `analytic.rpp_fit_prior`).
## 15.A learning package

Three rows about learning, all on engine E1: PM-114 (logit response),
PM-272 (learning from neighbours) and PM-303 (regret matching). All three
were implemented from a copy of the paper the registry cites; none is
blocked. Sources were fetched plainly (no publisher check was worked
around): two from the David K. Levine archive, one from the Erasmus
University repository.

### 15.A.1 PM-114 Logit response dynamics: scan of the article read; continuous time; three misprints

Source read: Blume, "The Statistical Mechanics of Strategic Interaction",
Games and Economic Behavior 5, 387–424 (1993), DOI 10.1006/game.1993.1023.
`source_access.json` lists the article as open at the publisher's DOI; from
here the DOI led to a ScienceDirect page that refused the request (HTTP
403). OpenAlex lists a second location, the David K. Levine archive
(`http://www.dklevine.com/archive/refs4488.pdf`), which served a 38-page scan
of the printed article (page images, no text layer). It was read from the
page images. Read in full: Secs. 1–7 (pp. 387–415). Not read: the appendices
(proofs, pp. 415–424) beyond the first page of Appendix 1.

- **Implemented.** The log-linear strategy revision process of Sec. 2
  (Eq. 2.3): every player has a Poisson clock of rate 1 and, when it rings,
  picks strategy v with probability proportional to exp(β × sum over
  neighbours of G(v, neighbour's strategy)). Any square payoff matrix.
- **Not implemented.** Simple best response (Eq. 2.1) and perturbed best
  response (Eq. 2.2, whose perturbing distribution q the source leaves open).
- **Registry against source.** The row says time is "Discrete" and the
  state "Binary". The source's process is in continuous time (Poisson
  clocks, so that no two players revise together; the source stresses that
  simultaneous revision behaves differently), and it treats any number of
  strategies (Sec. 6). The paper wins: continuous time, any number of
  strategies, two by default.
- **Network.** The source is about the infinite lattice Z^d with
  translation-invariant neighbourhoods. The same rule is run here on any
  finite undirected network without link weights. On a finite network the
  process can reach every configuration, so it has one stationary
  distribution; the non-ergodic cases and phase transitions of the source
  (Facts 7–9) belong to the infinite lattice.
- **Defaults.** Payoff matrix with rows (1, 0), (0, 2): the source's
  Sec. 5.4. β = 1: chosen, the source gives no number. Start "seeded":
  chosen (the source's Theorem 5.3 holds for every start).
- **Misprints.** (1) The selection probabilities displayed before Eq. 5.1
  have the wrong sign in front of b: with the source's labels (0 for the
  first row) Eq. 2.3 gives p(0|φ) = 1/(1 + exp(−2β{a|V| − b Σ(2φ(t) − 1)})),
  not "+ b". A test compares both forms with Eq. 2.3. (2) Sec. 5.4 prints
  a = 1/4 for the matrix with rows (1, 0), (0, 2); the definition, and
  Example 5.1's own a = (1 − x)/4 at x = 2, give −1/4 (the conclusion drawn
  there is the one for a < 0). (3) For the matrix of Example 5.2 the
  definition gives the constant −a where the text uses a; the statements
  depend on |a| only. Also: Eq. 6.4 writes the two-site potential as
  βĜ(φ(s), φ(t)), which depends on the order of s and t unless Ĝ is
  symmetric; Eq. 6.3 (with the symmetric matrix B) is the well-defined form
  and is the one used.
- **Checked.** Against the Markov chain of Eq. 2.3 built independently in
  the test and solved exactly: stationary distribution on small networks for
  a two-strategy matrix, a three-strategy matrix with a potential and
  rock-scissors-paper (no potential), and the distribution at a finite time
  (which fixes the revision rate). The Gibbs formula of Eqs. 6.1 and 6.3 is
  the exact stationary distribution when and only when the matrix has a
  potential. On a ring, node shares against the transfer matrix; the
  risk-dominant strategy takes over as β grows (Theorem 5.3, with the
  matrices of Sec. 5.4 and Example 5.3). All reproduced.
- **Not checked.** The source's statements about the infinite lattice that
  have no finite counterpart (discontinuity at x = 1 in d = 2, Example 5.1;
  convergence rates, Fact 11).

### 15.A.2 PM-272 Learning from neighbours: manuscript read; two-action case implemented; simulation inputs not stated; for the owner to decide

Source read: Bala and Goyal, "Learning from Neighbours", Review of Economic
Studies 65, 595–621 (1998), DOI 10.1111/1467-937x.00059, as the authors'
manuscript "Learning from Neighbors" (first version October 1993, "this
version: July 1996") at `https://repub.eur.nl/pub/1362/eeb19960111120062.pdf`,
the copy `source_access.json` lists. It is the same paper (same title,
authors, abstract, theorem numbering 3.1–5.2 and acknowledgement of "the
editor and two anonymous referees"), in its submitted version; it is not a
different working paper. It has 41 pages of text and no figures. Read in
full: Secs. 1–7 and Appendix A. Not read: Appendices B–D (proofs).

- **Implemented.** The model of Sec. 2 for the decision problem of Example
  2.1: a known action and a new one that pays 1 with probability θ (good) or
  1 − θ (bad); an agent takes the new action when its belief is at least 1/2
  (Eq. 2.4) and updates by Bayes' rule over its own outcome and those of the
  agents it observes (Eq. 2.10). This is the case used in the source's
  Example 4.1, footnote 24 and the first simulation of Sec. 6.
- **Not implemented (for the owner to decide whether it is wanted).** The
  general decision problem; the bandit of Example 2.2 with several unknown
  actions and more than two quality levels (used in Sec. 5 and in the
  four-crop simulation of Sec. 6); normally distributed payoffs. The row's
  state type "Categorical" fits those; what is implemented has two actions.
- **Observation.** On a directed network a link from i to j means that i
  observes j (the source allows one-sided observation; its Royal Family is
  observed by all). An agent always sees its own outcome.
- **Defaults.** θ = 0.55 and the new action being the better one: Sec. 6.
  Starting beliefs 0.75 (chosen nodes) and 0.25 (others): chosen. The source
  says only that beliefs are "heterogeneous, with about 1% of the farmers
  having a prior above 1/2". Step limit 500 periods: chosen.
- **The source's simulations: not reproduced number by number.** The
  starting beliefs are not stated and the figures are not in the version
  read, so no simulation number of the source is asserted in a test.
  Measured with the defaults on the source's 20 × 20 grid with joined edges
  and 8 neighbours, 4 farmers (1%) starting on the new crop, 100 runs each:
  at θ = 0.55 the share of adopters is 0.12 at t = 50, 0.34 at t = 100 and
  0.81 at t = 200 (source, one "typical" run: about 0.15, 0.41 and "nearly
  complete"); the median time to half adoption is 128 periods at θ = 0.55
  and 58 at θ = 0.57 (source: "approximately half the time"); a logistic
  curve fits each run at θ = 0.55 with R² of at least 0.990, median 0.997
  (source: 0.987 and 0.99); no run of 100 gave the new crop up at θ = 0.55
  and one did at θ = 0.57. The time scale depends on the starting belief of
  the non-adopters, which is the implementers' choice (it sets how many net
  successes an agent must see before it adopts), so the agreement in time
  scale carries no weight; the S shape and the faster adoption of a more
  profitable crop are what the source reports and what is seen.
  Footnote 25 (probability of incomplete learning "as high as 0.2" with a
  Royal Family) and Figs. 1–2 give no parameters and were not attempted.
- **Checked.** A single agent gives up a good action with the gambler's-ruin
  probability; a group in which all observe all follows the exact
  distribution of its common count, for a good and for a bad new action;
  beliefs equal Bayes' rule recomputed from the recorded outcomes on a
  directed network; Example 4.1 (when all five royal trials of period 1
  fail, everybody takes the known action from period 2, for beliefs below
  1/(1 + p²) and not above); a connected society ends on one action
  (Theorem 3.2, observed at 3000 periods). All reproduced.
- **Registry against source.** No disagreement on the mechanism.

### 15.A.3 PM-303 Regret matching: published article read; the source has no network; for the owner to decide

Source read: Hart and Mas-Colell, "A Simple Adaptive Procedure Leading to
Correlated Equilibrium", Econometrica 68, 1127–1150 (2000),
DOI 10.1111/1468-0262.00153. The repository address in `source_access.json`
(repositori.upf.edu) answered with a redirect to an error page. The
published article was served by the David K. Levine archive
(`http://www.dklevine.com/archive/refs4572.pdf`, a location OpenAlex lists
for the DOI) and was read from its text. Read in full: Secs. 1–4. Not read:
the Appendix (proof of the Main Theorem). The authors' 1997 working paper
(econ-papers.upf.edu, paper 200) was also downloaded but could not be
converted to text and was not used.

- **Implemented.** The procedure of Sec. 2 (Eqs. 2.1 and 2.2).
- **Not implemented.** The procedure of Theorem A, unconditional regret
  matching (Eq. 4.2), trembles, and the unknown-game variant of Sec. 4 (j).
- **Registry against source: no network in the source.** The row claims a
  static-graph substrate (confidence "Medium"). The source's game is any
  finite game of N players in strategic form; there is no network. What is
  implemented is the source's procedure, unchanged, on games specified by a
  network: the players are the nodes, each plays the same matrix game with
  every neighbour using one strategy against all, and its payoff is the sum.
  Every such game is a finite N-person game, so the source applies to it as
  written, and two nodes with one link are the two-person game with that
  matrix. Not covered: two-person games in which the players have different
  payoff matrices, and N-person games that are not sums of two-player games.
  **For the owner to decide** whether this way of entering the game is
  acceptable or whether the model should take no network and a general game
  instead.
- **Defaults.** Payoffs (6, 2 / 7, 0), a game of chicken: chosen; the source
  names chicken but gives no numbers. Inertia 2 (μ = twice the bound of
  footnote 5 on the given network): chosen; the source asks only for μ
  "large enough". Step limit 1000 periods: chosen.
- **Checked.** Switching probabilities after one period in closed form; the
  exact distribution of play after four periods by enumeration of all
  histories (two three-strategy games); the engine's regrets against
  Eq. 2.1b recomputed from recorded play, and against the correlated-
  equilibrium inequalities at the empirical distribution (the identity in
  the proof of the Proposition of Sec. 3); settling of the 2 × 2
  coordination game of Sec. 4 (h) on a pure equilibrium, with two exact
  settling probabilities. All reproduced.
- **Main Theorem: a limit, observed at finite time.** For two-player
  rock-scissors-paper (whose only correlated equilibrium is the uniform
  distribution, confirmed by linear programming in the test) the largest
  regret after 100,000 periods was 0.031 to 0.051 over six seeds, and the
  largest deviation of a profile's frequency from 1/9 was 0.017 to 0.034.
  The source gives no rate for this procedure. The test asserts that the
  regret falls from each decade to the next between 100 and 100,000 periods,
  that both quantities end below a third of their value at 100 periods, and
  bounds at twice the largest measured values (0.1 and 0.07). These bounds
  are measured, not derived: the first thresholds written for this test,
  before anything was measured, were too tight and failed, and were replaced
  by these.

### 15.A.4 Engineering

- Two new rule kinds, each with an engine built on the stepped-engine base:
  `matrix-game` (`engines/e1_games.py`; procedures `log-linear` for PM-114
  and `regret-matching` for PM-303, which share the game, the neighbour
  counts and the outputs) and `neighbour-learning`
  (`engines/e1_neighbour_learning.py`, PM-272). No existing rule kind has a
  payoff matrix or a belief per node; no existing engine was changed.
- Work per step is fixed (about one revision per node, or one period), so a
  step limit bounds time and memory. PM-114 needs a time limit (said in its
  explain text); PM-303 and PM-272 do not: they stop at a step limit named
  by the rule (1000 and 500 periods).
- With a payoff matrix for more than two strategies a run names its node
  states itself ("strategy 0", ...); the catalogue entry lists the two of
  the default matrix. The web interface needs no change to run the models,
  but it has no input for a matrix other than as a list of numbers, and its
  legend for a model is taken from the catalogue entry, so it may show two
  names for a three-strategy run; not tested in the browser.
- Closed forms in `analytic_learning.py`, explain text in
  `explain_learning.py`, specs in `models/catalogue_learning.py`, each
  hooked in by one or two lines.
## 15.E banking package

Three models: PM-254 Allen-Gale interbank contagion and PM-252 Leverage
cycle are implemented; PM-225 Credit-network financial accelerator is
blocked. Each source was fetched and read as text, with the equations and
figures used below checked against page images or the figure files.

### 15.E.1 PM-254 Allen-Gale interbank contagion: working-paper version read; the source has no numbers, so every default is chosen

Source read: Allen and Gale, "Financial Contagion", working paper dated May
1998, revised October 1998 (37 pages, the copy at
dklevine.com/archive/fc-sim~1.pdf), in full. Same title, authors and model
as the registry's source (J. Polit. Econ. 108, 1-33, 2000, doi
10.1086/262109). The published article was not obtained and not compared;
equation and section numbers are those of the working paper.

- **Reading the copy.** The text layer of the PDF is shifted by three
  character codes and its formulas are garbled. The text was decoded by
  shifting back; the equations used (the buffer, Eq. 7, conditions 6, 8, 9,
  11, 13 and the factor z/2 for the complete network) and the direction of
  the arrows in Figs. 1 to 3 were read from page images.
- **Defaults.** The source gives no numerical example. All six defaults are
  marked chosen: long return R = 1.5, scrap value r = 0.25, early fraction
  γ = 0.5, short asset y = 0.5 (the first best under logarithmic utility,
  y = γ, so c1 = 1 and c2 = 1.5), shock ε = 0.1, deposit z = 0.25 (the
  source's z = ω_H - γ with ω_H = 0.75). With them the ring of four ends
  with all banks bankrupt, the complete network (z/2 per link) with only
  the bank that was hit, and two separate pairs with the pair that was hit:
  the source's three results.
- **What is implemented.** The date-1 outcome after the shock of Sec. 5
  (the state S-bar: average demand everywhere, extra ε at one bank): the
  buffer of each bank, the value of deposits in bankrupt banks from Eq. 7,
  and the set of bankrupt banks with the fewest failures (found from below,
  one round per wave). Not implemented: the choice of the first-best
  contract itself (the parameters y and γ are inputs, c1 = y/γ and
  c2 = R(1-y)/(1-γ) follow), and the states S1 and S2 in which regions
  differ, where no bank fails.
- **Convention.** An arrow u → v of weight w means that v holds w of
  deposits in u, as for the other clearing models; the source's figures
  point the other way. Every bank must hold as much as is held in it; the
  model refuses other networks, and the service check says so.
- **Registry against source.** No disagreement found on the process. The
  registry's engine E11 is used with a new rule kind.

### 15.E.2 PM-252 Leverage cycle: misprint in the price equation of the variable equity model

Source read: Aymanns and Farmer, "The dynamics of the leverage cycle",
arXiv:1407.5305v2 (the authors' version of J. Econ. Dyn. Control 50,
155-179, 2015), in full, from its TeX source and figure files. The
publisher's copy was refused to an automated request (HTTP 403) and was
not compared. Figures are numbered by order of appearance in the preprint.

- The equation for p(t+1) in Sec. 4.2 has the noise trader's old weight
  w_N(t) in the denominator. The market-clearing condition of Sec. 2.4,
  which it solves, gives the new weight w_N(t+1).
- Measured against the stochastic panel of Fig. 5 (5000 steps; the figure
  shows prices from about 21.5 to 28.7 and leverage from about 2.2 to
  8.3): 20 runs with w_N(t+1) gave lowest prices 20.7 to 21.8, highest
  prices 28.3 to 29.6, lowest leverage 1.8 to 2.4, highest leverage 7.7 to
  8.8; 20 runs with w_N(t) gave highest prices 32.0 to 34.0 and highest
  leverage 10.2 to 11.6.
- The deterministic panel does not depend on the choice and is reproduced
  to the reading accuracy of the figure: price 21.35 to 34.39, leverage
  1.33 to 14.36, about 73 steps per cycle (figure: about 21.4 to 34.4,
  1.4 to 14.3, about 74).
- Implemented with w_N(t+1). For the owner's judgement: this is a
  correction of the printed equation, made because the paper's own
  condition and its figure agree on it.

### 15.E.3 PM-252 Leverage cycle: sign of the policy rule

- The rule is printed as dα(t+1) = ρ_α (α0 - α(t)) + θ q(t), with q the
  smoothed price trend: riskiness rises while prices rise. The abstract,
  the introduction, Sec. 4.2 and the conclusion say the opposite
  ("increase α(t) when prices fall and decrease α(t) when prices rise").
- Measured with α0 = 0.5, δ_α = 0.2, θ = 3 (the example of Fig. 9), mean
  over 6 runs: variation of the price 0.107 without the rule, 0.073 with
  the minus sign, 0.157 with the printed plus sign. Highest price 48.7
  without the rule and 44.4 with the minus sign; the figure's 500 steps
  show about 48 and 42.
- Implemented with the minus sign. For the owner's judgement, as above.

### 15.E.4 PM-252 Leverage cycle: one figure not reproduced; scope; registry against source

- **Not reproduced, not asserted.** The border between bankruptcy and
  instability in Fig. 7. For b = -0.5 the figure shows bankruptcy up to a
  riskiness of about 35 and instability above. Here, without noise, the
  run cycles up to α = 0.6, the bank goes bankrupt from 0.7 to 130 and the
  run is unstable from 150. The lower border moves with the starting
  variance, which the source does not give (bankruptcy from α = 3 with a
  starting variance of 0.01). The order of the regions is as in the figure.
- **Chosen default.** The starting perceived variance, 0.0004; every other
  default is from Table 2 or the captions and text of Sec. 4.2.
- **Derived, not stated.** The starting price λ0 E0 w_B / n0 = 25 and the
  noise trader's starting weight 0.5.
- **Leverage cap** (α = 0.2, mean variation of the price): 0.023, 0.023,
  0.022, 0.022, 0.026, 0.038, 0.056, 0.064 for a cap of 1, 2, 3, 5, 8, 12,
  20, 50; the highest leverage never exceeded the cap. The source's
  Fig. 10 was not compared number by number.
- **Scope.** Implemented: the variable equity model of Sec. 4.2 (one bank,
  one noise trader, one asset) with the policy rule and the leverage cap.
  Not implemented: the multi-asset model of Secs. 2 and 3 with dividends
  and portfolio choice, and the constant equity map of Sec. 4.1.
- **Registry against source.** The registry lists a static network; the
  source has none, and the model takes no input network.

### 15.E.5 PM-225 Credit-network financial accelerator: blocked, the printed equations do not give the paper's results in a literal simulation

Source read: Delli Gatti, Gallegati, Greenwald, Russo, Stiglitz, "The
financial accelerator in an evolving credit network", J. Econ. Dyn.
Control 34, 1627-1650 (2010), the published article from the open copy at
doi.org/10.7916/d82n5c4f: Secs. 1 to 8.2 and the conclusion in full, the
tables of Sec. 8.3 skimmed.

- **Left open by the source.** The leverage in the trade-credit rate of
  Eq. 3; the interest rate and profit of a firm that needs no loan (the
  leverage of Eqs. 7 and 9 is then negative and its power in Eqs. 8 and 10
  undefined); the net worth of entrants ("uniform with mean 1"); the order
  of partner choice and production; what the borrowers of a bankrupt
  lender owe.
- **Trials** (500 downstream firms, 250 upstream firms, 100 banks, 1000
  periods, 3 runs each; code kept outside the repository):
  1. Eqs. 4 to 16 as printed (a loan of wage bill minus net worth even
     when negative): aggregate output grows by a factor of 1.87 a period
     and passes 1e200 at period 724; no firm ever fails.
  2. The same with no loan for self-financed firms: output grows by 4.1 %
     a period to 7e20; nothing ever fails.
  3. A reading that departs from the printed equations (wages always
     paid, interest only on the loan): mean growth rate 0.0005 to 0.0023,
     standard deviation 0.077 to 0.104, skewness -0.52 to -0.56, kurtosis
     3.5 to 4.6, failure probabilities per period 6.6 % (downstream),
     0.3 % to 0.9 % (upstream), 0.2 % to 0.9 % (banks).
  The source's Table 3: 0.0010, 0.0778, -0.454, 3.71, 6.64 %, 1.95 %,
  0.81 %.
- **Decision.** The literal readings do not give the central result
  (fluctuating output with bankruptcy cascades), and the third is a guess
  at what the authors' program did. Nothing is in the repository (D-050).
- **Possible misprint, uncertain.** The price shock range reads
  "umax = 2 umin" in the extracted text where 2 - umin (mean 1) would be
  expected; a minus sign may have been lost in extraction.

### 15.E.6 Engineering

- Two new rule kinds, each with an engine built on the stepped-engine
  base: `deposit-run` (`engines/e11_deposits.py`, which reuses the payment
  solver of `engines/e11_clearing.py`) and `leverage-cycle`
  (`engines/e4_leverage.py`). No existing rule kind describes either; no
  change to an existing engine.
- One line added to `api/checks.py` so that the service check refuses a
  network on which PM-254 cannot run.
- Limits: PM-254 ends within as many rounds as there are banks. PM-252
  stops at the step limit (5000 by default), or earlier on bankruptcy or
  a price that is no longer a positive finite number; work per step is
  constant.
- Closed forms in `analytic_banking.py`, explain text in
  `explain_banking.py`, specs in `models/catalogue_banking.py`, each
  hooked in by one or two lines.
- The web interface needs no change to run the models.
## 15.C biology2 package

Models: PM-221 Epileptor (engine E4, implemented), PM-310 Nucleated protein
aggregation (engine E4, blocked), PM-323 Integrodifference invasion (engine
E4, implemented). Each entry is also in the notes of the model's spec or in
its blocking reason. Trial scripts and the downloaded papers are kept outside
the repository.

### 15.C.1 PM-310 Nucleated protein aggregation: blocked, the source could not be read

Source: Knowles, Waudby, Devlin, Cohen, Aguzzi, Vendruscolo, Terentjev,
Welland, Dobson, "An analytical solution to the kinetics of breakable
filament assembly", Science 326, 1533 (2009), doi 10.1126/science.1178250.
Only the abstract was seen (from a bibliographic index).

- **What was tried.** (1) The open copy on record, doi 10.5167/uzh-31902
  (University of Zurich repository): a plain request for the page is answered
  with an automated-access check ("Making sure you're not a bot"). The check
  was not evaded. (2) The same repository's public programming interface,
  asked plainly: it lists the item and one PDF (Knowles_Science_2009.pdf,
  364 883 bytes), and answers a request for that file with 401
  "unauthorized". So the file is not public at all, check or no check; the
  "open copy" of the access list is a record without an open file. (3) Open
  access indexes list one more repository copy (UCL Discovery, record
  141336); a plain request is answered with an automated-access check. (4)
  A title search on arXiv finds no preprint of the paper. The open-access
  indexes asked (Unpaywall, OpenAlex, Semantic Scholar, CORE) list no
  further copy. The publisher's page was not requested (the indexes do not
  list the article as open there).
- **Substitute not used.** arXiv 1006.3022 ("An accurate numerical solution
  to the kinetics of breakable filament assembly") found by a title search
  is a different paper by another author (B. D. Ganapol), by its title
  about the same equations. It was not read.
- **The supporting online material** of the article was not available
  either.
- **Registry against source.** Not checked: nothing of the paper beyond the
  abstract was read. The abstract speaks of "a set of coupled kinetic
  equations" for filaments and of primary and secondary nucleation; it has
  no network, so the row's static substrate ("Low" confidence) is doubtful.
- **What would unblock it.** The owner supplying the article and its
  supporting online material.

### 15.C.2 PM-221 Epileptor: repository copy read; equations stated in full; no published number to reproduce; noise convention open

Source read: Jirsa, Stacey, Quilichini, Ivanov, Bernard, "On the nature of
seizure dynamics", Brain 137, 2210-2230 (2014), as the copy the authors
deposited in HAL (hal-03626097; 35 pages: the article in the journal's
layout and the supplementary material). The PubMed Central copy of the
access list answered a plain request with an automated-access check (not
evaded); PubMed Central's own interface returns no full text for this
article. Read: abstract, introduction, the theory sections up to and
including "Dynamics of the Epileptor", the passages on noise and on the
logarithmic scaling, the supplementary section "Alternative formulation of
Epileptor equations" and the supplementary figure captions about
simulations. Not read closely: the experimental methods and results.

- **Equations.** In the PDF the equations and the line of parameter values
  are an image; they were read from the image. Implemented as printed, with
  the integral g(x1) carried as the variable u of the supplementary
  formulation (0.002 g = 2u, du/dt = −γ(u − 0.1 x1)). A test integrates the
  main-text form (with dg/dt = x1 − γg) independently and compares.
- **Registry against source.** The row says "coupled units spread seizures
  across a brain network" and lists a static substrate and "coupling" among
  the key parameters. The source defines one Epileptor and no network; the
  coupled version belongs to later papers. Implemented: the single unit,
  without a network. The row's known library, The Virtual Brain, was not
  consulted: it is not the source.
- **Initial values.** The main text gives x1 = 0, y1 = 5, z = 3, x2 = 0,
  y2 = 0 (used); the caption of supplementary Fig. 5 gives other ones
  (0.022, 0.91, 3.84, −1.11, 0.73) for its runs. The main-text values are
  used as printed.
- **Open: the noise.** "Linear additive Gaussian white noise with zero mean
  and a variance of 0.025 for the first subsystem and 0.25 for the second",
  integrated by Euler-Maruyama with a step that is not stated. What
  "variance" means for a white noise on a grid depends on the program and
  on the step. Reading used: the noise term is sqrt(variance) times a unit
  white noise, so an increment over Δt has variance 0.025 Δt (or 0.25 Δt).
  z gets no noise (values are given for the two subsystems only). The step
  is a parameter (default 0.05, chosen). The scheme is the library's
  stochastic Heun scheme, not Euler-Maruyama; for additive noise both
  converge to the same solution. A test checks the noise strength against
  the exact stationary variance of y2 at rest (noise variance × τ2 / 2).
- **Nothing published to reproduce.** The source gives no number for any
  simulated quantity: no seizure length, no interval, no threshold in x0;
  its simulation figures have no readable scales. So no published value is
  asserted or failed. Checked instead, without noise: (1) the resting state
  for x0 = −2.5 against the root of x1³ + 2x1² + 4x1 = 4x0 + y0 + I_rest1
  (reached to 1e-6); (2) seizures recur for x0 above −2.062 and not below,
  −2.062 being the fold of the fast subsystem at x1 = −4/3 (own
  calculation; tested at −2.10 and −2.00); (3) the statements of the text:
  seizures recur by themselves at the source's values, x1 + x2 shifts by
  more than 1.5 between the quiet and the seizure state (caption of Fig. 5:
  "a rapid and large shift"), z falls between seizures and rises during
  them, and the discharges slow down towards the offset.
- **Slowing at the offset: partly checked.** The source predicts a
  logarithmic scaling of interspike intervals near the offset
  (supplementary Fig. 1, not readable for numbers). In the implemented
  equations without noise the discharges (upward zero crossings of x1) come
  in groups of three to six, about 4 time units apart, and it is the pauses
  between groups that lengthen: 12.4, 14.2, 13.8, 9.8, 10.0, 10.8, 16.7,
  18.6, 17.6, 24.1, 25.8, 26.4, 28.8, 32.5, 42.9, 63.2 time units in the
  first seizure. The test asserts that the last eight pauses each exceed the
  one before. The logarithmic law itself was not fitted or asserted.
- **Measured.** Without noise, default values: seizures of 890 time units
  starting every 1850 to 1880 time units (read from values recorded every
  40 to 60 time units, so to that resolution). With the source's noise, four runs of 10 000 time units: 8 to
  10 seizures, mean length 494 to 593, mean interval 1039 to 1314; the noise
  roughly halves the cycle under the reading above.
- **The seizure count is this library's measure.** A seizure is counted
  when the running mean of x1 (the model's own low-pass filter, 1/γ = 100
  time units) rises above −0.5, until it falls below −1, on the 201 recorded
  times, leaving out the first 3/γ time units. The source defines no
  detector.

### 15.C.3 PM-323 Integrodifference invasion: scan of the article read; rule stated in full; speeds and Allee numbers reproduce; Fig. 5 reproduces to 6 % only

Source read: Kot, Lewis, van den Driessche, "Dispersal data and the spread
of invading organisms", Ecology 77(7), 2027-2042 (1996), the scan of the
journal article at zenodo.org (record 10753172, 16 pages). Read: abstract,
"Model", "Analytic results", "Empirical example", "Spread with Allee
effect", "Discussion", all figure captions, Appendix B and Eqs. A.14-A.39
of Appendix A. Skimmed only: the introduction and the first part of
Appendix A (the derivation of Eqs. 9a-b). The
text layer of the scan garbles the equations; Eqs. 1-4, 9-24, A.22-A.39 and
B.1-B.10 were read from the page images.

- **Registry against source.** The row lists a static network as substrate
  (confidence "Medium") and domains "Disease, Science". The source has no
  network: space is a continuous line. Implemented as the source defines it,
  without a network. The row's engine E4 (differential equations) holds a
  map in discrete generations here; it has its own rule kind.
- **Kernels.** The source fits five kernels (its density functions 1, 2, 3,
  4, 7). Implemented: 1 (normal, b = 608.1), 4 (root-exponential,
  α = 6.730678), 7 (Laplace, b = 27.8), and the Cauchy kernel of Eq. 22, for
  which the source gives no constant (default chosen). Not implemented:
  kernels 2 and 3, logarithmic curves (N = a − b ln x, and one with a
  further term) that become negative beyond a distance (the discussion
  says they "have a maximum dispersal distance"); how they are cut off and
  normalised is shown only as a drawing in Fig. 1.
- **K is not given.** The carrying capacity has no number in the source;
  K = 1 is chosen (the densities of Fig. 2 level off at 1.0).
- **Numerical method.** Source: "a fast-Fourier-transform-assisted
  implementation of the extended trapezoidal rule on a domain of length 50
  with 32 768 grid points". Here: the same trapezoidal sum, added up term
  by term. With a transform, rounding leaves about 1e-16 of the peak
  density at every grid point; ahead of the front the true density is
  smaller, and with tenfold growth per generation that error becomes a
  population everywhere after about 15 generations. The source's 12
  generations stay just below that. The direct sum costs the square of the
  number of grid points (0.17 s per generation at 32 768 points), so the
  grid is limited to 70 000 points.
- **Open: the point source on the grid.** "An initial point source of
  strength N0 = 50/32 767 centered at the origin". N0 equals the grid
  spacing, so the natural reading is the value 1 at one grid point (density
  N0/Δx); that is what is done. With the Beverton-Holt curve and K = 1 a
  cell at density 1 does not grow in generation 0, whereas Eq. 18, on which
  Eq. 21 rests, assumes N_1(x) = N0 R0 k(x).
- **Fig. 5 not reproduced within the figure's accuracy.** The source's
  Fig. 5 shows the simulated extent of model 4 on the curve of Eq. 21 at
  every generation ("an excellent job"). Extent in km, generations 3, 6, 9,
  12: Eq. 21 gives 0.754, 3.590, 8.533, 15.582. Measured with the reading
  above (A): 0.418, 3.322, 8.020, 14.689, i.e. 6 % below at generation 12
  and visibly below in a figure of that size. Two other readings, tried
  outside the repository: (B) the point source grows linearly once
  (N_1 = R0 N0 k), Beverton-Holt afterwards: 1.013, 4.395, 9.620, 16.878
  (8 % above); (C) the value N0 at one grid point: 0, 1.566, 5.337, 10.886.
  Eq. 21 lies between A and B; no reading tried reproduces the dots. What
  does reproduce is the law itself: the advance per generation grows by
  2 (ln R0 / α)² = 0.2341 km per generation (measured 0.2347 at generation
  12 on the source's grid; 0.2378 falling to 0.2356 over generations 14 to
  20 on a longer domain), and α sqrt(x_t) rises by 0.985 to 0.998 of ln R0
  per generation. The constant in the bracket of Eq. 21 is what differs,
  and it depends on the first generation. With linear growth throughout the
  extent is larger than Eq. 21 (18.95 km at generation 12), because several
  long moves in a row add to the tail, which Eq. 18 leaves out. The test
  asserts the rate, not the constant. The model is kept: its rule (Eq. 6,
  the growth functions, the kernels, the trapezoidal rule) is stated in
  full, and the paper's main results (constant speeds from Eqs. 9a-b for
  thin tails, acceleration for fat tails, the Allee thresholds) reproduce.
- **Reproduced.** Eq. 13 (normal kernel): c = 0.06153 km per generation;
  simulated advance 0.06005 at generation 12 and 0.06122 at generation 60.
  Eqs. 9a-b (Laplace kernel): c = 0.14939; simulated 0.14382 and 0.14830.
  The gap shrinks as 1/t (ratio of the gaps at generations 30 and 60: 2.0
  within 5 %), as it does for fronts of this kind; the source's Fig. 3
  shows 12 generations and reads the slope as c. Eq. 23 (Cauchy kernel,
  linear growth): to 1e-4 within 5 km of the origin. Appendix B, one
  generation of the stepwise Allee growth with the Laplace kernel: Eq. B.6
  to 5e-4. Captions of Figs. 7 and 9: 0.0330 km per generation (simulated,
  and from Eq. 27), 2x_c = 0.0184 km (Eq. 28; ranges 10 % above and below
  x_c spread and collapse in the simulation), 0.0688 km → 0.101 km
  (simulated, and from Eq. B.8).
- **Sign in the caption of Fig. 7.** The caption prints "Δx = −0.0330 km"
  for a spreading range (Nc/K = 0.2 < 1/2), because the text defines the
  distance invaded as x_t − x_(t+1) for a front that moves to the left. The
  library reports the advance of the range as positive.
- **Eq. 18 for fat tails.** For kernels of the second class the t-fold
  convolution of k behaves like t k(x) far out, not like k(x) (one long
  move among t), so N_t(x) ~ t N0 R0^t k(x) for linear growth; the
  expansion of Appendix A (A.26-A.34) keeps only one of the t terms. This
  adds ln t to the bracket of Eq. 21 and explains the 18.95 km above. Own
  observation, checked only numerically (not a tested claim of the library).

### 15.C.4 Engineering

- PM-221 is a system of the existing differential-equation engine
  (`engines/e4_seizure.py`, `OdeRule(system="epileptor")`). It integrates
  itself through the existing `advance` hook: the engine's DOP853 and
  tolerances without noise, the existing stochastic Heun scheme of
  `engines/sde.py` with noise. No change to the engine.
- PM-323 has a new rule kind, `integrodifference`, with a small engine on
  the stepped-engine base (`engines/e4_dispersal.py`), registered under E4
  in `RULE_ENGINES`. No existing rule kind describes a density on a line
  mapped in generations; the differential-equation engine divides a time
  span into 200 output intervals, which does not fit whole generations.
- Limits: PM-221 needs a time limit (said in its explain text) and at most
  20 million fixed steps with noise; PM-323 at most 70 000 grid points,
  ends with "size-limit" when the population reaches an end of the domain
  or a density exceeds 1e200, and stops at the step limit (12 generations
  by default).
- Closed forms in `analytic_biology2.py`, explain text in
  `explain_biology2.py`, specs in `models/catalogue_biology2.py`, each
  hooked in by one to four lines.
- The web interface needs no change to run the models. It has no view of
  the density profile along the line that a single run of PM-323 stores
  (32 768 values with the default grid), which is the natural picture of
  that model.
## 15.F growthflow package

Models: PM-245 KPZ interface growth (engine E4, implemented), PM-230
Stepping-stone model (engine E1, blocked), PM-249 Adaptive flow network
(Physarum) (engine E13, implemented). Each entry is also in the notes of the
model's spec or in its blocking reason. Trial scripts and the downloaded
papers are kept outside the repository.

### 15.F.1 PM-230 Stepping-stone model: blocked, the source could not be read

Source: Kimura and Weiss, "The stepping stone model of population structure
and the decrease of genetic correlation with distance", Genetics 49(4),
561-576 (1964), doi 10.1093/genetics/49.4.561.

- **What was tried.** (1) The open copy listed, PubMed Central PMC1210594:
  the plain request for the PDF was answered with an automated-access check
  (a reCAPTCHA page) and no article. (2) Europe PMC's copy of the same
  record: HTTP 403 behind an automated-access check. (3) The publisher's PDF
  at academic.oup.com (the link Crossref gives) and the old genetics.org
  address: HTTP 403. (4) PubMed Central's programmatic interfaces: the
  record carries the note "The publisher of this article does not allow
  downloading of the full text in XML form", the full-text tool returned an
  empty text, and the article is not in the open-data bucket. (5) Unpaywall,
  OpenAlex and Crossref list no further location; a web search found no
  repository or course-page copy. (6) The Internet Archive lists snapshots
  of the PDF at PubMed Central and at genetics.org; fetching a snapshot was
  not permitted in the build environment, so it was not read.
- **What was obtained.** The title and the bibliographic record only; not
  the abstract.
- **Nothing was implemented.** No access check was evaded and no other paper
  was used. A paper of 1964 has no preprint.
- **Registry row, as far as it can be judged without the source.** Not
  judged.
- **What would unblock it.** The owner supplying the article (it is free to
  read in a browser at PubMed Central), or permission to read the Internet
  Archive snapshot.

### 15.F.2 PM-245 KPZ interface growth: the source is an equation on a continuous line; the numerical method is chosen

Source read: Kardar, Parisi, Zhang, "Dynamic Scaling of Growing Interfaces",
Phys. Rev. Lett. 56, 889-892 (1986): the four printed pages as deposited at
Zenodo (record 1233849; the registry's list calls it a "submitted version",
the file is a scan of the journal pages with a text layer). All four pages
read; equations taken from the page images.

- **Registry against source.** The row claims a static network as substrate.
  The source has no network: it is a stochastic partial differential
  equation for a height above a d-dimensional continuous space. No network
  version is invented; the model runs without an input network, on a ring of
  sites that discretises a line. The row's key parameters (surface tension,
  nonlinearity, noise strength) are the source's ν, λ and D.
- **What the source does not contain.** Any simulation, lattice, boundary
  condition, time step or parameter value. Every default is therefore
  "chosen", and the whole numerical method is this library's: ring of L
  sites, spacing Δx, stochastic Heun steps (the existing integrator of
  engine E4), and the form of the nonlinear term on the sites,
  (λ/2)(a² + ab + b²)/(3Δx²) with a, b the height differences to the right
  and left neighbour.
- **Why that form.** The source states that in one dimension a
  fluctuation-dissipation theorem holds and the stationary fluctuations are
  those of the linear equation. With this form the stationary distribution
  of the linear equation on the ring stays exactly stationary when λ ≠ 0
  (short derivation in `engines/e4_interface.py`). This gives an exact
  number to test against. The implementer recalls that the same form
  appears in later literature on integrating this equation; that literature
  was not consulted and is not a source here.
- **Trial of the plain central difference** (λ/2)((h_(i+1) − h_(i−1))/(2Δx))²,
  the most literal reading, kept outside the repository: it follows Eq. (4)
  with second-order error as well, but its stationary width² is low by 2%
  at λ = 1 (64 sites: 5.21 ± 0.04 against 5.33) and by 6 to 9% at λ = 3
  (16 sites: 1.252 ± 0.009 against 1.328; 32 sites: 2.43 ± 0.02 against
  2.66), and its growth exponent was 0.31 (4096 sites, times 14 to 1000,
  8 runs). It is not used.
- **Checked against the source.** Eq. (4), the exact solution without noise:
  error falls by four per halving of Δx (5.2e-3, 1.3e-3, 3.3e-4 on 32, 64,
  128 sites). The uniformly moving solution: satisfied. χ = 1/2 with the
  amplitude of the linear equation: stationary width² at λ = 3 on 16 sites
  agrees with the exact (n² − 1)/(12n) within four standard errors (120
  runs). χ/z = 1/3: fitted growth exponent 0.315 ± 0.016 (2048 sites, times
  20 to 200, 24 runs; this is the test) and 0.357 ± 0.016 (8192 sites, times
  100 to 1000, 16 runs, not a test: 3.5 minutes); the linear equation gives
  0.2475 on the same sites. Both measurements agree with 1/3 within 1.5
  standard errors and exclude 1/4; they do not pin 1/3 to better than about
  0.02. z = 3/2 is not measured separately.
- **Not implemented.** d ≥ 2 (the source has no exact result there), the
  directed-polymer mapping as a method.
- **Stability.** The explicit scheme refuses ν Δt/Δx² above 0.125 and can
  still diverge for very large λ or noise; the run then stops with an error
  that says so (tested at λ = 400, Δt = 0.1).
- **For the owner.** Whether a model whose source gives the equation only,
  with every numerical choice and default made here, should stay.

### 15.F.3 PM-249 Adaptive flow network (Physarum): accepted manuscript read; rule stated in full; time step and maze wiring not given

Source read: Tero, Kobayashi, Nakagaki, "A mathematical model for adaptive
transport network in path finding by true slime mold", J. Theor. Biol. 244,
553-564 (2007): the authors' accepted manuscript dated July 11, 2006 from
the Hokkaido University repository (26 pages, all read). It is the same
paper, not the publisher's typeset text; the two can differ in detail.

- **Registry against source.** The row's "decay rate" is not a free
  parameter of the source's model as simulated: the source makes its
  equations dimensionless with the decay rate as the unit of time and the
  total flux as the unit of flux, and all its results are in that form. The
  row's "flux-response function" is the source's f: Type I Q^µ and Type II
  (1 + a)Q^µ/(1 + aQ^µ), both implemented. The row lists adaptive networks
  as a substrate: the set of links is fixed in the source and here; only the
  conductivities change. The row says continuous time: the source integrates
  with a semi-implicit step, which is what is implemented.
- **Not stated in the source.** (1) The value of the time step δt: a
  parameter, default 0.05, chosen; the error against an independent
  integration of Eq. (8) at time 5 is 0.0035 to 0.0056 at that step and
  halves with the step. (2) The wiring and edge lengths of the maze graph of
  Fig. 2(d): only the lengths of the four competing paths are given. The
  maze is therefore not shipped as a network; the tests use a graph with the
  structure of Fig. 4(b), the four given lengths and the stated numbers of
  edges per path, with dead ends added. (3) A number for when a tube has
  vanished: the reporting parameter `thin` (0.001), which does not enter the
  dynamics.
- **Reproduced.** T-shaped graph (Section 5.1): exact. Ring-shaped graph
  (Section 5.2): equilibrium B for µ < 1 to 1e-8, the shorter tube for
  µ = 1, constant ratio for equal lengths, the separatrix for µ > 1.
  Section 5.3: the critical value a_c = 24.73 (µ = 3, L1 = 1, L2 = 1.1) is
  24.7315 from counting the equilibria of Eq. (8); runs just below and
  above it end with one tube and with two. Section 4: dead ends cut by time
  5; µ = 1 leaves the shortest path from three random starts; µ = 0.9 and
  0.5 leave all four paths at the closed-form conductivities; µ = 1.2 and
  2.0 leave one path of each pair; a uniform start with µ = 1.2 gives the
  shortest path and a start biased as in Fig. 5(c) gives β2. Fig. 10
  (µ = 3; a = 15, 22, 27): one path of each pair; one of α and both of β;
  all four. The same calculation as for a_c gives 22.50 for the α pair and
  20.70 for the β pair, which lie between the three values of a as the
  figure requires.
- **A limit of the Fig. 10 check.** The Fig. 10 runs here start from equal
  conductivities, not from the source's random start in [0.5, 1.0]: above
  the critical value a sufficiently unequal start still loses one tube (the
  source says so for Fig. 15b), so with a random start the outcome depends
  on the draw. The source does not say which draw its figure shows.
- **No misprint found.**
- **Parallel tubes.** The source's ring-shaped graph has two edges between
  the same two nodes. The network format merges parallel links, so such a
  graph is entered with a node in the middle of each tube. Two tubes in
  series carry the same flux; started equal they stay equal (the difference
  of their conductivities decays as exp(−t) otherwise), so nothing changes.
- **Not implemented.** The oscillating total flux mentioned in Section 6
  ("essentially the same" results, no details given) and more than two
  food sources (the source says these need oscillator dynamics it does not
  give).

### 15.F.4 Engineering

- PM-245 is a new system `interface-growth` of the existing ODE engine
  (`engines/e4_interface.py`), integrated by the existing stochastic Heun
  scheme; no change to the engine.
- PM-249 has a new rule kind `adaptive-flow` and an engine on the
  stepped-engine base (`engines/e13_adaptive.py`). The existing E13 rule
  (`network-solve`) describes one solve or a burning cascade, not
  conductances that evolve. The pressure solve is the same balance equation
  as `solve_potentials` of the existing E13 engine, and a test checks the
  two against each other; it is laid out once per run and refilled at every
  step, which makes a step about ten times faster than calling the general
  solver (85 µs against 1 ms on 15 nodes).
- Vanishing conductances: a dead end reaches the smallest representable
  numbers after about 700 time units and the factorisation then failed in
  a trial. Tubes below 1e-200 of the largest conductance now enter the
  pressure equations at that floor and carry no flux (tested, including
  conductivities of exactly 0).
- Limits: both models need a time limit (said in their explain text). A
  step of either does a fixed amount of work. PM-245 caps the ring at
  1,000,000 sites; PM-249 stops at the step limit (100,000 steps unless
  another is given).
- Closed forms in `analytic_growthflow.py`, explain text in
  `explain_growthflow.py`, specs in `models/catalogue_growthflow.py`, each
  hooked in by one to three lines.
- The web interface needs no change to run the models, with one
  qualification for PM-249: its start is "two nodes, source then sink",
  which the interface can only express through its list of initial nodes
  (or a random pair); tube lengths need a network with link weights, and
  initial conductivities per link cannot be entered there. PM-245 has no
  network view; its final heights are a per-run table the interface does
  not show.

## 16. Found while extending the catalogue (batch 13)

Entries are grouped by package, in the order the packages were merged.

## 16.C finance2 package

Models: PM-253 Diamond-Dybvig bank run (engine E2, implemented), PM-318
Credit chains in production networks (engine E12, blocked), PM-258 Kesten
multiplicative process (engine E4, blocked). Each entry is also in the notes
of the model's spec or in its blocking reason. Trial scripts and the
downloaded papers are kept outside the repository.

### 16.C.1 PM-253 Diamond-Dybvig bank run: published article read; the source is a game played once, with no network, no dynamic and no numbers

Source read: Diamond and Dybvig, "Bank Runs, Deposit Insurance, and
Liquidity", J. Polit. Econ. 91(3), 401-419 (1983), the published article,
in full, from the University of Chicago's repository
(knowledge.uchicago.edu/records/3sa4m-hvw53; the address in
`source_access.json` returned "page not found", the record page gave the
file). Eqs. 2 and 3 and the suspension contract of Sec. III were lost in
text extraction and were read from page images.

- **What the source defines.** One bank, a continuum of depositors, three
  periods; a contract paying r1 per unit withdrawn in period 1, in the
  random order of a line, until the assets are gone (Eq. 2), the rest shared
  in period 2 (Eq. 3); the two pure-strategy equilibria (only the impatient
  withdraw; everybody withdraws); suspension of convertibility (Sec. III).
  It has no network, no process in time and no adjustment rule.
- **Registry against source.** The row claims a static network, discrete
  time, a deterministic process and engine E2 (monotone activation). The
  source has no network; the model takes none. The row lists a "liquidation
  cost" as a key parameter: in the source a unit liquidated early returns
  exactly 1 (footnote 7 mentions a lower value only as a remark); runs are
  possible because r1 > 1. The model is kept under E2 as the row asks, with
  its own rule kind.
- **What a run is, and why (for the owner to decide).** Depositors hold a
  common anticipation a of the share withdrawn. Each patient depositor
  withdraws exactly when r1 > V2 at that share. The anticipation is then
  replaced by the share this produces, until it is confirmed (at most two
  rounds). The source says only that each equilibrium occurs "if this is
  anticipated"; the repetition applies that definition and is not an
  adjustment process of the source. The existing fractional-threshold rule
  on a complete graph was considered and not used: activation there is
  irreversible, so a depositor who withdrew on a wrong anticipation could
  not return and the end state would not be an equilibrium of the source.
- **No utility function.** A patient depositor's choice follows from the
  payoffs alone: below the point where the bank runs out, everyone in the
  line is paid; above it (or beyond the suspension point) an unserved place
  leaves what waiting pays. So the model has no utility, computes no
  welfare, and r1 is a free parameter. The source's optimal r1 = c1*
  depends on a utility it leaves general; `demand_deposit_optimal_sharing_crra`
  gives it for power utilities, a family chosen here.
- **Defaults.** The source gives no numerical example of the contract, so
  all six defaults are chosen: N = 1000, R = 2, t = 0.25, r1 = 1.28 (c1* for
  u(c) = -1/c, rho = 1, which is 1.2815), no suspension, a = 1 (the run).
- **Finite number of depositors.** Exactly round(t N) are impatient. The
  j-th in the line (from 0) is served if j / N is below the suspension point
  and the bank still holds a full payment. The source writes "<=" for
  suspension and "<" in Eq. 2; they agree on a continuum. The bank can be
  left with less than one payment, which goes to period 2 (at most R r1 / N
  per depositor).
- **Checks.** With r1 = c1* and a = t the run pays c1* and c2* (footnote 6;
  c1*, c2* solved numerically from Eqs. 1b, 1c in the test, four parameter
  sets); a run exists for every r1 > 1 tried and pays 1 per depositor on
  average, none exists for r1 = 1; over 1008 combinations of R, r1, t and a
  the end state is an equilibrium by Eqs. 2 and 3 and the run occurs
  exactly above (R - r1) / (r1 (R - 1)); suspension anywhere in
  [t, (R - r1) / (r1 (R - 1))] leaves only the good outcome and a point
  above it admits the run; the example of Sec. V (r1 = 2, f = 1: one unit
  per head missing); the number of impatient depositors served in a run is
  hypergeometric (200 seeds).
- **A test corrected by its author, model unchanged.** The first version of
  the run test asserted that the impatient consume less than 1 on average
  in every run. That holds in expectation only (with r1 = 1.001 nearly
  everyone is served and a sample can average above 1). The test now
  asserts the expectation, r1 x share served <= 1.
- **Not implemented.** A random share of impatient depositors (Sec. IV: a
  proposition, no contract to simulate) and tax-financed deposit insurance
  (Sec. V: the optimal tax needs the utility function).
- **No misprint found.**

### 16.C.2 PM-318 Credit chains in production networks: blocked, the literal reading does not give the propagation of bankruptcies

Source read: Battiston, Delli Gatti, Gallegati, Greenwald, Stiglitz, "Credit
chains and bankruptcy propagation in production networks", J. Econ. Dyn.
Control 31, 2061-2084 (2007), the published article ("article in press"
print with the final page numbers), in full, from Columbia's repository
(doi 10.7916/D8QJ7T6B). Eqs. 15 to 19, the parameter page and Figs. 4 to 9
were checked on page images.

- **Left open by the source.** (1) The capacity factor θ of Eq. 3 is not
  among the settings of Sec. 4.1; Sec. 3.1 says it "can be assumed to equal
  1 without loss of generality", but Eq. 28 shows that the bankruptcy
  condition depends on β/θ. (2) The number of levels ("between 3 and 5")
  and of firms ("of the order of a thousand") of the runs shown. (3) How a
  missing input lowers a firm's output: Eq. 8 makes output the expected
  output times the firm's own failure indicator, Sec. 3.2 says output falls
  below expected output on a supply failure. (4) Which output counts as
  paid for (Y^s). (5) The firms over which the mean net worth of the entry
  level is taken. (6) Orders to an inactive supplier under strategy 2.
  (7) The neighbourhood in Eq. 32.
- **Inconsistent figures.** Fig. 6 shows aggregate growth around 0.088
  (strategy 1) and 0.132 (strategy 2) per period; Fig. 7 shows log10 of
  total output rising by about 0.012 and 0.042 per period over the same
  300 periods, which are growth rates of about 2.7 % and 10 %.
- **Trial** (code kept outside the repository). Most literal reading:
  θ = 1; ring levels with suppliers and customers at positions i-1, i, i+1;
  output = own indicator x inputs received (Eq. 1); paid output = deliveries
  to customers not bankrupt in the period; entry level 0.1 of the mean over
  active firms; inactive suppliers have no capacity under strategy 2; all
  other values from Sec. 4.1. One run of 300 periods each, about 1000 firms:

  | levels | strategy | mean aggregate growth | s.d. over time | bankruptcies per firm and period |
  | --- | --- | --- | --- | --- |
  | 3 | 1 | 0.158 | 0.038 | 0.017 |
  | 4 | 1 | 0.106 | 0.037 | 0.021 |
  | 5 | 1 | 0.080 | 0.025 | 0.021 |
  | 3 | 2 | 0.185 | 0.064 | 0.021 |
  | 4 | 2 | 0.152 | 0.074 | 0.025 |
  | 5 | 2 | 0.122 | 0.079 | 0.028 |

  Growth is exponential and strategy 2 grows faster, as in the source; the
  fluctuations of Fig. 6 are about 0.007, five to ten times smaller.
- **Propagation** (4 levels of 250 firms, 400 periods, first 50 dropped).
  Strategy 1, θ = 1: bankruptcies per active firm and period 0.0218; for a
  customer of a firm that went bankrupt in the period before, 0.0228; for a
  supplier of a firm that goes bankrupt in the same period, 0.147. Strategy
  2: 0.0271, 0.0315 and 0.187. With θ = 2 (strategy 1): 0.0386, 0.0795 and
  0.280. So under the literal reading almost every bankruptcy is a firm's
  own production failure (probability q = 0.02), failures pass to
  suppliers within a period, and they do not pass to customers; the
  source's Fig. 3 describes a bankruptcy inducing those of the firm's three
  customers in the next period and avalanches crossing the network.
- **Size distribution.** A Hill estimate on the largest tenth of outputs
  gives a tail exponent of 0.75 to 1.26 for strategy 2 against the source's
  2.02 (Fig. 9b), and 1.1 to 2.1 for strategy 1.
- **Decision.** Rules are open and the literal reading does not give the
  central result; a larger θ moves towards it, but choosing θ or a reading
  by fit would be guessing. Nothing is in the repository (D-050).
- **Registry row.** Its key parameters ("trade-credit terms, interest rate
  response") fit the source loosely: trade credit is always 100 % of the
  cost of supplies, and the interest-rate response is the preliminary
  scenario 3 (Eq. 32). The multilayer substrate it claims is the layered
  production network.
- **What would unblock it.** The authors' simulation code or the value of θ
  and the points listed above, or the owner's decision to accept a stated
  reading without the propagation result.

### 16.C.3 PM-258 Kesten multiplicative process: blocked, the source could not be read

Source: H. Kesten, "Random difference equations and renewal theory for
products of random matrices", Acta Mathematica 131, 207-248 (1973), doi
10.1007/BF02392040.

- **What was tried.** (1) The open copy listed, the PDF at Project Euclid:
  the plain request was answered with an automated-access check (an
  "Incapsula" page) and no article; the older download address of the same
  site gave the same. (2) The Springer page of the article: the PDF address
  redirects to the article page, which marks the article as not open
  access. (3) The journal's present publisher (intlpress.com): HTTP 403.
  (4) Unpaywall and OpenAlex list only the Project Euclid copy; CORE holds
  the bibliographic record without text; a web search found no repository
  or course-page copy.
- **What was obtained.** The bibliographic record only.
- **Nothing was implemented.** No access check was evaded and no other text
  was used. A paper of 1973 has no preprint. The recursion the row
  describes (a quantity multiplied by a random factor and shifted) is
  simple, but the row leaves the distributions of the factor and the shift
  to the source, and the tail result to be verified is the source's.
- **What would unblock it.** The owner supplying the article (Project
  Euclid serves it freely to a browser).

### 16.C.4 Engineering

- PM-253 has a new rule kind `demand-deposit` and an engine on the
  stepped-engine base (`engines/e2_deposit.py`), registered under E2. No
  change to an existing engine. A step does work proportional to the
  number of depositors, which is capped at 1,000,000; a run ends within two
  rounds (the default step limit is 100). It needs no time limit.
- Closed forms in `analytic_finance2.py`, explain text in
  `explain_finance2.py`, specs and blocking reasons in
  `models/catalogue_finance2.py`, each hooked in by one to four lines.
- `tests/unit/test_core.py::test_model_lookup_and_search` lists the
  implemented E2 models; PM-253 was added to its list.
- The web interface needs no change to run the model. It has no network
  view; the per-depositor results (type, place in the line, payments) are a
  per-run table the interface does not show.
- Measured: a default run (1000 depositors) takes about 5 ms; with
  1,000,000 depositors 0.1 s.
## 16.E grid package

PM-081 implemented and verified; PM-127 and PM-128 blocked.

### 16.E.1 PM-081 OPA power grid

- **Source read.** Carreras, Lynch, Dobson, Newman, "Critical points and
  transitions in an electric power transmission model for cascading failure
  blackouts", Chaos 12(4), 985-994 (2002): the published article as
  deposited at the University of Wisconsin repository
  (minds.wisconsin.edu/bitstream/1793/10882/1/file_1.pdf, the copy listed in
  `source_access.json`), fetched plainly. Read in full: all ten pages;
  Figs. 1, 3, 5 and 11 also as images.
- **Registry and source disagree; the paper wins.** The row describes the
  full OPA model: "Power-flow overloads and outages with slow load growth
  and upgrades", key parameters "load growth, line limits, outage and
  upgrade rules", substrates static and adaptive. The cited paper says of
  itself that it assumes "a fixed network and only study[s] the fast
  dynamics of the model of Refs. 9-11". The slow dynamics (load growth, line
  upgrades) are in those references (HICSS 2001 and 2002), which are
  different papers and were not read. Implemented: the fast cascade on a
  fixed network. If the full OPA model is wanted, the row needs one of
  those papers as its source.
- **A misprint in the cost function, corrected from the paper's text.**
  Eq. (2) reads Cost = sum over generators of P_i - W x sum over loads of
  P_j, with loads negative (constraint P_j <= 0). As printed, serving load
  adds W per unit to the cost, so the minimum would serve nothing. The text
  says W = 100 is "a high price for load shed", and every result has load
  shed only when unavoidable. Implemented: generation + W x (demand - served
  load). The constraints also omit that a load cannot receive more than its
  demand; that bound is implemented. This is a correction of a printed
  equation of the kind recorded for PM-252 (O-41), and needs the owner's
  confirmation in the same way.
- **Left open by the paper.**
  1. The least-cost dispatch is often not unique (when generation falls
     short, which loads are shed does not change the cost). The paper says
     its solutions above the line-limit transition "may depend on the
     numerical method" (it used the simplex routine of Numerical Recipes).
     Here: the vertex returned by the HiGHS dual simplex method. The load
     shed by one dispatch does not depend on this; the lines at their limit,
     and so the outages, do.
  2. An outage is modelled in the paper by multiplying the line impedance by
     "a large number" and dividing its limit by "another large number";
     neither is given. Here the line is removed (the limit of that
     procedure) and separated parts of the network are balanced each on its
     own.
  3. The distribution of the load fluctuation r in [2 - gamma, gamma] is not
     named. Uniform is used. The paper's formula for the spread of the total
     demand, sigma = (gamma - 1)/(2 sqrt(N_F)) P_D, corresponds to a
     standard deviation of r of (gamma - 1)/2; a uniform r has
     (gamma - 1)/sqrt(3). The printed range "0 <= gamma <= 2" includes
     values below 1 for which the interval is empty; 1 to 2 is accepted.
- **Not implemented, because not stated in full.** The grouping of nodes
  into regions that fluctuate together (Sec. V: "We group nodes by regions";
  the regions and their number N_F are not given); the random line failure
  p0 = 1e-4 (Sec. V, one sentence; when a line is tested is not said); the
  IEEE 118-bus case of Sec. VI (data not in the paper, and no data file is
  added to the repository).
- **Reproduced** (382-node tree, data of Table I; asserted in
  `tests/verification/test_e7_dispatch_cascade.py`):
  - loading 0.601 on all 360 lines outside the ring of generators, lower
    inside (Fig. 3); ten generators at their limit, one at 43%, one idle
    (Fig. 4 and text);
  - no load shed up to P_D/P_C = 1, then the share 1 - P_C/P_D, with no line
    out (Fig. 5; 0.30 just before the second transition);
  - the second transition: lines reach their limit at P_D/P_C = 1.445 (the
    paper: 1.45); with the 1% rule as stated the outages begin at 1.431;
  - the jump of the load shed there with p1 = 1: 0.916 to 0.935 over the
    scan 1.44 to 1.75 (Fig. 5: about 0.85 to 0.92);
  - p1 = 0.1: mean 0.65, standard deviation over runs 0.03, at 1.5, 1.6 and
    1.7 (40 runs each; Fig. 11: about 0.62 to 0.75); p1 = 0: no outage,
    shed 0.422 at 1.73 (Fig. 11: 0.42).
- **Not reproduced, not asserted.**
  - The number of line outages above the second transition: 324 to 346 here
    against about 150 to 170 in Fig. 5. It depends on which loads the
    solver sheds in the first dispatch (point 1 above): here whole served
    subtrees lose all their lines at once.
  - The probability distributions of blackout size (Figs. 12, 13, 16; power
    tails near the critical points) need the regions and p0 above and were
    not attempted as published. A trial with what the paper does state for
    fluctuations (independent uniform r at every node, gamma = 1.9, p1 = 1,
    no p0; 1500 runs per level) gave no blackout at all at P_D/P_C = 0.5 and
    0.7, and narrow, peaked distributions above: mean shed 0.059 at 0.8
    (largest 0.125), 0.165 at 0.9, 0.253 at 1.0, 0.476 at 1.3; no power
    tail. That is not the experiment of Sec. V, so it does not test it; it
    shows that the paper's second result is outside what is implemented.
    The script is kept outside the repository.
- **Misprints and inconsistencies in the paper.**
  - Captions of Figs. 3 and 4: "P_D/P_C = 0.3". The loading 0.601 and the
    generator pattern they show are those of the loads of Table I (74 per
    load node), which is P_D/P_C = 370 x 74 / (12 x 2623.9) = 0.870. At 0.3
    the loading would be 0.207 and four generators would run. The default
    level is therefore 0.87.
  - Eq. (4), the line flow at low demand, is exact for lines into
    generation k = 4 only. It halves the flow per generation, while a line
    into generation k feeds 2^(n-k+1) - 1 loads: on the outermost lines of
    the 382-node tree it gives 1.875 times the true flow. The line limits
    of Table I follow the exact count (ratios 127 : 63 : 31 : 15 : 7 : 3 : 1),
    not the halving the text describes. Both forms are in
    `analytic_grid.py`.
  - Table I lists the largest network as 384 nodes; it has 382.
- **Engineering.** New rule kind `dispatch-cascade` and engine
  `engines/e7_dispatch.py` on the stepped-engine base. It is a composition
  of two solvers around its own outage rule, as ARCHITECTURE section 10
  foresaw for this model: the dispatch is a sparse linear programme
  (`scipy.optimize.linprog`, HiGHS dual simplex; no new dependency), and
  the line flows are then computed from the dispatched injections by
  `solve_potentials` of the E13 engine. A unit test checks those flows
  against `dc_power_flow`. A run does one linear programme per round and
  ends after at most one round per line; no time limit is needed. One
  typical run (382 nodes, P_D/P_C = 1.5, three dispatches): 0.02 s.
- **Interface.** Three parameters are lists without defaults (generation
  limit and demand share per node, limit per line). The web interface can
  enter lists, but for a network of hundreds of nodes that is impractical;
  the source's tree cases are available from Python through
  `unde.engines.e7_dispatch.tree_case(generations)`. A network generator
  for that tree and a way to attach node and line data to a network would
  be front-end and network-format work, not done here. Lists of the wrong
  length are reported when the run starts, not by the check before it
  (the check has no access to the network inside the engine hook; the
  same holds for PM-149).

### 16.E.2 PM-127 Hidden failure model: blocked

- The registry's source is a review: Guo, Sun, Su, Simunovic, "A review on
  simulation models of cascading failures in power systems", iEnergy vol. 2
  (December 2023), doi 10.23919/ien.2023.0039. The row's description check
  says "Review source".
- Access: the publisher's PDF (ieeexplore.ieee.org, the copy listed in
  `source_access.json`) answered a plain request with HTTP 418 and an HTML
  page. The authors' accepted manuscript of the same paper at OSTI
  (osti.gov/biblio/2336649, 20 pages) was fetched plainly and read. Its body
  text has no text layer (each word is an image), so the pages were read as
  images: pages 3 and 6 to 8 and Table 2 (page 13) at full size, pages 9 to
  16 at reduced size to locate anything further on the two models (nothing
  beyond Table 2).
- What the review states (Section 3.1.3, one paragraph, and one row of
  Table 2): lines connected to a tripped line are "exposed"; an exposed
  line trips incorrectly with a probability that is "quite low" below the
  line limit, rises linearly from the limit to 1.4 times the limit, and
  stays at "its maximum value" above; after one hidden-failure trip the
  probability of that line is set to zero; the model is "based on the DC
  OPF method".
- What it does not state: the two probability levels, the dispatch, the
  initial event, what happens to overloaded lines, load shedding, the order
  of events, any test case or number. For these it points to its
  references 33 to 36 (Chen, Thorp, Dobson 2005; Phadke and Thorp 1996; and
  two others), which are different papers.
- Under the rule for review sources (implement only what the cited text
  states in full), nothing was implemented. Candidate source for the owner
  to approve: reference 33 of the review, Chen, Thorp, Dobson, "Cascading
  dynamics and mitigation assessment in power system disturbances via a
  hidden failure model" (2005); not read.

### 16.E.3 PM-128 Manchester model: blocked

- Same source and same copy as 16.E.2.
- What the review states (Section 3.1.2, four sentences, and one row of
  Table 2): the model computes a security index, the expected cost of
  unscheduled outages; it is based on AC power flow; hidden failures,
  generator instability and weather are modelled "with different failure
  probabilities"; its accuracy depends on those probabilities.
- No equation, rule, sequence of steps or number is given. The review
  points to its references 31 and 32, which are different papers and were
  not read. The row also needs an AC power flow, which the repository does
  not have and the review does not state.
- Nothing was implemented. No candidate source is named here: the titles of
  references 31 and 32 were not read from the page images.
## 16.D flows2 package

Models: PM-150 AC power flow (engine E13, implemented), PM-151 Hydraulic
network flow (engine E13, blocked), PM-229 Macroscopic fundamental diagram
(engine E4, blocked). Each entry is also in the notes of the model's spec or
in its blocking reason. The downloaded papers, the public test cases used
for one check and the trial scripts are kept outside the repository.

### 16.D.1 PM-150 AC power flow: the source states the equations, not the problem; implemented with the reading written down

Source read: Cetinay, Soltan, Kuipers, Zussman, Van Mieghem, "Analyzing
cascading failures in power grids under the AC and DC power flow models",
ACM SIGMETRICS Performance Evaluation Review 45(3), 198-203 (2018), in the
accepted author manuscript from the TU Delft repository (the copy listed
for the registry; the same paper and the same copy from which PM-149 was
built). Read in full: all six pages, text, captions and references.

- **Earlier finding (8.4) revisited.** Phase 5 left this model "not started"
  because the source "gives the equations but no complete solution
  procedure". That is still true. It is implemented now because the model
  the registry row describes ("nonlinear real and reactive power balance at
  every bus") is exactly the source's Eqs. 1 to 3, which are stated in
  full, and a numerical method for stated equations is a choice the
  catalogue already makes elsewhere (PM-245). What is taken from outside
  the equations is listed below; the owner may prefer to block the model
  instead (see the question at the end).
- **What the source states.** Eq. 1, S_i = V_i (YV)*_i, and Eqs. 2 and 3
  for P_i and Q_i; Eq. 7, the flow on a line is (|S_ik| + |S_ki|)/2; that
  there are voltage-controlled nodes and a slack node in every component;
  that the slack node is "the voltage-controlled node with the maximum
  power output" and makes up the losses; that demands have active and
  reactive power and supplies active power; that the equations are solved
  iteratively (with MATPOWER) and that the iteration can fail.
- **What it leaves to its references, and what is done.**
  (1) Which quantities are given at which kind of node. The source names
  the kinds but does not set the problem out. Used: P and Q given where the
  voltage is not controlled; P and |V| given at a voltage-controlled node;
  V given at the slack node. This is what the terms mean in the solver the
  source used; with it there are as many equations as unknowns.
  (2) How Y is made from the lines (the source cites a textbook). Used:
  a line is a series admittance y = 1/(r + ix), Y_ik = −y, Y_ii = the sum
  over the lines at i. The source's own Eqs. 4 and 5 (P = −BΘ) imply this
  form for B: its rows sum to zero. Line charging, shunts and transformers
  are not modelled by the engine; its solver function accepts any
  admittance matrix.
  (3) The formula for S_ik. Used: V_i conj(y (V_i − V_k)), the power
  entering the line at i.
  (4) The method. Used: Newton's method in angles and magnitudes from
  |V| = 1, θ = 0, one iteration per step, stopping when no equation is off
  by more than a tolerance (default 1e-8, chosen).
  (5) Units. None are given for Eqs. 1 to 3; per unit is used, as the
  source's condition "|V_i| = 1" of Section 2.2 implies.
- **Input format.** The link weight is the line susceptance b = 1/x, as in
  PM-149, so that PM-149 on the same network is exactly the source's DC
  approximation. Resistances enter as one ratio r/x for all lines (default
  0, chosen: the lossless case). Per-line resistances would need a second
  number per link, which the network format does not carry.
- **Registry against source.** The row cites this paper for "AC power
  flow"; the paper's subject is cascading failures under the AC and the DC
  model, and it takes the power flow equations as known. Only the
  equations are implemented. The AC cascade is not: the "reserved loss
  factor η" has no value in the paper, the amount by which supply and
  demand are reduced when the iteration fails is not given, and line
  capacities come from the IEEE cases.
- **Published results.** The paper prints no number for a power flow by
  itself: every result is a cascade statistic on the IEEE 30-, 118- and
  300-bus cases and the Polish grid. None was reproduced or attempted.
- **A check made outside the repository.** The public MATPOWER case files
  of the IEEE 30-, 118- and 300-bus systems were downloaded to the scratch
  directory (not added to the repository). They are the source's networks:
  30/118/300 nodes, 41/186/411 lines, 189.2/4242/23,525.85 MW of demand,
  as its Section 4.1.3 says. With their admittance matrices (built in the
  trial script with line charging, taps and shunts) the engine's solver
  function converged in 3, 4 and 5 iterations and gave the same voltages as
  PYPOWER 5.1.21 (a Python port of MATPOWER, run in a temporary environment) to
  1e-13 per unit and 1e-11 degrees at every node; losses 2.444, 132.863
  and 409.526 MW from both. This check is not in the test suite.
- **Convention noted, not a misprint.** Section 3.1 writes the loss on a
  line as "S_ik − S_ki", which takes S_ki as the power received at k. With
  both measured into the line, as in the engine's output, the loss is
  S_ik + S_ki.
- **Several solutions.** The equations can have more than one solution
  (two for two nodes: the test suite finds the low-voltage one from a
  start near it). From the flat start the engine found the high-voltage
  solution in every case tried; nothing guarantees it.
- **No solution.** When the load is beyond what the lines can carry the
  equations have no solution; the run then ends at the step limit (50
  iterations) with converged = 0. On a network without link weights a line
  has susceptance 1 and delivers at most 0.5 to a node whose voltage is not
  held, so powers must be small; the check before a run says so.
- **Question for the owner.** Accept PM-150 with the reading (1) to (5)
  above and with one r/x for all lines, or block it because the source
  does not set out the power flow problem itself.

### 16.D.2 PM-151 Hydraulic network flow: blocked, the source does not state the hydraulic model

Source read: Klise, Bynum, Moriarty, Murray, "A software framework for
assessing the resilience of drinking water systems to disasters with an
example earthquake case study", Environmental Modelling & Software 95,
420-431 (2017), doi 10.1016/j.envsoft.2017.06.022.

- **Copies.** The publisher's accepted-manuscript link listed for the
  registry answered HTTP 403. Read in full: the authors' manuscript
  SAND2017-6950J from OSTI (osti.gov/servlets/purl/1399510, 24 pages, all
  sections and the reference list). The accepted manuscript at PubMed
  Central (PMC6262876) was fetched as well and its Section 3.6 compared:
  the same text.
- **What the paper is.** A description of the software WNTR and a case
  study of an earthquake on one real water system (3,323 nodes, 3,829
  pipes; 27 scenarios of 50 realisations).
- **What it states.** Three attenuation formulas for peak ground
  acceleration and two for velocity (Eqs. 1-5), two repair-rate formulas
  and a correction factor (Eqs. 6-8), the leak rate through a hole
  (Eq. 9), the pressure-driven demand of a node (Eq. 10, from Wagner et
  al.), and two service metrics (Eqs. 11-13).
- **What it does not state.** The hydraulic model itself: no equation for
  the flow or the head loss in a pipe, no mass balance at a node, no pump
  curve, no tank equation, no valve. Section 3.6 says only that "the set
  of nonlinear equations describing network pressures and flows comprising
  the hydraulic model, including (10), is solved directly using a
  Newton-Raphson algorithm", and elsewhere refers to the EPANET manual and
  to the software. The registry's key parameters "pipe resistances, pump
  curves, tank levels" are not defined in the text.
- **Why blocked.** The model the row describes ("pressure-driven flow in
  pipes") would have to be taken from the EPANET manual or the WNTR
  documentation: different sources, not approved. Eqs. 9 and 10 alone are
  not a network model. Nothing was implemented.
- **Aside.** In the text of both copies Eqs. 4 and 5 read, for the velocity
  attenuation, 10^(0.848 + 0.775M + 1.834(R+17)) and
  10^(−0.285 + 0.711M − 1.85(R+17)), which grow or fall without bound with
  distance; a "log" before (R+17) is presumably missing. Not used.
- **Question for the owner.** Name the source for the hydraulic equations
  (for example the EPANET 2 manual), or leave PM-151 blocked.

### 16.D.3 PM-229 Macroscopic fundamental diagram: blocked, the source reports measurements and states no model

Source read: Geroliminis and Daganzo, "Existence of urban-scale macroscopic
fundamental diagrams: some experimental findings", Transportation Research
Part B 42(9), 759-770 (2008), doi 10.1016/j.trb.2008.02.002.

- **Copies.** The publisher's page listed for the registry answered HTTP
  403. Read in full: the journal's own PDF (13 pages) from the EPFL
  repository Infoscience, all sections, footnotes and captions.
- **What the paper is.** An analysis of one month of data from Yokohama
  (500 fixed detectors, 140 taxis with GPS). It shows that the averages of
  flow, density and speed over a neighbourhood of about 10 km² lie on one
  curve whatever the time of day, and that the rate at which trips end is
  proportional to the production (vehicle-kilometres per unit time).
- **Numbers it gives.** Largest average flow at an occupancy of 0.3 and a
  speed of 13 km/h; q_w/D′ about 0.033 in every 5-minute slice;
  production over trip completion rate about 2.3 km (the average trip
  length); a best-fitting horizontal scale of 131 lane-km.
- **What it does not give.** Any equation of motion (how the number of
  vehicles in the area changes), any formula for the curve (it appears as
  scatter plots and as a "fitted curve" whose form is not stated), and
  anything on several regions, transfers between them or boundary
  capacities. For the dynamics it refers to Daganzo (2005, 2007) and to
  Geroliminis and Daganzo (2007).
- **Registry against source.** The row's mechanism ("region-level flow as
  a function of vehicle accumulation, with transfers between regions") and
  key parameters ("regional flow-accumulation curve, boundary capacities")
  describe the model of those other papers, not this one. The cited paper
  is the experimental evidence for the model's premise.
- **Why blocked.** A one-region balance "inflow minus outflow(n)" with a
  curve of one's own choosing would be an invention on both counts.
  Nothing was implemented.
- **Question for the owner.** Change the row's source to the paper that
  defines the dynamics (Daganzo 2007, doi 10.1016/j.trb.2006.03.001, is
  the one this paper names), or leave PM-229 blocked.

### 16.D.4 Engineering

- PM-150 has a new rule kind `ac-power-flow` and an engine on the
  stepped-engine base (`engines/e13_power.py`), registered in
  `RULE_ENGINES`. The existing E13 rule `network-solve` is one linear solve
  with real potentials (or a burning cascade around it); the AC equations
  have complex voltages, two unknowns per node of three kinds and a
  nonlinear iteration, so they do not fit `solve_potentials`. The engine
  reuses `edge_list` of the existing E13 engine and the same network
  convention (link weight = susceptance), and a test checks it against
  `dc_power_flow` in the limit where the two must agree.
- One step is one Newton iteration, so a run shows the mismatch falling
  and ends "absorbed" when the equations are met. Not converging within
  the step limit (50 unless another is given) ends "step-limit" with
  converged = 0.
- Memory per step is bounded. The Newton system is factorised (sparse LU)
  when it has at most 3,000 unknowns or when a reverse Cuthill-McKee
  ordering shows a band narrow enough that even band factors stay under
  50 million entries; otherwise it is tried with diagonally preconditioned
  GMRES (at most 500 steps) and, if that does not meet the equations to a
  relative 1e-9, the run ends with "size-limit". Reason: in a trial the
  plain factorisation of a random network of 20,000 nodes was still
  running after 2.5 minutes with 1 GB in use. Measured with the bound in
  place: square grid of 10,000 nodes 0.55 s (4 iterations), 25,600 nodes
  2.6 s (6 iterations), 62,500 nodes "size-limit" after 3.6 s; random
  network of 20,000 nodes and mean degree 4, 1.25 s (4 iterations,
  iterative path); random network of 3,000 nodes 3.9 s (factorised).
  A typical small case (5 x 5 grid, 3 iterations) takes about 15 ms.
- Closed forms for two nodes in `analytic_flows2.py`, explain text in
  `explain_flows2.py`, specs and blocking reasons in
  `models/catalogue_flows2.py`, each hooked in by one to four lines; the
  rule class is appended to `spec.py` with one line added to the rule
  union.
- The web interface needs a change to make PM-150 usable: the model takes
  three lists with one value per node (active power, reactive power,
  voltage set-points). If the interface offers per-node lists as it does
  for PM-149's injections, these work the same way; the per-node and
  per-line result tables (voltages, angles, line flows, losses) are stored
  with a single run and are not drawn on the network.
## 16.B organisations package

Three rows on engine E12: PM-262 (knowledge barter diffusion), PM-263
(mutual learning) and PM-227 (Santa Fe artificial stock market). PM-262 is
implemented; PM-263 and PM-227 were built outside the repository, measured
against their papers and blocked under the line of D-050. All three sources
were fetched plainly. Where a publisher or repository page answered with an
automated-access check (doi.org for INFORMS, SSRN, the Maastricht
repository, core.ac.uk), another plain copy of the same paper was used; no
check was worked around. The trial code and its output are kept outside the
repository, in the batch's scratch directory (`organisations/scripts`,
`organisations/sfi`).

### 16.B.1 PM-262 Knowledge barter diffusion: working-paper version read; shape of Figs. 3 to 5 reproduced, published levels not

Source read: Cowan and Jonard, "Network Structure and the Diffusion of
Knowledge", MERIT (Maastricht) research memorandum dated 29 July 1999, from
the institute's site (`unu-merit.nl/publications/rmpdf/1999/rm1999-028.pdf`,
20 pages). It is the authors' working-paper version of the registry's
source, Journal of Economic Dynamics and Control 28, 1557–1575 (2004). Read
in full. The journal article itself was not obtained, so how the two differ
is not known.

- **A listed open copy is a different paper.** `source_access.json` gives
  the Maastricht repository file, which answered with an automated-access
  check. OpenAlex also lists `rm1999-026.pdf` on the institute's site as an
  open copy; that file is a different paper (ter Weel, "Investing in
  Knowledge"). The right file there is `rm1999-028.pdf`.
- **Text layer.** The PDF's text is in a shifted character encoding and its
  formulas and numbers carry no usable text. Text was decoded by shifting;
  every formula and number used was read from the rendered pages.
- **Implemented.** Sec. 3.2 and Sec. 4: agents on a network hold K knowledge
  levels; a meeting is a random agent and a random one of its links; the two
  trade if each is strictly ahead in some category (Eq. 3), in
  min{n(i, j), n(j, i)} categories each way, drawn at random on the larger
  side; the one behind gains α times the difference. Experts start at 30 in
  one category. Mean knowledge, its variance among agents and the
  dis-similarity index of Sec. 4.4 are reported.
- **Not part of the model here.** The rewiring of Sec. 3.1.1: a run takes
  the network it is given. The engine's Watts–Strogatz generator stands for
  the source's procedure (same idea; the order in which links are considered
  may differ).
- **Left open by the source, decided here.** Which agents are experts and in
  which category. The source says only that there are 25 experts, each in
  one category, and "for each category ... a small number of experts".
  Here: agents drawn at random, categories in rotation. This choice matters
  for the numbers. In a trial outside the engine (own rewiring code, 20 to
  40 runs per point), random placement gave a mean knowledge of 17.2 at
  p = 0.001 and evenly spaced experts 21.6; the published value is about
  19.6. At p = 1 the placement makes no difference (20.9 both ways).
- **Defaults.** All from Sec. 4: α = 0.5, K = 5, levels uniform on 0 to 10,
  25 experts in 500 agents (given here as the share 5%), expert level 30,
  T = 50,000 meetings.
- **Reproduced (shape).** Mean knowledge after 50,000 meetings is largest at
  an intermediate rewiring probability (Fig. 3) and so is the variance among
  agents (Fig. 4); the random network is ahead early and the small world
  overtakes it later (Fig. 5); dis-similarity is lowest on the nearly
  regular ring (Fig. 6).
- **Not reproduced (levels).** N = 500, n = 10, engine's Watts–Strogatz
  networks, 200 runs per point, mean ± standard error:

  | p | mean knowledge | published (Fig. 3) | variance | published (Fig. 4) |
  |---|---|---|---|---|
  | 0.001 | 17.41 ± 0.06 | about 19.6 | 54.7 ± 0.5 | about 65 |
  | 0.01 | 19.60 ± 0.05 | about 20.7 | 72.9 ± 0.2 | about 71 |
  | 0.04 | 21.17 ± 0.04 | about 21.5 | 76.6 ± 0.2 | about 71 |
  | 0.07 | 21.62 ± 0.04 | about 22.0 | 75.4 ± 0.2 | about 71.5 |
  | 0.4 | 20.88 ± 0.03 | about 20.8 | 71.3 ± 0.3 | about 70 |
  | 1 | 20.52 ± 0.03 | about 20.0 | 72.5 ± 0.2 | about 63.5 |

  The largest gap is on the nearly regular ring, where diffusion here is
  slower than in the source (Fig. 5 at p = 0.007 shows about 20.1 after
  50,000 meetings; the trial gave 18.2). The maximum of the mean is flat
  between p = 0.07 and 0.2 here (40 runs: 21.5, 21.6, 21.5) where the source
  reports a peak at p = 0.06. The process has not settled after 50,000
  meetings: in the trial the mean still rose from 21.3 to 22.1 between
  50,000 and 100,000 meetings at p = 0.07, although the source calls the
  values "long run". No published level is asserted by a test.
- **Checked.** The worked example of footnote 10, exactly. Exact
  consequences of the rule: no trade without a double coincidence; uniform
  choice of categories when the counts differ; the probability
  (1/N)(1/k_i + 1/k_j) that a meeting activates a given link, hence
  T / links activations per link (the source's 20); levels never fall and
  never pass the category's starting maximum; the run ends when no linked
  pair can trade. The shape of Figs. 3 and 4 on the source's network size.
- **Registry against source.** The row's "rewiring probability" is a
  property of the network, not a parameter of the model here; "absorptive
  capacity" is α. State "Continuous", time "Discrete", "Stochastic", static
  network: as in the source.

### 16.B.2 PM-263 Mutual learning (March): rules left open, Fig. 1 not reproduced; blocked

Source read: March, "Exploration and Exploitation in Organizational
Learning", Organization Science 2(1), 71–87 (1991), DOI 10.1287/orsc.2.1.71:
a copy of the published article (the JSTOR scan, 17 pages plus cover page)
on a university course page (`arken.nmbu.no`). The DOI and the SSRN page
listed in `source_access.json` answered with an automated-access check.
Read: the abstract, Sec. 1 and Sec. 2 (the mutual-learning model, pp. 74–81)
in full, Figs. 1, 2 and 4 from the page images and Figs. 3 and 5 from their
captions and the text; Secs. 3 and 4 (competition for primacy, a different
model, and the conclusions) were searched for further statements about the
mutual-learning rule and contain none.

- **What the source states.** Reality has m dimensions of value ±1. Each of
  n individuals and one code hold a belief of 1, 0 or −1 per dimension.
  Each period every individual changes each belief that differs from a
  non-zero code belief to the code's with probability p1; "at the same
  time" the code adapts to the "dominant belief" of the individuals "whose
  beliefs correspond with reality on more dimensions than does the code".
  Footnote 1: if the code differs from the "majority view" of that group on
  a dimension, it stays unchanged with probability (1 − p2)^k, k being the
  number of individuals in the group who differ from the code on the
  dimension minus the number who do not. m = 30, n = 50, 80 runs.
- **What it leaves open.** (1) The knowledge score that ranks individuals
  against the code. The text counts correct dimensions and defines
  knowledge as "the proportion of reality that is correctly represented".
  But it also says the starting individuals "exhibit, on average, no
  knowledge" (they are right on a third of the dimensions), and Fig. 5 has
  code knowledge "decline to 0" at chance where a ±1 code is right on half
  the dimensions: both fit correct minus incorrect, not the proportion
  correct. (2) The "majority view" when the group is evenly split, or when
  most of its members hold 0 on the dimension, and whether the code can
  then return to 0. (3) Whether k counts members holding 0.
- **Trial.** Most literal reading: score = number of correct dimensions;
  both updates from the beliefs at the start of the period; majority = sign
  of (members holding +1 minus members holding −1), no change on a tie; k as
  in footnote 1. Equilibrium knowledge of the code, 400 runs per point
  (standard error 0.003 to 0.005), against Fig. 1 as read from the page:

  | p2 | p1 = 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
  |---|---|---|---|---|---|
  | 0.9 trial | 0.864 | 0.810 | 0.760 | 0.716 | 0.690 |
  | 0.9 Fig. 1 | 0.975 | 0.91 | 0.855 | 0.77 | 0.75 |
  | 0.5 trial | 0.838 | 0.764 | 0.723 | 0.688 | 0.671 |
  | 0.5 Fig. 1 | 0.955 | 0.875 | 0.795 | 0.78 | 0.745 |
  | 0.1 trial | 0.755 | 0.695 | 0.677 | 0.673 | 0.661 |
  | 0.1 Fig. 1 | 0.855 | 0.805 | 0.80 | 0.805 | 0.795 |

  Slower socialization gives more knowledge, and the best case is slow
  socialization with a fast code: those two statements of the paper hold.
  The levels are 0.06 to 0.13 below the figure everywhere, and the third
  statement fails: with rapid socialization (p1 = 0.9) the paper has the
  slow code ahead (0.795 against 0.75), the trial has it behind (0.661
  against 0.690).
- **Other readings tried (80 runs per point), none of which gives Fig. 1.**
  Majority as the most frequent of the three values, with the code allowed
  to return to 0 (400 runs): 0.887 to 0.712 at p2 = 0.9, 0.762 to 0.656 at
  p2 = 0.1. Score = correct minus incorrect: 0.920 to 0.829 at p2 = 0.9 and
  0.892 to 0.916 at p2 = 0.1 (the slow code is then ahead at p1 = 0.9, but
  its curve rises with p1 where the figure's falls, and the levels at high
  p1 are 0.08 to 0.12 above the figure). Correct minus incorrect with the
  most-frequent-value majority: 0.964 to 0.883 and 0.893 to 0.891. Code
  first and then individuals within a period, or the reverse, with the
  count score: 0.865 to 0.547 and 0.863 to 0.560 at p2 = 0.9.
- **Two more comparisons with the literal reading.** Fig. 4 (period-20 code
  knowledge, p2 = 0.5, 400 runs): at p1 = 0.1 without turnover the trial
  gives 0.761 and the figure about 0.765; at p1 = 0.9 without turnover 0.669
  against about 0.72; with p1 = 0.9 moderate turnover raises code knowledge
  as the paper says (0.669 at p3 = 0 to 0.791 at p3 = 0.5; the figure peaks
  at about 0.85 near p3 = 0.2 to 0.4). With everyone replaced every period
  (p3 = 1), where only the code's rule matters, the figure shows about 0.605
  and the readings give 0.69 (literal), 0.65 (most frequent value) and 0.59
  (most frequent value with correct minus incorrect).
- **Decision.** Rules are open, the literal reading misses the paper's
  central figure by about 0.1 and reverses one of its three stated effects,
  and choosing among the other readings by fit would be guessing (no single
  one fits Figs. 1 and 4 together). Nothing is implemented. To unblock: the
  author's program, or a later paper approved by the owner as the
  definition of the rule.
- **Registry against source.** The row claims a static network; the source
  has none (individuals interact only through the code). The row's
  "turnover" is the source's p3.

### 16.B.3 PM-227 Santa Fe artificial stock market: rules left open, results reproduced in direction only and two reversed; blocked

Source read: LeBaron, Arthur and Palmer, "Time series properties of an
artificial stock market", Journal of Economic Dynamics and Control 23,
1487–1516 (1999), DOI 10.1016/S0165-1889(98)00081-5: a copy of the published
article (30 pages) in the Tesfatsion archive at Iowa State University
(`faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/sfiblake.pdf`). The
SSRN page listed in `source_access.json` answered with an automated-access
check; the first author's own page could not be reached (TLS failure).
Read in full (Secs. 1 to 4); the reference list was not read.

- **What the source states.** 25 agents with constant absolute risk
  aversion, one share each; a dividend following an AR(1) process; each
  agent holds 100 condition-forecast rules over 12 condition bits, uses the
  matched rule with the lowest squared-error estimate, and demands shares
  by Eq. 13; the price clears the market (Eq. 14); rule accuracy is an
  exponential average with horizon 75 (Eq. 15); a genetic algorithm run on
  average every k periods replaces the 20 worst rules by crossover
  (probability 0.1) or mutation (0.9). All numbers of Table 1 and Sec. 2.
- **What it leaves open.** (1) How the price is found when the limits on
  trades (10 shares per period, short at most 5) and the budget bind; the
  budget itself ("set up so that the constraints are not binding in most
  cases"). (2) The starting price and the price history the moving
  averages need for their first 500 periods. (3) Whether the condition
  bits use the price of the last period with the new dividend, or both of
  the last period. (4) Whether the default rule is one of the 100, and what
  accuracy it has. (5) Whether parents are drawn from all rules or from
  those that stay; what a mutated rule (one parent) inherits where the
  text says "the average ... of their two parents"; what "not been
  matched" means for a parent. (6) Generalisation: when it is checked,
  which quarter of the bits. (7) Footnote 21 gives the small mutation of a
  forecast parameter as "±0.05% times the allowable range", which may be a
  misprint for 5%. (8) How "on average every k periods" is drawn.
- **Trial.** A literal reading with these choices: clearing by Eq. 14, in
  which agents whose demand is outside the limits are held at the limit
  and the price is solved again for the rest, no budget; start at the
  rational-expectations price; bits from the last price and the new
  dividend; the default rule kept beside the 100, its forecast the
  accuracy-weighted mean of the others, its accuracy tracked like any
  rule's; parents from the rules that stay; a mutated rule inherits its
  parent's accuracy; generalisation checked when the agent learns, a quarter
  of the set bits (rounded up) picked at random; each agent learns each
  period with probability 1/k; mutation ±0.05% as printed. Run as in
  Sec. 3.2: 25 runs of 250,000 periods plus 10,000 recorded, for k = 250
  and k = 1000. Mean over runs ± standard error, against Table 4:

  | quantity | fast, trial | fast, Table 4 | slow, trial | slow, Table 4 |
  |---|---|---|---|---|
  | residual std. | 2.61 ± 0.25 (median 2.34) | 2.147 | 2.052 ± 0.021 | 2.135 |
  | excess kurtosis | 193 ± 154 (median 2.32) | 0.320 | 0.179 ± 0.029 | 0.072 |
  | autocorrelation ρ1 | −0.036 ± 0.012 | 0.007 | 0.005 ± 0.004 | 0.036 |
  | ARCH(1) statistic | 357 ± 66 | 36.98 | 11.6 ± 2.5 | 3.159 |
  | share rejecting no ARCH | 1.00 | 1.00 | 0.68 | 0.44 |
  | ρ1 of squared residuals | 0.170 ± 0.017 | 0.064 | 0.029 ± 0.004 | 0.017 |
  | excess return | 4.29% ± 0.27% | 3.062% | 2.73% ± 0.06% | 2.891% |
  | trading volume | 0.984 ± 0.021 | 0.706 | 0.515 ± 0.018 | 0.355 |

  Table 5: coefficient of the 500-period moving-average indicator
  −0.07 ± 0.17 (median −0.26) fast and −0.050 ± 0.015 slow, against +0.074
  and −0.025. Share of technical-trading bits set at the end: 7.4% ± 0.6%
  fast and 12.6% ± 0.8% slow, where the paper (Fig. 5) reports about four
  times as many for fast learning as for slow. Share of all bits set: 9.3%
  fast, 6.2% slow, where the paper (Fig. 4) has both below 5%. The BDS test
  was not computed.
- **With the small mutation read as ±5% of the range** (25 runs each): the
  same picture. Fast: excess kurtosis median 2.74, volume 1.00, technical
  bits 7.3%, moving-average coefficient −0.24. Slow: excess kurtosis 0.19,
  volume 0.49, technical bits 9.5%.
- **Decision.** The direction of the time-series results is there: fast
  learning gives fatter tails, more volatility persistence, a higher excess
  return and about twice the volume of slow learning, and slow learning is
  close to the rational-expectations benchmark. Their size is not (excess
  kurtosis about seven times the published value at the median, some runs
  far higher; volume 40% higher), and the paper's findings on what agents
  condition on are reversed (fewer technical bits with fast learning, and
  the moving-average indicator predicts with the opposite sign). With eight
  rules open, picking readings until the tables fit would be guessing.
  Nothing is implemented. To unblock: the program of the paper (the authors
  distributed one) approved by the owner as the definition of the open
  rules.
- **Misprint candidates noted.** Footnote 21's "0.05%" (see above). Table
  1 gives σ²_μ = 0.07429 and σ²_{p+d} = 4.00: consistent, since
  (1 + f)² × 0.07429 = 3.995 with f = 6.3333.
- **Registry against source.** The row claims no substrate, as the source
  has none (agents meet only through the price). Of its key parameters,
  the "learning rate" is the source's k, the "rule-set size" 100 and the
  "risk aversion" 0.5.
## 16.F fronts package

Models: PM-322 Reinforced random walk (engine E1, implemented), PM-041 Wave
equation on graphs (engine E4, implemented), PM-043 Eikonal (first arrival)
(engine E10, implemented). Each entry is also in the notes of the model's
spec. Trial scripts and the downloaded papers are kept outside the
repository.

### 16.F.1 PM-322 Reinforced random walk: arXiv version of the survey read; rule stated in full; one misprint; no published number to reproduce

Source read: Pemantle, "A survey of random processes with reinforcement",
Probability Surveys 4, 1-79 (2007), doi 10.1214/07-PS094, as arXiv
math/0610076v2, which carries the journal's header and page numbers. The
publisher's address answered a plain request with a page that held no
article. Read: Sec. 1, the reinforced-walk part of Sec. 2.1, the start of
Sec. 2.2, Sec. 5 (5.1 to 5.4) and the opening of Sec. 6.1. Secs. 3 and 4
(urn models and their applications), 2.3 to 2.5 (methods) and the rest of
Sec. 6 concern other processes and were not read.

- **The source is a survey.** The registry cites it for the model; the rule
  of the edge-reinforced walk is stated in it in full (weights 1 at the
  start, the next link chosen in proportion to the weights, the crossed
  link's weight raised by c), so it was implemented from the survey and no
  other paper was used.
- **Misprint.** Eq. (2.2) writes the weight as 1 + c times the number of
  crossings counted from k = 1, which leaves out the first step (X_0 to
  X_1). The sentence beside it and the definition in Sec. 5 count every
  crossing. Every crossing is counted; this is also what makes the urn
  description of Sec. 5.1 hold, which the tests check.
- **Variants.** Main rule: every crossing reinforces. Variant `once`: only
  the first crossing does (the once-reinforced walk of Sec. 6.1 with the
  same increment). Not implemented: the vertex-reinforced walk (Eq. 2.4
  counts visits from time 1 on and leaves open whether the start node
  counts as visited), general reinforcement sequences, the continuous-time
  process of Sec. 5.4.
- **Parameter.** `increment` c, default 1: the source's definition in
  Sec. 5 (the weight "is one more than the number of times the edge has
  been traversed in either direction"); Sec. 5.1 generalises it to "an
  arbitrary constant c > 0". For the `once` variant the source names no
  particular increment; the same default is used. On a network with link
  weights the weights are the starting weights (Remark 5.4 allows
  arbitrary ones).
- **What is checked.** Exact enumeration of all paths of a short walk
  against an ensemble (chi-square); the Pólya urns of Sec. 5.1 on a star
  (start node: one ball per link, 2c added) and on a path (other node: the
  link it was entered by starts at 1 + c); the equal probability of two
  paths with the same transition counts (Theorem 5.1); the kernel against
  the definition step by step; c = 0 against the ordinary random walk.
- **Not tested.** The density of the limiting weights on a general graph
  (Eq. 5.1) and the recurrence threshold of Theorem 5.2 on the infinite
  binary tree: the first needs a homology basis of the graph, the second an
  infinite tree. The survey reports no simulation numbers.
- **Registry row.** Consistent with the source as far as it goes.

### 16.F.2 PM-041 Wave equation on graphs: journal file read in full; the registry describes the vertex-based equation, the paper's subject is the edge-based one; both implemented; two misprints

Source read: Friedman and Tillich, "Wave equations for graphs and the
edge-based Laplacian", Pacific Journal of Mathematics 216(2), 229-266
(2004), the journal's own file (msp.org), all of it.

- **Registry against paper.** The registry row speaks of masses and springs
  and the Laplacian L, which is the paper's "vertex-based" wave equation
  u_tt = −Δ_V u. The paper states that equation in order to show that it
  has no finite speed of propagation, and is about another one, the
  "edge-based" equation on the links as strings (finite speed 1). The paper
  is clear about both, so both are implemented: the main rule is the
  vertex-based equation (what the registry describes), the variant `edge`
  the edge-based one.
- **Edge-based equation: what is followed.** Only the displacements of the
  nodes at whole multiples of 1/c, which Theorem 4.9 gives exactly
  (u(k) = T_k(Ã) u(0) for a start at rest, Ã the normalised adjacency
  matrix). Between those times and along the links the solution depends on
  the initial shape along every link, which a network does not carry.
- **Misprints.** (1) Sec. 4.6 says "(2/d) − 2 of the wave comes back";
  Theorem 4.10 just below, and the calculation, give (2/d) − 1. (2) The
  small-time form of the vertex-based solution is printed with a factor
  (−1)^d; the leading term is +t^(2d) N/(2d)!, as the paper's own next
  words ("u(x, t) > 0") need. A first version of the test used the printed
  sign and failed by exactly that sign; the test now uses the positive
  sign and says why.
- **Parameter.** `c`, default 1 (Sec. 4: coefficients 1 in both equations,
  "finite wave speed equal to 1"). For the vertex-based equation c only
  rescales time; it is not a speed of propagation there.
- **What is checked.** Vertex: the run against cos(t sqrt(Δ)) from an
  eigen-decomposition (unweighted, random and weighted networks), the
  small-time form, conservation of energy and of the sum. Edge: the run
  against Chebyshev polynomials of Ã computed from its eigenvalues, the
  d'Alembert solution on a path (method of images), Theorem 4.10 on stars
  with 3, 4 and 7 links, exact rest beyond distance k at step k against
  immediate motion everywhere in the vertex equation, the frequencies of
  Theorem 3.5 on a ring, and the scaling of time with c.
- **Not implemented.** Boundary vertices with Dirichlet or mixed
  conditions, links of unequal length, variable coefficients, the mixed
  equations. The applications of Sec. 5 are inequalities about graphs and
  are not tested.

### 16.F.3 PM-043 Eikonal (first arrival): author's manuscript read; the method is defined on a grid, not on a general network; no published arrival times

Source read: Sethian, "A fast marching level set method for monotonically
advancing fronts", Proc. Natl. Acad. Sci. USA 93, 1591-1595 (1996), as the
author's manuscript of the same paper (dated Oct. 20, 1995, "Submitted for
Publication: Proceedings of the National Academy of Sciences", 17 pages),
the file the author's own publication list gives under the article. All 15
pages of text were read (as page images: the file's fonts give no usable
text layer); the last two pages are references.

- **Why the manuscript.** The journal's address answered HTTP 403; the open
  copy at PubMed Central (PMC39986) and at Europe PMC answered with an
  automated-access check or a page without the article. No check was
  evaded. Section and equation numbers in the spec are the manuscript's;
  the printed article may differ in wording and numbering, which was not
  compared.
- **Grid, not network.** The registry lists the model among network
  dynamics; the source's method (the upwind scheme of Eq. 8) is defined on
  a rectangular grid in two or three dimensions and needs the coordinate
  directions. The model therefore runs only on a square or cubic lattice
  built by the `lattice` generator and refuses any other network at the
  check, with the reason. No scheme for general networks was invented.
- **Start.** Main rule: the source's set-up, a flat front on the first row
  (T = 0 there, T = dy/F on the next row, as in step 1 of the algorithm).
  Variant `sources`: the front starts on given points (alive, T = 0). This
  replaces the source's Sec. 4.2 (an arbitrary initial curve, initialised
  by a level set method the paper only refers to), which is not
  implemented.
- **Open sides.** The source uses periodic boundaries "where required" and
  does not say what it does at an open side. Reading used: no neighbour
  beyond an open side, the corresponding difference left out.
- **Parameters.** `speed` F, default 1 everywhere (the source's first
  example, Sec. 5.2, "F = 1"); a number or one value per point; must be
  positive. `spacing`, default 1: chosen (the source's grids have spacing
  1/(N−1) on a unit box; a network has no length scale).
- **What is checked.** The flat front (row r at r·h/F exactly); the
  starting values of step 1; the final times against an independent
  solver of the same difference equation (repeated sweeps to the fixed
  point) on open and periodic squares and cubes with random speeds; the
  residual of Eq. 8 at every point; acceptance in the order of the times
  (Sec. 4); convergence to the distance from a point (largest error
  0.041, 0.026, 0.016, 0.0092 on grids of 21, 41, 81, 161 points a side);
  the time limit and resuming.
- **No published number.** The source gives timings on its machine and
  pictures (Figs. 6 to 8), no arrival times; nothing from it could be
  asserted as a number. The trench example of Fig. 8 needs regions the
  front cannot enter, which are not available (speed must be positive).

### 16.F.4 Engineering

- PM-322 has a new rule kind `reinforced-walk` and an engine on the
  stepped-engine base (`engines/e1_reinforced.py`). The existing walk rules
  (E1 rotor walk, the linear-operator walks of E3) have no link weights
  that change with the walk.
- PM-041 has a new rule kind `graph-wave` and an engine on the
  stepped-engine base (`engines/e4_wave.py`). The existing ODE engine of E4
  offers no initial condition on chosen nodes and its systems are a closed
  list in a shared rule; the vertex-based form uses the same integrator and
  tolerances as that engine (imported from it), the edge-based form is an
  exact recurrence and needs none.
- PM-043 has a new rule kind `fast-marching` and an engine on the
  stepped-engine base (`engines/e10_marching.py`); the existing E10 engine
  propagates along links with link delays and has no upwind scheme. The
  band is a binary heap with stale entries skipped on removal instead of
  the source's back pointers (same order of acceptance).
- Limits: PM-322 stops at the step limit (10,000 unless set) and never
  makes more than 2,000,000 steps (`size-limit`); PM-041 needs a time
  limit in the vertex form (said in its explain text), the edge form stops
  at the step limit (200 unless set) and never makes more than 1,000,000
  steps (`size-limit`); PM-043 ends by itself when every
  point is alive.
- Closed forms in `analytic_fronts.py`, explain text in
  `explain_fronts.py`, specs in `models/catalogue_fronts.py`, each hooked
  in by one to three lines.
- The web interface needs no change to run the models. PM-043 needs a
  lattice network, which the interface can build; a speed that differs
  from point to point is a list of one value per node and cannot be drawn
  there.
## 16.A games2 package

Three rows: PM-301 (experience-weighted attraction learning, engine E1),
PM-304 (network game with strategic complements, E3) and PM-234
(non-Bayesian social learning, E4). All three were implemented, each from
the authors' working-paper version of the paper the registry cites; none of
the published articles could be fetched (the publishers' pages refused the
plain requests, and nothing was done to get past that). None is blocked.

### 16.A.1 PM-301 Experience-weighted attraction learning: working paper without its tables; no number of the source reproduced

Source read: Camerer and Ho, "Experience-weighted Attraction Learning in
Normal Form Games", Caltech Social Science Working Paper 1003 (March 1997,
revised December 1997, 42 pages), from the Caltech authors' library; the
registry cites the article in Econometrica 67, 827–874 (1999). Read in full:
Secs. 1–6 and the appendix. The text layer of the file has lost its Greek
letters, so the equations and every passage that gives a number were read
from the page images.

- **Not in this version.** Tables 1–6 and Figures 1a–1d are announced ("Table
  1 about here") but not included. So the payoff tables of the source's
  games, the estimated choice sensitivity λ and the fit statistics were not
  seen. Differences between this version and the printed article are not
  known here.
- **Implemented.** Eqs. 1 and 2 (experience weight and attractions) with the
  logit choice rule (Eq. 10), as a new procedure `attraction` of the existing
  `matrix-game` rule and its engine (batch 12, PM-114 and PM-303).
- **Not implemented.** The power choice rule (Eq. 11), players with different
  parameters, and the estimation from data.
- **The network is the implementers' reading.** The source has no network:
  its game is any n-person game in normal form. Here every node plays one
  matrix game with each neighbour, using one strategy against all, and is
  paid the sum; two nodes on one link are the two-person game. The source's
  own games cannot be entered this way: the constant-sum games have different
  matrices for the two players, and the median-action and guessing games are
  not sums of two-player games.
- **No published number is reproduced.** The source's results are parameter
  estimates from experimental data that is not part of it. The verification
  is therefore against the source's equations and its two proved special
  cases (weighted fictitious play; choice reinforcement), an exact
  enumeration, and the steady-state statement of Sec. 3.2. The rules are not
  open: Eqs. 1, 2 and 10 determine the process.
- **Defaults.** δ = 0.85, φ = 0.80, ρ = 0, N(0) = 0.65 are the median-action
  estimates quoted in the text (Secs. 5.3 and 6). λ = 1, the payoff matrix
  (a coordination game 1, 0, 0, 2) and equal initial attractions are chosen:
  the source's values are in the missing tables or belong to games that
  cannot be entered.
- **Registry.** No disagreement found. The source restricts N(0) to at most
  1/(1 − ρ) in its estimation; this is not enforced.

### 16.A.2 PM-304 Network game with strategic complements: working paper read; Table 1 reproduced; one misprint; "discrete time"

Source read: Ballester, Calvó-Armengol and Zenou, "Who's Who in Networks.
Wanted: the Key Player", Barcelona Economics Working Paper 178, version of
2 March 2005 (21 pages), read in full; the registry cites the article in
Econometrica 74, 1403–1417 (2006). An earlier working paper by the same
authors on crime networks (2004) was found first, judged a different paper
and not used.

- **Implemented.** The equilibrium of Theorem 1 and Remark 1's uniform case,
  x* = α b / (β + γ Σb) with b = (I − (λ/β) G)⁻¹ 1, refused unless
  β > λ × largest eigenvalue of G; the inter-centrality of Theorem 3
  (Remark 4's form on directed networks) and the key player.
- **Not implemented.** Players with different α (Remark 1), key groups, the
  applications of Sec. 5 as separate models, the extensions of Sec. 6.
- **Reproduced.** Table 1 (the 11-node network of Fig. 2, a = 0.1 and 0.2):
  centralities 1.75/1.88/1.72 and 8.33/9.17/7.78, inter-centralities
  2.92/3.28/2.79 and 41.67/40.33/32.67, to all printed digits; the key player
  changes from a type-2 node to node 1 as the source says. The
  inter-centrality equals the loss of total centrality when the node is
  removed (computed by removal), and the best pair at a = 0.2 is two type-2
  players of different cliques, as the source's {2, 7}.
- **Misprint.** Footnote 20 gives 2/(3 + √41) ≈ 0.213 as the largest
  admissible decay for the network of Fig. 2. The largest eigenvalue of that
  network is the largest root of μ³ − 3μ² − 8μ + 8 = 0, 4.404, so the bound
  is 0.2271. The printed value is the root of μ² − 3μ − 8 = 0, the same
  equation without its constant term. A test computes both and checks that
  the equilibrium exists at a = 0.22 (above the printed bound) and at
  0.999 / 4.404, and is refused at 1 / 4.404 and above.
- **Registry.** The row says "Time: Discrete". The model is a static
  equilibrium, not a process. One step of the run adds the walks of one more
  length to the centrality (Definition 1's series), so the series converge
  to the equilibrium, which is computed exactly by a linear solve whatever
  the step limit; this reading of "time" is the implementers'.
- **Defaults.** λ = 0.1 is the decay of Table 1's first row (with β = 1);
  α = 1, β = 1, γ = 0 are chosen (the source gives no numbers for them).
- **Limits.** The inter-centrality needs the whole inverse matrix and is
  computed up to 3,000 nodes; above that it and the key player are reported
  as not available, the efforts still are.
- The pre-run check of the service did not ask engines for conditions that
  depend on the network; `explain_games2.blocking` (one line in
  `api/checks.py`, like the two existing hooks) reports the eigenvalue
  condition there.

### 16.A.3 PM-234 Non-Bayesian social learning: working-paper version with three authors; signal family; slow convergence

Source read: Jadbabaie, Sandroni and Tahbaz-Salehi, "Non-Bayesian Social
Learning", PIER Working Paper 10-005, "second version", February 2010; the
registry cites the article in Games and Economic Behavior 76, 210–225
(2012), which has a fourth author (Molavi) and was revised after this
version. The article itself was not seen, so differences (in the conditions
of the theorem, in the examples or their numbering) are not known here. The
working paper has the same title and the same update rule and is the
submitted version listed for the DOI; it was taken to be the same paper.
If the owner reads "authors' preprint of the same paper" more strictly,
this model should be blocked instead. Read in full: Secs. 1–5 and Appendix
A; of Appendix B (proofs) only the statements of the lemmas.

- **Implemented.** The update of Eq. 3 on any network, with the signal
  family of Example 2: two signals per agent, independent across agents, each
  agent distinguishing one marked state from all others.
- **Extension by the implementers.** Example 2 has as many agents as false
  states, agent i marking state θ_i. For any number of agents, agent i marks
  state 1 + (i mod (K − 1)). Signal probabilities may be given per node,
  which covers Example 1.
- **Not implemented.** Signals correlated between agents (Example 4), more
  than two signals, general likelihood tables, the variant of footnote 5.
- **Link direction.** The source draws an arrow from the agent listened to
  towards the listener; here a link from i to j means that i listens to j,
  as in the other learning models of the catalogue.
- **Weights.** The source's a_ij are general; here a_ii is a parameter (one
  number or one per node) and the rest is shared in proportion to link
  weights. An agent that listens to nobody has a_ii = 1.
- **Example 1.** Its informed agent has a perfectly revealing signal, which
  contradicts nothing in the example but cannot be entered (every signal
  must have positive probability in every state, the source's general
  assumption); the test uses 0.05/0.95.
- **Reproduced.** Theorem 3 on Example 2 (everybody learns although nobody
  could alone), Example 1 (no learning with one-sided listening), the two
  special cases of Sec. 3.3. The theorem is a limit: over ten runs of
  Example 2, 1 − lowest belief in the truth was between 3e-4 and 7e-3 after
  3,000 periods and between 1e-12 and 8e-6 after 30,000. The test asserts
  that it falls at every checkpoint and is below 1e-4 at 30,000 periods.
- **Slow with the defaults.** On 60 nodes with the default signals (0.5
  against 0.25) the mean belief in the truth was about 0.85–0.9 after 4,000
  periods, and about 0.25 after 2,000 when a single node starts with an open
  mind. The default step limit is 3,000 periods and the explain text says
  that learning with the default signals takes thousands of periods.
- **Defaults.** 8 states with the truth numbered 0 follow Example 2 (seven
  false states); signal probabilities 0.5 and 0.25 are chosen (the example
  gives no numbers), as are a_ii = 0.5 and the seeded start.
- **Registry.** No disagreement found. PM-046 (DeGroot) is blocked in the
  catalogue; this model with uninformative signals reduces to it (a test
  checks that), which does not unblock that row.

### 16.A.4 Shared code touched by the package

- `spec.py`: `MatrixGameRule` gained the procedure `attraction` and its
  fields; `start` now has an empty default because the new procedure has no
  start choice (a validator requires it for the two earlier procedures). Two
  new rule kinds, `complements-game` and `social-learning`.
- `engines/e1_games.py`: the attraction procedure. The random streams of
  PM-114 and PM-303 are unchanged (their verification tests pass unchanged).
- `explain_learning.py`: returns nothing for the attraction procedure, whose
  text is in `explain_games2.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`, `api/checks.py`.
- The web interface needs no change to run the models. PM-301 and PM-304
  take no initial condition (their catalogue entries list no start modes).
  PM-304 has no node states, so the network view shows no colours during a
  run; efforts and centralities are per-node outputs of the result.

## 17. Found while extending the catalogue (batch 14)

Entries are grouped by package, in the order the packages were merged.

## 17.B economy package

Three rows: PM-140 (production-network shock model, engine E3), PM-142
(firm-level supply-chain model, E12) and PM-222 (Brock–Hommes adaptive
beliefs, E4). PM-140 was implemented from the authors' working paper of the
paper the registry cites. PM-142 and PM-222 are blocked, and nothing was
built for either.

### 17.B.1 PM-140 Production-network shock model: working paper read; own use and the direction of links; what was not checked

Source read: Acemoglu, Carvalho, Ozdaglar and Tahbaz-Salehi, "The Network
Origins of Aggregate Fluctuations", working paper dated October 2011
(Universitat Pompeu Fabra Economics Working Paper 1291, 36 pages), read in
full (Secs. 1–5, Appendices A–C; Appendix D, the higher-order bounds, was
skimmed). The registry cites the article in Econometrica 80, 1977–2016
(2012), which was not fetched. The copy listed in `source_access.json` (MIT
DSpace) answered a plain request with a "human verification" page, and
nothing was done to get past it; the same working paper was then fetched
plainly from three other places (UPF 1291, Barcelona GSE Working Paper 587,
MIT Department of Economics Working Paper 11-23), all dated October 2011
with the same text. Differences between this version and the printed article
are not known here.

- **Implemented.** The static economy of Sec. 2 on a given network: the
  influence vector v′ = (α/n) 1′[I − (1 − α)W]⁻¹ (Eq. 4), aggregate output
  y = v′ε for one draw of independent sector shocks (Eq. 3), aggregate
  volatility σ‖v‖₂ (Sec. 3.1), and the structural quantities of Sec. 3:
  degrees, second-order degrees (Eq. 11), the coefficient of variation
  (Definition 1) and the second-order interconnectivity coefficient (Eq. 9).
  A new rule kind `production-network` with its own small engine
  (`engines/e3_production.py`): the existing `linear` rule can iterate the
  influence vector but has no shocks, no column-normalised operator and none
  of the structural quantities.
- **Direction of links.** A link from i to j says that sector i supplies
  sector j, as the source draws its networks and as its "outdegree" d_i
  implies. In the working paper the sentence that defines the edges (Sec. 2)
  names the two vertices in an order that contradicts its own w_ij; the
  definitions of w_ij and d_i are unambiguous and were followed. The check
  against a directly constructed equilibrium (below) would fail under the
  opposite reading.
- **Own use is a parameter.** The source's W has a diagonal (a sector may use
  its own product), and its Examples 1 and 2 need it: the centre of the star
  of Fig. 2 has no supplier but itself. A network here cannot hold a link
  from a node to itself, so the own share w_ii is the parameter `own_share`
  (default 0, chosen), and a sector that no other sector supplies uses its
  own product only. The latter is what Assumption 1 (the shares of every
  sector add up to one) leaves for such a sector; it is the implementers'
  completion, not a sentence of the source. Input-output tables with large
  diagonals need `own_share` given per node.
- **Normalisation.** The weights of the links into a sector are divided by
  their sum, as the source does with its data in Sec. 4, so only shares
  matter (a test rescales every sector's purchases and gets the same result).
- **Shock distribution.** The registry lists "sector shock distribution" as a
  key parameter. The source fixes only mean 0 and a bounded variance
  (Assumption 2). The choice `normal` (default; Theorem 1 (a)), `uniform`,
  `laplace` is the implementers'.
- **Defaults.** α = 0.45 is 1 − 0.55, the average intermediate input share of
  Sec. 4; σ = 0.058 is the average standard deviation of sectoral total
  factor productivity of Sec. 4. Both are the source's numbers for the U.S.
  economy; the source never states "α = 0.45" in those words.
- **Verified.** (1) A competitive equilibrium built directly from unit costs,
  cost shares and market clearing on small economies with own use: every
  production function holds, markets clear, log real value added moves by
  exactly v′ε, and the sales shares equal v (Eqs. 2, 3, 5). (2) The closed
  forms of Example 1 (star) and Example 2 (the two economies of Fig. 4, their
  influence vectors as printed, τ₂ = (d − 1)(d − 2)d̃² against 0). (3)
  Balanced economies (ring, complete, regular): v = 1/n, and the source's
  0.058/√2295 ≃ 0.001. (4) The steps of a run against matrix powers
  (Eq. 15). (5) The lower bound of Eq. 16 and the identity behind Eq. 8.
  (6) Over 4000 draws: the variance of y, normality with normal shocks
  (Theorem 1 (a)), non-normal output on the star with uniform shocks
  (Theorem 1 (c)) and normal output on a ring with the same shocks
  (Theorem 1 (b)).
- **Not checked.** No data are included, so the statements of Sec. 4 about
  the U.S. input-output tables were not reproduced: the tail exponents of
  Table 1 (β̂ = 1.38, ζ̂ = 1.18) and that ‖v‖₂ of the U.S. table is about
  twice 1/√n. The asymptotic rates of Theorems 2–4 and the corollaries
  concern sequences of economies and are not asserted as such; the exact
  inequalities in their proofs are.
- **Misprint (working paper).** Definition 1 prints the coefficient of
  variation with (d_i − d̄) not squared inside the sum. The proof of
  Theorem 2 uses (n − 1)CV²/n² + 1/n = Σd_i²/n², which is the usual sample
  variance; that is implemented and tested.
- **Registry.** "Static" and "stochastic" agree with the source. "Causal
  measure: Granger (linear)" has no counterpart in a static model and was
  ignored. The step axis of a run is the order of interconnection of the
  series of Eq. 15, not time.

### 17.B.2 PM-142 Firm-level supply-chain model: published text not readable; the discussion paper leaves rules open and nothing in it can be checked; blocked

The registry cites Inoue and Todo, "Firm-level propagation of shocks through
supply-chain networks", Nature Sustainability 2, 841–847 (2019). The
publisher's page shows the abstract and the reference list only ("This is a
preview of subscription content").

Read instead, in full: the authors' discussion paper that `source_access.json`
lists as the open copy, "Firm-level simulation of supply chain disruption
triggered by actual and predicted earthquakes", in two versions: MPRA Paper
82920 (dated 22 November 2017, 26 pages) and RIETI Discussion Paper 18-E-013
(March 2018), which has the same text with corrections of wording and of the
indices of Eq. 11. The equations were also read from the page images of the
RIETI version. The paper has another title and predates the article by about
two years; how far its model and calibration (inventory 9 days, stop 6 days,
recovery ratio 0.025) agree with the article is not known here.

**What the discussion paper leaves open** (RIETI version).

1. Recovery. "A firm that is directly damaged stops for σ days and then
   recovers γ in ratio", δ_i(t) = (1 − ζγ)δ_i(t − 1), with ζ the ratio of
   "healthy" neighbours, "including already recovered firms". The rule never
   brings δ to zero, and the text gives no level at which a firm counts as
   recovered; ζ, and so the kink in its Fig. 7, depends on it. Whether
   "stops" means that production is zero for σ days or only that recovery
   waits is not said.
2. The starting inventories, the realised demand D* of the day before the
   disaster, and the order of the operations within a day (orders,
   production, rationing, inventory update) are not stated. Eq. 11 draws the
   inventory of day t + 1 down by the production of day t − 1, so the order
   changes the result.
3. Rationing. When even the smallest post-to-pre order ratio cannot be met,
   the firm "distributes its product to all of the clients and the final
   consumer equally": in equal amounts, or in proportion to the pre-disaster
   orders, is not said.
4. Slips of notation, each with an evident reading: Eqs. 5 and 7 write the
   inventory of firm i with the index j, Eq. 10 carries a stray index pair,
   and in the MPRA version Eq. 11 has the indices of holder and supplier
   exchanged.
5. The model needs a sector for every firm (suppliers of one sector
   substitute for each other) and a final demand C_i per firm, both taken
   from data.

**Nothing in it can be checked.** Every result (the fit to the industrial
production index after the 2011 earthquake, the factor 4.5 between the two
earthquakes, the histogram of single-firm losses) is computed on the
licensed Tokyo Shoko Research data, 887,715 firms and 3,223,137 links, with
transaction values estimated from the 2011 input-output table. The paper
reports no case on a network that can be rebuilt. The stricter line of D-050
asks that the central result be reproduced before a model with open rules is
kept; here it cannot even be tried, so no trial code was written and no
numbers were measured.

**Why blocked.** The cited article was not read; the earlier text is not
enough to fix the simulation; and no reading could be tested against
anything published. The paper points to the authors' simulator on GitHub; it
was not fetched, since code is not the source and the choice among readings
would then rest on it.

To unblock: the article's Methods section (from the owner), and a decision on
whether the authors' published simulator may settle the points above.

### 17.B.3 PM-222 Brock–Hommes adaptive beliefs: source not obtained; blocked

The registry cites Brock and Hommes, "Heterogeneous beliefs and routes to
chaos in a simple asset pricing model", Journal of Economic Dynamics and
Control 22, 1235–1274 (1998). `source_access.json` lists no open copy, and
OpenAlex, Unpaywall, Semantic Scholar and CORE list none either.

Tried, each with one or two plain requests on 13 December 2026:

- The DOI: it resolves to the publisher's site; the indexes above all list
  the article as closed, without a repository copy.
- The University of Amsterdam repository record of the article: metadata
  only, no file.
- The authors' working paper (University of Wisconsin SSRI Working Paper
  9621, 1996, "Hetergeneous [sic] Beliefs and Routes to Chaos in a Simple
  Asset Pricing Model"): RePEc lists no download; the department's archive
  address answered with an automated-access challenge (HTTP 202,
  `x-amzn-waf-action: challenge`). Nothing was done to get past it.
- A copy of the article on a university course page found by a web search
  (research.economics.unsw.edu.au): the host did not answer (HTTP 503 from
  the upstream, three attempts over the session).
- A second search hit with the article's title turned out to be lecture
  slides by a third person. They are a substitute; the file was deleted
  without being used.

No text of the paper was read, so nothing was implemented.

To unblock: the article or the SSRI working paper from the owner. The model
is a deterministic map with no network (the registry lists no substrate), so
it would join the existing maps of engine E4 (as PM-252 does).
## 17.F points package

Three rows: PM-264 (household epidemic with two levels of mixing, engine
E1), PM-096 (spatiotemporal Hawkes process, E5) and PM-103 (topic-aware
cascade, E2). All three were implemented; none is blocked. For each, the
text read is the paper the registry cites, in an author's own copy, because
the publisher's copy could not be fetched plainly.

### 17.F.1 PM-264 Household epidemic: published numbers reproduced, one printed value is not

Source read: Ball, Mollison, Scalia-Tomba, "Epidemics with two levels of
mixing", Ann. Appl. Probab. 7(1), 46–89 (1997), as the PDF on the second
author's university page (`www.macs.hw.ac.uk/~denis/epi/mixing.pdf`; the
journal's own typesetting, 44 pages). Project Euclid, the copy the
registry's access list names, answered a plain request with an
automated-access check, and the institutional repository copy at Rome asks
for a login. Read in full: Secs. 1–3.5, 5.1 and the start of 5.2; not read:
Secs. 3.6, 4 and the rest of 5.2.

- **Implemented.** The model of Sec. 3.1: an infective contacts each member
  of its own group at rate λ_L and each other individual at rate λ_G / N for
  an infectious period with a given distribution (exponential, constant, or
  gamma), then is removed. Groups of any sizes (a hypergraph that is a
  partition). Because Secs. 1.1 and 2.2 define local infection for any set
  of neighbours N(i), the neighbours of an ordinary undirected network can
  be used instead (the "great circle" model is a ring).
- **Not implemented.** A latent period, several types of individual,
  vaccination strategies, and the estimation of Sec. 5.1 from data.
- **Reproduced: caption of Fig. 2.** The critical global rates 0.6336,
  0.5321, 0.3296, 0.2429 for λ_L = 0.125, 0.1875, 0.5, 1.25 (households of
  5, exponential period with mean 1): computed 0.633600, 0.532109, 0.329617,
  0.242880. The sixteen distributions of the figure have the shapes the text
  describes (unimodal below the local threshold, bimodal just above the
  critical global rate when above it); the bar heights are not printed and
  were only compared by eye with the figure.
- **Reading of Fig. 2.** The figure labels its rates λ_L. Sec. 3.3.2 rescales
  the within-group rate to λ_L / (n − 1) "for the purpose of illustration"
  in Fig. 1; Fig. 2 states R_L = (n − 1) λ_L, the unscaled per-pair rate of
  Sec. 3.1, and the caption's numbers are reproduced with that reading only.
- **Reproduced: Sec. 5.1 (Tecumseh).** From the printed estimates (λ̂_L,
  π̂) and Table 1, constant period: p_L 0.15922 (printed 0.1592), z 0.17746
  (0.1775), λ_G 0.19505 (0.1950), R_G 0.79969 (0.7995), μ 1.41448 (1.4145),
  R_* 1.13115 (1.1309). Gamma period: p_L 0.16052 (0.1605), z 0.17750
  (0.1775), λ_G 0.19547 (0.1955), μ 1.41025 (1.4102), R_* 1.13020 (1.1303).
  The differences in the last digit come from the four-digit inputs; the
  test allows 5e-4.
- **Not reproduced: R̂_G = 0.8006 (gamma case).** The source's own λ̂_G =
  0.1955 and E[T_I] = 4.1 give 0.8016, and its μ̂ = 1.4102 and R̂_* = 1.1303
  give 0.8015; computed here 0.80142. The printed 0.8006 looks like a
  misprint for 0.8016. It is not asserted.
- **Simulation against the limit results.** Default values (λ_L = λ_G = 0.5,
  households of 5; R_* = 1.517), 300 runs on 2,000 households from one case:
  35.3% became global epidemics (Eq. 3.15: 32.9%), mean attack fraction
  0.5083 (Eq. 3.24: 0.5081). Great circle on a ring of 4,000 (p_L = 0.5,
  N p_G = 0.8, R_* = 2.4): 71.3% large outbreaks of mean size 0.733
  (Sec. 2.3: 0.733 for both).
- **Numerical limit.** The triangular systems of Sec. 3.2 lose accuracy for
  large groups (the source says "perhaps n = 50 or 100"); R_*, z and the
  outbreak probability are reported for households of at most 30 and left
  empty beyond.
- **Registry.** Engine E1 and continuous time agree with the source. The
  row claims static, multilayer and higher-order substrates; the source has
  no multilayer form and none is implemented. The registry's "household
  sizes" parameter is the network here, not a model parameter.

### 17.F.2 PM-096 Spatiotemporal Hawkes: a review; only what it writes out is implemented

Source read: Reinhart, "A review of self-exciting spatio-temporal point
processes and their applications", Statist. Sci. 33(3), 299–318 (2018), as
the author's arXiv version arXiv:1708.02647v2 (20 February 2018, 30 pages).
Differences from the journal text are not known here. Read in full: Secs. 1,
2, 3.3, 4.1, 4.2 and the start of 3.1; not read: Secs. 3.2, 3.4–3.6, 4.3,
4.4, 5.

- **The row's source is a review** (the registry says so: "Review source").
  It states the model class in full (conditional intensity, Eq. 2; cluster
  representation; two simulation algorithms) and writes out one triggering
  function completely: the Gaussian in space and exponential in time of
  Sec. 4.2 (from Mohler 2014). That is what is implemented, for one type of
  event. The earthquake kernels of Sec. 4.1 are only cited in their spatial
  form and are not implemented; nor are marks, backgrounds that vary in
  space or time, and estimation.
- **Background.** The review's μ(s) is general and taken from data in its
  examples; the model here has a constant rate inside a rectangle.
- **The two algorithms of Sec. 3.3 differ at the edge of the region.**
  Algorithm 4 (thinning) discards an offspring that falls outside X (step
  9), so that event does not exist and has no offspring; Algorithm 5
  (clusters) generates every offspring wherever it falls. They simulate the
  same process only when X is the whole plane. The engine follows Algorithm
  5 on the whole plane and counts the events inside the rectangle
  separately, which is the remedy the review gives for the spatial edge
  effect. The process starts empty at time 0; the offspring of events before
  time 0, which the review also mentions, are absent.
- **Reproduced.** Fig. 2's "average total cluster size of 4" with m = 0.75
  (Sec. 2.1: 1 / (1 − m)): the clusters of 1,000+ background events had mean
  size within four standard errors of 4. The simulated times pass the
  time-rescaling test against the intensity of Eq. (2) integrated over
  space, and fail it with a wrong m. An independent simulation by thinning
  (Algorithm 4 without step 9, written in the test) agrees in the numbers of
  events, of events inside the region and of close pairs.
- **Not reproducible.** The review prints no parameter values and its
  figures give none, so nothing else can be compared.
- **Defaults.** m = 0.75 from Fig. 2; the background rate 50, ω = 1,
  σ = 0.02 and the unit square are chosen and marked so.
- **Misprint.** Below Eq. (2) the event times are listed as
  "{t_1, t_2, ..., s_n}"; t_n is meant.
- **Registry.** Engine E5, event-driven, no substrate: as implemented. The
  row's "causal measure" (point-process Granger) concerns estimation and is
  not implemented.

### 17.F.3 PM-103 Topic-aware cascade: the rule is stated in full; the paper's results need its data

Source read: Barbieri, Bonchi, Manco, "Topic-aware social influence
propagation models", Knowl. Inf. Syst. 37(3), 555–584 (2013), as the
authors' accepted manuscript on the third author's page (34 pages, dated
"Accepted: Mar 29, 2013"). The open copy named in the registry's access list
(Zenodo record 3412245) has been withdrawn (HTTP 410) and the publisher's
PDF is not open. The 2012 conference paper of the same title is a different
paper and was not used. Read in full: Secs. 1, 2, 3 (opening), 3.2, 3.3, 4
(opening), 4.3, 5.2, 5.3, 5.6; not read: Secs. 3.1, 4.1, 4.2 (parameter
learning), 5.1, 5.4, 5.5.

- **Implemented.** The Topic-aware Independent Cascade model (Eq. 1) and,
  as the variant `linear-threshold`, the Topic-aware Linear Threshold model
  (Eq. 2). The source's Observation 1 says each is the topic-blind model
  with the link values Σ_z γ_z p^z, so the existing `activation` rule and
  engine are reused: the rule gained two optional fields and the engine
  runs on the graph that carries the mixed values.
- **Not implemented: AIR** (Sec. 4), the paper's main proposal. Its
  selection scaling factors f_v(i, u, t) and f(i, u, t) are left open ("e.g.
  by ensuring that f_v ∝ ..."; Sec. 5.2 then uses constants "∝", without the
  constant), and its parameters exist only as fitted values. The registry
  row describes the topic-wise edge probabilities, which is the TIC model.
- **Results not checked.** All results of the paper (log-likelihoods, AUC
  values of Table 3, spreads of Fig. 10) are measured on the Flixster and
  Digg propagation logs with learned parameters, none of which is printed.
  No number of the source could be recomputed. The verification is by exact
  small cases: enumeration of all live-link patterns, single-topic items,
  identity of the runs with PM-015 for the mixed probabilities, and the
  exact activation probabilities of a small threshold example.
- **Defaults.** The source prints no topic distribution and no topic-wise
  probability. Three topics follow Sec. 5.6 ("relevance over 3 topics",
  said of the AIR experiment); the shares (0.5, 0.3, 0.2) and strengths
  (0.2, 0.1, 0.05) are chosen and marked so.
- **Substrates.** The source's values are per link and per topic. A network
  with one layer per topic carries them (link weights of layer z are
  p^z). On an ordinary network all topics share the links and differ by one
  strength each, a special case. The web service can build layered networks
  only with the two-layer generator, without link weights, and cannot
  upload one; general per-link values need the Python interface.
- **Linear-threshold variant.** The source requires the weights into every
  node to sum to at most 1 for every topic. That is checked; an ordinary
  network without link weights rarely satisfies it.
- **Registry.** Engine E2, discrete time, binary state: as implemented. The
  row's "causal measure" (transfer entropy) is not part of the source.

### 17.F.4 Shared code touched by the package

- `spec.py`: `ActivationRule` gained the optional fields `topic_mix` and
  `topic_strength` (both or neither; not with `edge-weight-cutoff`). Two new
  rule kinds, `two-level-mixing` and `spatial-hawkes`.
- `engines/e2_monotone.py`: when a rule has topic fields, `compile` first
  replaces the graph by the one carrying the mixed link values
  (`engines/e2_topics.py`) and reads probabilities or weights from it. Rules
  without topic fields take the same path as before (the verification tests
  of PM-015 and PM-019 pass unchanged).
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`, `api/checks.py`.
- The web interface needs no change to run the models. PM-096 has no
  network and no node states: a run shows its series only, and the places of
  the events (in the result's event list) are not drawn.
## 17.C queues package

Models: PM-155 Packet routing with queues (engine E9, blocked), PM-223
Zero-intelligence order book (engine E9, implemented), PM-208 El Farol bar
problem (engine E12, blocked). Each entry is also in the notes of the model's
spec or in its blocking reason. The downloaded papers and the trial scripts
with their outputs are kept outside the repository.

### 17.C.1 PM-155 Packet routing with queues: blocked, the source could not be read

Source: Ohira and Sawatari, "Phase transition in a computer network traffic
model", Physical Review E 58, 193 (1998), doi 10.1103/PhysRevE.58.193 (the
title and authors are from Crossref).

- **Publisher.** `journals.aps.org/pre/abstract/...` and
  `link.aps.org/pdf/...` answered HTTP 403 to plain requests.
- **Open copies.** OpenAlex, Unpaywall and Semantic Scholar list none
  (`source_access.json` says the same). arXiv has no version: searches by
  title and by both authors return only other papers.
- **CiteSeerX.** OpenAlex lists a second location, CiteSeerX
  10.1.1.37.5752. Its download addresses now redirect to an Internet
  Archive snapshot (web.archive.org), and the session's network refused
  that host. Not tried another way.
- **Authors' pages.** The first author's former pages at Sony Computer
  Science Laboratories redirect to the laboratory's news page; a guessed
  address at his present university answered 403. No report series copy was found.
- **Other texts.** Later papers and reviews describe the model (a square
  lattice of routers with hosts on the boundary, packets created at a rate
  λ, a deterministic or randomised choice of the next router). Those are
  different papers and were not used.
- **Existing model.** PM-156 (congestion-aware routing, Echenique et al.)
  is a different model with its own source; nothing of it was changed.
- **Question for the owner.** Supply the paper, permit reading the Internet
  Archive snapshot of the CiteSeerX copy, or leave PM-155 blocked.

### 17.C.2 PM-223 Zero-intelligence order book: implemented; Eq. (1) of the source is not reproduced, all defaults are chosen

Source read: Farmer, Patelli, Zovko, "The Predictive Power of Zero
Intelligence in Financial Markets". The registry cites the SSRN working
paper (doi 10.2139/ssrn.483603; `source_access.json` lists it as not found
in OpenAlex). Read: the authors' arXiv version cond-mat/0309233v2 (dated
9 February 2004, same title and authors), in its TeX source, all of it
(main text, references, Supplementary Material, table, captions). The SSRN
file itself and the later PNAS article were not compared.

- **What the paper is.** A test, on London Stock Exchange data, of the
  model of Daniels et al. (2003) and Smith et al. (2003). It restates the
  model in its Sec. I.B and quotes two predictions (Eqs. 1 and 2). It runs
  no simulation of its own and gives no parameter values for the model.
  The implementation follows the restatement only; the two earlier papers
  were not read.
- **Rule as stated.** Orders of one size σ; market orders at μ shares per
  time; limit orders at α shares per price per time, buy orders on
  −∞ < p < a(t), sell orders on b(t) < p < ∞; every stored order cancelled
  at the rate δ; ticks dp; Poisson processes; equal rates for buying and
  selling.
- **Reading of μ.** The text says market orders "arrive at a rate μ" with
  "equal rates for buying and selling", and the Supplementary Material
  measures μ from the market orders "for both buy and sell orders": μ is
  taken as the rate of both sides together, half each. α is stated for
  each side.
- **Chosen, the source being silent.** (1) The infinite price axis is cut
  to a window of `levels` price levels that follows the prices; a level
  that enters receives a Poisson number of orders with mean α dp/(σδ),
  the exact stationary law of a level no market order has reached. Mean
  spreads did not depend on the window from about 15 spreads upwards
  (ε = 0.05: 0.318, 0.318, 0.319, 0.318, 0.320 p_c for windows of 4, 10,
  20, 40, 160 p_c; ε = 1: 1.326, 1.331, 1.344 for 20, 40, 160 p_c); the
  engine refuses a window below 20 times the spread of Eq. (1). (2) The
  start: that same law on every level, one empty level in the middle.
  (3) All six defaults (μ = α = σ = 1, δ = 0.05, dp = 0.01, 4000 levels);
  δ puts ε = σδ/μ inside the range the Supplementary Material describes
  for its stocks (σ/μ under a minute, 1/δ minutes to hours).
- **Eq. (1) is not reproduced.** The source gives the mean spread as
  (μ/α) f(σδ/μ), f(ε) ≈ 0.28 + 1.86 ε^(3/4), "predicted based on a mean
  field theory analysis". Engine, 8 runs each, dp/p_c = 0.001, second half
  of runs of 300/ε time units: ε = 0.002, 0.01, 0.04, 0.1, 0.3 give
  0.225, 0.248, 0.295, 0.376, 0.610 p_c (standard errors 0.0005 to 0.005)
  against 0.298, 0.339, 0.446, 0.611, 1.034: 76, 73, 66, 62 and 59 per
  cent. With dp/p_c = 0.01 the spreads are 1 to 3.5 per cent larger. Reading
  μ as the rate of each side (trial code, same rule otherwise) gives
  0.438, 0.463, 0.526, 0.623, 0.879, which crosses Eq. (1) near ε = 0.1
  and follows it nowhere else. So neither reading reproduces Eq. (1), the
  reading of μ was not chosen by fit, and no test asserts Eq. (1). The
  function is available as `order_book_spread_approximation` and is
  labelled as the source's approximation wherever it is shown.
- **Eq. (2) is not checked.** The price diffusion rate
  k μ^(5/2) δ^(1/2) σ^(−1/2) α^(−2) has an unstated constant k and, for the
  model, an unstated measuring interval ("short term"). One candidate, the
  sum of squared mid-price changes per unit of time, was measured in the
  trial: in units of μ²δ/α² it is 4.46, 2.03, 1.19, 0.79, 0.58, 0.54, 0.68
  at ε = 0.002, 0.005, 0.01, 0.02, 0.04, 0.1, 0.2, which follows ε^(−1/2)
  only between about 0.01 and 0.04. The engine reports no diffusion rate.
- **What is verified.** An exact calculation: on four fixed levels the
  book is a finite Markov chain, whose stationary distribution (10 633
  states, balance equations written out from the rule in the test) agrees
  with the engine's kernel in mean spread, mean number of orders and the
  joint distribution of best bid and ask. The exact Poisson law of far
  levels. The source's statement that only ε and dp/p_c matter (two
  parameter sets, identical event sequences). Its statements that the
  spread in units of p_c increases with ε and that successive price
  changes are anti-correlated (lag-one correlation −0.09 to −0.20 here).
- **Registry.** The row lists no substrate, which agrees with the source:
  one market, no network. Key parameters agree.
- **Question for the owner.** Keep PM-223 as built (rule from the cited
  paper's restatement, Eq. (1) not reproduced, defaults chosen), or block
  it until the papers that define and simulate the model (Daniels et al.
  2003; Smith et al. 2003) are approved as sources.

### 17.C.3 PM-208 El Farol bar problem: blocked, the source leaves the predictors open and the literal reading does not give its result

Source read: Arthur, "Inductive Reasoning and Bounded Rationality", American
Economic Review 84(2), Papers and Proceedings, 406-411 (May 1994). Read in
full (all six pages and Fig. 1) as the scan of the journal pages on the
author's own site at the Santa Fe Institute; the scan has no text layer and
was read as page images. The registry gives no DOI.

- **What it states.** 100 agents; the bar is enjoyable if fewer than 60
  attend; an agent goes if it expects fewer than 60 and stays home if it
  expects more than 60; each agent holds k predictors ("6 or 12 or 23,
  say") drawn from an "alphabet soup" of "several dozen focal predictors
  replicated many times" and acts on the currently most accurate one; the
  dynamics are deterministic given the start.
- **What it leaves open.** (1) The predictors: six are named (same as last
  week; mirror image around 50 of last week; rounded average of the last
  four weeks; trend in the last 8 weeks bounded by 0 and 100; same as 2
  weeks ago; same as 5 weeks ago), followed by "etc."; the several dozen
  used are not listed. (2) How accuracy is measured (over which weeks, by
  which error). (3) Ties between equally accurate predictors. (4) What an
  agent does when the forecast is exactly 60. (5) The attendance history
  before the first week. (6) How the trend is computed.
- **Worked example.** For the history ..., 76, 40, 56, 22, 35 the paper
  prints 35 (same as last week), 65 (mirror), 22 and 76 (2 and 5 weeks
  ago), which fit. It prints 49 for "a (rounded) average of the last four
  weeks", but 40, 56, 22, 35 average to 38; 49 is the rounded average of
  the four weeks before the last one (76, 40, 56, 22). It prints 29 for
  the trend; a least-squares line through the last 8 weeks gives 27, and
  last + (last − value 7 weeks earlier)/8 gives 29.
- **Trial, most literal reading.** Only the six named predictors; each
  agent receives k of them drawn at random with repetition; accuracy is
  the sum of absolute forecast errors so far; the first of equally
  accurate predictors is used; go if the forecast is below 60; average
  over the last four weeks as defined, trend as the formula that gives 29;
  eight random weeks as the start; 2000 weeks, 10 runs. Mean attendance
  after week 100: 55.2 (k = 6), 56.0 (k = 12), 51.3 (k = 23), where the
  paper says it "converges always to 60". Standard deviation of attendance
  in time: 31, 44, 49, where Fig. 1 stays within about 15 of 60 after the
  first weeks. Share of active forecasts above 60: 0.42, 0.44, 0.49 (the
  paper: 0.40). In the last 50 weeks attendance took 5 to 24 (k = 6), 3 to
  17 (k = 12) and 2 to 7 (k = 23) distinct values, that is, it settled
  into cycles, which the paper says are "quickly arbitraged away". With
  accuracy measured on the last week only: means 56.9, 52.4, 50.4 and
  cycles of 2 to 4 values.
- **Decision.** The central result needs the larger, unlisted set of
  predictors; choosing one until attendance averages 60 would be guessing
  (D-050). Nothing is in the repository; the trial script and its output
  are kept outside it.
- **Existing model.** PM-116 (minority game) is the later game form of the
  problem, with its own source and fully stated strategies; unchanged.
- **Question for the owner.** Name a source that lists the predictors (the
  paper points to Arthur 1992, Santa Fe Institute paper 92-07-038, for "a
  lengthier version"), or leave PM-208 blocked.

### 17.C.4 Engine and interface notes for this package

- New rule kind `order-book` (`OrderBookRule`) and engine
  `engines/e9_orderbook.py`, registered in `RULE_ENGINES` under
  ("E9", "order-book"). No existing E9 rule covers it: the queueing
  networks, the transport rules and the two routing models all move items
  between nodes of a network, while this model has one market and a
  moving pair of best prices that sets where orders may arrive.
- One step is 1000 events, and one call of the kernel moves the price
  window at most 8 times, so the work of a step is bounded and no array
  grows during a run. The model needs a time limit (`needs_max_time`),
  which the explain text says.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`; `spec.py` gains the rule class and its entry in
  the rule union.
- The web interface needs no change to run the model. It takes no network
  and no initial condition. The book at the end of a run (shares at each
  price) is an output of the result and has no dedicated chart.
## 17.A consensus package

Three rows, all on engine E3: PM-235 (randomized gossip averaging), PM-290
(distributed subgradient consensus) and PM-268 (expressed and private
opinions). All three were implemented; none is blocked. PM-235 was read as
the published article (first author's university page), PM-290 as the
authors' manuscript of the same paper, PM-268 as the authors' arXiv version
of the same paper. The publishers' pages were not used.

### 17.A.1 PM-235 Randomized gossip averaging: the source has no simulation; theorems checked instead

Source read: Boyd, Ghosh, Prabhakar, Shah, "Randomized Gossip Algorithms",
IEEE Trans. Inf. Theory 52(6), 2508–2530 (2006), the published article in
the copy at https://web.stanford.edu/~boyd/papers/pdf/gossip.pdf (23
pages). Read as page images: pp. 2508–2515 (Secs. I to III: the time model,
the algorithm, Theorem 3 and its proof) and pp. 2527–2528 (Sec. VI: the
natural averaging algorithm, the maximum-degree chain, footnote 8 on
Metropolis weights). The sections on the optimisation of the contact
matrix, on the geometric random graph and on the proofs of mixing-time
relations were only skimmed and are not implemented.

- **Rule.** A node chosen uniformly at random (its clock ticks) contacts
  neighbour j with probability P_ij; both take the mean of their two values.
  Three contact matrices of the source can be chosen: natural (a neighbour
  in proportion to link weight, Sec. VI-A; the default), maximum degree
  (each neighbour with probability 1/d_max, otherwise no contact, Sec. VI-B)
  and Metropolis (min(1/d_i, 1/d_j), footnote 8). The optimised matrix of
  Sec. IV (a semidefinite program) is not offered.
- **No simulation in the source.** The article proves bounds and prints no
  run. Checked: the mean matrix W of Eqs. 7/25 against a brute-force
  average over all pairs; E x(k) = W^k x(0) (4,000 runs, within 5 standard
  errors); the second moment on a complete graph, where the bound of Eq. 30
  is an equality (6,000 runs, within 4 standard errors); the two bounds of
  Theorem 3 on the ε-averaging time; and the distribution of the deviation
  against a separately written implementation (Kolmogorov–Smirnov).
- **Registry.** The mechanism "a random pair of neighbours" agrees with the
  source once the pair is read as "a random node and a neighbour chosen with
  the contact probabilities". The row claims a temporal substrate as well;
  the source treats a fixed graph and only the static substrate is
  implemented. The source-access list had no open copy for this row; the
  first author's page has the article.
- **End of a run.** The source has no stopping rule. A run ends
  ("absorbed") when the largest minus the smallest value is at most 1e-12
  times the largest starting magnitude (our choice), or at the step limit
  (100,000 steps of n ticks each).
- **Second eigenvalue.** Computed densely; above 1,000 nodes the output is
  NaN and the explain text says so.

### 17.A.2 PM-290 Distributed subgradient consensus: no example in the source; costs, step and weights chosen here; bounds hold but are loose by orders of magnitude

Source read: Nedić and Ozdaglar, "Distributed Subgradient Methods for
Multi-Agent Optimization", IEEE Trans. Autom. Control 54(1), 48–61 (2009),
as the authors' manuscript of the same title dated October 29, 2007 (28
pages), https://asu.mit.edu/files/2015/05/distributed-journal-final.pdf.
Read: Secs. 1, 2, 3.2, 4 and 5 and the statements of Lemmas 1 to 5; the
proofs of Sec. 3.1 were not read closely. The published article was not
compared with the manuscript; equation and section numbers are the
manuscript's.

- **What the source leaves open.** It has no numerical example, names no
  cost functions and gives no step size. Chosen here and marked as chosen:
  scalar estimates; cost of node i f_i(x) = |x − c_i| with the target c_i
  taken from the starting values (so the best common decision is a median of
  the targets, known exactly); subgradient sign(x − c_i), 0 at the target;
  all estimates start at 0; step α = 0.01. The update itself (Eq. 3) and
  the weights are the source's. Because the source prints no result, the
  stricter rule on models whose simulation rules are open (a literal
  reading that fails to reproduce the central result) has nothing to
  compare against; the central results here are the bounds of Proposition
  3, which hold in every run tried.
- **Weights.** a_ij = min(1/(n_i+1), 1/(n_j+1)) for linked nodes, the rest
  on the diagonal: the equal-neighbour weights of Sec. 2.1 made symmetric as
  Assumption 6 describes, so the matrix is doubly stochastic as the bounds
  need. Link weights of the network are ignored.
- **Fixed network only.** The source's model lets the links change in time
  (connectivity over intervals of length B). Only a fixed network (B = 1) is
  implemented; the registry row's temporal substrate is not.
- **Bounds.** Proposition 3 holds and is far from tight. Ring of 4 nodes,
  α = 0.05: the bound on the distance of an estimate from the mean estimate
  is 2αLC₁ = 930.5, the largest distance seen was 0.103; the bound on the
  cost at the time-averaged mean estimate after 55 rounds is 7,444, the
  measured gap was 0 to rounding. The constant C₁ grows like η^(−(m−1)B)
  (about 4e74 for 60 nodes with η = 0.25) and overflows for networks of a
  few hundred nodes; it is then reported as infinite.
- **Runs can end by themselves.** With these costs the estimates sometimes
  reach an exact fixed point x = Ax − αd (as many nodes stepping up as
  down); the run then ends ("absorbed"). Otherwise it runs to the step limit
  (default 1,000 rounds). The explain text says both.
- **Default step.** Measured with α = 0.01: the mean estimate was within
  0.01 of a minimiser after 150 to 300 rounds; single estimates stayed
  within 0.15 of it on a 3-regular network of 60 nodes and a scale-free one
  of 1,000, and up to 0.4 on a ring of 100.
- **Registry.** No disagreement on the mechanism. The triage list
  (`triage.py`) files this row under "a gradient step on the linear engine";
  it is implemented as its own rule kind on E3 and the triage note was left
  as it is. The source-access list had no open copy for this row; the
  manuscript is on the second author's site.

### 17.A.3 PM-268 Expressed-private opinion: "group average" is the neighbours' average by default; Sec. 3.5 numbers come from an unstated draw; Fig. 7 values reproduced with w₁₁ = 0.3

Source read: Ye, Qin, Govaert, Anderson, Cao, "An influence network model to
study discrepancies in expressed and private opinions", Automatica 107,
371–381 (2019), as the authors' arXiv version 1806.11236v3 (22 February
2019, same DOI), from its TeX source and PDF. Read in full: abstract and
Secs. 2 to 5. Not read: the introduction and the proofs in the appendix.
Section, equation and corollary numbers are those of the arXiv PDF.

- **Registry against source.** The row says the voiced opinion is pulled
  "toward the group average". In the source the default is the local public
  opinion, the average of the expressed opinions of the node's own
  neighbours and itself (Eq. 2); the global average over everybody is the
  special case of Remark 1. The paper wins: the default is local, with
  local-weighted (m_ij = w_ij) and global as choices.
- **Self-weights.** The network class drops self-loops, and the source needs
  w_ii > 0 for some nodes. The self-weight is therefore a parameter (one
  number or one per node); the remaining weight is shared among the
  neighbours in proportion to link weight. Susceptibility and resilience
  take one number or one per node (a list in the request to the service or
  in the programming interface; the web form was not tried with lists).
- **Sec. 3.5 not reproducible as printed.** φ_max = 0.9437, φ_min = 0.1994
  and the spreads 0.1613 and 0.3455 come from one random draw of weights,
  parameters and starting opinions that the source does not give. Checked
  instead: the orderings of Theorem 2 (Eq. 9) and the bound of Corollary 2
  (Eq. 10) on 20 draws made the way Sec. 3.5 describes (18 nodes, 3-regular,
  Beta(2,2) and Beta(2,8)), and the arithmetic of the printed numbers
  (κ = 0.9881 and the bound 0.163 follow from the printed φ values and
  spread).
- **Fig. 7 reproduced.** The source does not state the self-weight w₁₁ of
  the test individual. All six values printed as data tips in Fig. 7a–c
  (0.9278 and 0.8456; 0.137 and 0.0154; 0.9278 and 0.1045) are met to the
  printed digits by Eqs. 13–14 with w₁₁ = 0.3 and n = 8, and by runs of the
  engine with those values. The value 0.3 is an inference from the figure,
  not a statement of the source.
- **Not implemented.** The threshold variant of Sec. 4.4 (Eq. 15), in which
  the expressed opinion is 0 or 1.
- **Misprints in this version.** After Eq. 2 and in Corollary 2 the public
  opinion is written with ŷ_i inside a sum over j (ŷ_j is meant); Sec. 3.5
  has "λ_1 = 1 ∀ i" for λ_i = 1.
- **Defaults.** Susceptibility 0.2 and resilience 0.5 are the means of the
  Beta(2,8) and Beta(2,2) draws of Sec. 3.5; self-weight 0.25 is the mean
  self-weight of that section's construction; all three are marked as
  chosen. Public opinion "local" is the source's (Sec. 2).
- **End of a run.** No stopping rule in the source; a run ends ("absorbed")
  when no opinion moves by more than 1e-13 in a round (our choice).
- **Cross-check.** With φ = 1 for everybody the model is Friedkin–Johnsen;
  with self-weight 0 the private opinions equal those of PM-047 on the
  linear engine to 1e-13 (a test checks that).

### 17.A.4 Shared code touched by the package

- `spec.py`: three new rule kinds, `gossip-averaging`,
  `consensus-subgradient` and `expressed-private-opinion`, appended and
  added to the rule union. The existing linear rule cannot express a random
  pairwise average, a subgradient step with per-node costs, or an iteration
  over two opinions per node; the pair choice of the bounded-confidence
  engine is a uniform link, not a node clock with contact probabilities.
- New modules `engines/e3_consensus.py`, `analytic_consensus.py`,
  `models/catalogue_consensus.py`, `explain_consensus.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`, `api/checks.py`.
- The web interface needs no change to run the models. They have no node
  states, so the network view shows no colours during a run; values,
  estimates and opinions are per-node outputs of the result. Starting from
  a given list of values is possible only through the programming
  interface.
## 17.D boxes package

Models: PM-275 Lorenz-96 (engine E4, implemented), PM-292 Stommel two-box
model (engine E4, implemented), PM-037 Multicommodity dynamic flow (engine
E8, blocked). Each entry is also in the notes of the model's spec or in its
blocking reason. The downloaded papers and the trial scripts are kept
outside the repository.

### 17.D.1 PM-275 Lorenz-96: implemented without a network; one statement of the source holds for part of its range only

Source read: Lorenz, Emanuel, "Optimal sites for supplementary weather
observations: simulation with a small model", Journal of the Atmospheric
Sciences 55(3), 399-414 (1998). The publisher's site refused a plain request
(HTTP 403); the copy read is the journal's own pages on the second author's
file server at MIT (texmex.mit.edu). Read in full: all 16 pages.

- **Registry against source.** The registry claims a static network
  (confidence "medium"). The source has none: J sites in a closed chain, and
  the equation of site j uses j+1, j−1 and j−2, so east and west differ. An
  arbitrary undirected network cannot express that. Implemented as the
  source defines it: no network, the number of sites is a parameter. The
  registry's key parameters (forcing F, number of sites) are the source's.
- **Name.** The cited paper is from 1998. It says the model was "used
  previously in another context (Lorenz 1996)"; that report was not read.
- **What is implemented.** Eq. 1, with the random start of Sec. 4, the start
  of Fig. 1, or given values; a second solution started 0.0001 away (Fig. 4)
  to show the growth of a small error. Sections 4 to 7 (the experiment on
  where to put one extra observation) are an experiment run on top of the
  model and are not implemented.
- **Chosen, not from the source.** The twin starts at the beginning of the
  run (the source perturbs a solution already on the attractor); the distance
  is the root-mean-square difference over the sites; the doubling time of a
  run is a straight-line fit to the logarithm of the distance while it is
  below 1; long-term averages are taken over the second half of a run. The
  integrator is the engine's adaptive Runge-Kutta method of order 8, not the
  source's fourth-order scheme with a step of 0.05; the Lyapunov exponents
  are computed with the source's scheme.
- **Reproduced (F = 8, 40 sites).** Mean 2.340 ± 0.008 and standard
  deviation 3.640 ± 0.004 over six runs to time 600 (source: 2.3, 3.6). Largest Lyapunov
  exponent 1.686 over three starts, a doubling time of 0.411 units or 2.06
  days (source: 0.42 units, 2.1 days: the last digit of 0.42 is not met, 2.1
  days is). 13 positive exponents (source: 13). Kaplan-Yorke dimension 27.05
  (source: "about 27.1"). Error saturation at 5.16 ± 0.03 over 24 runs
  (source: 5.1; σ√2 with the measured σ is 5.15). Eq. 2 holds to 5 parts in
  10 000 over 300 time units.
- **Reproduced (F = 10).** Doubling time 1.50 to 1.54 days (source: 1.5);
  14 positive exponents (source: 14), the 14th being only 0.014 to 0.025 in
  four estimates over 3000 time units, and not separable from zero over
  1000; dimension 29.42 to 29.46 (source: "about 29.4").
- **Reproduced (stability).** Eq. 6 to four digits for a small wave; the
  steady state loses stability between F = 0.89 and F = 0.90 (source: 0.894
  from Eq. 6, 0.895 numerically).
- **Not reproduced in full.** "When F < 4.0, the perturbations ultimately
  develop into a perfect wavenumber 8, progressing westward." From the start
  of Fig. 1 this is what happens at F = 1, 1.5, 2, 2.5, 3 and 3.5 (a wave
  with 8 crests and its overtone, moving west without change of shape). At
  F = 3.2 the wave left at time 600, and still at time 3000, has 7 crests
  (97 per cent of the variance). At F = 3.7, 3.9 and 3.99 the state at time
  600 is a mixture that keeps changing, 7 crests being the largest part (70
  to 80 per cent). Fourth-order Runge-Kutta with a step of 0.05, the
  source's scheme, gives the same in every case. From a random start at
  F = 3 the wave has 7 crests. The tests assert the statement at F = 1.5
  and F = 3 only; nothing is asserted at the values where it fails.
- **Onset of chaos.** The source: "When F exceeds 4.0 ... a spatially
  irregular pattern with chaotic time variations appears." Largest Lyapunov
  exponent here (600 time units): zero within 0.002 at F = 3.5, 3.7, 3.9 and
  4.1; 0.087 at F = 4.5; 0.46 at F = 5. So the motion is not chaotic at
  F = 4.1 in this measurement; chaos sets in between 4.1 and 4.5. Not
  asserted in a test.
- **Misprint.** Caption of Fig. 1: "N = 40" for the number of variables,
  which the text calls J (N is the number of time steps in Sec. 4).

### 17.D.2 PM-292 Stommel two-box model: implemented; two numbers read off a graph in the source are off, one table entry is a misprint

Source read: Stommel, "Thermohaline convection with two stable regimes of
flow", Tellus 13(2), 224-230 (1961), from the journal's open archive
(tellusjournal.org; `source_access.json` lists no open copy, the DOI now
resolves to one). Read in full: all seven pages. The text layer of the scan
garbles the equations; they were read from the page images.

- **Registry against source.** The registry's key parameters are
  "freshwater forcing, relaxation times". The source has no freshwater
  flux: salinity is restored through the walls of the vessels just as
  temperature is. Its parameters are R (density effect of salinity over
  that of temperature), δ (ratio of the two transfer rates) and λ (pipe
  resistance). The freshwater-flux form is from later papers. The paper
  wins: the parameters are R, δ, λ. The registry claims a static network
  with low confidence; the source has two vessels and no network, and the
  symmetric form follows one of them.
- **Defaults.** R = 2, δ = 1/6, λ = 1/5 are the case of Fig. 7 and
  Table I. The start is chosen: the source sketches paths from many starts
  and names none. Default x = y = 0 (the start of the source's
  single-vessel experiment), with the choice of a random start in the unit
  square.
- **Steady states.** Exact: f = −1.068, −0.307, +0.219; (x, y) = (0.135,
  0.484), (0.352, 0.765), (0.432, 0.820). The source gives "approximate
  values" −1.1, −0.30, +0.23 and (0.13, 0.48), (0.36, 0.77), (0.42, 0.81),
  read off Fig. 6. The test compares to within 0.04 in f and 0.015 in x and
  y, and checks the exact values against the steady-state equations. The
  kinds agree with Table I (stable node, saddle, stable spiral).
- **Fig. 8 case (R = 2, δ = 1, λ = 1/5).** Closed form f = (√21 − 1)/2 =
  1.791, x = y = 0.358. Table I prints f = 1.76 (off by 0.03) and 0.36.
- **Misprint in Table I.** Last column, row "ad − bc": printed −.08. With
  the same column's ad = −6.48 and bc = 6.40 the difference is −12.88;
  −.08 is their sum. The conclusion drawn from its sign (a node) stands.
- **Not reproduced as stated.** "If λ were to become slightly greater than
  1/4, the two intersections a and b would vanish." With R = 2, δ = 1/6
  they vanish above λ = 0.334 (the steepest line through the origin that
  touches φ(f) for negative f; computed here). At λ = 0.26 and λ = 0.30
  there are still three steady states. The qualitative claim built on it
  is reproduced: with λ 3 per cent above 0.334 the flow goes over to the
  salinity-driven state and stays there when λ is set back to 1/5. Not
  asserted: the value 1/4.
- **Measured.** From random starts in the unit square 27.8 ± 1.0 per cent
  of 2000 runs end in the salinity-driven state.

### 17.D.3 PM-037 Multicommodity dynamic flow: source not obtained; blocked

Registry source: Hall, Hippler, Skutella, "Multicommodity flows over time:
Efficient algorithms and complexity", Theoretical Computer Science 379(3),
387-404 (2007), DOI 10.1016/j.tcs.2007.02.046.

- **Access.** `source_access.json` lists the paper as free to read at the
  DOI. The DOI leads to the publisher's site; plain requests for the
  article page and for its PDF were answered 403. Two web searches found no
  copy held by the authors or their institutions, only publisher pages for
  this article and for the conference version (ICALP 2003, Lecture Notes in
  Computer Science 2719), which is an earlier and different text and was
  not obtained either.
- **Refusal recorded.** One further command (a query to an open repository
  index, a university report listing and the publisher's programming
  interface together) was refused by the permission system of the build
  session. It was not repeated in parts or by another tool.
- **Result.** Nothing read, nothing implemented, no other text used. The
  model is in `BLOCKED`.
- **For whoever obtains the paper.** Its title and abstract (seen in the
  search results, which is not a reading) are about the complexity of
  multicommodity flows over time and algorithms for them. Whether the paper
  defines something that runs as a dynamic on engine E8, as the registry
  row assumes, has to be judged from the text.

### 17.D.4 Shared code touched by the package

- `spec.py`: two names added to the systems of `OdeRule` (`lorenz96`,
  `stommel`) and two paragraphs to its description. No new rule kind and no
  change to the engine: both systems use the existing hooks of
  `OdeSystem`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py` and
  `models/catalogue.py`.
- The web interface needs no change to run the models. Neither takes a
  network. Initial values for single sites or vessels can be given through
  the library; through the service the start is set by parameters.
## 17.E cascades3 package

PM-129 and PM-016 implemented and verified; PM-130 blocked.

### 17.E.1 PM-129 Influence and interaction graphs

- **Source read.** Hines, Dobson, Rezaei, "Cascading power outages propagate
  locally in an influence graph that is not the actual grid topology", IEEE
  Trans. Power Systems 32(2), 2017, doi 10.1109/TPWRS.2016.2578259. The
  publisher's file (ieeexplore.ieee.org, the copy listed in
  `source_access.json`) answered a plain request with HTTP 418 and an HTML
  page. The authors' accepted manuscript, arXiv 1508.01775 in its version of
  6 June 2016 ("Accepted for publication at the IEEE Transactions on Power
  Systems"), was fetched plainly and read in full from its TeX source: text,
  equations, tables, captions and references; the two figures of the 6-bus
  influences (Figs. 3 and 8) were also read as images.
- **Two readings of one step of the simulation (needs the owner's
  decision).** Step 4(b) of Sec. III: the outages caused by i are found "by
  sampling from g[j|i] κ times. This sampling is done using Bernoulli
  trials, such that for each trial {1 ... κ} component j will fail if
  g[j|i] > r, where r is a uniformly distributed random number".
  - Reading A (main rule, `trial = one-component`): a trial is one draw from
    g and marks exactly one component. Supported by the definition of g as
    the probability that j fails "given ... one outage in generation m+1"
    (Eq. 3); by Fig. 4 ("Drawing twice from g[j|i=2] results in nodes 1 and
    5 failing"); by "the total number of new child outages may be slightly
    less than κ"; by Sec. V ("the draw from f indicates the number of times
    one should draw from g"); and it makes the number of outages caused by
    one outage Poisson, which is how f is defined (Eq. 2).
  - Reading B (variant `every-component`): the quoted sentence by the
    letter, one test per component and trial, each with its own random
    number. A trial then marks none, one or several components (one on
    average), and the number caused by one outage has about twice the
    Poisson variance. The name of the source's figure file for Fig. 5
    ("..._bernoulli") suggests that the published figure was made this way,
    but that is not a statement of the paper.
  - A third reading, one random number per trial shared by all components
    (the components with g above it fail together), is not implemented.
  - All three give a component the probability 1 - exp(-λ g) of being marked
    (Eqs. 9 and 14), so Sec. IV holds for each. The cascade sizes differ:
    on the uniform graph of 2896 components with λ = 0.92 the exact
    probability of 50 or more outages is 0.0509 (A) against 0.0456 (B); with
    λ = 0.79, 0.0077 against 0.0138.
  - The paper's validation (Fig. 5, cascade sizes against its simulator
    data) cannot be used to decide: the data are not published. The main
    rule was chosen because it is the one consistent with the paper's
    definitions of f and g, not by fit. If the owner prefers the literal
    sentence, the variant becomes the main rule; nothing else changes.
- **Other readings.** A component goes out once ("a component cannot fail
  multiple times (and restoration is not included in this model)"): a mark
  on a component that is out already, in this or an earlier generation, is
  dropped. In the estimates of Sec. II-A the parents are the outages of
  generations 0 to M - 1, M the largest generation index in the data; with
  that the identities of Eqs. 6 and 7 hold exactly as printed (tested).
- **Network.** The registry lists a "static" substrate. The network of this
  model is the influence graph itself: nodes are components (lines), a link
  i -> j carries g[j|i] (link weights are normalised per origin, so the
  counters of Eq. 8 can be used as weights). It is not the grid.
- **Estimation from data.** The row's key parameter is "influence matrix
  estimated from cascade data". The estimate of Sec. II-A is implemented as
  a function (`unde.engines.e6_influence.estimate_influence_graph`) and
  tested on the paper's worked example and identities. It is not reachable
  from the web interface, which has no way to upload cascades.
- **Defaults.** The paper gives no rates that could be used on an arbitrary
  network: the nine values of Table I belong to its 6-bus case and the
  values of the large case are shown only as a histogram. Both rates default
  to 0.92, the overall later propagation rate of the large case (Sec. IV-C),
  marked as chosen.
- **Published numbers.**
  - Reproduced: Sec. IV-C, "a simple branching process, with one initiating
    outage and 2896 components": probability 0.05 of 50 or more outages at
    λ = 0.92; reduced by 85% at λ = 0.79; by 96% for 100 or more. Exact
    values for the uniform influence graph on 2896 components with one
    component per trial: 0.0509, 84.9%, 96.5%; without the limit on the
    number of components (Borel distribution): 0.0539, 84.4%, 95.9%. The
    engine agrees with the exact distribution (20,000 runs per rate). With
    reading B the same graph gives 0.0456 and a fall of 70%.
  - Table I is consistent with λ = C/P to the two decimals printed, for all
    nine lines (checked by hand, not a test).
  - Not reproducible from the paper: the expected sizes 5.16 and "< 2.28"
    and the criticalities 0.021 and 0.022 of the 6-bus case (Sec. IV-A). The
    influences g of that case are given only as line widths in Fig. 3; the
    TeX source has no numbers for them either.
  - Not attempted: everything that rests on the cascades of the 2896-branch
    case (Figs. 5, 6, 7, 9, the 83% share, the 94% and 80% reductions,
    Table II). They come from a power-system simulator (DCSIMSEP) and are
    not published with the paper. Fig. 5 is the paper's validation of the
    model, so the model's central result is neither confirmed nor
    contradicted here.
- **Misprint.** Eq. 23, second term: the numerator has e_i where the
  rank-one update of the inverse gives e_j. With e_j, Eq. 23 equals the
  difference of Eqs. 20 and 21 (tested); with another index it does not.
- **Eq. 20 as an estimate.** It adds the probabilities of all ways a
  component can be marked and counts repeats, so it is exact on an influence
  graph that is a tree directed away from the initial outage (tested, both
  readings) and an upper estimate otherwise (tested). Measured on a random
  graph of 60 nodes, one initial outage: rate 0.3, Eq. 20 gives 1.411 and
  the simulated mean is 1.387 (A) and 1.383 (B); rate 0.8, 3.881 against
  2.814 and 2.694.
- **Run time.** One run on 1,000 nodes: under 1 ms of engine time (0.17 s
  for an ensemble of 1,000). The verification test on 2896 components
  (8.4 million stored links, 40,000 runs, exact distributions) takes about
  30 s.

### 17.E.2 PM-016 Continuous-Time Independent Cascade

- **Source read.** The registry gives no DOI: "Gomez-Rodriguez et al. 2011
  (ICML, no DOI)". Identified as Gomez-Rodriguez, Balduzzi, Schölkopf,
  "Uncovering the temporal dynamics of diffusion networks", Proc. ICML 2011.
  The conference paper (icml.cc/2011/papers/354_icmlpaper.pdf, 8 pages) and
  the authors' arXiv version 1105.0697 (version 1, "To appear in the 28th
  International Conference on Machine Learning") were both fetched plainly.
  The arXiv TeX source was read in full; the text of the conference file was
  compared with it by machine (same paper; the settings used here appear in
  both).
- **What the model is.** The paper's subject is the inference of a network
  from cascades (NetRate). The registry row describes the diffusion process
  ("activation crosses each edge after a random delay"); that is the
  paper's generative model (Sec. 2 and the generation of synthetic cascades
  in Sec. 4.1), and it is stated in full: three transmission densities
  (Table 1), independent links, infection by the first parent, roots uniform
  at random, observation up to a horizon T. The inference is not a dynamic
  and is not a catalogue model; its likelihood (Eqs. 7 and 8) is provided as an
  analytic function and used in the tests.
- **Name.** "Continuous-time independent cascade" is the registry's name;
  the paper says only that a node is infected by its first parent "as in the
  independent cascade model".
- **Substrate.** The registry also claims temporal substrates. The paper
  assumes "static (fixed) but unknown networks"; only static networks are
  implemented.
- **Choices where the paper is silent.** (1) Rates of the default
  `uniform-draw` are drawn by a generator with a fixed seed when the run is
  set up, so they belong to the network and are the same in every run (the
  paper generates the network with its rates first and the cascades after);
  on an undirected network each direction gets its own rate. (2) Several
  initial nodes are allowed; the paper uses one root. (3) A rate of 0, and a
  delay beyond the largest floating-point number (possible with the
  power-law model for rates near 0.01), mean that the link never transmits.
- **Defaults.** All from the paper: exponential model (Table 1; the one
  assumed for real data, Sec. 4.2), rates uniform on [0.01, 1] (Sec. 4.1;
  the paper uses [0.01, 2] with the power law, which the default range does
  not follow automatically), δ = 1 (Sec. 2). T = 10 (Sec. 4.1) is a time
  limit of the run, not a parameter; without it a run goes on until nothing
  more can be infected.
- **Published numbers.** Not attempted: the accuracy of the inference
  (Figs. 1 to 4). It needs Kronecker and forest-fire networks of 1,024
  nodes, the MemeTracker data and a convex solver, and concerns the
  inference method. What is tested in its place: on cascades generated by
  the engine on a 6-node network (5,000 cascades, roots at random, T = 6)
  the rates that maximise Eq. 8 over all 30 ordered pairs lie within 4.5
  standard errors of the true ones, for the exponential and the Rayleigh
  model; measured mean relative error of the nine true rates 1.8% and 1.4%,
  largest estimate on a pair without link 0.000.
- **Run time.** One run on 1,000 nodes (mean degree 3): about 10 ms; an
  ensemble of 1,000 with T = 10: 7.5 s; one run on 100,000 nodes (mean
  degree 5): 2.2 s. The event loop is in Python (one heap entry per link).

### 17.E.3 PM-130 Time-domain cascade simulation: blocked

- The registry's source is the review of 16.E.2: Guo, Sun, Su, Simunovic,
  "A review on simulation models of cascading failures in power systems",
  iEnergy vol. 2 (December 2023), doi 10.23919/ien.2023.0039. The row's
  description check says "Review source".
- Access: the publisher's PDF answered a plain request with HTTP 418 (as in
  batch 13). The authors' accepted manuscript at OSTI
  (osti.gov/biblio/2336649, 20 pages) was fetched plainly. Its body has no
  text layer; pages 8 to 10 and 13 were read as images at full size, pages 2
  to 7, 11, 12 and 14 to 17 at reduced size to look for anything further on
  the model or any equation (the only equations, Eqs. 1 and 2 on page 12,
  belong to the interaction model of Sec. 3.2.3), and the reference list
  entries 33 to 45 on page 18. Page 1 (title, abstract) has a text layer;
  pages 19 and 20 (further references) were not read.
- What the review states (Section 3.1.4, one paragraph, and one row of
  Table 2): COSMIC describes the system by hybrid differential-algebraic
  equations; the discrete part is the action of five protective schemes
  (over-current relays, temperature relays, distance relays, under-voltage
  load shedding, under-frequency load shedding); loads follow a static
  "ZIPE" model (constant impedance, current, power, exponential, or a mix);
  the equations are solved by the trapezoidal rule; results agree with a DC
  model early in a cascade and differ later; it is slow.
- What it does not state: any equation of the generators, the network or
  the loads, any relay rule or setting, any parameter value, any test case
  or number. It points to its references 37 (Song, Cotilla-Sanchez,
  Ghanavati, Hines, "Dynamic modeling of cascading failure in power
  systems", IEEE Trans. Power Systems) and 38 (Song, Cotilla-Sanchez,
  Brekken, a 2013 conference paper on load modelling), which are different
  papers.
- Under the rule for review sources nothing was implemented. Candidate
  source for the owner to approve: reference 37 of the review; not read.

### 17.E.4 Shared code touched by the package

- `spec.py`: two new rule kinds, `influence-graph` and `transmission-delay`,
  and their entries in the rule union.
- New modules: `engines/e6_influence.py`, `engines/e2_delay.py`,
  `models/catalogue_cascades3.py`, `explain_cascades3.py`,
  `analytic_cascades3.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- `tests/unit/test_core.py`: PM-016 added to the list of implemented E2
  models in `test_model_lookup_and_search`.
- The web interface needs no change to run the models: both take initial
  nodes, node states and a network (uploaded directed, weighted edge lists
  work for the influence graph and for rates read from weights). Per-node
  rates of PM-129 can be typed as a list, which is impractical for large
  networks.

## 18. Found while extending the catalogue (batch 15)

Six packages; summary in DECISIONS D-063.

## 18.A influence package

PM-017 and PM-018 implemented and verified; PM-023 blocked.

### 18.A.1 PM-017 General Threshold (General Cascade)

- **Source read.** Kempe, Kleinberg, Tardos, "Maximizing the Spread of
  Influence through a Social Network", KDD 2003, doi 10.1145/956750.956769.
  `source_access.json` lists the publisher's copy as closed; it was not
  requested. The authors' copy of the same conference paper
  (cs.cornell.edu/home/kleinber/kdd03-inf.pdf, 10 pages, with the ACM notice
  "SIGKDD '03 Washington, DC, USA") was fetched by a plain request and read
  in full from the text of the PDF: Secs. 1 to 6, captions, references.
- **What the source defines and what the catalogue offers.** Sec. 4 defines
  the model for an arbitrary monotone function f_v of the set of active
  neighbours with f_v(∅) = 0: thresholds uniform on [0, 1], drawn once; v
  active in step t if f_v(S) ≥ θ_v for the set S active in step t − 1. This
  rule is stated in full and is implemented literally. A catalogue model
  needs named functions; five are offered through the choice parameter
  `threshold_function`:
  - `linear`, `independent`, `any-neighbour`, `all-neighbours`: functions the
    source writes down or uses (the Linear Threshold Model; the threshold
    form of the Independent Cascade Model by the source's second conversion;
    the Only-Listen-Once Model in threshold form; "active only when all of
    the u_i are", proof of Theorem 4.1).
  - `by-count`: a table indexed by the number of active neighbours, **chosen
    by the implementers** so that functions that are not submodular (for
    example "two neighbours are needed") can be entered. It is an instance
    of the source's definition; the source does not list it.
  Functions that depend on the identity of the active neighbours in other
  ways cannot be entered. Whether this selection is what the registry row
  ("node activation functions") intends is for the owner to judge.
- **Registry and source.** No disagreement found. The row's name "General
  Threshold (General Cascade)" matches the source, which shows that the two
  forms are the same process; the threshold form is the one run, the cascade
  form is the exact calculation of the tests.
- **Defaults.** `threshold_function` = linear (chosen: the special case the
  source names when it defines the model); `weights` = inverse-in-degree
  (source, Sec. 3: weights c_{u,v}/d_v and the weighted cascade 1/d_v);
  `p` = 0.1 (source, Sec. 3: "1% and 10% in separate trials", the larger);
  `level` = 0.5 (chosen: the source gives p_v no value); `levels` =
  (0, 0, 1) (chosen: the source gives no table).
- **Choices where the paper is silent.** Thresholds are drawn on (0, 1], so
  a node whose function is 0 never activates (the source writes [0, 1]; the
  difference has probability 0). 1/in-degree uses the number of links into
  the node (the source's network is undirected). The source's parallel
  links (multiplicities c_{u,v}) are merged by the network format; they can
  be supplied as link weights.
- **Verification** (`tests/verification/test_e2_general_threshold.py`, 11
  test cases): activation probabilities of one node worked out by hand for
  all five functions; the whole distribution of the final active set on a
  six-node network with a cycle against the exact calculation with the
  source's cascade form (chi-square at 0.001, 40,000 runs per case, and the
  mean within 4 standard errors); mean cascade size of `linear` against the
  catalogue's Linear Threshold model and of `independent` against its
  Independent Cascade model (different kernels, 300 nodes, within 4
  standard errors); the Set Cover instance of Theorem 2.4 (certain outcome,
  n + k active exactly when the chosen sets cover); a reduced instance of
  the construction of Theorem 4.1 (certain outcome, influence not
  submodular); the two conversions of Sec. 4 as identities. All passed as
  first written, except two expectations of the tests themselves that were
  wrong and were corrected: with the table (0, 0, 1) the nodes behind the
  joint node have one in-neighbour and stay inactive (3 active, not 6), and
  a rule with a certain outcome has one final set, which a chi-square test
  cannot take. No tolerance was changed.
- **Not attempted.** The experiments of Sec. 3 (Figs. 1 to 4: active set
  sizes of greedy selection and three heuristics on a co-authorship network
  of 10,748 nodes from the arXiv hep-th section; for example "about 2415
  activated nodes" for one targeted node at p = 10%). The network is not in
  the paper and no data are added to the repository. No test asserts them.
  The paper's subject, the choice of the initial nodes, is an optimisation,
  not a dynamic; it is not a catalogue model (see 18.A.2 for the check of
  its guarantee on small cases).
- **Run time.** One run on 1,000 nodes (mean degree 4, 10 initial nodes):
  about 10 ms; an ensemble of 1,000: 1.2 s; one run
  on 100,000 nodes (mean degree 5): 27 ms. The rounds are NumPy passes over
  the out-links of the newly active nodes.

### 18.A.2 PM-018 Triggering Model

- **Source read.** The same paper and copy as 18.A.1, read in full.
- **What the source defines and what the catalogue offers.** Sec. 4: every
  node independently draws a triggering set T_v from a distribution over
  subsets of its neighbours; an inactive node becomes active in step t if a
  member of T_v is active at time t − 1. The rule is stated in full and is
  implemented literally (all sets are drawn when the run is set up). The
  distribution is the model's parameter; the three offered through
  `triggering_sets` are exactly the special cases the source gives:
  `independent` (proof of Theorem 2.2, the Independent Cascade Model),
  `at-most-one` (proof of Theorem 2.5 and Claim 2.6, the Linear Threshold
  Model) and `all-or-none` (the Only-Listen-Once Model). Other distributions
  cannot be entered.
- **Registry and source.** No disagreement found.
- **Defaults.** `triggering_sets` = independent (chosen: the source gives
  no default; the first of its special cases, defined for any link values);
  `weights`, `p`, `level` as in 18.A.1.
- **Verification** (`tests/verification/test_e2_triggering.py`, 13 test
  cases): probabilities of one node by hand for the three distributions;
  the whole distribution of the final active set against the enumeration of
  all triggering sets (chi-square at 0.001, 40,000 runs per case); Claim
  2.6 exactly (enumerated at-most-one sets against the cascade form of the
  linear threshold function, on the six-node network and four random
  five-node networks) and against the catalogue's Linear Threshold model;
  the equivalent threshold function of each distribution, exactly; the
  catalogue's Independent Cascade model; the Only-Listen-Once rule (a node
  that hears a second, certain neighbour later is active with p_v, not
  more, and only ever in the round after the first); Theorem 4.2 and
  Theorem 2.1 on the six-node network (σ computed exactly for all 64
  initial sets is monotone and submodular; greedy selection of 1, 2 and 3
  nodes reaches at least 1 − 1/e of the best set; the engine's mean for the
  greedy pair agrees). All passed as first written.
- **Not attempted.** As 18.A.1 (Figs. 1 to 4).
- **Run time.** One run on 1,000 nodes: about 11 ms; an ensemble of 1,000:
  0.6 s; one run on 100,000 nodes (mean degree 5): 20 ms (independent),
  130 ms (at-most-one). Every run draws the triggering sets of all nodes
  first, which is one pass over all links.

### 18.A.3 PM-023 Competitive Independent Cascade: blocked

- The registry's source is Bharathi, Kempe, Salek, "Competitive Influence
  Maximization in Social Networks", WINE 2007, LNCS 4858, doi
  10.1007/978-3-540-77105-0_31. `source_access.json` lists it as closed
  with no open copy.
- Access, all by plain requests on 2026-12-13:
  - link.springer.com/content/pdf/10.1007/978-3-540-77105-0_31.pdf answered
    with the chapter's web page (HTML, "Access this chapter", "Log in via
    an institution"), not the paper.
  - OpenAlex and Semantic Scholar: closed, no repository copy with full
    text. OpenAlex names a submitted version formerly at
    www-rcf.usc.edu/~dkempe/publications/viral-competitive.pdf (through
    CiteSeerX).
  - Authors' copies: david-kempe.com, www-bcf.usc.edu and www-rcf.usc.edu
    could not be reached (the connection is reset by the session's network
    rules; these hosts are not allowed from the build environment);
    viterbi-web.usc.edu answered HTTP 403 for both file names tried;
    citeseerx.ist.psu.edu could not be reached either. Nothing was tried to
    get round these refusals.
  - A web search returned only later papers that describe the model
    (different papers, not approved as sources).
- Nothing was implemented and no rule was taken from memory or from the
  later papers. The registry row's own summary ("Several sources compete to
  activate each node"; key parameters "p per contagion, tie-break rule") is
  not enough to fix the tie-break rule or the timing.
- For the owner: an authors' copy probably exists on the second author's
  page; with network access to it, or the file supplied, the model can be
  added to engine E2 next to the signed cascade (PM-102), which already has
  several active states and a rule for which attempt wins.

### 18.A.4 Shared code touched by the package

- `spec.py`: one new rule kind, `set-activation` (class `SetActivationRule`,
  forms `threshold-function` and `triggering-set`), and its entry in the
  rule union.
- New modules: `engines/e2_sets.py`, `models/catalogue_influence.py`,
  `explain_influence.py`, `analytic_influence.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- Why a new rule kind and not the existing `activation` rule: the main E2
  kernel compares one running total per node with a threshold, or tosses
  one coin per link. The general threshold model needs the activation
  function to be chosen per run (and functions of the count of active
  neighbours), and the triggering model draws a node's set jointly over its
  in-links (at most one; all or none). The existing Independent Cascade and
  Linear Threshold models are not changed; they are the reference in four
  of the tests.
- `tests/unit/test_core.py`: PM-017 and PM-018 added to the list of
  implemented E2 models in `test_model_lookup_and_search`.
- The web interface needs no change to run the models: both take initial
  nodes, node states and a network, and their parameters are choices,
  numbers and one list. Per-node levels can be typed as a list, which is
  impractical for large networks.
## 18.F bursts package

Models PM-121 (Izhikevich network), PM-126 (CASCADE), PM-165 (SEIZ rumor).
For none of the three does `source_access.json` list an open copy.

### 18.F.1 PM-121 Izhikevich network: implemented

- **Source read.** E. M. Izhikevich, "Simple model of spiking neurons", IEEE
  Trans. Neural Networks 14(6), 1569-1572 (2003), doi 10.1109/tnn.2003.820440:
  the published article (journal page numbers and DOI on the pages), fetched
  by a plain request from the author's own site
  (izhikevich.org/publications/spikes.pdf). All four pages were read as text;
  the figures were not measured. The parameter values of the cell types that
  appear only inside Fig. 2 (an image) were not used; those used are the ones
  printed in Sections II to IV.
- **What is implemented.** The program printed in Section IV, statement by
  statement: 800 excitatory and 200 inhibitory neurons, the random neuron
  parameters, the full random weight matrix `[0.5*rand, -rand]` (self-links
  included, as in the program), the normal input of strength 5 and 2 drawn
  every millisecond, v = -65 and u = b v at the start, reset before the
  update, two half steps of 0.5 ms for v and one step of 1 ms for u.
- **Registry and source.** (a) The registry assigns engine E5 (point
  processes); the model is deterministic hybrid dynamics with noise (already
  noted in 4.2). The spec keeps the code E5 and is run by the
  differential-equation engine (the implementation of E4, registered under E5
  for rules of kind `ode`) through its hook for fixed-step schemes with resets,
  like PM-185. (b) The registry claims a static network. The source's
  network is its random weight matrix between all pairs; the model therefore
  runs without a network to give and draws the matrix itself. A run on a given
  weighted network is not implemented: the program does not say which neurons
  of a given network are inhibitory, and it was not invented.
- **Additions marked as ours.** A factor `heterogeneity` in front of the
  source's spreads (1 in the source; 0 makes all neurons of a kind alike, which
  is needed to study one cell type); upper bounds of the weights and inputs
  (1000) and of the number of neurons (3000: the weight matrix is dense). The
  step of 1 ms is not a parameter: the program gives the noise per step and the
  source does not say how it scales with the step.
- **Published numbers.** "Mean firing rates around 8 Hz": measured 7.56 Hz
  over 20 seeds of 1000 ms (7.20 to 7.83; excitatory 7.60, inhibitory 7.41).
  Asserted as 8 ± 1 Hz. "Episodes of synchronized firings in the alpha and
  gamma frequency range (10 and 40 Hz)": the strongest line of the spectrum of
  the population activity is at 7 or 8 Hz in 18 of 20 runs (asserted as lying
  between 5 and 15 Hz); the power between 30 and 45 Hz is raised (30 to 45
  times the level above 100 Hz) but forms no separate peak, so the gamma
  rhythm is **not asserted**.
- **Not confirmed.** "Neurons fire Poisson spike trains": the intervals
  between the spikes of single neurons have a coefficient of variation of
  0.36 on average (every 50th neuron, 20 runs), far below the 1 of a Poisson
  train; the neurons fire once per cycle of the slow rhythm. Not asserted in
  any test. The source's random numbers are those of its own software, so no
  run can be compared with Fig. 3 spike by spike.
- **Cell types (Section III).** At the program's resolution of 1 ms a single
  neuron with I = 10 shows what the text says: RS a short first interval and
  longer ones after (27, then 47 to 64 ms), IB a burst and then single spikes,
  CH bursts of three to four spikes recurring every 48 ms (the source: "as
  high as 40 Hz"), FS more than three times the spikes of RS. The intervals
  are not smooth at 1 ms (RS: 47, 49, 64, 57, 50); Fig. 2 used 0.1 ms and was
  not reproduced numerically.
- **Own algebra, marked as such.** Resting potential (lower root of
  0.04 v² + (5 − b) v + 140 + I = 0: −70 mV for b = 0.2) and the input at which
  the resting state loses stability (3.7975 for a = 0.02, b = 0.2). The engine
  agrees: silent at I = 3.7, firing at I = 3.8.
- **Run time.** One run of the source's network (1000 neurons, 1000 ms):
  about 0.1 s (0.25 s for the first run of a session).

### 18.F.2 PM-126 CASCADE: blocked, source not accessible

- The registry's source: Dobson, Carreras, Newman, "A loading-dependent model
  of probabilistic cascading failure", Probability in the Engineering and
  Informational Sciences 19, 15-32 (2005), doi 10.1017/s0269964805050023.
- Plain requests made: the DOI (Cambridge page: abstract only); OpenAlex and
  Unpaywall (closed, no open location) and Semantic Scholar (closed); OSTI
  (no record found by title); the first author's page
  iandobson.ece.iastate.edu/PAPERS/dobsonPEIS05.pdf and its home page (both
  answered "Request Rejected"); dobson.ece.iastate.edu (connection refused by
  the proxy, 502); the addresses of the authors' preprint that OpenAlex lists
  from CiteSeerX (eceserv0.ece.wisc.edu/~dobson/PAPERS/dobsonPEIS05.pdf,
  web.ornl.gov/sci/fed/Theory/publication/pub2004/cascadePEIS-8.pdf,
  pserc.wisc.edu/.../dobsoncascadepreprint03.pdf: all redirect to home
  pages); CiteSeerX itself (redirects to a web.archive.org snapshot; the
  connection was reset, and a direct request for an archive snapshot was
  refused by the session's permission system, so the archive was not tried
  another way). An arXiv search by title found nothing.
- Other papers by the same authors on the same model (conference papers of
  2002 to 2004) are different papers and were not used.
- Nothing was implemented. To unblock: a copy of the article, or the owner's
  approval of the authors' preprint if it differs from the article.

### 18.F.3 PM-165 SEIZ rumor: implemented as the source defines it

- **Source read.** Jin, Dougherty, Saraf, Cao, Ramakrishnan, "Epidemiological
  modeling of news and rumors on Twitter", SNA-KDD '13 (ACM 2013), doi
  10.1145/2501025.2501027: the workshop paper (ACM copyright block of SNA-KDD
  '13 on its first page), fetched by a plain request from the last author's
  page (people.cs.vt.edu/naren/papers/news-rumor-epi-snakdd13.pdf). The whole
  text, the tables and the captions were read; the figures were not measured.
- **Registry and source disagree; the source is clear.** The registry lists a
  stochastic multi-state model on a static network for engine E1. The paper
  defines four ordinary differential equations (Eq. 2a-2d) for a mixed
  population: no network, no randomness. That is what is implemented, without
  a network; the spec keeps the code E1 and is run by the differential-equation
  engine (registered under E1 for rules of kind `ode`). No network version was
  invented.
- **No default comes from the source.** Every rate, probability, initial
  number and N are fitted to tweet counts and none of the fitted values is
  printed (only the three ratios of Table 4 for one event). All ten defaults
  are marked as chosen, with the reason. The paper's central results (fit
  errors of Table 3, the R_SI values of Fig. 16) need its tweet data, which
  are not published, and cannot be reproduced; no test claims them.
- **Reading made.** N is taken as the sum of the four initial numbers (the
  equations keep that sum constant, and Section 4.3 says N is constant). The
  source fits N and the initial numbers as separate unknowns and does not say
  whether its fitted N equals their sum.
- **Misprint.** Table 2 prints the effective rate of S -> I as "βρ"; Eq. 2c
  and Table 4 show it is βp.
- **Checks.** Conservation and signs of Eq. 2; two reductions to the logistic
  equation with known solutions (own derivation: β = 0, and p = 1 without
  skeptics); the source's own forward Euler (Section 4.4), written
  independently, converges to the engine at first order and differs by under
  1% of N at the source's step of 0.05; Eq. 3.
- **Run time.** One run to time 40 with the defaults: about 0.05 s.

### 18.F.4 Shared code touched by the package

- `spec.py`: two names added to the systems of `OdeRule`
  (`izhikevich-network`, `seiz`) with their description.
- `engines/__init__.py`: `RULE_ENGINES` gains `("E5", "ode")` and
  `("E1", "ode")`, both the differential-equation engine under that code
  (`FiledOdeEngine`), so that a model the registry files under E5 or E1 but
  whose source defines differential equations keeps its registry code.
- New modules: `engines/e4_bursts.py`, `models/catalogue_bursts.py`,
  `explain_bursts.py`, `analytic_bursts.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- The web interface needs no change to run the two models (no network,
  numeric parameters, a time limit). It has no raster plot: the list of spikes
  of PM-121 is stored with a single run but not drawn.
## 18.C protocols package

Three rows: PM-294 (Push-sum gossip, engine E3), PM-295 (Blockchain block
propagation, engine E1) and PM-299 (Path-vector routing, stable paths,
engine E1). All three were implemented; none is blocked. The source-access
list had no open copy for any of them. PM-294 was read as the authors'
conference text on an author's university page, PM-295 as the published
paper on the authors' institute's publication server, PM-299 as the
published article in a copy on a course reading list of another university.
The publishers' pages were not requested.

### 18.C.1 PM-294 Push-sum gossip: Lemma 2.3 does not reproduce as printed; three ways of choosing shares, one of them the registry's and not the source's

Source read: Kempe, Dobra, Gehrke, "Gossip-Based Computation of Aggregate
Information", FOCS 2003, the authors' 10-page conference text at
https://www.cs.cornell.edu/johannes/papers/2003/focs2003-gossip.pdf, in
full (text layer; Theorem 3.1 also from the page image). It has no
proceedings page numbers; differences from the printed proceedings are not
known.

- **Rule.** Protocol Push-Sum (Algorithm 1) for the average: sum s = own
  value, weight w = 1; each round a node keeps half of (s, w) and sends half
  to a target; estimate s/w. Three choices of shares: `uniform` (target
  uniform among all nodes, itself included: the source's Uniform Gossip, the
  default; it ignores the links), `flooding` (Sec. 2.3, equal shares
  1/(d+1) to itself and each neighbour) and `neighbour` (half kept, half to
  a uniformly chosen neighbour).
- **Registry against source.** The row says "sends half of both to a random
  neighbour". The source's protocol sends to a node chosen uniformly among
  all nodes; a random neighbour appears only as a case of its general shares
  α_{t,i,j} (Sec. 2), with no result about it. Both are offered; the default
  is the source's. The row also claims temporal networks; the source defines
  none and only static networks are implemented.
- **Lemma 2.3 does not reproduce as printed.** It states
  E[Φ_{t+1} | Φ_t = φ] = (1/2 − 1/(2n)) φ. Trying every choice of targets
  gives exactly (1/2 − 1/(4n)) φ for n = 2, 3, 4, 5, from the starting
  state and from a state with unequal weights (floating point in the test;
  exact fractions in a separate script outside the repository). By hand for
  n = 2 from the start (Φ = 1): the four choices of targets give Φ = 1, 0,
  1/4, 1/4, mean 3/8, not 1/4. In the lemma's proof the term for two nodes k ≠ k′
  that call the same node is written with coefficient 1/2 over ordered pairs;
  expanding the square gives 1/4 over ordered pairs, which leads to 1/(4n).
  The conclusion the paper draws (E[Φ_t] ≤ n 2^{−t}, Theorem 2.1) holds with
  either constant. The tests assert the exact factor and the bound 1/2, and
  a simulation of 4000 runs agrees with the exact factor and is more than 6
  standard errors away from the printed one. `push_sum_potential_factor`
  returns 1/2 − 1/(4n).
- **Theorem 3.1, a second inconsistency.** Its statement defines the
  relative error with the divisor |Σ_j x_j|; its proof divides by
  |(1/n) Σ_j x_j|. The engine reports |estimate − average| / |average| (the
  proof's).
- **Chosen here.** That the node itself is one of the receivers under
  `flooding` (the source says only that shares are usually equal); the end
  of a run (largest minus smallest estimate at most 1e-12 of the largest
  starting magnitude; the source has no stopping rule); counting rounds from
  the first exchange (the source's time 1 only receives each node's message
  to itself).
- **Not implemented.** Sums and counts (one node with weight 1), synopses,
  random sampling, quantiles, failed or leaving nodes, link weights.
- **Checks.** A round by hand; mass conservation with and without loss;
  the exact potential factor (above); flooding against powers of the share
  matrix built separately, and the limit weights n(d+1)/Σ(d+1);
  convergence to the average under each mechanism; Theorem 2.4 (with loss
  0.5 the mean number of rounds to a relative error of 1e-6 grows, by less
  than the factor 8 of the bound). The source has no simulation and prints
  no number that could be compared.
- **For the owner.** Whether `neighbour` should stay although the source
  proves nothing about it.

### 18.C.2 PM-295 Blockchain block propagation: the source is a measurement study; its relay rules are implemented with a chosen delay per link

Source read: Decker, Wattenhofer, "Information Propagation in the Bitcoin
Network", IEEE P2P 2013, the published 10-page paper at
https://tik-db.ee.ethz.ch/file/49318d3f56c1d525aabf7fda78b23fc0/P2P2013_041.pdf,
in full.

- **What the source contains.** Measurements of the live Bitcoin network
  (delays until nodes announce a block: median 6.5 s, mean 12.6 s; 169 forks
  in 10,000 blocks, 1.69%), and a model in one formula: Pr[fork] =
  1 − (1 − P_b)^U with P_b = 1/633.68 per second and U = 11.37 s the time
  integral of the share of uninformed nodes, giving 1.78% (Eqs. 2 and 3). It
  takes U from its histogram and simulates nothing. The rules by which
  nodes find, announce, ignore and switch blocks are stated in words
  (Secs. II-C, II-D, III-B, III-D, IV-B).
- **What is implemented.** Those rules as an event-driven process on a
  network: blocks found as a Poisson process, the finder uniform among the
  nodes (the source's "simplifying assumption"), a new block on the finder's
  head, relay to neighbours with a delay, a block adopted only if higher
  than the head, a block that is not higher ignored and not forwarded.
- **Open in the source, chosen here.** (a) The delay per link: the source
  measures end-to-end delays only and says they depend on block size; here
  every link has the same fixed delay `relay_delay`, default 3 s (chosen:
  of the order of the measured 6.5 to 12.6 s over a few links). (b) The
  announce/request/transfer/verify exchange of Fig. 2 is one delay. (c) A
  node that switches to a higher block on another branch is taken to have
  the blocks in between at once; the source says it switches and does not
  say how long fetching takes.
- **Does the literal reading give the source's central result?** The
  central result is that the propagation delay accounts for the forks
  through Eq. 2. With the fixed delay: the chance that the first height of
  a run forks equals the continuous-clock form of Eq. 2 exactly, mean over
  finders o of 1 − exp(−U_o/T), on a complete graph, a path, a star and a
  random regular graph (6,000 runs each, within 4 standard errors); a run
  of 15,000 blocks on a 3-regular network of 30 nodes (T = 600, delay 3)
  has a fork rate within 4 standard errors of Eq. 2 with the network's U;
  with the source's own T = 633.68 and U = 11.37 (a complete network of 4
  with delay 15.16) Eq. 2 gives 1.78% and 30,000 runs agree. Eq. 2 neglects
  terms of relative size U/T (nodes that are two blocks behind); measured
  with T = 100, U ≈ 8: fork rate 7.1% against 7.7% predicted. On this
  evidence the model was kept (D-050).
- **Not reproducible here.** The observed 1.69% and the drop to 0.78% with
  the changed client (Sec. V) are measurements of the real network.
- **Inside the source.** The mean delay is given as 12.6 s (Sec. III-B) and
  the integral of 1 − f, which is the same mean, as 11.37 s (Eq. 3), both
  from the histogram of Fig. 3; no reason is given. "1 − 11.37/633.68 =
  98.20%" is 98.21% when rounded (98.2057%).
- **Registry.** "Relay delay, block interval" are the two parameters. The
  row's "until one chain wins" is the source's longest-chain rule.
- **For the owner.** Whether a network simulation with a chosen fixed
  delay per link is acceptable for a source that gives the relay rules in
  words and a formula, or the row should be blocked or reduced to the
  formula.

### 18.C.3 PM-299 Path-vector routing (stable paths): the protocol is stated in full; the order of message processing is chosen; DISAGREE usually cycles for ever

Source read: Griffin, Shepherd, Wilfong, "The Stable Paths Problem and
Interdomain Routing", IEEE/ACM Trans. Networking 10(2), 232–243 (2002),
the published article in the copy at
https://www.cs.princeton.edu/~jrex/teaching/spring2005/reading/griffin02.pdf
(a course reading list; not the publisher, not an author). Secs. I, III,
IV, V-B to V-F, VI and VII were read in full, the figures and displayed
formulas from page images; Sec. II and the proof of Theorem V.1 for their
statements only. The first author's publication page links only to the ACM
listing. A second copy (a manuscript version, on another course page) was
fetched and not used.

- **Rule.** The protocol SPVP of Fig. 5 with first-in-first-out message
  queues, started from the state induced by the empty assignment (Sec.
  V-E). Instances: the seven named ones of Figs. 1 to 4, or a list of
  ranked paths. The model takes no input network: the instance is the
  graph.
- **Chosen here.** The order of processing. The source allows any fair
  activation sequence. Offered: `random` (a uniformly random link among
  those with waiting messages; the default) and `round-robin` (links in a
  fixed cyclic order). The registry calls the model deterministic; only
  `round-robin` is. Also: rankings are strict orders (the source allows
  equal ranks for paths with the same next hop); links not used by any
  permitted path are left out (they could only carry messages that change
  nothing); the default instance is BAD GADGET.
- **Reproduced from the source.** The stable assignments of all seven
  instances, by trying every assignment with a separately written check:
  exactly those of Figs. 1b, 1d, 2b, 3b, 3c and 4b, none for BAD GADGET.
  Fig. 6: each of its nine steps is the changing node's best path. SPVP
  reaches the solution on SHORTEST 1, SHORTEST 2, GOOD GADGET and BAD
  BACKUP (30 seeds, both orders); never settles on BAD GADGET; on NAUGHTY
  GADGET it settles on the solution under `random` (40 seeds) and cycles
  for ever under `round-robin` (the whole network state recurs), as the
  source says it can; a settled state is always a stable assignment
  (Theorem V.6; 150 random instances).
- **Measured, not in the source.** DISAGREE from the empty start settles
  in 70 of 200 `random` runs, always after 10 messages, and otherwise
  never: once nodes 1 and 2 have each adopted the direct path before
  hearing of the other, every message between them makes the receiver
  change path and send one back, so two messages circulate whatever the
  order. Under `round-robin` it always cycles. The source says only that
  DISAGREE has two solutions and, in general, that SPVP can diverge when a
  solution exists.
- **Not implemented.** Dispute-wheel detection, link failures as an
  operation, cost functions (Sec. VI), the BGP translation (Sec. II).
- **Limits.** A run ends with "size-limit" if more than a million messages
  wait (not seen: at most 234 waited in the runs above). The stable
  assignments are counted only when there are at most a million
  assignments to try.

### 18.C.4 Shared code touched by the package

- `spec.py`: three new rule kinds, `push-sum`, `block-propagation` and
  `path-vector`, appended and added to the rule union. Why not existing
  kinds: the gossip-averaging rule changes two values to their mean in one
  contact and has no weight; the linear rule has no per-round random
  shares; the compartmental and delay rules of E1 and E2 have no chain of
  blocks on which a node's reaction to a message depends; no existing rule
  holds per-node path lists and message queues.
- New modules: `engines/e3_pushsum.py`, `engines/e1_protocols.py`,
  `models/catalogue_protocols.py`, `explain_protocols.py`,
  `analytic_protocols.py`. `initial_values` of `engines/e3_consensus.py` is
  reused for the starting values of PM-294.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`, `api/checks.py`.
- The web interface needs no change to run the models. None has node
  states, so the network view shows no colours during a run. PM-299 runs
  without a network; a custom instance is typed as a list of numbers
  separated by -1, which is workable only for small instances.
## 18.D swarms package

Three rows, all engine E12: PM-118 (Cucker–Smale flocking), PM-119 (Couzin
zonal model) and PM-261 (repeat-victimization crime model). PM-118 and PM-261
are implemented from the articles the registry cites. PM-119 was built,
measured and removed. `source_access.json` lists no open copy for any of the
three; each article was fetched with a plain request from a university page
(given per entry).

### 18.D.1 PM-118 Cucker–Smale flocking: no simulation in the source, all defaults chosen; Example 1 has a misprint

Source read: Cucker, Smale, "Emergent Behavior in Flocks", IEEE Transactions
on Automatic Control 52(5), 852-862 (2007), the published article (11 pages),
from a seminar page of the Max Planck Institute for Informatics
(`people.mpi-inf.mpg.de/~mehlhorn/SeminarEvolvability/CuckerSmale.pdf`; a
second identical copy is on a Princeton course page). Smale's own page at
TTIC answered 403/404. Read in full; the equations are images in the text
layer and were read from page images.

- **What is implemented.** Eqs. 2-3 (weights K/(σ² + d²)^β), Eq. 5
  (continuous time, integrated with the classical fourth-order Runge-Kutta
  method at a fixed step) and Eq. 4 (the map), chosen by a parameter, in
  three dimensions as in the source. Section VI (language evolution) is not
  implemented.
- **No network.** The source's adjacency matrix is complete and weighted by
  distance; the registry claims no substrate either. Substrate `none`.
- **Defaults.** The source is a mathematical paper: no simulation, no
  parameter value, no initial condition. All seven defaults (K = 1, σ = 1,
  β = 0.25, continuous time, Δt = 0.01, start spread 10, start speed 1) are
  the implementers' and marked `chosen`.
- **Registry against source.** The registry lists the model as continuous in
  time; the source gives the discrete form first and treats both. No
  contradiction. Key parameters agree.
- **Misprint in Example 1.** The source sets γ = (K^(1/β) − σ²)/2 "so that
  K/(σ² + 2γ)^β = 1" and starts two birds at (−γ, γ). Their squared distance
  is 4γ², so the weight of Eq. 3 is K/(σ² + 4γ²)^β, which is 1 only for
  γ = 1/2. For K = 3, β = 1, σ = 1 the printed γ = 1 gives the weight 0.6 and
  the velocity difference shrinks by the factor −0.2 per step instead of
  flipping sign for ever. With γ = sqrt(K^(1/β) − σ²)/2 the example works as
  described (period 2, velocities never converge); that is what
  `flock_period_two_half_distance` returns and what the test runs. The
  printed form is asserted not to have weight 1.
- **Loose constant.** Lemma 1 bounds ν from below by 1/(3k). For the form Q
  of the source, ‖x‖²_Q = k ‖x‖² on the subspace it is used on, so ν = k
  exactly. The bounds of Theorem 2 are computed with the source's 1/(3k);
  they hold in every run tried and are far from tight (for 10 birds the
  guaranteed decay rate is 2 × 10⁻³ of the observed one at β = 0, 3 × 10⁻⁶
  at β = 0.25 and 7 × 10⁻¹⁵ at β = 0.4).
- **Checks.** The rates against the Laplacian written as a matrix; one and
  two steps of the map against Eq. 4 in matrix form; conservation of the mean
  velocity (to rounding); two birds on a line for β = 1/2 and β = 1 against
  the exact final separation and the exact threshold for flying apart (a
  calculation made here from Eq. 5, not in the source, whose Section IV
  treats the pair v' = −v/(1 + x)^α instead); β = 0 against the exact
  exponential and geometric decay; Theorem 2's bounds B₀ and Eq. 12;
  Theorem 3 i) and Proposition 6 for the map; Example 1; fourth-order
  convergence of the integrator.
- **Not checked.** Case iii) of Theorems 2 and 3 (β > 1/2, a condition on
  the start) is implemented in `flock_position_bound` for Theorem 2 but not
  tested against a run; Theorem 3 ii) and iii) are not implemented.
- **Limits.** In continuous time a step longer than
  2.5 σ^(2β)/(2 (k − 1) K) is refused (the fixed-step method would be
  unstable; the bound on the largest rate is the source's Lemma 3). The map
  ends with the reason `size-limit` if a velocity component reaches 10¹⁰⁰.
  The default K = 1 is above the limit of Theorem 3 for any number of birds,
  so the map needs a smaller K (the explanation says so).

### 18.D.2 PM-119 Couzin zonal model: blocked, the printed rule does not give the torus or the hysteresis of Fig. 4

Source read: Couzin, Krause, James, Ruxton, Franks, "Collective Memory and
Spatial Sorting in Animal Groups", Journal of Theoretical Biology 218, 1-11
(2002), the published article, from the paper library on a faculty page of
the University of South Carolina (`jmvidal.cse.sc.edu/library/couzin02a.pdf`;
an identical file is on a Princeton course page). Read in
full (11 pages; equations and Figs. 3 and 4 from page images). The lab page
address tried first (a guessed one) failed its certificate check and was not
pursued.

- **What it states.** N individuals in three dimensions with unit
  directions; time step τ = 0.1 s; repulsion from all neighbours closer than
  r_r, with priority (Eq. 1); otherwise orientation with neighbours between
  r_r and r_o (Eq. 2, the sum of their directions) and attraction to
  neighbours between r_o and r_a (Eq. 3, the sum of unit vectors towards
  them), both outside a blind cone of interior angle 360° − α behind the
  individual; with neighbours in both zones "d_i = ½[d_o + d_a]"; no
  neighbours or a zero vector: keep the direction; the desired direction is
  rotated by a random error; the individual turns towards it by at most θτ;
  constant speed s. Parameters of Figs. 3 and 4: N = 100, r_r = 1, α = 270°,
  θ = 40°/s, s = 3, σ = 0.05 rad, r_a = 14 in Fig. 4.
- **What it leaves open.** (1) The error: "rotating it by an angle taken at
  random from a spherically wrapped Gaussian distribution with standard
  deviation σ"; in three dimensions the axis of that rotation is not given.
  (2) The start: "random positions within a sphere in which each can detect
  at least one individual"; no radius. (3) Eq. 5, m = (1/N)|Σ r_ic × v_i|
  with r_ic = c_i − c_group as printed, is not bounded by 1, while the text
  says 0 ≤ m ≤ 1; that holds with unit vectors r_ic. (4) Over which steps
  the plotted p and m of Fig. 4 are averaged.
- **Trial, most literal reading.** d_o and d_a the sums of Eqs. 2 and 3,
  halved and added; the blind cone for orientation and attraction only;
  error: a turn by an angle drawn from N(0, σ) about a uniformly random axis
  perpendicular to the direction; start uniform in a sphere of radius 5 with
  random directions; m with unit vectors. Protocol of Fig. 4: r_o raised
  from 1 to 4 in steps of 0.25 and lowered again, 2000 steps per value, 15
  replicates, p and m averaged over the last 500 steps of each stage.
  Measured against the figure (read off the graph):

  | r_o | up m, trial | up m, Fig. 4 | up p, trial | up p, Fig. 4 | down p, trial | down p, Fig. 4 |
  |---|---|---|---|---|---|---|
  | 1.0 | 0.19 | 0.25 | 0.19 | 0.17 | 0.22 | 0.17 |
  | 1.5 | 0.26 | 0.87 | 0.19 | 0.22 | 0.31 | 0.89 |
  | 2.0 | 0.41 | 0.94 | 0.20 | 0.25 | 0.42 | 0.92 |
  | 2.5 | 0.60 | 0.90 | 0.19 | 0.27 | 0.46 | 0.92 |
  | 3.0 | 0.73 | 0.38 | 0.17 | 0.68 | 0.45 | 0.91 |
  | 3.5 | 0.75 | 0.07 | 0.23 | 0.90 | 0.47 | 0.91 |
  | 4.0 | 0.62 | 0.08 | 0.41 | 0.91 | 0.51 | 0.91 |

  The swarm at r_o = 1 agrees. The rest does not: the rotation about the
  centre grows gradually to 0.75 at r_o = 3.25 to 3.75 instead of jumping to
  0.87 at 1.5; the group has polarised in under half of the runs at r_o = 4
  instead of in all by 3.5; and on the way back about half the runs are
  polarised at every r_o instead of all down to 1.5, so the hysteresis loop
  of the figure, the paper's "collective memory", is not there. A starting
  sphere of radius 10 changes little (up m 0.27, 0.38, 0.55, 0.71, 0.77,
  0.67 at r_o = 1.5, 2, 2.5, 3, 3.5, 4). Running 30 000 steps at one r_o
  from a random start leaves m at 0.2 to 0.4 (r_o = 1.5), 0.2 to 0.5 (2.0)
  and 0.4 to 0.65 (2.5), with and without error, so it is not a matter of
  run length. From random starts (5000 steps, 6 runs) the sequence swarm,
  rotating group, parallel group does appear as r_o grows, but with the
  rotating group at r_o = 2.5 to 3.5 and m at most 0.76.
- **Other readings tried, one at a time** (random starts, 5000 steps, 6
  runs; m at r_o = 1.5, 2.0, 2.5, then p at 4.0): the individual's own
  direction added to d_o: 0.26, 0.39, 0.59; 0.24. The blind cone applied to
  repulsion as well: 0.28, 0.37, 0.63; 0.27. d_o and d_a each scaled to unit
  length before they are averaged: 0.82, 0.91, 0.90; 0.91. With that last
  reading the protocol of Fig. 4 gives up m = 0.85, 0.80, 0.74, 0.77, 0.63,
  0.09 and up p = 0.14, 0.19, 0.26, 0.23, 0.39, 0.88 at r_o = 1.5, 2, 2.5,
  3, 3.5, 4, and down p = 0.88 to 0.91 from 4 down to 1.5, 0.84 at 1.25 and
  0.18 at 1: the torus, the polarised group and the hysteresis loop of the
  figure, with the upward transition to the polarised group about 0.5 later
  than in the figure and the loop closing at 1.25 instead of 1.5.
- **Decision.** The paper's text does not say that d_o and d_a are scaled
  before they are averaged; Eqs. 2 and 3 are printed as plain sums. Taking
  that reading because it fits Fig. 4 would be choosing by fit (D-050). The
  literal reading does not give the paper's central figure. Nothing is in
  the repository; the trial scripts and their output are kept outside it
  (scratch directory `batch15/swarms/trial_PM-119/`).
- **Question for the owner.** Approve the reading "d_o and d_a are scaled to
  unit length before averaging" (it is how the same first author writes the
  rule in a later paper, which was not read for this), together with the
  error as a turn about a random perpendicular axis, a starting sphere of
  the implementers' choice and m with unit vectors; or leave PM-119 blocked.
  With approval the model is about 150 lines on the existing E12 scheduler;
  the neighbour search of `engines/neighbours.py` is two-dimensional and
  periodic and does not apply (three dimensions, open space, at most 100
  individuals in the source).

### 18.D.3 PM-261 Repeat-victimization crime model: implemented; burglar numbers of the hotspot panels of Fig. 3 come out lower

Source read: Short, D'Orsogna, Pasour, Tita, Brantingham, Bertozzi, Chayes,
"A statistical model of criminal behavior", Mathematical Models and Methods
in Applied Sciences 18, Suppl., 1249-1267 (2008): the publisher's proof of
the article (stamped 25 July 2008, journal pagination) on Bertozzi's page at
UCLA (`www.math.ucla.edu/~bertozzi/papers/M3AS-final.pdf`). Read in full (19
pages; Fig. 2 and Eq. 3.23 from page images).

- **What is implemented.** The discrete model of Sec. 2: Eqs. 2.1-2.5 in
  the order of the flowchart of Fig. 2 (all burglars act on the
  attractiveness of the start of the step; then the houses are updated;
  then new burglars are placed), with a uniform A⁰ and Γ. The continuum
  equations of Sec. 3 are not simulated; their equilibrium and linear
  stability results (Eqs. 2.10, 3.19-3.21, 3.23) are in `unde.analytic`.
- **Substrate.** The source's lattice is square with periodic boundaries;
  its rule is written with "the sites neighbouring s" and one coordination
  number z, and it says other arrangements are possible without defining
  one. The engine accepts any undirected, unweighted network in which every
  node has the same number of links and refuses all others: with unequal
  numbers of neighbours Eq. 2.5 has no single z and no rule is given. The
  registry's substrate claim (static, confidence low) is kept in this sense.
- **Registry against source.** The registry's engine (E12), discrete time
  and key parameters (boost θ, decay ω, spread η) agree with the source.
- **Defaults.** η = 0.03, θ = 0.56, Γ = 0.019 (Fig. 3(c), stationary
  hotspots), ω = 1/15, A⁰ = 1/30, δt = 1/100 (Sec. 2.2), all from the
  source. `steps_per_record` = 100 (one recorded step is one day) is the
  implementers' and not a quantity of the model.
- **Two details read here.** "Burglars are also generated at each lattice
  site at a rate Γ": a Poisson number with mean Γ δt per house and step
  (drawn as one Poisson total placed on uniformly drawn houses, which is the
  same). "The number of criminals at each site n_s(0) being, on average,
  equal to n̄": a Poisson number with mean n̄ at every house. Neither is
  stated; with Γ δt of order 10⁻⁴ the first cannot matter, the second only
  affects the first days.
- **A⁰ = 0 is refused.** With A⁰ = 0 a burglar can face neighbours of zero
  attractiveness, for which Eq. 2.3 is 0/0. The source uses A⁰ = 1/30 in its
  simulations and A⁰ = 0 only in the continuum inequality 3.22.
- **Reproduced.** The equilibrium of Eq. 2.10 (mean B within its standard
  error of θΓ/ω; burglars about 2% below n̄, see below). The burglar numbers
  printed in Fig. 3(a) (1619, 1603, 1575 at 10, 365, 730 days) and 3(b)
  (175, 165, 156): three runs here gave 1662, 1632, 1641; 1640, 1593, 1565;
  1609, 1559, 1590 for (a) and 148, 160, 152; 131, 155, 147; 155, 172, 149
  for (b). No hotspots for η = 0.2 and hotspots for η = 0.03, as Eq. 3.19
  says (limit η = 0.114). Eq. 3.23 equals the numerically found peak of the
  growth rate of Eq. 3.17 to seven digits, and λ* = 2π/|k*| converted to
  lattice spacings (one spacing is sqrt(z ω δt) in the units of Eq. 3.8)
  gives the line of Fig. 6: 29.6, 37.1, 42.7 at η = 0.02, 0.04, 0.06, read
  off the graph as 29.5, 37, 43.
- **Not reproduced: burglar numbers of the hotspot panels.** Fig. 3(c)
  prints 1497, 1015, 722 burglars at 15, 50, 730 days. Three runs here gave
  1315, 880, 671; 1392, 964, 652; 1346, 945, 680: about 10% fewer at 15 and
  50 days and 7% fewer at 730 days, where the three runs agree with each
  other to 2%. Fig. 3(d) prints 94, 103, 91; here 84, 76, 81; 71, 76, 71;
  70, 77, 73: about 20% fewer. Each published value is one run. In a steady
  state the burglaries per day are fixed by Γ, so fewer burglars means they
  sit at more attractive houses: the hotspots here are somewhat more
  intense than the published ones. No cause was found; the two readings
  above cannot explain a steady-state difference. Whether the published
  program loops over burglars in a way that lets one act twice in a step,
  or updates houses in place, cannot be told from the text. These numbers
  are not asserted in any test; the model stays because its rule is stated
  in full (D-050).
- **Equilibrium number of burglars.** Eq. 2.10 assumes every burglar faces
  the mean attractiveness. In the simulated homogeneous regime (Fig. 3(a)
  parameters, 64 × 64, six runs) the time-averaged number is about 2% below
  n̄ per house times the houses, because burglars drift towards the houses
  that chance has made more attractive. The test asserts a one-sided 5%
  band and says why; the mean of B, which is exact in expectation, is
  asserted within four standard errors.
- **Hotspot spacing in the discrete model.** The source compares Eq. 3.23
  with its continuum simulations only (Fig. 6). On the 128 × 128 lattice the
  direction-averaged power spectrum of B, averaged over eight runs after 50
  days, peaks at 128/m with m = 6, 4, 3 for η = 0.01, 0.03, 0.06, where
  128/λ* is 5.33, 3.79, 3.00: agreement to the resolution of the lattice
  for the two larger η, and a spacing about 11% shorter than predicted at
  η = 0.01 (21 against 24). Single runs scatter by one in m. The test
  asserts |m − 128/λ*| < 1 and that m falls as η grows.

### 18.D.4 Shared code touched by the package

- `spec.py`: two names added to the models of `AgentRule` (`cucker-smale`,
  `burglary`) and to its docstring. No new rule kind and no new engine: both
  models are `AgentModel` entries of the existing E12 engine.
- New modules: `engines/e12_flock.py`, `models/catalogue_swarms.py`,
  `explain_swarms.py`, `analytic_swarms.py`.
- One-line hooks in `engines/__init__.py`, `explain.py` (import, `how`,
  `hints`, `watch`), `analytic.py`, `models/catalogue.py`, and in
  `api/checks.py` (a `blocking` hook, so that the check before a run refuses
  a network whose nodes have different numbers of links).
- The neighbour search of `engines/neighbours.py` is not used: it is for a
  periodic square box in two dimensions; PM-118 has every bird act on every
  other in open three-dimensional space, and PM-261 takes its neighbours
  from the network.
- No existing test was changed.
- Web interface: both models run from it as it is (PM-118 needs no
  network and a number of birds; PM-261 needs a lattice with periodic
  boundaries, a ring or a random regular network and has no initial
  condition). A map of the attractiveness on the lattice at the end of a run
  is available as node data; showing the birds' positions in three
  dimensions would need a front-end change.
## 18.E markets package

Three models of networks in economics: PM-271, PM-317, PM-200. All three
were implemented from the papers the registry cites, each read from a copy
of the journal's own pages found on a university page. The modules of this
package carry the suffix `markets2` (`catalogue_markets2.py`,
`explain_markets2.py`, `analytic_markets2.py`) because a `markets` package
already exists (section 13 of batch 11).

### 18.E.1 PM-271 Connections model: the source defines payoffs and stability, not a process; what a run does is decided here, for the owner to confirm

- Source read: Jackson, Wolinsky, "A Strategic Model of Social and Economic
  Networks", J. Econ. Theory 71, 44-74 (1996), the journal's pages, from
  a copy on a course page of Carnegie Mellon University
  (`math.cmu.edu/~af1p/Teaching/INFONET/Papers/NetworkGrowth/jackson-wolinsky.pdf`).
  Read: Secs. 1, 2, 3.1 (all of it) and 3.2 up to the proof of
  Proposition 4, and Sec. 5; Fig. 1 and Example 1 from page images. Not
  read: Sec. 4 (the general model) and the appendix.
- What the source defines: the payoff of a player in the symmetric
  connections model (δ to the power of the distance to every other player,
  minus c per own link), pairwise stability and the relation "defeated by"
  (Sec. 2.3), and results on which networks are efficient and which are
  stable. It defines no process by which a network forms; Sec. 2.3 says so in
  words ("we have not formally modeled the procedure through which a graph
  is formed").
- The registry calls the mechanism "agents add or cut links by weighing the
  benefit of indirect connections against the cost of a link", discrete
  time, deterministic. What is implemented: each step looks at one pair of
  players and makes the change to their link that defeats the present
  network, if there is one; the run ends when every pair has been looked at
  since the last change, which is exactly when the network is pairwise
  stable. The test applied to a pair is the source's. Looking at one pair
  per step, and the order of the pairs (parameter `order`: `sweep`, the
  default, in a fixed order, deterministic as in the registry; or `random`),
  are choices made here and marked as chosen. They decide which stable
  network a run ends in, never whether the end is stable. **For the owner:**
  if a run of this kind is not what the registry row means, the model
  should be blocked instead; the payoffs, the stability test and the tests
  of the propositions stand on their own.
- Whether every run ends was not proved here and the source has no such
  statement. A run that does not end stops at the step limit and reports
  `pairwise_stable = 0`. In the runs tried (16 in the verification test,
  8 to 14 players, both orders; three of 30 players with reach 2) all ended
  by themselves.
- Defaults: δ = 0.9 and c = 1 are the values of the source's Example 1.
  With them (c > δ) small or sparse starting networks lose all their links:
  a ring of 6, a star of 6 and the empty network of 6 all end with no links.
  The 16-player network of the example is stable and stays as it is.
  `reach` = 0 (no truncation) and `order` are chosen.
- Registry row: engine E12 as implemented. Substrates "static, adaptive":
  the model takes a static network as the starting set of links and changes
  it itself; the adaptive substrate (networks that change by a rule of
  their own) is not used. "State type: binary" fits the links, not the
  nodes; nodes have no state.
- Misprint in the source, Sec. 3.1.1: the symmetric model is introduced with
  "w_ii = 1 for all j ≠ i and w_ij = 0", the indices exchanged; it must be
  w_ij = 1 for j ≠ i and w_ii = 0, as the formulas that follow use.
- Checked: payoffs by hand; Example 1 (value of the 16-player network and
  of the star as printed, u_12 = 0.13 and u_26 = -0.17 as printed, the
  network pairwise stable); Propositions 1 and 2 by listing every network
  of up to 6 players with a separate computation; the remark on lines and
  circles of four players; Proposition 3 for the truncated model by listing
  every network of 6 players. Proposition 2 (iv) is empty for δ = 0.9 at
  six players or fewer (nothing with links is stable above c = δ), so it is
  also checked at δ = 0.5, c = 0.53, where the circle is stable.
- Not implemented: the co-author model (Sec. 3.2), the general model with
  side payments and allocation rules (Sec. 4), the asymmetric version with
  weights w_ij and costs c_ij.

### 18.E.2 PM-317 Job-contact network: rule stated in full; the printed simulation numbers are not reproduced at the stated parameter values

- Source read: Calvó-Armengol, Jackson, "The Effects of Social Networks on
  Employment and Inequality", Am. Econ. Rev. 94(3), 426-454 (2004), the
  journal's pages, from a copy on a course page of New York University
  (`pages.nyu.edu/debraj/Courses/NewRes05/Papers/CalvoJackson.pdf`). The
  journal's own site answered the PDF request with a refusal (HTTP 403) and
  was not tried again. Read: the introduction and Secs. I to III with their
  figures from page images. Not read: Sec. IV (dropping out of the labour
  market), Sec. V, the conclusion, the appendix.
- The rule of Sec. I is stated in full and is implemented as written. Two
  readings were needed: (a) an agent with several offers in a period takes
  one job; (b) the breakup at the end of a period applies to everybody
  employed then, the newly hired included. Reading (b) is fixed by the
  source's only analytic number: an agent without contacts is unemployed
  13.2 per cent of the time, which is b / (b + a (1 - b)) = 0.1322; sparing
  the newly hired gives 0.1304.
- **Not reproduced.** The source's other numbers (Figs. 2, 3 and 5,
  Example 3) are from its authors' simulations ("hundreds of thousands" of
  periods, footnote 8) with a = 0.100, b = 0.015. The exact Markov chain of
  the stated rule at those values gives lower unemployment throughout:

  | network (agent) | printed | exact, a = 0.100, b = 0.015 | exact, a = 100/1001, b = 16/1001 |
  |---|---|---|---|
  | two linked agents | 0.083 | 0.0786 | 0.0837 |
  | circle of 4 | 0.063 | 0.0568 | 0.0606 |
  | complete, 4 | 0.050 | 0.0466 | 0.0499 |
  | circle of 8 | 0.060 | 0.0565 | 0.0604 |
  | complete, 8 | 0.030 | 0.0291 | 0.0312 |
  | bridge network, agents 1 / 2 / 3 | 0.047 / 0.048 / 0.050 | 0.0453 / 0.0457 / 0.0460 | 0.0485 / 0.0489 / 0.0492 |
  | circle of 8 with diameters | 0.048 | 0.0453 | 0.0484 |

  The standard error of a time average over 300,000 periods is about 0.001
  to 0.0015 for these networks (computed from the chain), so the printed
  numbers are 3 to 6 standard errors above the exact ones. The engine
  itself agrees with the exact chain (long runs, every agent, within 4.5
  standard errors).
- A possible explanation, not established: the authors' simulation program
  (Maple worksheets in `labornetworks.zip` on the second author's Stanford
  page) could be extracted as text only in part. As far as it could be
  read, it draws whole numbers from 0 to 1000 and compares them with
  1000 - 100 and with 15 by strict inequalities, which gives an arrival
  probability of 100/1001 and a breakup probability of 16/1001 = 0.01598
  instead of 0.015. With those two values the exact chain gives the last
  column, which agrees with every printed number within its rounding plus
  three standard errors of a simulation of 200,000 periods (the circle of 4
  and the complete network of 8 are each about two standard errors off).
  The reading of the worksheet may be wrong; only the agreement of the
  numbers is a fact. The model's defaults stay at the stated 0.100 and
  0.015.
- What is asserted in the tests: the 13.2 per cent; the orderings the
  source reads off its numbers (they hold in the exact chain at the stated
  values); the printed numbers only at the two values above, with the
  tolerance just described. The printed correlations (called "only
  moderately accurate" by the source) and Table 1 are not asserted. The
  exact correlations at the stated values are 0.052 (two linked agents;
  printed 0.041), 0.021 and 0.019 (circle of 4; printed 0.025 and 0.019),
  0.028 (complete, 4; printed 0.025).
- Fig. 5: the lower of its two networks could not be recovered from the
  page image with certainty and is not used.
- Not implemented: the drop-out decision of Sec. IV (a game on top of this
  process), wages (Sec. V and the general model of the appendix).
- Registry row agrees (E1, binary, discrete, stochastic, static network).
  A run has no end; the default limit of 100 periods is the length of the
  source's Figs. 7 and 8.

### 18.E.3 PM-200 Rate-control fluid model: implemented; the network is given as routes and resources; the worked example rests at 1.016, printed as 1.0

- Source read: Kelly, Maulloo, Tan, "Rate control for communication
  networks: shadow prices, proportional fairness and stability", J. Oper.
  Res. Soc. 49, 237-252 (1998), the journal's pages, from the first
  author's page at the University of Cambridge
  (`statslab.cam.ac.uk/~frank/rate.pdf`). Read in full as text; Eqs. 5-7,
  9, 40-42, the matrices Σ1 and Σ2 and Fig. 1 checked on page images.
- Implemented: the primal algorithm (Eqs. 5-6) and the dual algorithm
  (Eqs. 9-10, variant `dual`), on the existing differential-equation engine
  E4. Not implemented: the versions with random feedback, with time lags
  and with routing choice, and the users' own choice of w_r (the "utility
  functions" of the registry's key parameters: in the source the
  willingness to pay w_r is fixed while the algorithm runs, and the
  utilities enter only through the choice of w_r, Sec. 2). The source's
  Figs. 2-4 (lagged and stochastic systems) and the critical gain of the
  lagged system are therefore not reproduced; the covariance matrices of
  the stochastic system are computed in closed form (Eqs. 19-24) and agree
  with the printed Σ1 and Σ2 to the printed digits.
- How a network is given: the source's network is a set of resources and a
  set of routes, each route a subset of the resources. Here it is a
  two-sided network: a node is a resource or a route, and a link means "the
  route uses the resource". Parameter `resources` says how many of the
  first nodes are resources; 0 (default, chosen) finds the two sides from
  the links. A ring of 8 nodes is the source's four-node example (Fig. 1).
  A network with a link inside one side is refused. This is a convention of
  this implementation, for the owner to confirm.
- Defaults from the source's worked example (Sec. 7): κ = 0.01,
  w = 0.0002, the price of Eq. 40 with N = 128 and a slot of length 50, per-route supply with a = 1 for the
  dual. Chosen: capacity 1 and ε = 0.1 for the capacity price (used only
  when that price is selected), the starting value 0.5 for every rate or
  price, `resources` = 0.
- Worked example: the source says the rates rest at "x = 1.0" with price
  "0.0001" per resource. The rest point of Eq. 5 with the printed price
  function and values is x = 1.0157, μ = 0.0000985 (Eq. 40, N = 128) and
  x = 1.0137, μ = 0.0000987 (Eq. 41, N = 125); both round to the printed
  values. The price of Eq. 40 at a load of exactly 2 is 0.0000606, not
  0.0001. Recorded as rounding in the source, not as a disagreement.
- Run time and scale: with κ = 0.01 and w = 0.0002 the rates move by
  0.000002 per time unit; from the default start the four-node example is
  at rest by about time 500,000. A run needs a time limit.
- Registry row agrees (E4, continuous, deterministic, static network).

### 18.E.4 Shared code touched by the package

- `spec.py`: the differential-equation rule accepts two more systems
  (`rate-control-primal`, `rate-control-dual`), the agent rule one more
  model (`pairwise-link-formation`); one new rule kind, `job-contact`, and
  its entry in the rule union.
- `engines/e12_agent.py`: an agent model may now return events with a run
  (optional field `events`); used here for the links at the end.
- New modules: `engines/e4_ratecontrol.py`, `engines/e1_jobs.py`,
  `engines/e12_formation.py`, `models/catalogue_markets2.py`,
  `explain_markets2.py`, `analytic_markets2.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py` and `api/checks.py`.
- The web interface needs no change to run the models. Two things it does
  not show: for PM-200 a network must be two-sided (a ring with an even
  number of nodes works; there is no generator for routes over a given
  network), and per-route values of w are typed as a list in node order;
  for PM-271 the links at the end are returned with the result but the
  live view shows the series only, not the changing network.
## 18.B evolution package

Three rows: PM-057 (evolutionary graph theory, engine E1), PM-274 (image
scoring, engine E1) and PM-054 (replicator–mutator, engine E4). All three
were implemented; none is blocked. Each source was read in full from a copy
fetched by a plain request: PM-057 as the authors' manuscript with its
supplementary notes, PM-274 as the authors' institute report that contains
the paper, PM-054 as the published article. The publishers' pages
(nature.com, science.org) answered with a paywall or a refusal and were not
used further; two copies on a Harvard programme page were refused (403) and
were not pursued.

### 18.B.1 Module names: the package name was taken

`catalogue_evolution.py`, `explain_evolution.py`, `analytic_evolution.py`
and `tests/verification/test_batch11_evolution.py` already exist (batch 11:
PM-286, PM-210, PM-209). The modules of this package therefore carry the
suffix `evolution2`: `models/catalogue_evolution2.py`,
`explain_evolution2.py`, `analytic_evolution2.py`,
`tests/verification/test_batch15_evolution2.py`,
`tests/unit/test_api_batch15_evolution2.py`. The earlier files were not
changed.

### 18.B.2 PM-057 Evolutionary graph theory: source, registry, what is left out

Source read: Lieberman, Hauert, Nowak, "Evolutionary dynamics on graphs",
Nature 433, 312–316 (2005), as the authors' manuscript with Supplementary
Notes (28 pages), from the course archive of the last author's course at
https://legacy-www.math.harvard.edu/archive/153_fall_04/Additional_reading_material/evolutionary%20graph%20theory.pdf.
All pages read.

- **Rule.** Stated in full: an individual is chosen in proportion to
  fitness and its offspring replaces the neighbour reached along link i→j
  with probability w_ij (parameter `update` = `vertex`); or, for any
  non-negative weights, a link is chosen in proportion to its weight times
  the fitness at its tail (`update` = `edge`).
- **Registry.** Mechanism and key parameters agree with the source. The row
  claims a higher-order substrate; the source defines weighted directed
  graphs only, and only the static substrate is implemented. The
  source-access list had no open copy for this row.
- **Not implemented.** Games on graphs (the directed cycle with four
  orientations, the source's Fig. 5) and the remark on death–birth updating.
  The super-star, funnel and metafunnel have no generator; they can be
  uploaded as edge lists.
- **Self-loops.** The substrate drops links from a node to itself, so a
  matrix W with a non-zero diagonal cannot be run.
- **Checks.** Simulation against the exact chain over all 2^N arrangements
  (own calculation) on small weighted directed graphs for both update forms;
  Eq. 1 on circulations; fixation probability 1/N on one-rooted graphs and 0
  with several roots; the star of Fig. 4a (exact values 0.18186, 0.17027,
  0.17322, 0.17352 for N = 10, 100, 1000, 10000 against Eq. 2 with K = 2,
  0.17355, and the points of the figure).

### 18.B.3 PM-057: the curves of Fig. 4b are not reproduced in size

Fig. 4b plots the amplification factor K of "scalefree graphs with 100
vertices and an average connectivity of 2m" against r. The source does not
say how the graphs were grown, whether they are directed, how many graphs
were used or where the mutant starts. With undirected preferential-
attachment graphs (`barabasi_albert(100, m)`), the mutant on a random
vertex, six graphs and 4000 runs per graph and point, K was measured as:

| m | r = 1.25 | r = 2.4 | r = 5 | r = 10 |
|---|---|---|---|---|
| 1, measured | 1.361 | 1.164 | 1.079 | 1.041 |
| 1, read from the figure | 1.71 | 1.57 | 1.41 | 1.26 |
| 2, measured | 1.144 | 1.063 | 1.047 | 1.022 |
| 2, read from the figure | 1.36 | 1.235 | 1.14 | 1.06 |
| 3, measured | 1.107 | 1.055 | 1.037 | 1.007 |
| 3, read from the figure | 1.145 | 1.075 | 1.04 | 1.02 |

What the text claims holds: K is above 1, largest for r near 1, falls
towards 1 as r grows, and falls with m. The sizes for m = 1 and 2 do not
agree. The model's rule is stated in full, so the model stays; the test
asserts the claims in kind only and the published curves are not asserted.
The super-star points of Fig. 4a (K = 3 and K = 4) were not checked: the
source does not give the numbers of leaves and loops used for them.

### 18.B.4 PM-274 Image scoring: source, registry, rules the source leaves open

Source read: Nowak, Sigmund, "Evolution of indirect reciprocity by image
scoring", Nature 393, 573–577 (1998), as the authors' IIASA Interim Report
IR-98-040 (https://pure.iiasa.ac.at/id/eprint/5608/1/IR-98-040.pdf), whose
first part (pages 1–11, with Methods and Figs 1–4) is this paper. That part
was read in full; Figs 2 and 3 also as page images. The second part of the
report is a different paper ("The dynamics of indirect reciprocity") and was
not used.

- **Registry.** The row claims a static network. The source has none: donor
  and recipient are drawn from the whole population. The model runs without
  a network. Key parameters agree. The source-access list had no open copy.
- **Left open by the source, and the reading taken.**
  1. "To avoid negative payoffs we add 0.1 in each interaction": to whom is
     not said. Parameter `baseline_to` offers both players or the donor
     only. Trial runs of the Fig. 2 case (n = 100, m = 300, mutation 0.001,
     10^7 generations) gave for the frequencies of k = −5 … 6: both players
     0.027, 0.040, 0.084, 0.169, 0.175, 0.213, 0.004, 0.004, 0.009, 0.066,
     0.099, 0.110 (share of k ≤ 0: 0.709); donor only 0.026, 0.035, 0.073,
     0.163, 0.171, 0.174, 0.004, 0.005, 0.010, 0.088, 0.115, 0.137 (0.642).
     Read from Fig. 2c: about 0.025, 0.035, 0.075, 0.16, 0.175, 0.215, 0, 0,
     0.005, 0.065, 0.105, 0.115 (about 0.69). "Both" is the default.
  2. Scores "range from −5 to +5": a score at the end of the range stays
     there.
  3. "Players leave offspring in proportion to their payoff": each of the n
     offspring is drawn independently with probability proportional to
     payoff.
  4. Fig. 3, "each interaction is observed by 10 randomly chosen
     individuals" (text: "on average 10"): every agent other than donor and
     recipient observes independently with probability 10/(n − 2); the
     recipient always observes; an agent without information takes the score
     to be 0 (this last point is stated).
- **Central results with these readings.** Fig. 3 gives the share of
  cooperative strategies (k ≤ 0) as 90%, 47% and 18% for n = 20, 50, 100.
  Trial runs (2·10^6, 10^6 and 5·10^5 generations) gave 92.7%, 45.8% and
  19.1%. The Fig. 1 case (m = 125, no mutation) ends with one strategy; in
  one run it was k = 0 after 70 generations.
- **Not implemented.** Fig. 4: strategies that look at their own score as
  well as the recipient's.

### 18.B.5 PM-274: payoff levels of Fig. 2b and the starting point of the "universal constant"

- **Fig. 2b.** The panel shows the average payoff per individual over time
  for m = 300, with a level of about 4.45 while the population cooperates
  and about 1.0 while it defects. With n = 100, m = 300, b = 1, c = 0.1 and
  0.1 added, full cooperation gives 300·(0.9 + 0.2)/100 = 3.3 (0.1 to both)
  or 3.0 (donor only), and full defection 0.6 or 0.3. Neither reading gives
  the levels of the figure. The frequencies of Fig. 2c are reproduced (see
  18.B.4), so the scale of panel b is recorded as a discrepancy and not
  asserted.
- **Methods, the constant 0.7380294688360.** The source says that in the
  limit of many rounds the frequency of helped interactions among
  discriminators approaches this constant "for all" starting compositions.
  Iterating the Methods' own equations reproduces the number
  (0.738029468836018) when the group with score −1 starts with a share and
  the others start with a very high score (0.7380294688360 with the others
  at score 200; 0.73797 at 20, 0.726 at 5, 0.642 at 1, 0.5 at 0). The source does not state the starting scores. The function
  `image_score_cooperation_limit` documents the starting point it uses.
  The other Methods formulas agree with direct iteration to rounding; no
  misprint was found.

### 18.B.6 PM-054 Replicator–mutator: source, registry, what is left out

Source read: Nowak, Komarova, Niyogi, "Evolution of universal grammar",
Science 291, 114–118 (2001), the published article in the copy at
https://langev.com/pdf/nowak01evolutionOf.pdf (journal pages 114–118). All
of it read.

- **Rule.** Eq. 1 with F_ij = (a_ij + a_ji)/2 and the matrix Q given
  directly, by one accuracy q (Q_ii = q, the rest spread evenly), or by the
  source's memoryless or batch learner after b sentences. A new system of
  engine E4 (`replicator-mutator`); no new rule kind.
- **Registry.** The row lists no substrate and the key parameters "payoff
  matrix, mutation matrix"; this agrees with the source. The source-access
  list had no open copy.
- **Memoryless learner for unequal a_ij.** The source describes the
  algorithm and prints the accuracy for equal a_ij only. The matrix Q is
  computed from the algorithm as described: the learner starts with a
  uniformly chosen grammar; a sentence of teacher k fits hypothesis i with
  probability a_ki; otherwise the learner jumps to one of the other n − 1
  grammars, chosen uniformly.
- **Batch learner.** The source gives the accuracy "in a generic case" for
  equal a_ij; it is offered for one number a only.
- **Not implemented.** Grammars of different fitness, and the competition
  between universal grammars (Fig. 3), which uses an equation the paper
  cites from its note 34 without writing it out.
- **Limit on n.** At most 100 types (the matrices have n² entries and a run
  records n series).

### 18.B.7 PM-054: closed forms hold for many grammars; one caption statement is imprecise

- The source's X = (q/2)(1 ± √D), q1 = 2√a/(1 + √a) and
  q2 = 1 − (1 − a)/(na) are stated for n ≫ 1/a. For Fig. 1's own values
  (n = 10, a = 1/2) the exact finite-n numbers differ: at q = 0.95 the
  dominant share is 0.89337 (engine and exact root) against 0.89408 from
  the closed form, and the uniform state loses stability at q = 0.925
  against 0.9. The tests compare the engine with the exact finite-n values
  and the closed forms with their large-n limit.
- The memoryless learner's accuracy 1 − [1 − (1 − a)/n]^b is likewise the
  n ≫ 1 form; the exact value is 1 − (1 − 1/n)(1 − (1 − a)/(n − 1))^b
  (n = 200, b = 500: 0.71716 against 0.71394).
- Fig. 1 caption: "In the limit where q approaches 1, the frequency of the
  most common grammar is simply given by q and grammatical coherence is
  given by q²." From the caption's own formula, X ≈ 1 − (1 − q)/(1 − a)
  near q = 1, which equals q only for a → 0. Recorded as an imprecision of
  the caption; the equation is unaffected.
- Fig. 2: "exactly n stable one-grammar solutions if b is large enough and
  a_ij < 1". How large depends on the largest a_ij. In three random tables
  of 20 grammars (largest off-diagonal entries 0.997, 0.999, 0.99996),
  18, 19 and 19 grammars keep a share above 0.9 with b = 2000 and all 20
  with b = 10^6. The first one-grammar states appeared between b = 60 and
  b = 100 in five tables (the source: about 3.5n = 70).

### 18.B.8 Shared code touched by the package

- `spec.py`: two new rule kinds, `graph-selection` and `image-scoring`, and
  their entries in the rule union; `replicator-mutator` added to the
  systems of the existing `ode` rule.
- New modules: `engines/e1_selection.py`, `engines/e4_mutation.py`,
  `models/catalogue_evolution2.py`, `explain_evolution2.py`,
  `analytic_evolution2.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- The web interface needs no change to run the models. PM-057 takes a
  network (directed and weighted uploads work) and initial nodes; PM-274 and
  PM-054 run without a network; PM-054 needs a time limit. The table a_ij
  and the matrix Q of PM-054 are typed as a list of n² numbers, which is
  impractical beyond a few types.

## 19. Found while extending the catalogue (batch 16)

## 19.C control package

Three rows: PM-110 (Signed consensus, engine E3), PM-297 (Kalman consensus
filter, engine E3) and PM-300 (Distributed Bellman-Ford, engine E3). PM-300
was implemented. PM-110 and PM-297 are blocked: no copy of either source
could be read. The source-access list had no open copy for any of the
three. All requests were plain requests made on 2026-12-13.

### 19.C.1 PM-300 Distributed Bellman-Ford: implemented; the timing of events and the stopping rule are chosen here

Source read: Bertsekas, "Distributed Dynamic Programming", IEEE Transactions
on Automatic Control AC-27(3), 610-616 (1982), the scan of the published
article on the author's MIT page
(https://web.mit.edu/dimitrib/www/DistDP.pdf, linked from his publication
list), in full, all seven pages. The text layer of the scan is poor
(equations 6 and 8 are missing from it), so the prose was read from the
text layer and every equation from the page images. The publisher's page
was not requested.

- **Rule.** The source's algorithm (Sec. III) for its Example 1 (shortest
  paths to one node). Node i holds its own estimate and one buffer per
  out-neighbour. A transmission from j to i copies j's estimate into i's
  buffer (Eq. 12); a computation at i sets its estimate to the smallest of
  (link length + buffered estimate) over its out-neighbours, 0 at the
  destination (Eqs. 8, 13, 14). Link lengths are the link weights (1 without
  weights) and must be positive.
- **Chosen here (the source leaves them free on purpose).** The source
  allows any timing with a bound P such that every interval of length P
  holds a computation at every node and a transmission on every link
  (Assumption 1). Here time is counted in rounds; in a round every link
  transmits once and every node computes once, either all transmissions
  first and then all computations (`synchronous`, the default: one round is
  one application of the mapping T) or in a uniformly random order
  (`random`). Both satisfy Assumption 1 with P = two rounds. Events are
  instantaneous; the source lets them take time and overlap. The stopping
  rule (every buffer current and no computation would change anything) is
  ours; the source states only that such a time exists (Proposition 2).
- **Starts.** The source allows any start between 0 everywhere (Eq. 17a)
  and infinity except 0 at the destination (Eq. 17b). These two extremes are
  offered (`zero`, `infinite`); starts in between are not.
- **Registry against source.** The row says "sets its distance to the best
  of its neighbours' distances plus the link cost": the same rule. It names
  "update order" as a key parameter (offered as `order`), files the model
  as deterministic (true for `synchronous`; `random` depends on the seed)
  and claims temporal networks, which the source does not define (it only
  remarks that the weak conditions on the start help when the problem data
  change); only static networks are implemented. The source's subject is
  general dynamic programming; shortest paths are its Example 1, which it
  says is "essentially the same as the routing algorithm originally
  implemented in the ARPANET in 1969".
- **Outside the source's assumptions.** The source assumes every node has
  a path to the destination. Without it: from `infinite` such nodes keep
  an infinite estimate and the run ends; from `zero` their estimates grow
  for ever and the run stops at the step limit. A node without
  out-neighbours gets an infinite estimate (the smallest of nothing). This
  behaviour is what the source's formulas give; the source does not
  discuss it.
- **A small imprecision in the source, not an error.** The proof of
  Proposition 2 says T^k of the upper start equals the distances "for
  k ≥ n"; n − 1 rounds are enough (a shortest path has at most n − 1
  links). The test asserts the exact count (the largest number of links on
  a shortest path) and that it is at most n − 1, which is consistent with
  the printed bound.
- **Checks.** Three synchronous rounds from each start on a four-node
  weighted network by hand; single events in a chosen order by hand; final
  estimates against Dijkstra's algorithm of networkx and against a listing
  of all paths, for both orders, both starts, directed and undirected
  networks; k synchronous rounds from infinity against a listing of all
  paths of at most k links, and from zero against a listing of all walks of
  k links; the two-sided bound of Eq. 21 with the monotonicity of Eqs.
  24-28 under the random order; the number of rounds from zero on a
  three-node chain, ceil(far/near) + 1 (worked out in the test), against
  two rounds from infinity; the next hops as shortest routes (Proposition
  3); nodes without a path and refusals. The source has no simulation and
  prints no number that could be compared.
- **Run time.** One run on a random regular network of 60 nodes with 3
  links each: 15 ms (8 rounds); 10,000 nodes with 4 links each: 36 ms
  (`synchronous`, `infinite`, 11 rounds) and 51 ms (`random`, `zero`, 20
  rounds). Measured once, while other tests were running on the machine.
- **For the owner.** Whether the default order should be `random` (the
  source's subject is the asynchronous algorithm) rather than
  `synchronous` (the registry's "deterministic").

### 19.C.2 PM-110 Signed consensus: blocked

- The registry's source is Altafini, "Consensus Problems on Networks With
  Antagonistic Interactions", IEEE Transactions on Automatic Control 58(4),
  935-946 (2013), doi 10.1109/TAC.2012.2224251. `source_access.json` lists
  it as closed with no open copy.
- Access:
  - OpenAlex and Semantic Scholar: closed. OpenAlex names one repository
    record, iris.sissa.it handle 20.500.11767/30106; its page was fetched
    and has no file attached.
  - arXiv: no author listing found for the paper (the address tried for
    the author's listing answered 404; a search returned no arXiv copy of
    this paper).
  - The author's own copy: a web search names
    users.isy.liu.se/en/rt/claal20/Publications/bipartite_consensus.pdf
    (also under people.isy.liu.se). Both hosts are outside the network
    domains allowed to the build session: the proxy answered 502 and the
    name did not resolve. Nothing was tried to get round that.
  - people.sissa.it/~altafini/papers/ answered 404.
  - The other texts a search returned are later papers about the model
    (different papers, not approved as sources).
- Nothing was implemented and no rule was taken from memory or from the
  later papers.
- For the owner: with users.isy.liu.se allowed in the session's network
  settings, or the file supplied, the model can be added to engine E3 (a
  linear flow with the signed Laplacian).

### 19.C.3 PM-297 Kalman consensus filter: blocked

- The registry's source is Olfati-Saber, "Distributed Kalman Filtering for
  Sensor Networks", Proc. 46th IEEE Conference on Decision and Control
  (2007), 5492-5498, doi 10.1109/CDC.2007.4434303. `source_access.json`
  lists it as closed with no open copy.
- Access:
  - OpenAlex, Semantic Scholar and CORE: closed, no repository copy with
    full text.
  - The author's former pages at Dartmouth (engineering.dartmouth.edu,
    thayer.dartmouth.edu, www.dartmouth.edu/~olfati) answered 404 for each
    address tried.
  - citeseerx.ist.psu.edu could not be reached (connection reset; a second
    address answered with a redirect to an archive snapshot, which was not
    followed).
  - Two web searches returned: the author's 2005 conference paper
    "Distributed Kalman Filter with Embedded Consensus Filters", a book
    chapter with a similar title, slides of a reading group about the
    paper, and later papers. These are different texts, not approved as
    sources.
- Nothing was implemented and no rule was taken from memory or from those
  texts.
- For the owner: with the paper supplied, its Kalman-consensus filter
  would be a new rule kind on engine E3 (a target process, noisy
  measurements per node, and the consensus term on the estimates).

### 19.C.4 Shared code touched by the package

- `spec.py`: one new rule kind, `distributed-shortest-path` (class
  `DistributedShortestPathRule`), and its entry in the rule union.
- New modules: `engines/e3_distance.py`, `models/catalogue_control.py`,
  `explain_control.py`, `analytic_control.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`, `api/checks.py`.
- Why a new rule kind and not the existing linear rule of E3: the update
  is a minimum over neighbours, not a weighted sum, and the state holds a
  buffer per link besides the value per node, with transmissions and
  computations as separate events.
- The web interface needs no change to run the model: its parameters are
  one node number and two choices, and it has no initial condition to set.
## 19.A culture package

Three rows: PM-050 (Axelrod's culture model, engine E1), PM-021
(absolute-threshold contagion, engine E2) and PM-113 (Schelling's
segregation model, engine E12). All three were implemented; none is blocked.
All three DOIs are closed at the publisher. Each source was read from a copy
of the published article fetched by a plain request: PM-050 from the
author's own page, PM-021 from the first author's research group's page,
PM-113 from a university course page (not the author's own copy; see
19.A.3).

### 19.A.1 PM-050 Axelrod: source, registry, what was and was not reproduced

Source read: R. Axelrod, "The Dissemination of Culture: A Model with Local
Convergence and Global Polarization", Journal of Conflict Resolution 41(2),
203–226 (1997), the published article as the scan at
http://www-personal.umich.edu/~axe/research/Dissemination.pdf. The file has
no text layer; all 25 pages were read as page images.

- **Rule.** Stated in full (the two steps of an event and footnote 4): pick
  a site at random and one of its neighbours at random; pick a feature at
  random; if the two agree on it and differ on some other feature, the site
  takes the neighbour's trait on one of the features on which they differ,
  chosen at random. Only the chosen site changes; one event at a time.
- **Engine.** No existing rule kind holds a vector of traits per node. A
  new rule kind `feature-copy` and a stepped engine
  (`engines/e1_culture.py`) were added; one step is N events. A run ends
  when no pair of neighbours can still interact.
- **Registry.** Mechanism and key parameters (F, q) agree with the source.
  The row claims an adaptive substrate; the source has fixed sites only, and
  only the static substrate is implemented. The source's territory is a
  square grid with sides and corners; `lattice([10, 10], periodic=False)` is
  its 10 × 10 territory. Its neighbourhoods of 8 and 12 sites have no
  generator here and were not tested.
- **Table 2** (average number of stable regions, 10 × 10 sites, ten runs
  per cell). Measured over 200 runs per cell: 1.04, 4.08 (s.e. 0.17), 19.27
  (s.e. 0.67) / 1.00, 1.04, 1.52 / 1.00, 1.00, 1.04; the source: 1.0, 3.2,
  20.0 / 1.0, 1.0, 1.4 / 1.0, 1.0, 1.2. With ten runs per cell the source's
  numbers have a standard error of about 0.8 (5 features, 10 traits) and
  about 3 (5 features, 15 traits); the test compares each cell within three
  standard errors of the difference between a ten-run and a 200-run mean.
  The cell 3.2 against 4.08 is the largest difference, about one standard
  error of a ten-run mean.
- **The 100 runs with 5 features and 10 traits.** The source: median 3
  stable regions, 14% of runs with one region, 10% with more than six.
  Measured (200 runs): median 4, 12.5% with one region, 14% with more than
  six. The median differs by one; not asserted.
- **Fig. 2** (territory size, 5 features, 15 traits). Measured mean number
  of stable regions: 2.8 (2 × 2), 9.95 (5 × 5), 21.3 (10 × 10), 22.2
  (12 × 12), 20.1 (15 × 15), 16.7 (20 × 20), 9.2 (32 × 32), 4.7 (s.e. 0.5,
  50 × 50). The source: a peak of about 23 at 12 × 12, about 10 at 32 × 32
  and about 6 at 50 × 50. The shape and the place of the peak agree.
- **Time to stability.** 32 × 32 sites: 8,658 events per site (s.e. 375,
  40 runs) against the source's 10,036; 50 × 50: 27,177 (s.e. 1,220, 10
  runs) against 25,900. The first differs by 3.7 standard errors of this
  measurement; the source gives no error for its own mean over ten runs.
  Recorded as not reproduced closely; not asserted in a test.
- **Exact checks.** A chain of three sites with two features of two
  traits (64 states), built from the two steps of the source's main text
  and solved exactly for the final patterns and the mean number of events,
  and the boundary walk of Table 3 solved exactly (probability 0.7 that
  the larger dialect wins), agree with simulation (6,000 runs each, four
  standard errors).
- **Left out.** Cultural drift, terrain, mobility and the other extensions
  of the source's last section; the source names them without defining
  them.

### 19.A.2 PM-021 Absolute-threshold contagion: source, registry, Fig. 5 not reproduced

Source read: D. Centola, M. Macy, "Complex Contagions and the Weakness of
Long Ties", American Journal of Sociology 113(3), 702–734 (2007), the
published article (33 pages) from
https://ndg.asc.upenn.edu/wp-content/uploads/2016/04/Centola-Macy-2007-AJS.pdf.
All pages read as text; Figs. 3–5 were read from their captions and the
text, not as images.

- **Rule.** Stated in full: a node becomes active when at least a of its
  neighbours are active and stays active. Implemented as a setting of the
  existing activation rule (`threshold_counts`: the threshold is a number
  of neighbours, not a share), plus an option that makes the start "the
  chosen node and all its neighbours" (p. 719). No new engine.
- **Order of updating (differs from the source).** The source updates the
  inactive nodes one at a time in random order. The E2 engine activates in
  synchronous rounds. Because activation is monotone, the final active set
  is the same for every order (tested against a random-order closure
  written in the test), so cascade sizes and frequencies are the source's;
  the number of rounds is not the source's number of time steps.
- **Registry.** The mechanism text says "bootstrap percolation": the source
  does not use the term, and the rule is the same. The key parameter is
  called k in the registry and a in the source; the parameter is named a.
  "Deterministic" is right for the rule; the source's results are over
  random networks and random seeds. The row claims multilayer and
  higher-order substrates; the source has neither, and only the static
  substrate is implemented.
- **Reproduced exactly.** On ring lattices of degree 4, 6, 10 the contagion
  passes if and only if a ≤ z/2 (the source's limit; Eq. 6 gives the share
  of ties that may be rewired). On Moore lattices with r = 1, 2, 3 it
  spreads at a = 3, 9, 19 and stalls at one more (footnote 15, a_c = 2r² + 1).
- **Fig. 5 not reproduced in its numbers.** The source rewires a Moore
  lattice (N = 40,000, z = 8) keeping all degrees, by a method it gives
  only by reference (Maslov and Sneppen 2002), and reports that
  propagation fails above a share of rewired ties of about 0.1 for a = 2
  and about 0.03 for a = 3. With a rewiring written for the test (p·E/2
  swaps of the ends of two random ties, refusing self-links and double
  links; 20 networks per point): a = 2 succeeds in every run up to
  p = 0.3, in 95% at 0.4, 80% at 0.5 and in none from 0.6; a = 3 in every
  run up to 0.06, 90% at 0.1, 50% at 0.15 and none from 0.2. The critical
  shares are about five times the source's. Possible reasons, none
  confirmed: how the source counts "p" against swaps, and its limit on
  the running time. What does agree: cascades reach everything or almost
  nothing (no partial cascades seen), the number of rounds first falls
  (190 without rewiring to 41 at p = 0.3) and then rises (59 at p = 0.5)
  before propagation fails, and a = 3 fails sooner than a = 2. The test
  asserts these qualitative statements on a lattice of 10,000 nodes (8
  networks per point) and does not assert the source's critical values. No generator for the rewiring was
  added to the library.
- **Left out.** The robustness variants (heterogeneous and changing
  thresholds, probabilistic activation, unequal influence, weak random
  ties, heterogeneous degree) are not implemented, except that a may be
  given per node.

### 19.A.3 PM-113 Schelling segregation: open rules, the printed Fig. 7, for the owner to confirm

Source read: T. C. Schelling, "Dynamic Models of Segregation", Journal of
Mathematical Sociology 1, 143–186 (1971), as the scan of the printed
article at
https://www.stat.berkeley.edu/~aldous/157/Papers/Schelling_Seg_Models.pdf.
This is a course page, not the author's or the publisher's copy; it is the
same article. The scan's text layer is unusable; pp. 143–175 were read as
page images (the linear model, the area model that is implemented, and the
first part of the bounded-neighbourhood model). Pp. 176–186 (the rest of
the bounded-neighbourhood model and "tipping", a different model without
locations) were not read. The spec is marked `read="sections"`.

- **Rule as the source states it** (pp. 154–158): a board of 13 rows and
  16 columns, each square vacant or holding a star or a zero; the
  neighbourhood is the eight surrounding squares (fewer at sides and
  corners); an individual is discontent when the number of like neighbours
  is below what it demands for its number of neighbours (demand for half:
  1, 1, 2, 2, 3, 3, 4, 4 of 1 to 8 neighbours); a discontent individual
  moves to the nearest vacant square that satisfies it, distance counted in
  squares moved horizontally and vertically; rounds are repeated until
  nobody is discontent.
- **Open in the source, decided here.** The source moved the pieces by
  hand. (1) Order of moves: a parameter `order` (row by row from the upper
  left, from the centre outwards, or random; default rows, chosen). (2)
  Which of several nearest satisfactory squares: one at random. (3) A
  discontent individual with no satisfactory vacant square: it stays. (4)
  An individual with no neighbours: content. Measured over 200 or more
  random default boards per setting: the three orders, taking the first
  instead of a random nearest square, and counting an individual without
  neighbours as discontent all give a mean final share of like neighbours
  of 0.78. The results do not depend on these choices, which is why the
  model was kept rather than blocked under the rule for sources that leave
  the simulation open.
- **Against the source's results.** Demand for half, 600 random boards:
  mean share of like neighbours 0.78 (ratio 3.6 to 1), against "upwards of
  four to one" and the 5/6 and 4/5 of Fig. 9; 38.6% without a neighbour of
  the other group (Fig. 9: 54 of 138, 39%; at the start 5.3%). A share of
  like neighbours of 0.8 or more for a group occurs in 18.6% of outcomes
  and 5/6 or more in 1%. The source's Fig. 8 (two-thirds without opposite
  neighbours) is more separated than any run here (largest 54%). With the
  demand of Fig. 11 (1, 1, 1, 1, 2, 2, 2, 2) the ratio ends at 1.31 to
  1.33 (the source: less than 1.5). The central result (a mild demand
  produces strong separation; a milder one much less) appears; the ratio
  "upwards of four to one" is not reached on average. The test asserts a
  ratio below 1.5 for Fig. 11's demand, more than twice that and a share
  above 0.7 in every run for the demand for half, and that Fig. 9's 39%
  lies between the quartiles of the runs; it does not assert 4 to 1.
- **The printed Fig. 7 against the text.** Transcribed from the scan (69
  stars, 69 zeros, 138 in all, as the text says): 53.5% like neighbours for
  the zeros (text: 53) and 13 individuals without opposite neighbours
  (text: 13) agree; the stars have 48% like neighbours where the text says
  46, and 28 stars and 24 zeros are discontent where the text says 25 and
  18. Either the hand counts of the source or the printed figure is off by
  a few pieces, or the transcription is; every symbol was located on the
  figure's grid by program and the result compared with the image row by
  row. The test asserts the numbers that agree (138, 69 and 69, 53%, 13)
  and names the others in its description without asserting them.
- **Registry.** The row claims a static network. The source's model needs
  distances on a board and vacant squares; it runs with no network
  (substrate `none`) and builds its board from `rows` and `columns`. The
  key parameters "tolerance threshold, vacancy fraction" are `min_like`
  (a table of eight numbers, as the source states the demand) and
  `vacant`. The registry lists Mesa as a known library; it was not used
  or consulted.
- **Engine.** A new rule kind `relocation` and a stepped engine
  (`engines/e12_relocation.py`). The board is limited to 40,000 squares
  and a run to 10,000 rounds (it then ends with the step limit); a round
  without any move ends the run.
- **For the owner to confirm:** the four decisions above, and that a scan
  on a course page is an acceptable copy of the cited article.
- **Left out.** The linear model, unequal demands of the two groups,
  neighbourhoods of 24 squares, demands in absolute numbers,
  congregationist and integrationist preferences, the bounded-neighbourhood
  and tipping models.

### 19.A.4 Shared code touched by the package

- `spec.py`: three optional fields on the existing activation rule
  (`threshold_counts`, `seed_neighbours_param`, `seed_neighbours_value`;
  defaults leave every earlier model unchanged) and two new rule kinds,
  `feature-copy` and `relocation`, with their entries in the rule union.
- `engines/e2_monotone.py`: the count threshold (the in-degree divisor is
  set to one, the kernels are unchanged) and the start "chosen nodes and
  their neighbours". With that start an ensemble draws the focal nodes per
  realisation in Python and calls the batch kernel once per realisation.
- New modules: `engines/e1_culture.py`, `engines/e12_relocation.py`,
  `models/catalogue_culture.py`, `explain_culture.py`,
  `analytic_culture.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- The check before a run (`/api/experiments/check`) validates parameters
  of stepped engines only; for PM-021 a threshold that is not a whole
  number is refused when the run is created (422), not by the check.
- The web interface needs no change to run the models. PM-113 runs without
  a network; its table `min_like` is typed as a list of eight numbers. An
  explicit starting board (PM-113) or explicit starting traits (PM-050)
  can be given from Python only.
## 19.E circuits package

Models PM-068 (Hill-function regulatory network), PM-307 (Cross-inhibition
collective decision), PM-240 (Synfire chain). For none of the three does
`source_access.json` list an open copy.

### 19.E.1 PM-307 Cross-inhibition collective decision: blocked

- **Source.** T. D. Seeley, P. K. Visscher, T. Schlegel, P. M. Hogan,
  N. R. Franks, J. A. R. Marshall, "Stop signals provide cross inhibition in
  collective decision-making by honeybee swarms", Science 335, 108-111
  (2012), doi 10.1126/science.1210361.
- **What was read.** The published article, in full, as the copy in the
  publication archive of the Shoals Marine Laboratory (where the experiments
  were done), fetched by a plain request. A second copy (the first-release
  version, on rangevoting.org) was fetched and searched for the model's
  equations, not read in full; it has none either.
- **Why blocked.** The article describes its three models in words (direct
  switching; indiscriminate stop signals; stop signals aimed at the other
  site) and shows their flow in Fig. 3. It contains no equation, no rate and
  no parameter value: "The results of this modeling work, illustrated in
  Fig. 3 and presented in detail in (18)", and (18) is the Supporting Online
  Material. The supplement could not be read: science.org answered HTTP 403
  to plain requests for the article PDF and for four addresses of the
  supplement, and OpenAlex, Unpaywall, CORE and Europe PMC list no open
  copy. The request was not disguised and no other route to the publisher's
  file was tried.
- **Not used.** The equations appear in later papers by some of the authors
  (and in the earlier ref. 3 for model (i)); those are different papers.
- **Registry.** The row gives "recruitment, abandonment and stop-signal
  rates" as key parameters, which fits the article's words; it lists a static
  network, while the article's models are well mixed (ordinary differential
  equations for the fractions of scouts committed to each site).
- Nothing was implemented.

### 19.E.2 PM-068 Hill-function regulatory network: implemented (the repressilator)

- **Source read.** M. B. Elowitz, S. Leibler, "A synthetic oscillatory
  network of transcriptional regulators", Nature 403, 335-338 (2000), doi
  10.1038/35002125: the published article (journal pages), fetched by a
  plain request from a course page of Rensselaer Polytechnic Institute
  (sites.ecse.rpi.edu/~agung/ese680files/elowitz00.pdf). This is a copy of
  the same paper but **not an authors' copy**: the publisher's page is
  closed, the first author's laboratory site no longer serves the file, and
  Caltech's repository holds only the record. All four pages were read as
  extracted text; the figures were not measured.
- **What is implemented.** The six equations of Box 1, "Deterministic,
  continuous approximation", for the symmetric ring of three repressors, in
  the source's units; a new system `repressilator` of engine E4, integrated
  by the engine's DOP853. The engine's hook that follows a solution between
  recorded times locates the maxima of the first protein, for the period.
- **Registry and source.** The row reads "sigmoidal activation and
  repression of expression rates" on a static network, with "Hill
  coefficients, thresholds, rates" as parameters. The source defines one
  network (three identical genes in a ring, repression only); it mentions
  other rings and activators in one sentence without equations. The model
  runs without a network; a version on an arbitrary network was not
  invented. The threshold of the registry is the source's K_M, which is the
  unit of protein level and therefore not a parameter.
- **Defaults.** α = 216.19, α₀ = 0.2164, β = 0.2, n = 2 are **computed**
  from the dimensional values Box 1 lists for Fig. 1c (0.5 and 5e-4
  transcripts per second, 20 proteins per transcript, half-lives 10 min and
  2 min, K_M = 40): α₀ and α + α₀ are, by Box 1's definition, the proteins
  per cell in units of K_M maintained by a repressed and a free promoter,
  i.e. transcripts per second × proteins per transcript × protein lifetime /
  K_M, with lifetime = half-life / ln 2. The source does not print the
  dimensionless values. The starting state is not given by the source; the
  default (one K_M of LacI, nothing else) is ours.
- **Misprint-level remark on the stability condition.** Box 1: unstable when
  (β+1)²/β < 3X²/(4+2X). For X ≤ −2 the right side is negative or infinite
  and the inequality as printed says "stable", while the characteristic
  equation it comes from, ((λ+1)(λ+β))³ = (βX)³, has an unstable root for
  every β. This is consistent with the source's own remark that for n = 2.1
  no limit on β remains at large α, and it cannot happen for n ≤ 2.
  `repressilator_unstable` returns unstable for X ≤ −2; the test compares it
  with numerically computed eigenvalues at 400 random parameter sets.
- **Internal inconsistency of the stochastic section, not used.** The
  stochastic version gives "translation (0.167 mRNA⁻¹ s⁻¹)", which is 20
  proteins per 120 s, i.e. per mRNA half-life, not per mRNA lifetime (173 s:
  28.9 proteins per transcript). It does not affect the continuous model.
- **Not implemented.** The stochastic version of Box 1: the source lists
  reactions and rates but not what a promoter with one of its two operator
  sites occupied transcribes, nor whether bound repressor decays.
- **Numbers.** With the defaults the engine gives a sustained oscillation of
  period 43.44 mRNA lifetimes (125.3 min for the source's 2 min half-life)
  and protein peaks of 59.2 K_M (2370 per cell). Fig. 1c was not measured
  (its axes run to 1000 min and 6000 proteins per cell), so these two numbers
  are **not compared with the source** and not asserted against it.
- **Run time.** Default parameters, 346.6 mRNA lifetimes (the 1000 min of
  Fig. 1c): about 0.5 s.

### 19.E.3 PM-240 Synfire chain: implemented, with open rules and unmatched published positions

- **Source read.** M. Diesmann, M.-O. Gewaltig, A. Aertsen, "Stable
  propagation of synchronous spiking in cortical neural networks", Nature
  402, 529-533 (1999), doi 10.1038/990101: the published article, fetched by
  a plain request from the publication page of the last author's group at
  the University of Freiburg (brainworks.biologie.uni-freiburg.de, file
  1999/journal papers/Nature-PP.pdf). All five pages were read as extracted
  text; the figures were not measured.
- **What is implemented.** The network of the source's Fig. 1d, e: groups of
  w leaky integrate-and-fire neurons, full connection from each group to the
  next, none inside a group, a delay of 5 ms, background Poisson input
  through 17,600 excitatory and 2,400 inhibitory synapses at 2 and 12.5 Hz,
  alpha-function currents giving potentials of 0.14 mV that peak after
  1.7 ms, threshold 15 mV above rest, absolute refractoriness 1 ms, time
  step 0.1 ms, started by a pulse packet (a spikes, dispersion σ). A new
  system `synfire-chain` of engine E4, through the engine's hook for
  fixed-step schemes. The engine gained one small general addition: such a
  system can end its own run with a stop reason (used for a ceiling on the
  work of a run, reason `size-limit`).
- **Rules the source leaves open.** (1) "relative refractoriness (t < 15 ms)
  modelled by K-conductances": no equation, no value. **Left out.** (2) The
  potential after a spike: taken as the resting potential (a parameter,
  marked ours). (3) The scheme inside a time step: the linear equations are
  advanced exactly. (4) The time constant of the alpha function is not
  printed; it follows from the time to peak (0.3256 ms), and the half-width
  that results, 8.54 ms, agrees with the printed 8.5 ms.
- **What reproduces.** The shape of the potential (0.14 mV, 1.7 ms, 8.5 ms);
  the standard deviation of the background fluctuations, 2.848 mV by
  Campbell's theorem and in the engine (source: 2.85 mV); and the central
  result in kind: a volley either settles on one stable state with
  sub-millisecond dispersion, whatever the packet it started from, or dies
  within a few groups; survival depends sharply on the number of spikes of a
  synchronous packet; groups below a certain size carry nothing.
- **What does not reproduce (measured over 40 runs each, none asserted).**

  | quantity | source | engine |
  |---|---|---|
  | stable volley, groups of 100: spikes | about 95 | 101 |
  | stable volley: dispersion | 0.5 ms | 0.22 ms (percentile measure), 0.28 ms (s.d. within ±2 ms) |
  | synchronous packet, groups of 100 | 50 spikes survive, 48 die (Fig. 1d, e) | 48: 40 of 40 survive; 44: 28; 42: 20; 40: 6; 36: 0 |
  | packet at the source's saddle (65 spikes, 1.2 ms) | on the border | 40 of 40 survive; (50, 1.2 ms): 26 of 40 |
  | smallest group | 89 | 85: 40 of 40 pass 20 groups; 80: 10 of 40; 75: 0 |
  | background firing rate | 2 Hz | 2.83 Hz |
  | mean potential above rest, neuron not firing | 8.25 mV | 8.40 mV (Campbell's theorem with the source's own numbers gives 8.402) |

  The engine's neuron is more excitable than the source's in every row, which
  is the direction in which leaving out the relative refractoriness acts
  (after a background spike the source's neuron is harder to fire for 15 ms,
  and a neuron cannot fire twice in a volley; here about one neuron per
  volley does, hence 101 spikes from 100 neurons). Whether that accounts for
  the whole difference cannot be told without the missing equations. The
  source's 8.25 mV is 1.8% below what its own rates and potential shape give.
- **Why the model was kept (a judgement under D-050).** The rule is stated
  except for one mechanism, there is one literal reading (leave the
  unspecified mechanism out), no quantity was chosen by fit, and the paper's
  central result appears. Against keeping it: every published position is
  off by 5 to 50%. If the stricter reading of D-050 is wanted, the model
  should be removed and blocked; the trial code and the measurements are in
  the scratch directory of this package.
- **Registry.** The row lists a static network and the parameters "pool
  size, spike dispersion", which agree with the source's w and σ. The
  source's network is a row of groups fixed by two numbers; the model runs
  without a network. A chain embedded in a given network was not invented.
- **Volley statistics are a convention of ours.** The source measures a
  volley from trial averages. Here the volley of a group is the set of its
  spikes within ±5 ms (a parameter) of the arrival time of the previous
  volley; its dispersion is half the distance between the 16th and 84th
  percentiles, so that the few background spikes in the window do not
  inflate it. "Propagated" means that the last group fired a volley holding
  at least half its neurons.
- **Run time.** Default parameters (10 groups of 100 neurons, 90 ms): about
  0.2 s.

### 19.E.4 Shared code touched by the package

- `spec.py`: `repressilator` and `synfire-chain` added to the systems of the
  existing `ode` rule (no new rule kind).
- `engines/e4_ode.py`: a system that integrates itself may end the run by
  putting a stop reason under `ended` (and the time reached under
  `ended_at`) in its context; six lines, used by `synfire-chain`.
- New modules: `engines/e4_circuits.py`, `models/catalogue_circuits.py`,
  `explain_circuits.py`, `analytic_circuits.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- The web interface needs no change to run the two models: both run without
  a network and need a time limit. The spike raster of PM-240 is stored with
  a single run (arrays `spike_time`, `spike_neuron`) but the interface has no
  raster view; the three vector parameters of PM-068 are typed as lists.
## 19.F navigation package

Three rows: PM-158 (Greedy navigation, engine E10), PM-279 (Bus bunching,
engine E4) and PM-147 (Insulated heat diffusion, engine E3). All three were
implemented; none is blocked. The source-access list had no open copy for
any of them. PM-158 was read as the published article on the author's
university page, PM-147 as the published article on the first author's
university page, PM-279 as the author's earlier working paper in the
University of California repository (19.F.2). The publishers' pages were
not requested, except that PubMed Central was asked for PM-147 once and
answered with an automated-access check; nothing further was tried there.

### 19.F.1 PM-158 Greedy navigation: Fig. 1c reproduces in shape and at its minimum, not point by point; ties and the drawing of contacts are our choices

Source read: Kleinberg, "Navigation in a small world", Nature 406, 845
(24 August 2000), the published one-page article at
https://www.cs.cornell.edu/home/kleinber/nat00.pdf, in full; Fig. 1 from the
page image.

- **Rule.** An n × n lattice; every node is connected to its nearest
  neighbours and has q long-range contacts, node v with probability
  proportional to r^-α, r the lattice distance. The holder of a message
  passes it across the connection that brings it closest to the target. The
  graph given to the model is the lattice (built with the lattice generator,
  with or without wrap-around); the long-range contacts are drawn during the
  run. Because the distance to the target falls at every step, no node holds
  the message twice, so drawing a node's contacts when the message arrives
  is the same in distribution as drawing all contacts first. This also lets
  the verification run the source's 20,000 × 20,000 lattice, which could not
  be stored.
- **Left open by the source and chosen here.** Which connection is taken
  when several lead equally close: one of them uniformly. Whether "random
  source and target" may coincide: they are drawn different. On an open
  lattice the contact probabilities are normalised over the nodes that
  exist (the source normalises over all other nodes).
- **Not implemented.** Short-range connections to all nodes within p > 1
  steps and lattices of other dimensions, both named by the source as
  generalisations.
- **Fig. 1c, not reproduced point by point.** The figure (20,000 × 20,000
  toroidal lattice, each point the average of 1,000 runs, ln T against α)
  has no table; the values were read off the page image, good to about
  0.03. Measured here: ln of the mean delivery time of 4,000 runs
  (standard error 0.006), random source and target, q = 1.

  | α | 0 | 0.5 | 1.0 | 1.5 | 1.8 | 2.0 | 2.1 | 2.2 | 2.3 | 2.4 | 2.5 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | figure | 6.44 | 6.06 | 5.61 | 5.06 | 4.93 | 5.08 | 5.33 | 5.58 | 5.97 | 6.42 | 6.85 |
  | torus (the caption's setting) | 6.63 | 6.23 | 5.75 | 5.17 | 4.97 | 5.07 | 5.25 | 5.50 | 5.83 | 6.22 | 6.63 |
  | open lattice | 6.64 | 6.22 | 5.69 | 5.11 | 4.94 | 5.11 | n.m. | n.m. | 5.97 | n.m. | 6.84 |

  (n.m.: not measured.) On the torus the shape is the figure's: T falls up
  to α ≈ 1.8, is smallest there (4.97 against 4.93), and rises steeply
  beyond 2 (5.07 against 5.08 at α = 2). But the points at α ≤ 1.5 are 0.11
  to 0.19 higher than the figure and those at α ≥ 2.1 are 0.08 to 0.22
  lower: 12 to 21 % and 8 to 20 % in T, far outside the reading and
  sampling errors. Taking the mean of ln T instead of ln of the mean lowers
  every point by 0.05 to 0.09 and does not remove the difference. On a
  lattice without wrap-around (which contradicts the caption) the points
  from α = 1.5 upwards agree with the figure to 0.05 while those below
  stay 0.08 to 0.19 high. Two contacts per node (q = 2) lower all points by
  0.2 to 0.8 and fit nowhere. The cause was not found; the source gives no
  detail of its simulation beyond the caption. The verification asserts
  what reproduces (the order of the points, the minimum at 1.8 to 2, and
  the values at α = 1.8 and 2.0 within 0.06) and asserts none of the
  other points.
- **Other checks.** The engine against the exact expected delivery time on
  small lattices, computed by going through every possible contact (four
  lattices, with and without wrap-around, q = 1 and 2; and the mean over
  all pairs); the contacts against r^-α by a chi-square test; one run
  step by step; the growth of T with n against the lower-bound exponents of
  Fig. 1b (measured between n = 4,000 and 64,000: 0.663 at α = 0, where the
  bound is 2/3; 0.51 at α = 1, bound 1/3; 0.92 at α = 3, bound 1/2) and
  T/(ln n)² constant to 15 % at α = 2 (1.51, 1.61, 1.69).
- **Registry against source.** The row gives "node coordinates or hidden
  metric" as parameters; the source's parameters are the exponent α and the
  numbers p and q. The row says the process is deterministic; the rule is,
  the network is random.

### 19.F.2 PM-279 Bus bunching: read as the working paper that became the article; no network; printed numbers agree with the exact series to a few per cent

Source read: Daganzo, "How to Improve Bus Service", working paper
UCB-ITS-VWP-2008-6, 12 August 2008 (14 pages), at
https://escholarship.org/uc/item/6m707144, in full; equations from the page
images. The registry cites Daganzo, "A headway-based approach to eliminate
bus bunching: Systematic analysis and comparisons", Transportation Research
Part B 43(10), 913-921 (2009), which is closed and could not be fetched.

- **Is it the same paper? Inferred, not seen.** Same author; the working
  paper is from the year before; and a later working paper of the same author (Daganzo and
  Pilachowski, UCB-ITS-VWP-2009-12, read only for this purpose) cites the
  article for what the working paper contains: holding at discrete control
  points, a "Proposition 2" on the headway variance for independent noise,
  19 s/km of added time against 60 s/km for schedule control (the working
  paper's Sec. 4.1: slack 19 s per 1 km segment for α = 0.1, and 4σ = 1 min
  for schedule control). The title changed, and the article is longer (ten
  references against one; "systematic analysis and comparisons"), so it may
  contain material, corrections or different numbers not seen here. If the
  owner does not accept the working paper as the same paper, PM-279 has to
  be blocked instead.
- **The repository answers plain scripted requests with an empty page.** The
  file was obtained with the session's page-fetch tool, which saved the PDF;
  it was then read locally. No request was disguised.
- **Rule.** Deviations ε_n of bus run n from its schedule, from control
  point to control point: ε_n ← (1 − α) ε_n + α ε_(n−1) + noise with
  headway control (Eq. 8), ε_n ← (1 + β) ε_n − β ε_(n−1) + noise without
  (Eq. 5 written for the deviations). Run 0 keeps its schedule; all runs
  start on schedule (the source's boundary conditions).
- **No network.** The source's buses form a line; the registry's "static
  graph" is not used and the model takes no network.
- **Chosen here.** Normal noise (the source gives mean 0 and a variance; it
  remarks that real delays are skewed). The end of a run when a headway
  reaches 0: the source's equations hold "as long as the headways are not
  allowed to deviate much from H" and say nothing beyond. 100 bus runs and
  150 control points by default (the source: "several thousand consecutive
  bus runs", "s = 1, 2… 150 control points").
- **Not implemented.** Kernels over several buses ahead (Eq. 10; their
  exact variances are in `unde.analytic`), parameters that vary along the
  line or between runs (Sec. 2.3), refusing passengers when the holding time
  would be negative (Sec. 2.3), schedule-based control (Sec. 2.1.2) and the
  comparison of Table III.
- **Table I** (amplification of the deviations without control; two printed
  digits). Of the 36 printed entries, 30 are the exact value rounded; six
  differ by 2 to 7 %: exact 1.73 printed 1.8; 3.61 printed 3.7; 21.0 printed
  22; 572 printed 560; 2.13 printed 2.2; 1.07 printed 1. The test allows
  8 % for every entry.
- **Result 1 (Eq. 14)** reproduces exactly as stated: the errors of the
  approximation are 6.8 % at s = 10 and 2.0 % at s = 30 for α = 0.1 or 0.9,
  and smaller inside the range.
- **Result 2 (Eqs. 17) and Table II.** Both equations are numbered 17a in
  the working paper. The second, k_h < [α(1 − α)]^(−1/2), is not only a
  bound: the series of Eq. 16 converges to exactly 1/(α(1 − α)) (shown here
  from the transfer function of the recursion; the series plus its
  asymptotic remainder agrees to 0.2 %). The first, k_h ≈ 0.95
  [α(1 − α)]^(−1/2) "with error below 1 % for α in (0.1, 0.9)", is a fit to
  simulations of finite routes: against the exact value it is 4.5 %, 1.8 %
  and 0.3 % high after 30 segments and 1.1 %, 2.1 % and 2.7 % low after 150
  segments, for α = 0.1, 0.2 and 0.5. The 1 % is not met at any single
  route length and is not asserted; that the fit is within 5 % for
  routes of 30 to 2000 segments is. Table II's headway variances (3.8, 5.6,
  10.5, 2.35, 3.5, 6.4) are 2 to 10 % below the exact limits (4, 6.25,
  11.11, 2.397, 3.677, 6.600) and within 6 % of the exact values after 150
  segments (3.82, 5.89, 10.26, 2.38, 3.66, 6.55). The other columns of
  Table II (segments to equilibrium, slack) were not checked.
- **Sec. 4.1** reproduces: σ_h ≈ 36 s and d ≈ 25 s for α = 0.2, 47 s and
  19 s for α = 0.1, added waiting 2 s and 4 s; a run of 20,000 buses over
  150 control points gives a headway standard deviation within 3 % of the
  exact 36.4 s.
- **Registry against source.** The row's parameters "passenger arrival
  rate, boarding time" enter the source only through their product β; the
  row's "target headway" is H. The row's time "discrete" is the sequence of
  control points.

### 19.F.3 PM-147 Insulated heat diffusion: only the diffusion process is a model; the influence is symmetric although the source says it is not in general

Source read: Vandin, Upfal, Raphael, "Algorithms for Detecting Significantly
Mutated Pathways in Cancer", Journal of Computational Biology 18(3), 507-522
(2011), the published article at
https://www.dei.unipd.it/~vandinfa/papers/VandinUR_JCB2011.pdf: abstract,
Secs. 1, 2 and the opening of Sec. 3 in full; Secs. 3.1 to 3.3, the
conclusion and the appendix skimmed.

- **Rule.** Sec. 2.2: fluid pumped into a source node at a constant rate,
  diffusing along the links and lost from every node at rate γ:
  df/dt = −(L + γI) f + b_s, L = D − A, equilibrium (L + γI)^-1 b_s, read as
  the influence of the source on every node. γ = 8 by default (Sec. 3: about
  the mean degree of the source's network; "similar results" with 1 or 30).
- **What is not a model here.** The rest of the paper is a statistical
  procedure on mutation data (influence graph on tested genes, the
  combinatorial and enhanced influence models, the two-stage test). None of
  it is a process on the network and none is implemented.
- **Symmetry.** The source defines the edge weight of its influence graph
  as the smaller of i(g_j, g_k) and i(g_k, g_j) because "in general the
  influence is not symmetric". With L = D − A of an undirected network, as
  its footnote 1 defines it, (L + γI)^-1 is symmetric, so the two are
  equal. The sentence may have directed interactions in mind (the network
  model of Sec. 2.1 mentions protein-DNA interactions); the experiments use
  an undirected network. Recorded, and checked by a test; the model is
  defined for undirected networks only.
- **Second-hand origin.** The source takes the process from Qi et al.
  (2008), which was not read. Only what the source prints is used.
- **Chosen here.** One source node per run (the source's b_s). The time
  course, which the source does not compute (it inverts the matrix): exact,
  shown at times spaced 1/(4γ). The end of a run: every amount within 1e-12
  of its steady value, relative to the largest. Link weights are accepted
  and enter L (the source's conclusion proposes this; its own network is
  unweighted).
- **Work limit.** Networks of more than 1000 nodes are advanced with the
  action of the matrix exponential, whose work grows with (largest degree)/γ.
  A run estimated above 1e10 operations is refused before it starts
  (measured: 20,000 nodes with a hub of several hundred links take 0.8 s at
  γ = 8 and 11 s at γ = 1; γ = 0.1 is refused). An earlier version solved
  the steady state with a sparse direct solver and took more than 100 s on
  that network; it was replaced by conjugate gradients.
- **Checks.** No published number could be compared: the source's numbers
  come from its protein network and mutation data. Checked instead: two
  nodes by hand; the steady state against a dense inverse; the time course
  against a general differential-equation solver, the eigenvector solution
  and closed forms on the complete graph; the total amount (1 − e^(−γt))/γ on
  every network; the source's qualitative claim of Fig. 1 (two nodes joined
  through a hub influence each other less than along a chain: by the closed
  form on a star, 22 times less for a hub of 236 links at γ = 8).
- **Registry against source.** The name "insulated heat diffusion" is not
  the source's. The row says "continuous time, deterministic", which fits.

### 19.F.4 Shared code touched by the package

- `spec.py`: three new rule kinds, `greedy-navigation`, `headway-control`
  and `pumped-diffusion`, and their entries in the rule union.
- New modules: `engines/e10_navigation.py`, `engines/e4_headway.py`,
  `engines/e3_pumped.py`, `models/catalogue_navigation.py`,
  `explain_navigation.py`, `analytic_navigation.py`.
- Hooks in `engines/__init__.py` (three imports and one update of
  `RULE_ENGINES` after the table), `explain.py`, `analytic.py`,
  `api/checks.py`, `models/catalogue.py`.
- Why new rule kinds. The diffusion is linear, but the existing `linear`
  rule has no inflow and no start from an empty network, and it is used by
  many models and code paths; a separate small rule keeps them untouched.
  The bus model is a linear recursion with noise on a line of buses, for
  which no rule existed. Greedy navigation needs lattice distances and
  contacts drawn during the run.
- The web interface needs no change to run the models. PM-158 needs a
  network built with the lattice generator (two sides) and, with chosen
  nodes, exactly two of them (source, then target); PM-279 runs without a
  network; PM-147 takes one source node.
## 19.B spatialgames package

Models PM-055 (spatial prisoner's dilemma), PM-115 (public goods game on
networks) and PM-302 (fictitious play). PM-115 is implemented; PM-055 and
PM-302 are blocked because their sources could not be read.

### 19.B.1 PM-115: implemented from the paper; the normalisation M is given in words only

- **Source read.** F. C. Santos, M. D. Santos, J. M. Pacheco, "Social
  diversity promotes the emergence of cooperation in public goods games",
  Nature 454, 213-216 (2008): the published letter, its Methods page and the
  Supplementary Information (15 pages) in one file on the first author's
  university page (web.tecnico.ulisboa.pt/franciscocsantos/MyArticles/
  Santosetal.Nature08.pdf). All of it was read as text; Figs. 1 and 2 were
  also looked at as page images, because the values of Fig. 2 are not in the
  text. The registry's access list had no open copy.
- **What is implemented.** A new rule kind `group-game-imitation` and a new
  implementation of engine E1 (`engines/e1_groupgame.py`). Payoffs follow
  the Methods (P_D = c r n_C/(k_x + 1), P_C = P_D − c per game for a fixed
  cost per game; the displayed equation for a fixed cost per individual),
  accumulated over the k + 1 groups of a node. The update is the Methods'
  synchronous one: every node draws one neighbour and copies it with
  probability (P_y − P_x)/M if P_y > P_x.
- **Open point: M.** The Methods say M "ensures the proper normalization and
  is given by the maximum possible difference between the payoffs of x and
  y" and give no formula. The implementation takes this literally for the
  node x and its drawn neighbour y (`normalisation = pair`, the default): the
  payoff difference is linear in the strategies of all nodes, so its largest
  size over all assignments is the larger of the sum of the positive
  coefficients and minus the sum of the negative ones. The engine computes
  this exactly for every link; a test compares it with trying all 2^N
  assignments on small graphs. A second form, `population` (the largest pair
  value over all links, the same M for every pair), is offered as an
  alternative; it is the implementers', not the source's.
- **Reproduction, measured.** Source's protocol: 1,000 nodes, mean degree 4,
  half cooperators at random, 100,000 generations and then the average over
  2,000; here 10 graphs with one run each (the source: 100 runs on each of
  10 graphs), so a mean near 0.5 is uncertain by about 0.15, runs being
  mostly near 0 or near 0.9. Values of Fig. 2 read from the page image.

  | case | η | `pair` | `population` | Fig. 2 (read off) |
  |---|---|---|---|---|
  | scale-free, cost per individual | 0.20 | – | 0.03 | 0 |
  | | 0.25 | 0 | 0.52 | 0 |
  | | 0.30 | 0 | 0.77 | 0.02 |
  | | 0.35 | 0.17 | 0.88 | 0.31 |
  | | 0.40 | 0.73 | 0.91 | 0.69 |
  | | 0.45 | 0.92 | – | 0.87 |
  | scale-free, cost per game | 0.45 | – | 0 | 0 |
  | | 0.50 | – | 0.09 | 0 |
  | | 0.55 | 0 | 0.27 | 0.08 |
  | | 0.60 | 0.09 | 0.68 | 0.43 |
  | | 0.65 | 0.71 | 0.92 | 0.78 |
  | | 0.70 | 0.88 | 0.87 | 0.95 |
  | regular ring (2 neighbours each side) | 0.65 | 0 | 0 | 0 |
  | | 0.70 | 0 | 0 | 0.75 |
  | | 0.75 | 0 | 0.89 | 1 |
  | | 0.80 | 0.98 | 0.98 | 1 |

  With `pair` the curve of Fig. 2b is reproduced and that of Fig. 2a within
  the uncertainty (a little low at η = 0.6). The paper's central result, the
  ordering regular < scale-free per game < scale-free per individual, holds
  with both forms and is what the tests assert.
- **Not reproduced.** (a) The regular curve: cooperators take over between
  η = 0.75 and 0.8 (`pair`) or between 0.7 and 0.75 (`population`), against
  between 0.65 and 0.7 in Fig. 2. Neither of the two forms of M gives it.
  (b) "The results are robust with respect to changes both in the detailed
  form of the normalization factor": with the two forms tried here the
  scale-free per-individual curve moves by about 0.1 in η. Neither number is
  asserted by a test.
- **Statements of the source that disagree with each other.** The text says
  "Cs survive extinction for values of η about 0.25"; Fig. 2b shows 0 at
  0.25 and about 0.02 at 0.3. The Methods call the scale-free points of
  Fig. 2 "blue circles"; the figure is black and grey. The caption of
  Fig. S4 refers to "Figures 3 and 4" where Figs. S2 and S3 are meant.
- **Registry.** The row agrees with the paper (binary states, discrete time,
  stochastic, parameters r and c). It also claims higher-order substrates;
  the source defines the groups from an ordinary graph only, and only that
  is implemented.
- **Defaults.** r = 1.7 (the run of Fig. S1), c = 1 (Methods), contribution
  per individual (the setting of Fig. S1 and of the displayed payoff
  equation), M `pair` (chosen, see above). With these defaults on a
  Barabási-Albert graph η is 0.34, below the change at about 0.37: most runs
  end with all defectors, although the source shows this r as "a
  representative run" in which cooperators dominate. On small networks the
  outcome varies from run to run.
- **Not implemented.** The other update rules the text calls equivalent
  (asynchronous, birth-death, death-birth, mutations); the classes of
  Fig. S1 (by degree and wealth) are not reported as such, the node payoffs
  are.
- **Limit.** Computing M exactly visits every (link, group of an end node,
  member of that group) triple; networks for which this exceeds 4 × 10^8
  operations are refused with a message (measured: a Barabási-Albert graph
  of 100,000 nodes is accepted and takes 2 seconds; a star of 15,000 nodes
  is refused). A step does a fixed amount of work (two sparse products).
- **Run time.** 1,000 nodes, 102,000 generations: 10 seconds for a run
  that does not end early (up to 30 while the build machine was shared).

### 19.B.2 PM-055: blocked, the source could not be read

- Source: M. A. Nowak, R. M. May, "Evolutionary games and spatial chaos",
  Nature 359, 826-829 (1992), doi:10.1038/359826a0.
- The publisher's page and its PDF address return the abstract page only
  (paywall). OpenAlex and Semantic Scholar list no open copy; the registry's
  access list has none.
- The first author's publication pages (ped.fas.harvard.edu), which web
  searches say list a PDF, answered plain requests with "Access Denied"
  (HTTP 403), for the file and for the list.
- Web searches found one more copy: a PDF of the paper in a third party's
  public code repository. The permission system of the build session refused
  the download; it was not attempted in another way.
- Nothing was implemented. The 1993 companion paper ("The spatial dilemmas
  of evolution") and later texts describing the model are other papers and
  were not used.

### 19.B.3 PM-302: blocked, the source could not be read

- Source: D. Monderer, L. S. Shapley, "Fictitious play property for games
  with identical interests", Journal of Economic Theory 68, 258-265 (1996),
  doi:10.1006/jeth.1996.0014.
- The publisher's site answered a plain request with HTTP 403 and an
  automated-access page. OpenAlex and Semantic Scholar list no open copy.
- The first author's copy (ie.technion.ac.il/~dov/, the link the Wikipedia
  article on fictitious play gives) could not be reached: the connection was
  closed on three attempts at different times, and a fetch tool got HTTP
  503. The archived snapshot of that file (web.archive.org) and the
  CiteSeerX copy were not reachable from the build session either
  (connections closed). Three web searches found no other copy.
- Nothing was implemented. Note for a later attempt: the paper is a
  convergence theorem for fictitious play in a class of games, not a network
  model; the registry row claims a static network and lists it under engine
  E1 with "structured per-node state". Whether the paper defines the process
  on a network could not be checked.

### 19.B.4 Found in passing: the `barabasi_albert` generator has smaller hubs than attachment in proportion to degree

- Over 20 graphs of 1,000 nodes with two links per new node, the package's
  `barabasi_albert` gave a mean largest degree of 58.5 and a mean squared
  degree of 33.8; `networkx.barabasi_albert_graph` gave 78.5 and 42.3 (mean
  degree 3.99 in both, smallest degree 2 in both). The generator calls
  igraph's `Barabasi` with its defaults; the cause was not looked into.
- It matters for PM-115: with a fixed cost per individual, `pair`, η = 0.4,
  the share of cooperators was 0.18 on the package's graphs against 0.73 on
  the networkx graphs (10 runs each). The verification tests and the table
  above use the networkx graphs. Nothing was changed in the generator.

### 19.B.5 Shared code touched by the package

- `spec.py`: one new rule kind, `group-game-imitation`, and its entry in the
  rule union.
- New modules: `engines/e1_groupgame.py`, `models/catalogue_spatialgames.py`,
  `explain_spatialgames.py`, `analytic_spatialgames.py`.
- One-line hooks in `engines/__init__.py`, `explain.py`, `analytic.py`,
  `models/catalogue.py`.
- The web interface needs no change to run the model: it takes an undirected
  network, initial nodes (the cooperators) and four parameters, two of them
  choices.
## 19.D ecology package

PM-201 (mutualistic network dynamics), PM-267 (environmental-reservoir
epidemic, SIWR) and PM-175 (Abrams–Strogatz language competition). All three
are implemented; nothing is blocked.

### 19.D.1 PM-201 Mutualistic network dynamics: implemented

- **Source read.** Bastolla, Fortuna, Pascual-García, Ferrera, Luque,
  Bascompte, "The architecture of mutualistic networks minimizes competition
  and increases biodiversity", Nature 458, 1018–1020 (2009), doi
  10.1038/nature07950. `source_access.json` lists no open copy. The published
  letter with its online Methods was fetched by a plain request from the last
  author's laboratory page (bascompte.net/s/Nature-09.pdf, linked from its
  publication list), and the Supplementary Information from the publisher's
  page of the article (a freely served file). The letter and Methods were
  read in full. Of the Supplementary Information: Sections 1 to 5, the start
  of Section 6, Section 6.2 and Supplementary Fig. 1 were read; Section 6.1
  (a variant with predation) and the three appendices were not.
- **What is implemented.** Methods Eq. 7 (the same as Supplementary Eq. 1),
  with the competition matrices of the source's mean-field type
  (β_ij = β0 (ρ + (1 − ρ) δ_ij), Supplementary Section 2) and one mutualistic
  strength for all links of a two-sided network (the "soft mean field" of
  Supplementary Section 3.4), each with the uniform random spread the source
  uses in its own simulation (Supplementary Fig. 1). All defaults are the
  values of that caption, written as centre and half-width.
- **Registry and source.** No disagreement on the model. The registry's
  "key parameters" (growth rates, competition and mutualism strengths,
  handling time) are those of Eq. 7.
- **Choices made where the source is silent** (each stated in the spec):
  (a) which nodes are plants: the source names two sets; here either the
  first `n_plants` nodes, or, by default, a two-colouring of the network in
  which the lowest-numbered node of every connected part is a plant;
  (b) the caption of Supplementary Fig. 1 gives one interval for γ_ij; the
  benefit to the plant and the benefit to the animal of a link are drawn
  separately; (c) the competition matrix is drawn symmetric (the source
  requires symmetric matrices) with one draw per pair; (d) link weights, if
  the network has any, multiply the strength of the link; (e) a species is
  counted as present while its abundance is above 10⁻⁶ (in the equations an
  abundance never reaches zero); (f) the source integrates with a
  fourth-order Runge–Kutta scheme "with small integration step" (not
  stated); the engine uses LSODA at its usual tolerances.
- **Supplementary Fig. 1 (50 plants, 25 animals, fully connected).** The
  caption: "The same system without mutualism leads to the extinction of one
  animal and 17 plant species." The random numbers of that example are not
  published, so the counts cannot be compared one to one. Measured here over
  300 draws of the caption's parameter intervals, with the equilibrium of
  pure competition computed exactly (non-negative least squares on each
  group's competition matrix): 14.8 ± 2.4 plant species lost (range 6 to 22;
  exactly 17 in 14% of draws) and 1.0 ± 1.1 animal species lost (range 0 to
  5; exactly 1 in 28% of draws). The source's 17 and 1 are an ordinary draw.
  With mutualism all 75 species were present at time 200 in each of 8 runs
  (smallest abundance 0.025 to 0.08), and the caption's statement that the
  values are in the weak-mutualism regime holds (γ² = 0.04 against the
  threshold 0.064 of Supplementary Eq. 9). The figure's curves were not
  measured; the largest plant abundance at time 200 was 0.36 to 0.44 and the
  largest animal abundance 0.55 to 0.61, inside the figure's axes (0.6
  and 1). Counting extinctions from a run needs a long time limit: in pure
  competition the losing species decline slowly, and at time 200 only 2 to 7
  of the plants that eventually die out were below 10⁻⁶.
- **Not implemented.** The predicted maximum number of species of the main
  text (Eqs. 1–6: a calculation on the effective competition matrix, not a
  dynamics; the matrix itself, Supplementary Eqs. 4–5, is in
  `unde.analytic`), Fig. 2 (it needs the 56 real networks, which the source
  lists by reference only), the assembly argument, the variant with
  predation.
- **Checks.** One plant and one animal against the root of a quadratic; the
  weak-mutualism fixed point of Supplementary Eqs. 3–5 on a nested network
  (exact for a handling time of 0), with Supplementary Eq. 21 against Eq. 5;
  pure competition against the exact equilibrium with extinctions;
  Supplementary Eqs. 6–10 for the fully connected community (the effective
  competition, the threshold between weak and strong mutualism, divergence
  above it without handling time, abundances of order 1/h with it); a root
  finder for positive handling times; link weights and drawn growth rates;
  Supplementary Fig. 1 in kind; the nestedness of the Methods.
- **Limits.** At most 2000 species (the integrator and the drawn competition
  matrices need memory that grows with the square). With both handling
  times at 0 and mutualism above the weak regime the abundances become
  infinite in a finite time; the run then ends with the reason `size-limit`
  when an abundance reaches 10⁹.
- **Run time.** Supplementary Fig. 1's community (75 species) to time 200:
  about 0.24 s. A lattice of 1600 species to time 200: about 7 s.

### 19.D.2 PM-267 Environmental-reservoir epidemic (SIWR): implemented as the source defines it

- **Source read.** Tien and Earn, "Multiple transmission pathways and
  disease dynamics in a waterborne pathogen model", Bull. Math. Biol. 72,
  1506–1533 (2010), doi 10.1007/s11538-010-9507-6. `source_access.json`
  lists no open copy. The published article (journal header and page
  numbers) was fetched by a plain request from the second author's page at
  McMaster University (ms.mcmaster.ca/earn/pdfs/
  TienEarn2010_BMB_WaterbornePathogens.pdf). The whole text with its appendix
  was read; the figures were not measured.
- **Registry and source disagree; the source is clear.** The registry
  claims a static network. The article defines four ordinary differential
  equations for a well-mixed population (Eq. 1; scaled, Eq. 2). The scaled
  system is implemented without a network; no network version was invented.
- **Defaults.** All eight are the values printed with Fig. 2 (the reference
  SIWR curve): β_I = β_W = 0.6217, γ = 0.1340, ξ = 0.0333, μ = 0, s0 = 0.99,
  i0 = 0.01, w0 = r0 = 0.
- **Published numbers reproduced.** R0 = 9.3 (Fig. 2) and 2.7 (Fig. 3) from
  Eq. 7; the SIR values 4.5 and 2.6 and the infectious periods 12.6 and 22.5
  days from the printed rates. The article says the fitted SIR incidence
  curves lie "nearly on top of" the SIWR curves; with the printed
  parameters the largest difference in daily incidence is 1.3% of the peak
  for Fig. 2 and 4.5% of the peak for Fig. 3.
- **Not implemented.** The unscaled system (Eq. 1; the same dynamics in
  other units), the model with several infected stages (Appendix), and the
  fitting study of Section 4.2 (Figs. 4–6: simulated annealing whose
  temperature schedule is not given; its 175 sampled parameter sets are not
  printed).
- **Reading note.** Eq. 12 is R0 = 1 + T_I λ [1 + T_W (λ − λ̃)]; this
  follows from Eq. 9 and agrees with Eq. 14. No misprint was found.
- **Checks.** The conserved quantity of the proof of Proposition 4; the
  final-size relation, Eq. 27, in the limit of a small start and the exact
  relation for a finite start; Eq. 28 with pathogen in the water at the
  start; the measured initial growth rate against Eq. 9, and Eq. 12; the
  endemic state of Eq. 8 reached from three starts (Proposition 3); the SIR
  model for β_W = 0 and its approach for fast water (Eq. 29) with an error
  falling like 1/ξ; Proposition 2 on measured growth; the published numbers.
- **Run time.** The default run (56 days): about 0.06 s.

### 19.D.3 PM-175 Abrams–Strogatz language competition: implemented

- **Source read.** Abrams and Strogatz, "Modelling the dynamics of language
  death", Nature 424, 900 (2003), doi 10.1038/424900a. `source_access.json`
  lists no open copy. The published one-page communication was fetched by a
  plain request from the first author's page at Northwestern University
  (dmabrams.esam.northwestern.edu/pubs/, the file named "Abrams and Strogatz
  - Modelling the dynamics of language death - Nature 2003.pdf"). All of it
  was read; the data points of Fig. 1 were not measured.
- **Registry and source.** They agree: one equation for a well-mixed
  population, parameters s and a; the registry claims no network substrate.
- **Defaults.** a = 1.31 (the text: "a = 1.31 ± 0.25") and s = 0.33 (Fig.
  1a) are the source's. The source fits c and x(0) to each data set and
  prints neither: c = 1 (sets the unit of time) and x(0) = 0.8 are chosen.
- **What cannot be reproduced.** The fits of Fig. 1 and the estimate of a
  need the census data of the 42 regions, which are not printed ("further
  details are available from the authors"). No test claims them. What is
  checked against Fig. 1: with each panel's printed s and a = 1.31, the
  tipping point lies above the largest share on that panel's axis, so the
  model declines from every share shown, as the figure does.
- **Statement of the source that holds only in its range.** "equation (1)
  generically has three fixed points. Of these, only x = 0 and x = 1 are
  stable." For the fitted form this holds for a > 1 (checked by runs from
  both sides of the third point). For a < 1, which is outside the source's
  fitted range but satisfies its stated assumptions except smoothness at
  x = 0, the third point is stable and the two languages coexist (own
  algebra, confirmed by a run). The parameter is allowed from above 0, and
  the explanation says which case applies.
- **Not implemented.** The "extension to equation (1) that incorporates
  such control on s through active feedback": the source gives no equation
  for it.
- **Checks.** a = 1 against the logistic solution; the fixed-point
  statement; the symmetry between the two languages stated in the source;
  c as a pure change of the unit of time, against an independent
  integrator; the direction of change for Fig. 1's statuses.
- **Run time.** The default run to time 60: about 0.03 s.

### 19.D.4 Shared code touched by the package

- `spec.py`: three names added to the systems of the existing `ode` rule
  (`language-competition`, `siwr`, `mutualistic-network`) and three entries
  in its docstring. No new rule kind and no new engine.
- `engines/e4_ode.py`: one optional field of `OdeSystem`, `limit`, a
  function that is positive while the state is in range; the run ends with
  the reason `size-limit` where it first reaches zero (passed to the solver
  as a terminal event). Used by the mutualistic community; no existing
  system sets it.
- New modules: `engines/e4_ecology.py`, `models/catalogue_ecology.py`,
  `explain_ecology.py`, `analytic_ecology.py`.
- One-line hooks in `engines/__init__.py`, `explain.py` (four lines),
  `analytic.py`, `models/catalogue.py`, and two lines in `api/checks.py`
  (the check refuses a network that is not two-sided before the run).
- The web interface needs no change to run the three models. PM-175 and
  PM-267 run without a network. PM-201 needs a two-sided network: of the
  generators, a star, a path, a ring with an even number of nodes and a
  lattice with even sides qualify, and a list of plant-animal links can be
  uploaded. There is no generator for a fully connected or a nested
  two-sided network with groups of different sizes, so the source's
  Supplementary Fig. 1 (50 plants, 25 animals, all linked) needs an upload.

## 20. Found while extending the catalogue (batch 17)

## 20.F streams package

PM-011 (competitive SIS), PM-198 (optimal velocity car-following) and PM-248
(max-plus timetable delay propagation). PM-011 is implemented; PM-198 and
PM-248 are blocked because their sources could not be read.

### 20.F.1 PM-011 Competitive SIS: implemented

- **Source read.** Prakash, Beutel, Rosenfeld, Faloutsos, "Winner takes all:
  competing viruses or ideas on fair-play networks", Proc. WWW 2012,
  1037–1046, doi 10.1145/2187836.2187975. `source_access.json` lists no open
  copy. The authors' copy of the same paper (10 pages, with the conference's
  copyright block, file dated November 2011) was fetched by a plain request
  from the third author's page at Carnegie Mellon University
  (cs.cmu.edu/~roni/papers/WinnerTakesAll-WWW2012.pdf) and read in full.
  Other addresses tried first: two guessed addresses on the first and last
  authors' pages (HTTP 404) and a report copy at apps.dtic.mil (HTTP 403).
- **What is implemented.** The paper's SI1I2S model (Sec. 3.1, Fig. 2) as an
  exact continuous-time Markov process: a node carrying virus k passes it to
  each susceptible neighbour at rate β_k and heals at rate δ_k; a node carries
  at most one virus; all nodes have the same rates. It is a parameterisation
  of the existing compartmental rule (three states, four transitions, the
  initial nodes taking the two infected states in turn). No engine code was
  added.
- **Registry and source.** No disagreement on the model. The registry's μ1,
  μ2 are the paper's cure rates δ1, δ2; the parameters are named after the
  registry, with the paper's symbols recorded.
- **Defaults.** None. The paper gives no values of β or δ anywhere, only the
  strengths σ = λβ/δ of its three scenarios (0.6 and 0.2; 6 and 0.2; 6 and
  4). All four rates must be given.
- **Mean-field and stochastic.** The paper's theorems are proved for its
  mean-field equations (Eqs. 3–4). The model that is run is the stochastic
  process, as in the paper's own simulations. On a finite network every
  contagion dies out eventually; the explanation says so.
- **Misprint in the source.** Lemma 9, condition 1, reads "σ1 < 1 and
  σ1 < 1"; its proof and Theorem 3 give σ1 < 1 and σ2 < 1.
- **Checks.** (a) The engine against the exact solution of the Markov chain
  on a four-node graph (81 configurations), typed from the paper. (b) The
  paper's three scenarios on a clique of 1000 nodes with 30 initial nodes per
  virus (Sec. 5.1): both extinct in BELOW; in MIXED and ABOVE the weaker virus
  extinct and the stronger at N − δ1/β1 = 833.3 (measured means over 24 runs:
  833.0 and 831.9, standard error about 2.2). (c) On a random graph of 400
  nodes in scenario ABOVE the weaker virus dies out although it persists
  alone, and the stronger reaches the level of the single-virus SIS model
  with the same rates (312.7 against 314.0, standard errors 1.4 and 1.3).
  (d) The paper's Eqs. 3–4 integrated independently: the end state is the
  fixed point Theorem 3 names, the survivor satisfies Eq. 7 with the largest
  eigenvalue of SA; on a clique, Eq. 2 and the fixed point of Sec. 4.2.
- **Not reproduced.** The runs on the AS-OREGON and PORTLAND networks (Figs.
  1, 4, 5a): the data are not part of this package. The barbell graph of
  Sec. 4.3 (two cliques joined by links of weight 0.01) was not run. The
  paper's figures give no rates and no unit of time, so only the end states
  of its simulations can be compared, not the curves. The search-interest
  data of Sec. 5.3 are not a model result.
- **Run time.** One run on a clique of 1000 nodes to time 50 (about 83,000
  events): 0.7 s. One run on a random graph of 400 nodes to time 80: 0.09 s.

### 20.F.2 PM-198 Optimal velocity car-following: source not obtained; blocked

The registry cites Bando, Hasebe, Nakayama, Shibata, Sugiyama, "Dynamical
model of traffic congestion and numerical simulation", Phys. Rev. E 51,
1035–1042 (1995). `source_access.json` lists no open copy; OpenAlex,
Unpaywall and Semantic Scholar list the article as closed, without a
repository copy.

Tried, each with one or two plain requests on 14 December 2026:

- The publisher's PDF addresses (journals.aps.org, link.aps.org): HTTP 403.
- arXiv: a search by author and title finds no preprint of this paper.
- INSPIRE: the only traffic paper it lists for these authors is
  "Phenomenological study of dynamical model of traffic flow" (1995), a
  different, later paper.
- Two web searches for a copy: only texts that cite or restate the model
  (student theses, later papers). These are substitutes and were not opened.

Nothing was built. The model is short and widely restated, but every
restatement is another text; the owner's rule does not allow it.

### 20.F.3 PM-248 Max-plus timetable delay propagation: source not obtained; blocked

The registry cites Goverde, "A delay propagation algorithm for large-scale
railway traffic networks", Transportation Research Part C 18, 269–287 (2010).
`source_access.json` lists no open copy; OpenAlex, Unpaywall and Semantic
Scholar list the article as closed, without a repository copy.

Tried, each with one or two plain requests on 14 December 2026:

- The DOI and the publisher's PDF address (sciencedirect.com): HTTP 403.
- A core.ac.uk download address returned by a web search: an
  automated-access challenge page. Nothing was done to get past it.
- Two file addresses at repository.tudelft.nl returned by the same search:
  "File not found" (the one tried); the research.tudelft.nl record page:
  HTTP 403.
- The publisher's text-mining address listed by Crossref: the session's
  permission system refused the request. It was not tried another way.
- The author's 2006 conference paper "A delay propagation algorithm for
  large-scale scheduled rail traffic" is listed by TU Delft; it is a
  different text and was not used.

Nothing was built.

### 20.F.4 Shared code touched by the package

- No rule kind and no engine code was added: PM-011 uses the existing
  compartmental rule and engine unchanged.
- New modules: `models/catalogue_streams.py`, `explain_streams.py`,
  `analytic_streams.py`.
- Hooks: four lines at the end of `models/catalogue.py`, one line at the end
  of `analytic.py`, and in `explain.py` one import line and three two-line
  hooks (rule text, hints, what to watch), placed before the generic
  compartmental text so that the model gets its own sentences.
- The web interface needs no change to run PM-011. It has no default rates,
  so the user must enter all four; the run needs at least two initial nodes
  for both contagions to be present.
## 20.A criticality package

Three rows: PM-087 (Olami–Feder–Christensen, engine E7), PM-131 (Forest-fire
model, engine E1) and PM-132 (Bak–Sneppen, engine E1). PM-087 was implemented
from the published letter, read in full in the copy on the third author's
university page. PM-131 and PM-132 are blocked: no copy of either letter
could be read. The source-access list had no open copy for any of the three.

### 20.A.1 PM-087 Olami–Feder–Christensen: implemented; B at α = 0.20 and at α = 0.25 reproduce; what the letter leaves open

Source read: Olami, Feder, Christensen, "Self-Organized Criticality in a
Continuous, Nonconservative Cellular Automaton Modeling Earthquakes", Phys.
Rev. Lett. 68, 1244-1247 (24 February 1992), the scan of the published letter
at https://zeeman.cmth.ph.ic.ac.uk/people/k.christensen/papers/published/prl68_1992a.pdf
(linked from the author's page on the model; the page names the host
www.cmth.ph.ic.ac.uk, whose certificate is issued to zeeman.cmth.ph.ic.ac.uk,
so that name was requested). The scan has no text layer; all four pages were
read as images.

- **Rule (p. 1245, steps 1 to 4, Eq. 7).** An L × L array; every site starts
  with a random value between 0 and F_th; any site with F ≥ F_th is set to 0
  and each of its four nearest neighbours gains αF; this is repeated until
  the earthquake is "fully evolved"; then the largest value F_max is found
  and F_th − F_max is added to all sites. The boundary is "rigid, implying
  that F = 0 on the boundary". The size of an earthquake is "the total number
  of relaxations". Implemented exactly so, as a new rule kind
  `threshold-release` of engine E7; one step of a run is one earthquake.
- **Registry against source.** The row says "Deterministic": the dynamics is,
  the starting values are random. "Key parameters: conservation level α,
  threshold": the source calls 4α the level of conservation and gives no
  value for the threshold F_th, which only sets the unit of force. The row
  claims static graphs in general; the source defines the model on the
  square array with the rigid boundary only, and the implementation is
  restricted to that (an open two-dimensional lattice; rectangular allowed).
- **Left open by the source, and what was done.**
  (a) Whether the sites at the threshold relax together or one after the
  other. Here: together, sweep after sweep. On the square lattice nothing is
  open within a sweep: an earthquake starts at one site, so the sites of a
  sweep lie on one sublattice and are never neighbours. A depth-first order
  across sweeps would be a different reading; it was not tried.
  (b) How many earthquakes are left out before measuring. Here: a parameter
  `warmup`, default 0 (chosen).
  (c) The value of F_th. Here 1 (chosen; unit only; checked exactly against
  F_th = 4).
  (d) The fit range of the exponents. In the tests: 3 ≤ E ≤ 100 on 35 × 35.
- **Published numbers compared.** B ≈ 0.91 at α = 0.20 (Fig. 3, L = 15 to
  50): measured 1 + B = 1.909 on 35 × 35 (10^6 earthquakes left out, 2 × 10^6
  measured, least-squares slope of log P(E) for 3 ≤ E ≤ 100; other seeds
  1.912, 1.919, 1.927; on 50 × 50 one run gave 1.874). B = 0.22 in the
  conservative case α = 0.25 (p. 1247, Fig. 2b): measured 1 + B = 1.200,
  1.197, 1.197 for three seeds, 0.02 below the published value; within the
  test's tolerance of 0.05, which is meant to cover the unstated fit range
  (moving the range within 3..100 moves the slope at α = 0.20 by about 0.03).
  Both are asserted in tests marked slow.
- **Not compared.** The other points of Fig. 2(b) (given only as a plot),
  the cutoff scaling L^2.2, the transition to localised behaviour near
  α ≈ 0.05 and B = 2 near α ≈ 0.07.
- **Not implemented.** The anisotropic case α1 ≠ α2 (Eq. 6 defines it; the
  letter leaves it to a later paper) and the test with noise "with zero mean
  and with a variance up to 0.25 F_th in each relaxing site" (one sentence,
  no distribution, not said where the noise enters).
- **Floating point and ties.** Two sites that relax in the same earthquake
  are both 0 and rise together; if neither receives anything they reach the
  threshold at the same moment and, in exact arithmetic, slip in the same
  earthquake. The engine puts every site that is exactly equal to the largest
  at the threshold. Sites that are equal in exact arithmetic but received the
  same amounts in a different order can differ in the last binary digit and
  then slip in two earthquakes separated by a loading of about 1e-16. On
  35 × 35 at α = 0.20 this was 139 of 300000 earthquakes (0.05%), 110 of
  them of size 1. Any floating-point implementation has this; the letter does not
  discuss it. For this reason the comparison with the exact-arithmetic
  reference implementation in the tests runs up to the first exact tie of
  each case (103 and 184 earthquakes in two of the three cases; the third had
  no tie in its 400).
- **A guard that is ours.** An earthquake that would pass 1000 relaxations
  per site is cut off and the run ends with "size-limit". With α ≤ 0.25 on an
  open lattice every earthquake ends by itself; the largest seen at α = 0.25
  on 35 × 35 had 6786 relaxations (5.5 per site). `warmup` times the number
  of sites may not exceed 10^10 (the drive touches every site once per
  earthquake).

### 20.A.2 PM-131 Forest-fire model: blocked, the source could not be read

- Source: B. Drossel, F. Schwabl, "Self-organized critical forest-fire
  model", Phys. Rev. Lett. 69(11), 1629-1632 (1992),
  doi:10.1103/PhysRevLett.69.1629.
- OpenAlex, Unpaywall and Semantic Scholar list the letter as closed; CORE
  has two records of it, neither with a file; a title search at OSTI did not
  return it; a lookup at fatcat answered 404. No arXiv version and no author
  or institutional copy was found by web search; the address tried for the
  first author's group publication page did not exist.
- The publisher's PDF address answered a plain request for the companion
  row's letter (PM-132) with HTTP 403; it was not requested again for this
  one.
- A web search returned a text copy on a publisher host
  (harvest.aps.org/v2/journals/articles/10.1103/PhysRevLett.69.1629/fulltext).
  The permission system of the build session refused the request; nothing
  was tried to reach it another way.
- What is openly available are other papers: the review by Clar, Drossel and
  Schwabl (arXiv cond-mat/9610201), Drossel and Schwabl's later papers, the
  Physica A paper of the same year. They were not used.
- Nothing was implemented. Note for whoever obtains the letter: the row's
  engine is E1 with "growth probability p, lightning probability f"; the
  abstract says the critical state needs the limit f → 0 with the time
  scales of growth and burning separated, so check which update the letter
  itself prints (synchronous with fire lasting one step, or instantaneous
  burning of a cluster).

### 20.A.3 PM-132 Bak–Sneppen: blocked, the source could not be read

- Source: P. Bak, K. Sneppen, "Punctuated equilibrium and criticality in a
  simple model of evolution", Phys. Rev. Lett. 71(24), 4083-4086 (1993),
  doi:10.1103/PhysRevLett.71.4083.
- OpenAlex, Unpaywall and Semantic Scholar list the letter as closed; CORE
  has a record without a file; OSTI has the bibliographic record only (id
  5207364, no full text); a lookup at fatcat answered 404; no arXiv version
  was found. The
  publisher's PDF address answered a plain request with HTTP 403. Two
  addresses tried for the second author's pages did not exist or did not
  answer.
- The same publisher host as in 20.A.2 was not requested for this letter
  after the refusal there.
- What is openly available are other texts: Flyvbjerg, Sneppen, Bak (PRL
  71, 4087), Sneppen et al. (PNAS 1995), the review by Bak and Boettcher
  (cond-mat/9701157), de Boer et al. (cond-mat/9409074), and teaching
  hand-outs. They were not used.
- Nothing was implemented. The row's remark in section 4.2 stands: the state
  is continuous, which fits E1 only under a broad reading.

### 20.A.4 Shared code touched by the package

- `spec.py`: one new rule kind, `threshold-release` (placed after the
  sandpile rule), and its entry in the rule union.
- New modules: `engines/e7_release.py`, `models/catalogue_criticality.py`,
  `explain_criticality.py`.
- Hooks: `engines/__init__.py` (one import and one entry added to
  `RULE_ENGINES` after the table), `explain.py` (import, how, hints, watch),
  `api/checks.py` (the check of the network before a run),
  `models/catalogue.py` (three lines at the end).
- Why a new rule kind and not the sandpile rule. The sandpile rule has
  integer heights, a fixed quantum, one avalanche per run from a prepared
  pile and a perturbation at one site. This model has real-valued forces, a
  transfer proportional to the force, a global drive and a run that is a
  sequence of earthquakes. The kernels share nothing but the shape of a
  sweep.
- The web interface needs no change to run the model: it needs a network
  built with the lattice generator, two sides, not wrapping around; there is
  no initial condition to choose and no node states, so a run shows series
  only.
## 20.D markets3 package

### 20.D.1 PM-056 Network coordination game: implemented

- **Source read.** S. Morris, "Contagion", Review of Economic Studies
  67(1), 57-78 (2000): the published article, from a copy of the journal's
  PDF kept on a course page of IASI-CNR (OpenAlex lists no open copy; the
  publisher's page was not requested). Secs. 1-8 in full, of the appendix
  Lemmas 1, 2 and 4 and the proofs of Propositions 1 and 2; the remaining
  proofs skimmed.
- **What is implemented.** The source's deterministic best response
  dynamics (Sec. 2): every player plays one of two actions against all
  neighbours; action 1 is a best reply when at least the share q of the
  neighbours play it; all players revise at once; a player who is
  indifferent takes action 1. As a choice, the monotone operator of Sec. 5
  (a player on action 1 stays). A run ends at an equilibrium or at two
  configurations that alternate (the source's two-cycle on a line, Sec. 7).
- **Registry against source.** (1) The registry calls the process monotone
  adoption ("adoption when enough neighbours make it the best response") and
  files it under engine E2, whose existing rule switches nodes on for good.
  The source's dynamic is not monotone: a player returns to action 0 when
  too few neighbours play action 1. It is implemented as the source defines
  it, on E2 with a rule kind of its own, and the monotone version is a
  setting. (2) "payoffs a and b": only the ratio q of payoff differences
  enters (the source's Eq. 2.1); q is the parameter. (3) The registry claims
  the multilayer substrate; the source has one network. Static only.
- **Infinite against finite.** All results of the source are for an
  infinite population. The dynamic is defined for any network and is what
  runs; the contagion thresholds are tested on lattices with periodic
  boundaries large against the starting group.
- **Chosen by the implementer.** The default q = 0.3: the source gives q no
  value. A player without neighbours keeps its action (the source assumes a
  connected network). Link weights are refused (the source names them only
  as an extension).
- **Not implemented.** Revision at random times (Sec. 7.1), random initial
  conditions as a threshold of their own (Sec. 7.2) and mutations
  (Sec. 7.3): the source discusses them without defining a process of its
  own.
- **Checks.** The operator against an exact calculation with sets and
  fractions on random graphs, ties included; Example 1 and the two-cycle of
  Sec. 7 on a ring; Table 1 (thresholds 1/2, 1/2, 1/2, 3/8, 5/12, 7/16,
  9/26): at exactly the threshold a small ball converts the whole lattice,
  1e-6 above it does not and a band of n + 1 layers holds out against
  everybody else; Example 2 (1/(2m)); Example 4 (regions) and Example 5 (a
  hierarchy cut after a number of levels), 1/(m+1); Lemma 4's bound
  (M + 1) #X for q above 1/2; a group more than (1 - q)-cohesive never
  switches; a worked case in which best replies blink and the monotone
  operator spreads.
- **Nothing failed to reproduce.** No misprint found that affects the
  model.
- **Run time.** 10,000 nodes, 12 periods: about 0.01 s.

### 20.D.2 PM-138 Liquidity hoarding: implemented

- **Source read.** P. Gai, A. Haldane, S. Kapadia, "Complexity,
  concentration and contagion", Journal of Monetary Economics 58(5),
  453-470 (2011), in the authors' version of 1 August 2011 on the Bank of
  England's site ("Forthcoming in Journal of Monetary Economics, 58(5)"),
  34 pages, all of it; Eq. 1, Table 1 and Figs. 6 to 8 on page images
  because the text layer loses λ, μ and the minus signs. The same file is
  also on the site of De Nederlandsche Bank. Not checked against the
  printed article.
- **What is implemented.** The liquidity condition, Eq. 1, with repo
  liabilities set by Eq. 4 at the initial haircut; a bank that fails it
  hoards (withdraws the fraction λ of its deposits from every borrower) for
  the rest of the run; rounds until nobody is added. The rounds use the
  round kernel of the existing monotone activation engine; the rule kind is
  new because the threshold of a bank comes from seven balance-sheet
  quantities and because a bank can be short before any lender hoards,
  which the existing rule does not allow.
- **Disagreement inside the source.** Eq. 1 calls a bank liquid when the
  expression is strictly positive, so a bank left with exactly nothing
  hoards. Eqs. 2 and 3, derived from it, use strict inequalities in the
  other direction, which puts that bank on the liquid side. With the
  haircut at 0.2 every bank with 15 lenders of which one hoards is in this
  position, so the choice matters for Fig. 6. Measured on 1000 networks of
  250 banks per point, frequency of systemic hoarding with the haircut
  shock at average degree 20, 22, 24: Eq. 1 reading 0.842, 0.579, 0.313;
  the other reading 0.692, 0.374, 0.168; Fig. 6 shows 0.845, 0.555, 0.275.
  Eq. 1 is followed.
- **Fig. 6 reproduced.** Frequency of systemic hoarding, figure (read
  from the page image) against 600 networks per point here. Baseline,
  average degree 2: 0.80 / 0.812; 5: 0.965 / 0.967; 9: 0.78 / 0.800; 10:
  0.61 / 0.613; 12: 0.215 / 0.207; 20: 0 / 0. With the haircut shock, 10:
  1.0 / 1.0; 20: 0.845 / 0.842; 22: 0.555 / 0.528; 24: 0.275 / 0.275. The
  mean extent of a systemic episode is 0.80 at degree 2 and above 0.99 from
  degree 5, as in the figure. The test asserts each frequency within three
  standard errors of the difference (600 networks here, 1000 in the source)
  plus a reading error of 0.015. In earlier trials with other random
  numbers (400 to 1000 networks per point) single points differed from the
  figure by up to 0.06 (0.435 against 0.375 at degree 23 with the shock;
  0.74 against 0.695 at degree 11 for the targeted shock), about two to
  three standard errors. The targeted-shock curve of Fig. 6 was compared in
  such a trial only (400 networks per point; at the 7 degrees read from
  the figure the differences lie between -0.03 and +0.05) and is not
  asserted by a test.
- **Not compared.** Figs. 7 to 10 use networks with geometric degree
  distributions built "following the algorithm outlined by Newman et al
  (2001)". The source does not say whether the geometric distribution
  starts at 0 or 1 nor what is done with repeated links and self-links, and
  the package has no such generator; these figures were not attempted.
- **Not implemented.** Policy Exercise 4's partial withdrawal ("their
  liquidity shortfall plus half of any remaining interbank assets"): one
  sentence, no equation, and the shortfall of a bank that has only been
  chosen to hoard is not defined. A constant λ below 1 is available. New
  interbank borrowing L^N (0 throughout the source) is not a parameter.
- **Registry against source.** The registry gives randomness "either" and
  state "binary", both consistent. Nothing else disagrees.
- **Chosen by the implementer.** No default. The banks chosen at the start
  hoard whatever their balance sheet (the source's "very large" shock). A
  link u -> v means u lends to v; on an undirected network each link is a
  loan in both directions. Exact ties are decided with a margin of 1e-12 of
  the size of the terms of Eq. 1.
- **Checks.** Hand-worked networks; every round against Eq. 1 evaluated
  literally in exact fractions with a balance sheet, haircut and shock per
  bank; the tipping point of Eq. 3 on regular networks (7.5 and 15, and
  other balance sheets); Fig. 6; banks short before any withdrawal.
- **Run time.** 250 banks: under 0.01 s a run; the Fig. 6 test (6,000
  networks) about 35 s, marked slow.

### 20.D.3 PM-298 Proportional response dynamics: blocked

The registry's source is F. Wu, L. Zhang, "Proportional response dynamics
leads to market equilibrium", STOC 2007, pp. 354-363, doi
10.1145/1250790.1250844. It could not be read:

- dl.acm.org answered a plain request for the PDF with HTTP 403;
- OpenAlex, Unpaywall and Semantic Scholar list the paper as closed, with
  no repository copy;
- CORE records two authors' copies, both gone: `hpl.hp.com/personal/
  Li_Zhang/papers/p2m-c.pdf` (a request to that host got no answer) and
  `research.microsoft.com/en-us/um/people/lzha/papers/p2m-c.pdf` (redirects
  to the front page of Microsoft Research); CORE's own PDF answered 403;
- CiteSeerX, which holds a cached copy, now redirects every request to an
  archive snapshot (web.archive.org); the session's network policy reset
  that connection, and it was not tried another way;
- arXiv has no version.

Two PDFs that a web search offered under the names `prop_response.pdf` and
`propresponse.pdf` are Birnbaum, Devanur and Xiao, "Distributed algorithms
via gradient descent for Fisher markets" and its long version: a different
paper, discarded. Zhang's later "Proportional response dynamics in the
Fisher market" is a different paper and a different market (buyers with
money; the registry row describes traders who exchange what they received),
so it is not an authors' version either. Nothing was implemented. To
unblock: the paper from the owner.

### 20.D.4 Shared code touched by the package

- `spec.py`: two rule kinds, `threshold-play` and `funding-withdrawal`
  (classes before the union, one line in the union).
- New modules: `engines/e2_markets3.py` (two stepped engines; the second
  calls the round kernel of `engines/e2_monotone.py`, which is unchanged),
  `models/catalogue_markets3.py`, `explain_markets3.py`,
  `analytic_markets3.py`.
- One-line hooks: `engines/__init__.py` (import and two entries in
  `RULE_ENGINES`), `explain.py` (four places), `analytic.py`,
  `models/catalogue.py`, `api/checks.py` (two lines: a weighted network for
  PM-056 and a per-bank list of the wrong length for PM-138 are refused
  before the run).
- The web interface needs no change to run the two models. To reproduce the
  source's targeted shock for PM-138 the user has to enter the node with the
  most outgoing links; the check's hint names it.
## 20.E insects package

Three registry rows: PM-306 Response-threshold division of labour, PM-237
Self-organizing hierarchy (Bonabeau), PM-066 Ant colony stigmergy.
`source_access.json` lists no open copy for any of the three. PM-237 and
PM-066 are implemented from the papers the registry cites; PM-306 is
blocked. Trial code and the downloaded papers are outside the repository.

### 20.E.1 PM-306 Response-threshold division of labour: blocked, Eq. 3 as printed takes the stimulus below zero and it then runs away

Source read: Bonabeau, Theraulaz, Deneubourg, "Quantitative study of the
fixed threshold model for the regulation of division of labour in insect
societies", Proc. R. Soc. Lond. B 263, 1565-1569 (1996), doi
10.1098/rspb.1996.0229. The publisher's page answered 403. The published
article (a JSTOR scan, 5 pages and a cover sheet) was fetched by a plain
request from the second author's page at CNRS
(`guy-theraulaz.cnrs.fr/wp-content/uploads/2026/05/16.pdf`, linked from his
list of journal articles as number 16). Read in full; Eqs. 1-3 and the
figures from page images.

- **What it states.** One task, two castes, N individuals, no network (the
  registry claims a static network with medium confidence; the source has
  none: every individual senses the same stimulus s). An inactive individual
  of caste i starts the task with probability s²/(s² + θ_i²) per time step
  (Eq. 1); an active one stops with probability p (Eq. 2);
  s(t+1) = s(t) + δ − (α/N)(N_1 + N_2), with N_i the active individuals of
  caste i (Eq. 3). Figs. 2-4: θ_1 = 8 (majors), θ_2 = 1 (minors), α = 3,
  δ = 1, p = 0.2, N = 10 and 100. A two-task version is described in words
  (Sec. 3).
- **What it leaves open.** (1) What happens when Eq. 3 takes s below zero.
  Nothing in the text bounds s; the only remark is that the parameters
  "have been adjusted so as to prevent the stimulus from diverging or from
  becoming much smaller than the thresholds". (2) The order within a time
  step (individuals first or stimulus first). (3) The length of a
  simulation: Figs. 2, 4, 5 and 6 plot "number of acts per major during
  simulation" without it, so their vertical scales cannot be compared with
  a run. (4) The starting stimulus (the text says the results do not depend
  on it).
- **Trial, most literal reading.** Eqs. 1-3 as printed, individuals updated
  together with the stimulus of the start of the step, then Eq. 3; s(0) = 0,
  nobody active; 1000 steps; 40 runs per point. With the published
  parameters the minors overshoot (they stay at work for 1/p = 5 steps
  after the stimulus is gone), Eq. 3 takes s below zero, and because Eq. 1
  depends on s², a negative stimulus recruits as a positive one does: more
  work, a more negative stimulus, without end (s falls by about 1.5 per
  step). Share of runs that end with s below −100, by fraction of majors
  0.1, 0.2, ..., 1.0:

  | N | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.85 | 0.68 | 0.50 |
  | 100 | 0.80 | 0.47 | 0.12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

  The share of time a major is at work then comes out at 0.83 to 0.48
  (N = 10) instead of rising from near zero, so the curve of Fig. 2, the
  paper's central result (shown for N = 10 and N = 100), does not appear.
  The other order within a step gives the same.
- **Two readings the text does not state, tried one at a time.** (a) The
  stimulus is held at zero when Eq. 3 would take it below. (b) The stimulus
  may go below zero but nobody responds to a negative one. Share of time a
  major is at work, fractions 0.1 to 1.0 (N = 100): (a) 0.010, 0.013,
  0.017, 0.024, 0.040, 0.079, 0.146, 0.217, 0.280, 0.332; (b) the same to
  three decimals; N = 10 within 0.003 of these. Both have the shape of
  Fig. 2 (flat and low up to a fraction of about 0.5, then rising to one
  third, which is δ/α as Eq. 3 demands when all are majors), and of Fig. 4
  (with θ_1 = 2 the curve starts at 0.134, 40% of its final value; the
  figure shows about 30 of 70).
- **Fig. 3 is not reproduced by any reading.** It shows 5 to 10 majors at
  work (of the 20 majors of N = 100 at a fraction of 0.2) before the demand
  is doubled at t = 500, and peaks near 28, more than there are majors.
  Readings (a) and (b) give 0.26 majors at work before and 3.7 after. The
  rise after t = 500 is there; the level is not, and the figure's level
  also disagrees with the paper's own Fig. 2 at the same parameters.
- **Decision.** The rule as printed does not give the central result, and
  a reading that does has to be added by the implementer; (a) and (b) agree
  with each other but neither is in the text. By the line of D-050 the
  model is not kept: built, measured, removed. The trial code is in the
  scratch directory (`batch17/insects/trial/ftm_trial.py`,
  `ftm_trial2.py`). If the owner accepts reading (a) as what "stimulus
  intensity" implies, the model is small: one stimulus, two castes, three
  equations.
- **Registry and source.** The row files the model under E1 with a static
  network; the source is a single well-mixed colony. "Key parameters:
  response thresholds, stimulus growth rate" agrees with the source.

### 20.E.2 PM-237 Self-organizing hierarchy (Bonabeau): implemented; open details of the lattice simulation, misprints, and a formula that describes another index than it says

Source read: Bonabeau, Theraulaz, Deneubourg, "Phase diagram of a model of
self-organizing hierarchies", Physica A 217, 373-392 (1995), doi
10.1016/0378-4371(95)00064-E. ScienceDirect answered 403 and the copy
listed at HAL points to a library service that asks for a login. The
published article (a scan, 20 pages) was fetched by a plain request from
the second author's page at CNRS
(`guy-theraulaz.cnrs.fr/wp-content/uploads/2026/05/12.pdf`, number 12 of
his list of journal articles). Read in full; Figs. 5 and 6 and the
equations from page images.

- **What is implemented.** The Monte Carlo simulation of Sec. 2: N
  individuals on a square lattice, at most two per site, a fight when two
  share a site (win probability 1/(1 + exp(−η(F_i − F_j))), forces ±1),
  relaxation F → F − μ tanh(F) in every step (or F → F − μF, which the
  source names as an alternative), the dominance index X = D/(D + S) and
  the order parameter σ² = Σ(X_i − ½)². The registry files the model under
  E12 with a static network claimed at low confidence; the source's own
  lattice is used and no network is supplied. Its "density, memory decay"
  are ρ and μ.
- **Not implemented as a model.** The mean-field equations of Sec. 3
  (Eq. 2, ordinary differential equations with a small added noise whose
  size is not given). Their results are in `unde.analytic` and are checked
  in the tests by integrating Eq. 2 there.
- **Details the text leaves open, and the reading used.** "N individuals
  performing a random walk on a 2D square lattice: at each discrete time
  step, all individuals arrive at a site where there may be another
  individual (there are 0, 1, or 2 individuals at any particular site)".
  Not stated: the boundary (read: periodic); the move (to one of the four
  nearest sites, chosen at random); how the limit of two is kept (a move
  onto a site that holds two is not made); the order of the moves (one
  individual after the other, in a fixed order); the start (random places,
  two per site at most; forces zero); the order of fight and relaxation
  (moves, fights, relaxation). No other reading was tried.
- **Central result with this reading** (N = 500, μ = 0.1, 10^6 time steps,
  one run each; the figure values are read off Figs. 5 and 6 to about
  0.005 in σ²/N and 0.01 in ρ):

  | η | ρ | σ²/N, engine | σ²/N, figure |
  |---|---|---|---|
  | 5 | 0.08 | 0.0001 | 0 |
  | 5 | 0.10 | 0.0002 | about 0.006 |
  | 5 | 0.115 | 0.010 | about 0.025 |
  | 5 | 0.13 | 0.031 | about 0.047 |
  | 5 | 0.16 | 0.052 | about 0.06 |
  | 5 | 0.2 | 0.067 | about 0.07 |
  | 5 | 0.3 | 0.077 | about 0.08 |
  | 5 | 0.5 | 0.082 | about 0.08 |
  | 0.05 | 0.15 | 0.0000 | 0 |
  | 0.05 | 0.2 | 0.012 | 0 |
  | 0.05 | 0.25 | 0.048 | about 0.07 |
  | 0.05 | 0.3 | 0.069 | about 0.08 |
  | 0.05 | 0.5 | 0.081 | about 0.08 |

  Reproduced: no hierarchy below a density of about 0.1 for η = 5 and a
  continuous rise above it to the plateau 1/12; for η = 0.05 nothing up to
  0.15 and a steeper rise between 0.2 and 0.3. Not reproduced point by
  point: on the rise the engine's values lie below the figure's by 0.01 to
  0.02, as if shifted by about 0.01 in density, and for η = 0.05 the figure
  shows exactly zero at 0.2 and nearly the plateau at 0.25 (the paper's
  "discontinuous jump") where the engine gives 0.012 and 0.048. Whether the
  rise for η = 0.05 is a jump cannot be told from these runs. The tests
  assert the zero below 0.1, the values at 0.2 and 0.5, and the later rise
  for η = 0.05; they do not assert the points on the rise.
- **Linear relaxation.** The source says that with F → F − μF "only
  continuous transitions are observed" and gives no parameters. With
  μ = 0.1 and η = 5 the engine shows no hierarchy at any density up to 2
  (σ²/N at most 0.0003 after 10^5 steps); with μ = 0.001 it shows one at
  density 0.3 (0.059). Nothing is asserted about it.
- **Misprints and inconsistencies in the source.**
  1. Figs. 5 and 6 label the vertical axis σ/N with values up to 0.09. With
     σ² = Σ(X_i − ½)² ≤ N/4, σ/N is at most 1/(2√N) = 0.002 for N = 50 000.
     The values fit σ²/N, whose largest value for an evenly spread ranking
     is 1/12 = 0.083, the plateau of the figures.
  2. The captions of Figs. 2, 3 and 4 give lattices of 55 × 55, 70 × 70
     and 100 × 100 for 50 000 individuals, densities of 16.5, 10.2 and 5,
     which the limit of two per site excludes and which the captions
     describe as near and below ρ_c ≈ 0.1. The text says the side ranges
     from 300 to 1000; 550, 700 and 1000 (densities 0.165, 0.102, 0.05)
     would fit the descriptions.
  3. The caption of Fig. 5 gives the second value of η as 0.05, the text
     below it as 0.005. 0.05 is used here.
  4. Eq. 17, the profile "X_i = i/N ± μ/(2ρ)", is derived with
     F_i/(ρt) = 2X_i − 1, which holds for X = D/(D + S) only without
     forgetting. Integrating Eq. 2 (in the tests) shows that Eq. 17
     describes ½ + F_i/(2ρt), the index measured from the growth of the
     forces, to within 0.01, while the index counted from wins and losses
     is i/N itself where the ranking is strict (0.000 and not 0.05 for the
     lowest rank at ρ = 1, μ = 0.1). Between Eqs. 15 and 16 a factor ρ is
     missing on the left-hand side of Eq. 16; Eq. 17 follows with it.
     `unde.analytic.hierarchy_mean_field_profile` states which index it
     gives.
- **Mean field and simulation.** The mean-field critical density
  2μ/[η(1 + 1/N)] is 0.04 for η = 5, μ = 0.1 and 4 for η = 0.05, where the
  simulation shows about 0.1 and about 0.2. The source says the two differ
  for small η. The explanation text quotes the mean-field value as a guide
  to direction only.
- **Defaults.** η = 5, μ = 0.1 and the tanh relaxation are the source's
  (Sec. 2); N = 500 is the smaller population of Fig. 6. Chosen: the
  density 0.3 (inside the range of Figs. 5 and 6, above the critical
  density) and 100 time steps per recorded step.
- **Own result used in a test.** The share of individuals that share a
  site per step, 2p_2/ρ with site occupancies distributed as z^k/k!, is
  not in the source; it follows from the walk leaving all arrangements
  equally likely, and the engine agrees with it to 0.1% to 0.9%.
- **Run time.** The default run (500 individuals, 100 000 time steps):
  1.6 to 2.1 s. 10^6 time steps: about 17 s. The source's 50 000
  individuals for 10^6 steps would take about half an hour.

### 20.E.3 PM-066 Ant colony stigmergy: implemented as the ant-cycle algorithm; what the source leaves out

Source read: Dorigo, Maniezzo, Colorni, "Ant System: optimization by a
colony of cooperating agents", IEEE Transactions on Systems, Man, and
Cybernetics - Part B 26(1), 29-41 (1996), doi 10.1109/3477.484436. The
first author's own pages at the Université Libre de Bruxelles could not be
reached (the connection was closed). The published article with the
journal's page numbers (13 pages, carrying a university library's download
stamp) was fetched by a plain request from a course page of the University
of Granada (`sci2s.ugr.es/.../Ant_System_Dorigo_IEEE_SMC_1996.pdf`); a
second copy of the same article, reset to 10 pages, on a University of
Washington course page was fetched as well and not used. Read in full.

- **What is implemented.** The ant-cycle algorithm of Secs. II and III on
  a symmetric travelling salesman problem: transition probabilities
  (formula 4), tabu list, trail update after every complete tour (formulas
  1-3), the stop at NC_MAX or when all ants make the same tour; the elitist
  strategy of Sec. V-C as an option; uniform or random placement of the
  ants (Sec. V-B). The registry's "evaporation ρ, trail and visibility
  exponents" are ρ, α and β. Note that the source's ρ is the share of
  trail that stays; 1 − ρ evaporates.
- **Registry and source.** The registry describes agents that "deposit
  and follow decaying traces in the environment" on a static network. The
  source's environment is the complete graph of the towns of a travelling
  salesman problem with their distances, and its ants have a memory of the
  towns visited. The model therefore takes no network: the towns are the
  source's T × T grid problems (Sec. V-A, Fig. 11, Table II) or, from
  Python, any list of coordinates. A sparse network would need a rule for
  an ant with no unvisited neighbour, which the source does not have.
- **Not implemented.** Ant-density and ant-quantity: Sec. III gives what
  an ant lays per move (formulas 5 and 6) but not the trail update that
  goes with it (when evaporation is applied), and refers to earlier
  reports. The asymmetric problem, quadratic assignment and job-shop
  scheduling (Sec. VII): the latter two are sketched, with details in
  other papers. The node branching of Figs. 5 and 7 (it needs a cut-off ε
  that is only called "very small").
- **Oliver30.** The paper's main benchmark (Figs. 3-10, Tables I, III, IV;
  best tour 423.741) is not offered and none of those results is checked:
  the coordinates of the 30 towns are in the paper's reference [34], not
  in the paper.
- **The initial trail c.** "a small positive constant c" (Sec. II), no
  value. Default 1, marked as chosen. On the 4 × 4 grid with β = 1, 2, 5
  (30 runs each, pre-implementation trial) the mean number of cycles to
  the optimum was 23.6, 23.3, 22.8 (β = 1), 6.9, 6.8, 7.2 (β = 2) and 2.4,
  2.3, 2.6 (β = 5) for c = 10⁻⁶, 10⁻², 1, and 31.5, 12.9, 4.9 for
  c = 100: no effect up to 1, slower above.
- **Zero trails.** A trail that is not renewed is multiplied by ρ per
  cycle and reaches exactly zero in floating point after about 1075 cycles
  at ρ = 0.5. If every edge an ant could take has trail zero, formula 4 is
  0/0. The engine then chooses by visibility alone (formula 4 for equal
  trails). The weights of formula 4 are compared through their logarithms,
  so that τ^α does not reach zero earlier than τ does.
- **Table II.** "the algorithm always found the optimal solution" on the
  grids up to 8 × 8, with average numbers of cycles 5.6, 13.6, 60, 320,
  970. The table does not say which parameters were used. Asserted here:
  the optimum (160, 254.1, 360) is found in every one of ten runs on the
  4 × 4, 5 × 5 and 6 × 6 grids with the source's best set (α = 1, β = 5,
  ρ = 0.5, Q = 100). Not asserted, measured: mean cycles to the optimum
  2.9, 6.2 and 26.5 with β = 5 (30, 20 and 10 runs); 8.2, 15.4 and 78.2
  with β = 2; 28.6 and 83.4 with the default β = 1 on the two smaller
  grids, and on the 6 × 6 grid the optimum in 4 of 10 runs within 1000
  cycles. The table's numbers lie between those for β = 2 and β = 5. The
  7 × 7 and 8 × 8 grids were not run to the optimum.
- **Fig. 12** (communication helps) is reproduced in direction: on the
  4 × 4 grid with β = 5, 2.9 cycles to the optimum with α = 1 against 10.0
  with α = 0. Fig. 13 (cycles against the number of ants) is not checked.
- **Stagnation.** With α = 5 on the 5 × 5 grid 8 of 10 runs end within 20
  cycles with all ants on one tour and none of the ten finds the optimum,
  as Sec. IV describes for high α. Two of the ten do not end within 2000
  cycles: the ants settle on a few tours that differ by where an ant
  starts. The source's stop rule is implemented as written (all ants make
  the same tour, compared as closed paths in either direction); with three
  towns or one ant it ends the run after the first cycle.
- **The grid optimum.** `unde.analytic.ant_grid_shortest_tour` gives
  T² × edge for even T and (T² − 1 + √2) × edge for odd T. The source
  prints the five values of Table II, which these are, and not the
  formula; the 3 × 3 value is confirmed by enumeration in the tests.
- **Defaults.** α = 1, β = 1, ρ = 0.5, Q = 100 (Sec. IV, "The default
  value of the parameters"), one ant per town (Sec. IV), uniform placement
  (footnote 5), no elitist ants (the algorithm of Sec. III), the 4 × 4
  grid with edge 10 (Sec. V-A). Chosen: c = 1.
- **Run time.** The default problem, 1000 cycles: about 0.1 s. The 6 × 6
  grid, 600 cycles: about 0.4 s. 400 towns and 400 ants: about 0.4 s per
  cycle.

### 20.E.4 Shared code touched by the package

- `spec.py`: two names added to the models of the existing agent rule
  (`contest-hierarchy`, `ant-system`) and two entries in its docstring. No
  new rule kind and no new engine class.
- New modules: `engines/e12_insects.py` (the two models, registered with
  the agent engine of E12), `models/catalogue_insects.py`,
  `explain_insects.py`, `analytic_insects.py`.
- One-line hooks in `engines/__init__.py`, `analytic.py`,
  `models/catalogue.py` (four lines) and `explain.py` (seven lines). No
  change to `api/checks.py`.
- Both models run without a network and without an initial condition to
  choose, so the web interface needs no change to run them. The ant model
  returns the trail on every edge and the best tour by town; the interface
  has no view that draws a tour over town coordinates.
- Existing tests that fail only because the models now exist, left as
  they are: the state counts in `tests/unit/test_api.py` and
  `test_model_pages_list_every_implemented_model` in
  `tests/unit/test_status.py`.
## 20.C wireless package

Three rows: PM-157 (Backpressure routing, engine E9), PM-281 (Slotted ALOHA,
engine E1) and PM-289 (Belief propagation, engine E4). All three were
implemented from the cited paper, each read in full. The source-access list
had no open copy for any of the three; the copies read are an institutional
deposit, a course page and the author's own site. All requests were plain
requests.

### 20.C.1 PM-157 Backpressure routing: implemented; restrictions, and the points the source leaves to choice

Source read: Tassiulas and Ephremides, "Stability Properties of Constrained
Queueing Systems and Scheduling Policies for Maximum Throughput in Multihop
Radio Networks", IEEE Transactions on Automatic Control 37(12), 1936-1948
(1992), as deposited in the University of Maryland repository
(http://hdl.handle.net/1903/5346): a technical report cover (CSHCN TR 92-3 /
ISR TR 92-129) followed by the journal pages. The file has no text layer;
all pages were read as page images. One plain request to the DOI returned
an empty reply from the publisher; it was not pursued.

- **Rule.** The source's policy pi_0 (Sec. III.B) on its constrained
  queueing system (Sec. II, Eq. 2.1). Stage 1: each link gets, per class,
  the weight (queue at its origin minus queue at its end) times the service
  probability, the whole origin queue if the end is the destination; the
  link's weight is the largest over classes. Stage 2: an allowed set of
  links of largest total weight is chosen. Stage 3: a chosen link is
  switched on only if the queue it serves holds more packets than there are
  links leaving its node. Then service (success with the service
  probability), then arrivals.
- **Restrictions.** One destination node per class (the source allows a set
  of nodes); one service probability for all links; Poisson arrivals, equal
  at all source nodes (the source asks only for independent, identically
  distributed arrivals with finite second moments); two constraint sets:
  the matchings of the network (the source's radio network with secondary
  interference tolerated, Sec. V.A) and all link sets. Not implemented: the
  radio network without that tolerance, the systems of Sec. V.B-C.
- **Chosen here (the source says "arbitrarily" or is silent).** Among
  classes of equal weight a link takes the first; links of weight 0 are
  left out of the chosen set; ties between sets of equal weight are broken
  by the matching routine; an undirected link is two servers, one per
  direction; the network starts empty. All parameter defaults are chosen:
  the source has no simulations and no numerical example.
- **Registry against source.** The registry names temporal networks as a
  substrate; the source defines the model on a fixed network only. Static
  networks only here. The registry files the model as "Either" random or
  deterministic; arrivals and service are random here.
- **What was checked.** The three stages by hand; the chosen set against
  all matchings of small networks; a single queue against its exact Markov
  chain; Theorems 3.2 and 4.1 on a two-hop line, where the boundary of the
  stability region is known (one half of the service probability under
  'matching', the service probability under 'none'): below it the number of
  packets stays bounded, above it it grows at least at the rate the
  capacity implies.
- **Observation, not a disagreement.** Above capacity on the two-hop line
  with matchings the policy delivered about 0.48 packets per slot, not the
  capacity 0.5, because the middle node fills to half of the first node's
  queue and the literal Stage 3 holds packets back. The theorems say
  nothing about throughput above capacity, so nothing is contradicted; the
  test asserts only the lower bound on growth that the capacity implies.
- **Limits.** A maximum-weight matching is computed in every slot: networks
  of at most 400 nodes under 'matching'. A run needs a time limit.

### 20.C.2 PM-281 "Slotted ALOHA": the cited paper is the unslotted ALOHA; implemented as the paper has it

Source read: Abramson, "THE ALOHA SYSTEM - Another alternative for computer
communications", Proc. AFIPS Fall Joint Computer Conference 37, 281-285
(1970), a scan of the proceedings pages on a course page of the University
of California, Berkeley
(https://people.eecs.berkeley.edu/~pister/290Q/Papers/MAC%20protocols/ALOHA%20abramson%201970.pdf),
all five pages, from its text layer. The publisher's file answered 403 (an
automated-access check) to a plain request, and so did the archive holding
the author's technical report; neither was pursued. A file fetched from a
guessed address on another university site turned out to be a different
paper of 1985; it was deleted and not used.

- **Registry against source.** The registry names the row "Slotted ALOHA",
  files it as discrete in time, and lists a retransmission probability. The
  cited paper has no slots and no retransmission probability: users send
  "in a completely unsynchronized" manner, a packet is lost if any other
  packet starts within one packet duration before or after it, the relation
  between utilization and traffic is r tau = R tau exp(-2 R tau) (Eq. 2)
  and the capacity is 1/2e. The slotted protocol, with exp(-G) and 1/e, is
  not in this paper. The paper is clear, so it won: the model is unslotted
  ALOHA in continuous time, named "ALOHA random access (unslotted)" in the
  catalogue. The registry row should be renamed or its source changed.
  The registry also claims a static network; the source has none (every
  console reaches one receiver), and the model takes no network.
- **From the source.** Packet duration 34 ms; message rate 1/60 per second
  per active user; overlap loses both packets; repetition until success.
- **Chosen here (source silent).** New packets are a Poisson process of
  rate k lambda (the source gives an average rate and assumes exponential
  gaps between all packet starts). A lost packet is repeated after a delay
  uniform between 0 and D packet durations after its end; the source says
  only that repetition follows a time-out and that users may have
  different delays. Default D = 200. Default number of users 162, half the
  source's maximum of 324. Users are not followed one by one. Noise errors
  are not modelled.
- **Does the literal reading give the central result?** Yes. Eight runs of
  2 000 000 packet durations each; deviation of the measured utilization
  from Eq. 2 applied to the measured traffic, at offered loads 0.05, 0.10,
  0.15: with D = 1000: +0.01 %, -0.12 %, -0.19 % (spread between runs about
  0.1 %); with D = 200: -0.14 %, -0.42 %, -1.26 %. The source's own
  statement is that simulations agree with Eq. 2 "for values of the channel
  utilization less than 0.15"; it gives no figures. The deviation grows
  with shorter delays, as expected: Eq. 2 assumes that repeats are as
  random as new packets. In a separate trial with D = 100 the channel
  collapsed at load 0.15 within 500 000 packet durations, and with D = 20 at
  load 0.10. Above 1/2e the channel collapses for every D tried.
- **Misprint in the source.** The maximum 1/2e is printed as 0.186;
  1/(2e) = 0.1839. The source's k_max = 324 follows from 0.1839 (324.6,
  rounded down), not from 0.186 (328).
- **Limits.** A run needs a time limit. A run stops with 'size-limit' when
  more than 20 000 packets wait to be repeated (the channel has collapsed)
  and loads above 100 packets per packet duration are refused.

### 20.C.3 PM-289 Belief propagation: implemented for trees; several parents not implemented; two printed numbers of Example 2.2 do not follow from the paper's own rules

Source read: Pearl, "Fusion, Propagation, and Structuring in Belief
Networks", Artificial Intelligence 29, 241-288 (1986), the reprint on the
author's site (https://ftp.cs.ucla.edu/pub/stat_ser/r42-reprint.pdf, UCLA
Cognitive Systems Laboratory report R-42: the journal pages under a report
cover), all 48 pages; prose from the text layer, and Eqs. 21-22, Example
2.2 and Figs. 3-4 from page images. One plain request to the DOI returned
only the publisher's redirect page, without the article; it was not pursued.

- **Rule.** Sec. 2.2, propagation in trees: lambda messages to the parent,
  pi messages to the children, beliefs as the normalised product, Steps 1
  to 6; evidence as virtual evidence (a dummy child posting one lambda
  message), of which certain evidence is the special case.
- **Not implemented.** Sec. 2.3 (singly connected networks with several
  parents per node): it needs a table P(A | B, C) per node, for which the
  parameters have no place. A network in which a node has two parents, or
  any cycle, is refused. Sec. 3 and Appendix B (building a tree from data)
  are a different task. The registry also claims hypergraphs; the source's
  only link to them is the remark that a node with several parents acts as
  a hyperedge, i.e. Sec. 2.3. Static trees only.
- **From the source.** Defaults are the source's worked example: prior
  (0.8, 0.1, 0.1) (Example 2.2), link matrix 0.8 on the diagonal and 0.1
  elsewhere (Example 2.1), evidence (0.8, 0.6, 0.5) (Example 2.2).
- **Chosen here.** Every starting node receives the same evidence vector;
  one link matrix for all links or one per link; the root of an undirected
  tree (default node 0); two schedules (all nodes at once; one after
  another in random order), the source allowing any order; a run starts
  from the equilibrium without evidence and ends with the first step in
  which no message changes (a change below 1e-12 relative does not count).
- **Inconsistency in the source, Example 2.2.** After the alibi evidence
  the paper prints BEL(A) = (0.404, 0.333, 0.263) and BEL(B) = (0.423,
  0.326, 0.251). The paper's own rules, and the exact posterior by
  enumeration of the joint distribution, give BEL(A) = (0.343, 0.349,
  0.309) and BEL(B) = (0.384, 0.336, 0.280). The printed BEL(A) is what one
  gets by multiplying lambda(A) with the previous belief of A instead of
  pi(A), which counts the laboratory report twice; the printed BEL(B)
  corresponds to pi(B) = (0.334, 0.343, 0.317), not to the (0.30, 0.35,
  0.35) printed two lines above it. These two printed vectors are not
  reproduced and are not asserted in any test; every other number of
  Secs. 2.2.1 and 2.2.2 is reproduced and asserted.
- **What was checked.** The printed numbers above; final beliefs against
  enumeration of the joint distribution on random trees, for both
  schedules; the number of steps against the longest path from the
  evidence; independence of the final beliefs from the schedule; refusal
  of networks that are not trees.
- **Registry.** Filed as deterministic: true for the schedule 'parallel'
  with listed starting nodes.
## 20.B neurons2 package

PM-062 (pulse-coupled oscillators), PM-219 (balanced excitatory–inhibitory
network) and PM-071 (leaky integrate-and-fire network). All three are
implemented; nothing is blocked. For PM-062 and PM-219 a figure of the
source is not reproduced with its printed parameters (20.B.1, 20.B.2);
these are listed below and are not asserted by any test.

### 20.B.1 PM-062 Pulse-coupled oscillators: implemented

- **Source read.** Mirollo and Strogatz, "Synchronization of pulse-coupled
  biological oscillators", SIAM J. Appl. Math. 50, 1645–1662 (1990), doi
  10.1137/0150098. The publisher's page refused a plain request (403). A
  scan of the published article (18 pages) was fetched by a plain request
  from a course page (iasi.cnr.it/~vbonifaci/semcn/Mirollo1990.pdf) and read
  in full, the equations of pages 1647, 1650 and 1651 from the page images.
- **What is implemented.** Section 2.1 and 3.1: N identical oscillators,
  each with a state x = f(φ) that rises along a smooth, increasing, concave
  curve from 0 to 1; at 1 the oscillator fires and returns to 0, and every
  other oscillator is raised by ε or to the threshold, whichever is less.
  An oscillator brought to the threshold is absorbed: it joins the firing
  group at 0 without firing a pulse of its own in that event (the source's
  first convention, Section 3.1), and from then on the group fires as one
  with pulses that add (a group of m raises the others by mε). Two curves:
  the leaky one of Peskin's equation dx/dt = S0 − γx (Eq. 1.1, 2.1) and the
  curve f(φ) = (1/b) ln(1 + (e^b − 1) φ) of Eq. 2.16. The scheme goes from
  firing to firing with no time step.
- **Misprint in the source.** The example of Section 2.1 gives the leaky
  curve as f(φ) = C(1 − e^(−γφ)) with C = 1 − e^(−γ). With f(1) = 1 the
  constant has to be C = 1/(1 − e^(−γ)) in the normalised case the example
  writes, and for Eq. 1.1 itself f(φ) = (S0/γ)(1 − e^(−γTφ)) with
  T = ln(S0/(S0 − γ))/γ. The implementation derives the curve from Eq. 1.1.
- **Fig. 5 not reproduced with the printed parameters.** Section 3.4 and
  the caption give N = 100, S0 = 2, γ = 1, ε = 0.3, random initial states,
  and the figure shows the number of oscillators firing together reaching
  100 after about 9 cycles. Measured here with those values over 40 seeds:
  all runs synchronise, after 0.09 to 0.56 cycles (median 0.13): with
  ε = 0.3 four oscillators at the threshold already pull every other one
  to it. With smaller pulses: ε = 0.03, 0.5 to 1.8 cycles; ε = 0.01, 2.5 to
  4.5; ε = 0.003 (the printed value divided by N), 8.1 to 23.3 cycles
  (median 11.3); ε = 0.001, 24 to 65. The figure's time scale would fit a
  pulse of ε/N per oscillator, which the text does not state. The default
  stays the printed 0.3; the test of Section 3.4 asserts that the
  population synchronises (the theorem), not the time it takes.
- **Registry and source.** The registry names static networks; the source
  has no network, every oscillator acts on all others, and the model runs
  without one. The registry's engine code E5 is kept; the model is run by
  the differential-equation engine registered under that code through its
  hook for schemes that advance themselves.
- **Defaults.** oscillators 100, drive 2, leak 1, pulse 0.3: Section 3.4.
  rise "leaky": the curve of Section 3.4. dissipation 3 (used only by the
  logarithmic curve): chosen, the middle of the values 1, 3, 10 the source
  plots.
- **Checks.** Two oscillators against the firing map h and the return map
  R of Section 2 worked by hand, the fixed point of Eq. 2.17 and the
  expansion factor of Eq. 2.10; the engine against a direct numerical
  integration of Eq. 1.1 with pulses; synchrony for all of a set of random
  starts (Theorem 3.2); no synchrony at ε = 0, and immediate absorption for
  large pulses.
- **Run time.** The default run (100 oscillators, 20 cycles): under 0.1 s.

### 20.B.2 PM-219 Balanced excitatory–inhibitory network: implemented

- **Source read.** van Vreeswijk and Sompolinsky, "Chaos in neuronal
  networks with balanced excitatory and inhibitory activity", Science 274,
  1724–1726 (1996), doi 10.1126/science.274.5293.1724. The publisher's page
  refused a plain request (403). The published report (3 pages) was fetched
  by a plain request from a course page
  (neurophysics.ucsd.edu/courses/physics_171/Vreeswijk_Sompolinsky.pdf) and
  read in full, notes and captions included.
- **What is implemented.** N_E excitatory and N_I inhibitory two-state
  units. A unit of population k receives a connection from a unit of
  population l with probability K/N_l, of strength J_kl/√K. A unit updated
  becomes active if its input, K·J_k0·m0 from outside plus the sum over its
  active inputs, exceeds its threshold, drawn once, uniform between θ_k√K
  and (θ_k + D)√K. Units are updated one at a time in random order, an
  excitatory one once per unit of time on average and an inhibitory one
  once per τ.
- **Fig. 2B contradicts Eq. 3 with the caption's own parameters.** The
  caption of Fig. 2 gives J_E0 = J_EE = J_IE = 1, J_I0 = 0.8, J_EI = −2,
  J_II = −1.8, θ_E = 1, θ_I = 0.8, D = 0.3, K = 1000. With these, Eq. 3
  gives m_E = m_I = m0 − 1/√K exactly (worked by hand in the test): both
  population activities rise with slope 1 in m0 and are equal in the limit.
  Fig. 2B shows two different straight lines, with slopes of about 1.7 and
  1.4 (read from the figure: m_E ≈ 0.305 and m_I ≈ 0.243 at m0 = 0.2, onset
  near m0 ≈ 0.023); Fig. 4 agrees with Fig. 2B. The simulation follows
  Eq. 3 and the Gaussian theory built on Eqs. 1–2: at m0 = 0.08, 0.14, 0.20
  with 5000 units per population it gives m_E = 0.0558, 0.1135, 0.1739 and
  slopes of 0.98 for both populations. Which strengths the figure was
  drawn with cannot be told from the report. The slopes of Fig. 2B are not
  asserted; the defaults are the caption's values.
- **Choices made where the source is silent** (each stated in the spec):
  (a) the numbers of units: the source's theory is for N much larger than
  K and gives no size; 5000 per population is chosen (20 million links).
  Measured against the Gaussian theory for an infinite network (K = 1000,
  m0 = 0.08, theory m_E = 0.0573, m_I = 0.0647): 3000 units per population
  give 8 per cent less, 5000 give 1 to 4 per cent less, 10 000 give 1 to 3
  per cent less; (b) the start: all units quiescent; (c) the external
  input is the constant K·J_k0·m0 of Eq. 1, not K random external units;
  (d) the update: one unit at a time chosen at random, excitatory or
  inhibitory in the ratio N_E : N_I/τ (the source: "updated at random
  times", mean interval 1 and τ).
- **The Gaussian theory** used in the checks is the implementer's working
  out of note 8 of the source (input Gaussian with the mean of Eq. 1 and
  the variance of Eq. 2, averaged over the thresholds); the source prints
  only its limit, Eq. 3. It is solved in two independent ways in the test.
- **Registry and source.** The registry names static networks; the wiring
  of the source is its own random directed wiring with two populations and
  signed strengths, drawn inside the model, which runs without a network to
  give. Engine code E1 is kept (run by the differential-equation engine
  registered under it through its hook for schemes that advance
  themselves).
- **Limits.** At most 200 000 units and 60 million links; a run ends with
  the reason size-limit after 2·10¹⁰ updates. With K = 100 and m0 = 0.08
  the network stays quiescent from the quiescent start (the external input
  is below every threshold); this is the model, not an error.
- **Checks.** A small fully connected network against the exactly solved
  Markov chain of the numbers of active units (600 runs); Eq. 3 by hand;
  the large network against the Gaussian theory within 5 per cent; the
  balance (excitatory and inhibitory parts of several thresholds each, the
  net input below the threshold), the linear rise with m0, the broad skewed
  distribution of activity over units, and the loss of balance without
  inhibition onto the excitatory units.
- **Run time.** The default run (10 000 units, 120 units of time): about
  0.7 s, plus about 3 s the first time the kernels are compiled.

### 20.B.3 PM-071 Leaky integrate-and-fire network: implemented

- **Source read.** Brunel, "Dynamics of sparsely connected networks of
  excitatory and inhibitory spiking neurons", J. Comput. Neurosci. 8,
  183–208 (2000), doi 10.1023/a:1008925309027. The publisher's page shows
  the abstract only. A copy in the journal's published layout (26 pages)
  was fetched by a plain request from a university page
  (neuro.bstu.by/.../brunel00JCNS.pdf). Read: Sections 1 to 7 and the start
  of the appendix (A.1, the beginning of A.2). Not read: the rest of the
  appendix and the reference list.
- **What is implemented.** Model A (Section 2, Eqs. 1–2): N_E excitatory
  and N_I inhibitory neurons with τ dV/dt = −V + τ Σ J_ij δ(t − t_j − D);
  every neuron receives C_E = εN_E excitatory and C_I = εN_I inhibitory
  connections chosen at random, of strength J and −gJ, and C_E external
  synapses of strength J, each an independent Poisson train of rate ν_ext;
  threshold θ, reset V_r, refractory time τ_rp, during which input is
  ignored. ν_ext is given as a multiple of ν_thr = θ/(J C_E τ). Model B
  (different time constants, strengths and delays for the two kinds) and
  random delays (Section 5.2) are not implemented.
- **Simulation method and start are not stated in the source.** The source
  does not say how its simulations were computed (time step or not) or how
  the potentials start. The implementation solves Eqs. 1–2 exactly, pulse
  by pulse with no time step (in intervals of one delay, inside which no
  neuron feels a spike of the same interval), and starts every neuron at
  V = 0. Both are the implementer's choices.
- **Table 1 and Fig. 8 at the source's size** (10 000 + 2500 neurons,
  ε = 0.1, J = 0.1 mV, D = 1.5 ms), measured: state C (g = 5,
  ν_ext = 2ν_thr) 38.4 Hz (two runs of 1.2 s: 38.5, 38.2) against the
  source's simulated 37.7 Hz (theory 38.0); state B (g = 6, 4ν_thr) 63.3 Hz
  (63.7, 62.9) with a global rhythm at 172 to 174 Hz against 60.7 Hz and
  180 Hz (theory 55.8 and 190); state D (g = 4.5, 0.9ν_thr) 5.8 Hz (eight
  runs of 2.2 s, standard deviation 0.3 Hz) with an irregular rhythm at 20
  to 26 Hz against 5.5 Hz and 22 Hz (theory 6.5 and 29); state A (g = 3,
  2ν_thr) fast, regular firing in step at about 330 Hz, as the source
  describes. The rates are 2, 4 and 5 per cent above the source's simulated
  ones; the slow test accepts 4 per cent for C, 6 per cent for B and
  0.6 Hz for D. The stationary rates of Eq. 21 reproduce the "Theory"
  column to its printed decimal (55.84, 37.95, 6.52 Hz). States C and D
  held for 2.5 s and 2.2 s in every run made (3 and 8 runs), state B for
  2.5 s (one run).
- **Pulses that arrive at the same instant.** Several neurons are often
  made to fire by one and the same pulse, at exactly the same time, and
  their pulses then reach a common target together. Eq. 1 makes them one
  jump, their sum, and the engine applies them so. A first version of the
  engine applied them one after the other, excitatory first, so a neuron
  could fire before the inhibition of the same instant counted; with it
  the network locked into firing in step at about 330 Hz after a while
  (state D in 3 of 8 runs of 2.2 s, state C in one of three runs of 2.5 s,
  denser networks within a second). That was an error of the
  implementation, found by these runs and corrected; a test now holds a
  denser network (1250 neurons, ε = 0.2, J = 0.3 mV) to Eq. 21 for 5 s
  (56.1 Hz; measured 57.8 Hz). Other sizes measured after the correction:
  (N_E, N_I, ε, J) = (2000, 500, 0.1, 0.2 mV) 63.3 to 64.7 Hz over 5 s
  (Eq. 21: 63.0); (400, 100, 0.1, 0.5) 83 Hz (81.9); (4000, 1000, 0.25,
  0.1) 38 to 41 Hz (38.0); (1000, 250, 0.1, 1.0) 52 to 71 Hz (60.4).
- **Registry and source.** The registry names static and adaptive
  networks. The source's network is its own random wiring with a fixed
  number of inputs per neuron and a division into excitatory and
  inhibitory neurons; it is drawn inside the model, which runs without a
  network to give. The source has no adaptive network. Engine code E5 is
  kept (run by the differential-equation engine registered under it
  through its hook for schemes that advance themselves).
- **Defaults.** All from the source: N_E = 10 000, N_I = 2500, ε = 0.1
  (Section 5 and Fig. 8); J = 0.1 mV, D = 1.5 ms, g = 5 and
  ν_ext/ν_thr = 2 (Fig. 8, state C); τ = 20 ms, θ = 20 mV, V_r = 10 mV,
  τ_rp = 2 ms (Section 2).
- **Limits.** At most 200 000 neurons and 60 million connections; a run
  ends with the reason size-limit after 10¹¹ pulses; the list of single
  spikes in the events stops after the first million.
- **Checks.** Without spikes, the mean, variance and third moment of the
  potentials against Campbell's theorem, and the exact decay without
  input; Eq. 21 against Table 1's theory column and against a plain
  numerical evaluation; Eqs. 23–24 by hand; a network of 2500 neurons
  against Eq. 21 within 4 per cent with irregular firing and the
  refractory time respected; a denser network against Eq. 21 over 5 s; at
  the source's size, Table 1 and Fig. 8 as above (marked slow, about 80 s).
- **Run time.** The source's network: about 20 s of computing per second
  of model time in state C, about 35 s in state B and about 5 s in state
  D, plus about 1.3 s to draw the wiring. The quick configuration of the notes (2500 neurons,
  J = 0.2 mV): about 1.5 s per second of model time.

### 20.B.4 Shared code touched by the package

- `spec.py`: three names added to the systems of the existing `ode` rule
  (`pulse-coupled`, `balanced-binary`, `lif-network`) and three entries in
  its docstring. No new rule kind, no new engine and no new hook: the
  three schemes use the existing `advance` hook of the differential-equation
  engine and its `size-limit` ending.
- New modules: `engines/e4_neurons2.py`, `models/catalogue_neurons2.py`,
  `explain_neurons2.py`, `analytic_neurons2.py`.
- One-line hooks in `engines/__init__.py`, `analytic.py`,
  `models/catalogue.py` (two lines) and `explain.py` (four lines).
- The web interface needs no change: the three models run without a
  network.

## 21. Found while extending the catalogue (batch 18)

## 21.A spins package

PM-108 (majority-vote with noise), PM-051 (Ising / Glauber dynamics) and
PM-233 (Kawasaki spin exchange). PM-108 is implemented; PM-051 and PM-233
are blocked because their sources could not be read.

### 21.A.1 PM-108 Majority-vote with noise: implemented

- **Source read.** M. J. de Oliveira, "Isotropic majority-vote model on a
  square lattice", J. Stat. Phys. 66, 273–281 (1992), doi
  10.1007/bf01060069. `source_access.json` lists no open copy; the
  publisher's page answered a plain request with a cookie page instead of
  the article. A copy of the printed article (9 pages, with the journal's
  page numbers 273 to 281) was fetched by a plain request from a
  third-party paper index
  (scispace.com/pdf/isotropic-majority-vote-model-on-a-square-lattice-3nm1lfv2y7.pdf)
  and read in full; Eqs. 1 and 2, which the text layer of the file loses,
  were read from the page image.
- **What is implemented.** Eq. 1 with the procedure of Sec. 3: one spin
  chosen uniformly at random flips with probability
  w = ½[1 − (1 − 2q) σ S(Σ neighbours)], S(0) = 0; that is, q when it
  agrees with the majority of its neighbours, 1 − q when it does not, ½ on
  a tie. N trials are one Monte Carlo step, the unit of the time axis.
- **Engine.** The existing imitation rule (voter-type models, engine E1)
  gained one optional field, `majority_noise`, and its engine one small
  kernel; counters, series, scalars and start modes are shared with the
  q-voter. No new rule kind and no new engine.
- **Registry and source.** No disagreement: binary state, discrete time,
  the noise q as the only parameter. The source defines the model on "a
  regular lattice" for any choice of neighbourhood and studies the square
  lattice with four neighbours and periodic boundaries. Eq. 1 is applied
  here to the neighbours of a node on any undirected network without link
  weights (the registry's static graph); on such a network a node can have
  no neighbours, and Eq. 1 then gives a tie, so it changes with probability
  ½. This is the literal reading of Eq. 1, not something the source
  discusses.
- **Defaults.** None. The source scans q from 0.03 to 0.12 and reports the
  critical value 0.075 ± 0.001; it gives no single value to run with. The
  source restricts q to [0, ½]; values up to 1 are accepted because Eq. 1
  is defined for them (the source maps q > ½ to 1 − q by reversing one
  sublattice).
- **Checks.** (a) Eq. 1 against the engine's flip probability for every
  neighbourhood of up to six neighbours. (b) The source's factor (1 − q)/q
  between the closed path 1212 and its reverse (Sec. 1), with one and with
  two down neighbours. (c) The sublattice transformation: every w
  unchanged, and the staggered magnetization at q = 0.95 equal to the
  magnetization at q = 0.05 in a simulation. (d) The distribution over all
  64 configurations of a six-node network (degrees 0 to 3) after a number
  of trials against the exact chain, for q = 0, 0.075, 0.3, 0.9. (e) The
  stationary means of |m|, m² and m⁴ on the periodic 3 × 3 lattice against
  the exact stationary distribution (512 configurations), to better than 1
  per cent. (f) q = ½: uniform stationary distribution, and ⟨m²⟩ = 1/N on
  a random network. (g) Published values at q = 0.075, runs of 10⁵ Monte
  Carlo steps as in the source, four runs each: the cumulant is 0.6106 ±
  0.0010 for L = 10 and 0.6150 ± 0.0033 for L = 20 (source: 0.61 ± 0.01);
  the magnetization is 0.7005 ± 0.0019 for L = 10 and 0.6502 ± 0.0058 for
  L = 20 (source: (0.94 ± 0.01) L^(−1/8), that is 0.7049 and 0.6464). The
  test allows the source's error plus four standard errors. (h) Below and
  above the critical noise (Fig. 2): at q = 0.05 the magnetization is
  0.867 for L = 16 and 0.866 for L = 32; at q = 0.12 it is 0.104 for
  L = 32 and 0.050 for L = 64, a ratio of 0.48 against the source's "1/L".
- **Not reproduced (not attempted).** The fitted exponents ν, γ/ν and the
  amplitudes of the susceptibility (Figs. 5 to 7), which need lattices up
  to L = 80 with 9 × 10⁴ steps at many values of q. Outside the tests,
  runs at q = 0.075 gave the cumulant 0.608 (L = 5) and 0.612 ± 0.008
  (L = 40) and the magnetization 0.7636 (L = 5; source formula 0.7687) and
  0.596 ± 0.012 (L = 40; 0.5927), all inside the source's errors. The
  pair-approximation value q_c = 5/37 quoted in Sec. 1 comes from another
  paper and was not derived.
- **Misprints.** None found that affect the model. ("sublatices",
  "differes", and "the skin and the source" for the sink, in Sec. 1.)
- **A test of the package corrected by its author.** A side condition in
  check (c) first demanded a magnetization above 0.9 at q = 0.05 on a
  6 × 6 lattice, a guess; the measured value is 0.865 and the exact chain
  on 3 × 3 gives 0.877. The condition now only says "ordered" (above 0.5).
  A service case first expected a run without noise on a random graph to
  end by itself; it need not (nodes whose neighbours stay evenly split, or
  without neighbours, keep changing), and the case was moved to the
  square lattice.
- **Run time.** One run of 1000 Monte Carlo steps on an 80 × 80 lattice
  (6.4 million trials): 0.23 s. 10⁵ steps on a 20 × 20 lattice: about 1 s.

### 21.A.2 PM-051 Ising / Glauber dynamics: source not obtained; blocked

The registry cites Glauber, "Time-dependent statistics of the Ising model",
J. Math. Phys. 4, 294–307 (1963), doi 10.1063/1.1703954.
`source_access.json` lists no open copy; OpenAlex, Unpaywall and Semantic
Scholar list the article as closed, without a repository copy.

Tried, each with one or two plain requests on 14 December 2026:

- The publisher (pubs.aip.org, the article page and its PDF address): HTTP
  403.
- The OSTI record of the article (osti.gov/biblio/4695172): a catalogue
  entry without full text.
- Seven web searches. They found one third-party copy, a file on a
  personal page at home.ustc.edu.cn (`~zegang/Ref/Project_Ising_model.pdf`):
  the address now answers "404 Not Found". The Internet Archive's index
  lists a snapshot of that file from February 2022, but web.archive.org is
  not reachable from the session (the connection is reset by the session's
  network rules); as instructed, it was not tried another way.
- arXiv: the paper predates it, and no author's copy was found.

Nothing was built. The model is among the most restated in the field, but
every restatement is another text. If the owner supplies the paper, the
single-spin-flip rule can very probably be added to the same imitation
rule as PM-108 (a flip probability that depends on the neighbours' sum).

### 21.A.3 PM-233 Kawasaki spin exchange: source not obtained; blocked

The registry cites Kawasaki, "Diffusion constants near the critical point
for time-dependent Ising models. I", Phys. Rev. 145, 224–230 (1966), doi
10.1103/physrev.145.224. `source_access.json` lists no open copy; OpenAlex,
Unpaywall and Semantic Scholar list the article as closed, without a
repository copy.

Tried on 14 December 2026: the publisher's addresses (link.aps.org,
journals.aps.org): HTTP 403. Five web searches for an author's, repository,
report-server or third-party copy found only the publisher's pages, index
entries and later papers that restate the exchange rule; those are
substitutes and were not used.

Nothing was built. Note for when the paper is available: the registry
classes the model under the discrete-state engine with "a walker or
particle, not node states" (REGISTRY_ISSUES 4.2); an exchange of the states
of two neighbouring nodes would need a pair update that the imitation rule
does not have.

### 21.A.4 Shared code touched by the package

- `spec.py`: one optional field (`majority_noise`) on the existing
  `ImitationRule`, one line in its validator, one paragraph in its
  docstring.
- `engines/e1_imitation.py`: `majority_flip_probability`, the kernel
  `_run_majority`, a branch in `_step`, a parameter check, and
  `requires_max_time` true for the majority vote. The existing kernel is
  unchanged.
- `explain_spins.py` existed already (random-field spins and threshold
  units, an earlier batch) and is already hooked into `explain.py`; the text for
  PM-108 was added to it, so `explain.py` is unchanged.
- New modules: `models/catalogue_spins.py`, `analytic_spins.py`. One-line
  hooks in `analytic.py` and `models/catalogue.py` (three lines).
- The web interface needs no change: PM-108 runs on a network with one
  parameter and a time limit, like the noisy voter model.
## 21.B automata package

Three rows: PM-180 (Elementary cellular automata, engine E1), PM-232
(Domany–Kinzel automaton, engine E1) and PM-182 (Manna sandpile, engine E1).
PM-180 was implemented from the published article, read in part in the scan
on the author's own site. PM-232 and PM-182 are blocked: no copy of either
letter could be read. The source-access list had no open copy for any of the
three.

### 21.B.1 PM-180 Elementary cellular automata: implemented; two published statements do not reproduce; three statements disagree with the paper's own tables

Source read: Wolfram, "Statistical mechanics of cellular automata", Rev. Mod.
Phys. 55(3), 601-644 (July 1983), the scan of the published article at
https://www.stephenwolfram.com/publications/academic/statistical-mechanics-cellular-automata.pdf
(the author's own site; it redirects to files.wolframcdn.com; 45 pages, 71 MB,
no text layer, read page by page as images). The address first tried on
content.wolfram.com answered 403 and was left. Read: pp. 601-608, 611-615 and
621-623 (Sec. I, Sec. II, the first half of Sec. III, the first three pages
of Sec. IV). Not read: pp. 609-610 (Fig. 8), pp. 616-620, the rest of
Sec. IV, Sec. V and Sec. VI.

- **Rule (Sec. II, Fig. 1).** Sites on a line with values 0 or 1; the
  neighbourhood is the site and its two neighbours; all sites are updated at
  once; the rule is an eight-digit binary number giving the new value for the
  neighbourhoods 111, 110, 101, 100, 011, 010, 001, 000, quoted by its
  decimal value. Implemented exactly so, as a new rule kind
  `neighbourhood-table` of engine E1, for all 256 rules. The source restricts
  most of its study to the 32 "legal" rules but shows illegal ones in Fig. 7;
  none is refused.
- **Boundaries (p. 607, Fig. 9, Sec. IV).** Periodic (a ring) and null (sites
  beyond the ends held at 0). Both are implemented: `ring(n)` and `path(n)`.
- **Registry against source.** The row claims static graphs in general
  ("lattice or graph"). The source defines the model on a line, where a site
  has a left and a right neighbour; nothing in the pages read defines it on a
  general graph. The implementation is restricted to a ring or an open chain
  whose nodes are numbered along the line, and refuses any other network. The
  row's "Interaction order: Group" and "Deterministic" agree with the source
  (the only randomness is the disordered starting configuration).
- **Defaults.** `rule_number` = 90: the rule of Fig. 1, Fig. 2 and Eq. (2.1).
  `density` = 0.5: Fig. 8 and p. 607. Both from the source.
- **Chosen by the implementer.** (a) A run ends when a step changes no site;
  the source's Fig. 3 stops at the first repeated configuration of any period,
  which would need the whole history; only period 1 is detected. (b) The
  default limit of 1000 time steps. (c) In the "random" start the count of
  starting nodes of the general interface is not used; each site is 1 with
  probability `density`, as the source's disordered configurations are. (d)
  The scalar `mean_density` averages the T + 1 configurations of times 0 to
  T; the source's time average on p. 613 is written (1/T) Σ from τ = 0 to T.
- **Compared and asserted.** Fig. 1 (table of rule 90); Fig. 2 (one step of
  rule 90, all 19 printed digits); all 256 rules against an independent
  evaluation; Fig. 4 and Eq. (3.2) (rule 90 from one site is Pascal's
  triangle modulo two, 2^#1(τ) ones) for 64 steps; rule 150 as the
  coefficients of (x² + x + 1)^n modulo two for 40 steps; Eq. (3.1) for every
  rule, exactly, over all configurations of a ring of 8; Eq. (3.3) for rule
  90 at ρ0 = 0.2 for τ = 0..50 (24 rings of 20000 sites, every point within 5
  standard errors); limiting density of rule 18: 0.2513 at t = 4000 on
  200000 sites from ρ0 = 0.2 and 0.5 (source: 1/4; distance from 1/4
  0.0058, 0.0027, 0.0013 at t = 200, 1000, 4000, falling as t^(-1/2) as the
  source's kink argument says); rule 182: 0.7487 (source: 3/4); rule 22:
  0.351 (source: 0.35 ± 0.02); rule 36 at ρ0 = 1/2: 0.0623 (source: about
  1/16); rule 50: 0.500 (source: 1/2); rule 254: a site is still 0 after τ
  steps with probability (1 − ρ0)^(2τ+1), exactly; rule 90 on a ring reaches
  exactly 1/2 of the configurations for N = 7, 9 and 1/4 for N = 6, 8, 10;
  rules 0 and 204 reach one and all configurations; Hamming distance of rule
  90 equal to 2^#1(τ) for 100 steps; the 32 legal rules are those of Fig. 3
  and the additive ones among them are 0, 90, 150, 204.
- **Did not reproduce (not asserted).**
  (1) p. 614: "asymptotic densities ρ∞ = 1/4 for the complex nonadditive
  rules 146, 122, and 126". Rule 146 gives 0.2513 at t = 4000 (agrees). Rules
  122 and 126 give 0.5015 and 0.5016 (ring of 100000, mean over t = 1500 to
  3000, starting densities 0.1, 0.5 and 0.9; on 200000 sites at t = 4000:
  0.5014 for both). The tables of rules 122 and 126 are unambiguous, so the
  model stays; the explanation text says what the source states and what
  runs give.
  (2) Fig. 21 caption: the null configuration "occurs with the largest
  probability ≃ 0.13" (ring of N = 10, rule 126, ten steps from the
  equiprobable ensemble). Exact enumeration gives 124/1024 = 0.121 at every
  time from 2 steps on (counted independently: the 122 rings with no three
  equal values in a row, which become all 1 and then all 0, plus the two
  uniform rings). It is the most probable configuration, as the caption
  says. The test asserts 124 and does not assert 0.13.
  (3) p. 622: for rule 126 the Hamming distance after a change of one site
  "tend[s] at large τ to the form H_τ ≃ τ". Measured over 40 random starts on
  a ring of 2001: the difference had died out in 12 of them by τ = 200; among
  the other 28 the mean distance at τ = 200 is then about 168 (derived as
  117 × 40/28, not measured separately); the mean over all
  40 was 56 at τ = 100 and 117 at τ = 200. Linear growth is seen; the factor
  1 is not. Asserted only loosely (between 0.5 τ and 1.5 τ among the pairs
  still apart).
- **Statements that disagree with the paper's own tables (misprints or loose
  wording; the tables were followed).**
  (1) p. 603, as read from the scan: "rule 18 is equivalent to s+ = s ∨ (s− ⊕
  s+) ..., rule 22 to s+ = s ∨ (s− ∧ s+)". Neither expression gives the
  table of that rule number (the first is the table of rule 222, the second
  of rule 236; reading the second operator as ⊕ gives rule 108, not 22). Rule 18 (00010010) is "not s, and exactly one neighbour"; rule 22
  (00010110) is "exactly one of the three". An overbar or operator may be
  lost in print or scan. The forms printed for rules 54, 90 and 150 agree
  with their tables.
  (2) p. 613: "For rule 4, the final density is equal to the initial density
  of 101 sequences, so that ρ∞ = ρ0²(1 − ρ0)". Rule 4 is 00000100: only 010
  gives 1, so the final density is that of 010 sequences, ρ0(1 − ρ0)². Exact
  enumeration on a ring of 12 confirms ρ0(1 − ρ0)² at ρ0 = 0.2, 0.5, 0.7; the
  printed form agrees only at ρ0 = 1/2.
  (3) p. 623: "Rule 4 generates only those configurations in which no two
  adjacent sites have the same value." Exact: it reaches exactly the
  configurations in which no two adjacent sites both have value 1.
- **Not implemented.** Sec. V (more than two values, larger neighbourhoods,
  two dimensions): not read. Detection of cycles longer than 1.
- **Run time.** Ring of 100000 sites, rule 110, 1000 time steps: 0.34 s.

### 21.B.2 PM-232 Domany–Kinzel automaton: blocked, source not readable

Source of the row: Domany, Kinzel, "Equivalence of Cellular Automata to
Ising Models and Directed Percolation", Phys. Rev. Lett. 53(4), 311-314
(1984), doi 10.1103/PhysRevLett.53.311.

- The source-access list, OpenAlex, Unpaywall and Semantic Scholar give it as
  closed, with no repository file. There is no arXiv version (1984).
- doi.org and journals.aps.org/prl/pdf/... answered 403 to a plain request.
- A web search named one copy, a file on a teaching platform of the
  University of Florence (e-l.unifi.it/mod/resource/view.php?id=382098). A
  plain request got 404. It is a course copy, not an author's or a
  repository copy; nothing more was tried.
- Openly available: other papers that restate the automaton, among them the
  review that is the source of PM-075 (Hinrichsen 2000, Eqs. 82-84), whose
  update rule is already in `analytic.domany_kinzel_probabilities`. These are
  different papers and were not used.
- Nothing was implemented. If the owner supplies the letter, or approves the
  review as the source, the model is a probabilistic table on the same line
  of sites as PM-180.

### 21.B.3 PM-182 Manna sandpile: blocked, source not readable

Source of the row: Manna, "Two-state model of self-organized criticality",
J. Phys. A: Math. Gen. 24(7), L363-L369 (1991), doi
10.1088/0305-4470/24/7/009.

- The source-access list, OpenAlex, Unpaywall and Semantic Scholar give it as
  closed, with no repository file. There is no arXiv version (1991).
- doi.org and iopscience.iop.org/article/.../pdf answered 403.
- The author's page at bose.res.in lists the letter in its publication lists
  without a file. (That host's robots.txt disallows automated access; this
  was seen only after the directory listing and three list pages had been
  fetched. Nothing else was fetched from it.)
- Openly available: other papers that restate the model (the author's 1999
  review arXiv cond-mat/9908316; papers by others). Different papers, not
  used.
- Nothing was implemented.
## 21.E foodwebs package

### 21.E.1 PM-161 Generalized Lotka–Volterra community: implemented as the source's linear model

- **Source read.** R. M. May, "Will a large complex system be stable?",
  Nature 238, 413-414 (18 August 1972), doi 10.1038/238413a0: the published
  letter, as a scan of the two journal pages kept among the seminar papers
  of a faculty page of MIT (`www.mit.edu/~kardar/research/seminars/
  Populations/papers/May1972.pdf`). OpenAlex, Unpaywall and Semantic
  Scholar list no open copy; the publisher's page was not requested. The
  copy is neither the publisher's nor an author's; it is the printed text.
  All of it was read: the text layer (OCR) and both pages as images; the
  equations were read from the images, because the text layer garbles
  exponents and puts the equations out of order. For the owner to accept or
  reject, as in D-045.
- **Registry against source.** The registry names the row "Generalized
  Lotka–Volterra community", with the mechanism "species abundances coupled
  through an interaction matrix" and the parameters "growth rates r,
  interaction matrix A". The source has no Lotka–Volterra equations, no
  abundances and no growth rates. It says the populations "may obey some
  quite nonlinear set of first-order differential equations", which it does
  not write down, and studies only the linearisation near an equilibrium:
  dx/dt = A x for the disturbances x (Eq. 1), A = B − I with B a random
  matrix (Eq. 2). The source is clear, so it wins: the linear model is
  implemented, under the name "Random community stability (May)". No
  Lotka–Volterra model was invented. If the owner wants the generalized
  Lotka–Volterra equations themselves, the row needs another source.
- **What is implemented.** One disturbance per node; diagonal of A equal to
  −1; an element b_jk for every link from k to j, drawn once per
  realisation with mean zero and mean square α², then fixed. The registry
  claims a static network and the source's own words are that "a diagram of
  the trophic web immediately determines which a_jk are zero", so the
  network gives the pattern of B. On the library's directed random network
  (every possible directed link present with probability C) this is exactly
  the source's ensemble of connectance C.
- **Wording slip in the source.** P. 414: the distribution "has mean value
  zero and mean square value α". Eqs. 3-7, and the sentence "α²C plays the
  role previously played by α²", need the mean square to be α² (α the root
  mean square). Implemented so; with it the transition is found where
  Eqs. 5-6 put it.
- **Left open by the source, chosen here.** (1) The distribution of the
  elements: "some statistical distribution", none named. Three are offered
  (normal, the default; uniform; two values ±α); the transition is at the
  same place for all three. (2) The source says a pair of species
  "will interact" with probability C and also that each matrix element is
  drawn with probability C; the second, which is the stated rule of the
  matrix, is what a directed network gives. On an undirected network both
  elements of a linked pair are present, with separate strengths: that is
  a different ensemble from the source's, and the explanation says so.
  (3) The initial disturbances: the source integrates nothing; independent
  standard normal numbers are used, or given values. (4) The default
  α = 1/√3: the source gives no value for its own ensemble; this is the
  value it quotes for Gardner and Ashby's computations.
- **Central result reproduced.** Measured with the engine's own drawing
  routine (scratch script, not in the repository; normal distribution,
  connectance 1 unless stated): the critical value of α√(nC) of single
  draws had 10th percentile, median and 90th percentile 0.947, 1.080, 1.211
  at n = 50 (400 draws); 0.961, 1.041, 1.119 at n = 100 (300); 0.967,
  1.018, 1.075 at n = 200 (200); 0.983, 1.014, 1.043 at n = 400 (100);
  0.975, 1.016, 1.049 at n = 400 with C = 0.2 (100); 0.988, 1.007, 1.021 at
  n = 800 (40). Uniform and two-point distributions at n = 200: medians
  1.024 and 1.023. The transition is at α√(nC) = 1 and sharpens with n, as
  Eqs. 3-6 say.
- **Published statements not asserted in a test.** (1) "The relative width
  of the transition region scales as n^(−2/3)": the 10-to-90 per cent
  widths above (0.244, 0.152, 0.106, 0.060, 0.032 for n = 50 to 800) fall
  as about n^(−0.73) over this range, by a straight-line fit of the two
  ends. That is near the stated exponent, but the widths at n = 400 and 800
  rest on 100 and 40 draws and the fit is rough; no test asserts the
  exponent. (2) The agreement "not more than 30% discrepant even for
  n = 4" with Gardner and Ashby, and the example of 12 species in three
  blocks (35 per cent stable), use numbers of Gardner and Ashby's paper,
  whose model differs (diagonal −0.55 on average) and is not specified in
  the source; neither was attempted.
- **Engine.** A new system `random-community` of the existing `ode` rule
  on engine E4, in `engines/e4_foodwebs.py`. Because the equations are
  linear the solution can shrink or grow by any factor, and an absolute
  tolerance would lose it; the system therefore uses the engine's existing
  `advance` hook: it holds a vector of length 1 and the logarithm of the
  length, and integrates pieces with DOP853 at the engine's tolerances. One
  small general addition to `e4_ode.py`: a field `directed` of a system and
  `OdeEngine.allows_directed`, because until now no system of this engine
  ran on a directed network (every other system keeps the default, false).
- **Limits.** At most 5000 species and 2,000,000 interactions; a run ends
  with size-limit when the length of the disturbance reaches 10¹², or after
  20,000 integrated pieces (a time of about 100,000 divided by the largest
  rate of the matrix); the leading eigenvalue is put in the summary up to
  400 species; the drawn strengths are listed up to 200,000 interactions.
- **Checks.** The run against SciPy's matrix exponential of the matrix it
  lists (to 10⁻⁸, also where the solution has shrunk by e⁻²⁰); the closed
  form for two species with strengths ±α (growth at α − 1 or a shrinking
  rotation); no links (decay at rate 1, exact in the logarithm down to
  e⁻²⁰⁰⁰); mean, sign balance and mean square of the drawn strengths for
  the three distributions; Eqs. 5-6 at n = 400, C = 0.25 (12 draws at
  α√(nC) = 0.8 all stable, 12 at 1.2 all unstable, eigenvalues computed in
  the test); Eq. 7 (C = 0.5 against C = 0.125 at equal α²C: equal mean
  leading eigenvalue within four standard errors); the late growth rate of
  a run against the leading eigenvalue; the transition for the uniform and
  two-point distributions.
- **Run time.** 200 species, 3966 interactions, time 40: 0.43 s. 5000
  species, 499,582 interactions, time 50: 3.8 s.

### 21.E.2 PM-202 Rosenzweig–MacArthur predator–prey: blocked

The registry's source is M. L. Rosenzweig, R. H. MacArthur, "Graphical
representation and stability conditions of predator-prey interactions",
The American Naturalist 97(895), 209-223 (1963), doi 10.1086/282272. It
could not be read:

- journals.uchicago.edu answered a plain request for the PDF with HTTP 403;
- JSTOR (stable/2458702) answered with an automated-access check page,
  which was not worked around;
- OpenAlex, Unpaywall and Semantic Scholar list the paper as closed, with
  no repository copy; two requests to CORE's search timed out;
- web searches found no author's or institutional copy. What they offer is
  other texts: H. L. Smith's lecture notes "The Rosenzweig-MacArthur
  predator-prey model", Noy-Meir (1975), and later papers. These are
  different works and were not used.

Nothing was implemented. Note for whoever unblocks it: the search results
quote the abstract as describing a graph of predator against prey
densities from which stability is predicted, so the paper may not contain
the pair of equations with logistic growth and a saturating functional
response that now carries the authors' names; the registry row
("saturating consumption; growth rate, carrying capacity, attack rate,
handling time") describes that later form. This could not be checked. To
unblock: the paper from the owner.

### 21.E.3 PM-203 Allometric trophic network: blocked

The registry's source is U. Brose, R. J. Williams, N. D. Martinez,
"Allometric scaling enhances stability in complex food webs", Ecology
Letters 9(11), 1228-1236 (2006), doi 10.1111/j.1461-0248.2006.00978.x. It
could not be read:

- onlinelibrary.wiley.com answered a plain request for the PDF with HTTP
  403;
- OpenAlex, Unpaywall and Semantic Scholar list the paper as closed, with
  no repository copy; the record of TU Darmstadt's repository that OpenAlex
  names has no file;
- a web search found one copy, on the wiki of the Santa Fe Institute
  (`wiki.santafe.edu/images/archive/1/1d/20070606150408!Brose_et_al_2006_
  Ecol_Lett.pdf`). Several plain requests to that host (two paths, HTTP/1.1,
  TLS 1.2 as the highest version) were all reset during the TLS handshake;
  the unencrypted address is not served by the session's proxy (503). A
  summarising page reader was not used on it, since its answer would not
  be a reading of the source;
- two further web searches found no other copy. Later papers that restate the model (the bioenergetic model
  of Yodzis and Innes, Williams and Martinez 2004, and others) are
  different works and were not used.

Nothing was implemented. To unblock: the paper from the owner, or a
session that can reach the Santa Fe copy.

### 21.E.4 Shared code touched by the package

- `spec.py`: one name added to the systems of the existing `ode` rule
  (`random-community`) and one entry in its docstring.
- `engines/e4_ode.py`: the field `directed` of `OdeSystem` (default
  false) and the method `allows_directed` of the engine, which reads it.
- New modules: `engines/e4_foodwebs.py`, `models/catalogue_foodwebs.py`,
  `explain_foodwebs.py`, `analytic_foodwebs.py`.
- One-line hooks in `engines/__init__.py` and `analytic.py`; three lines at
  the end of `models/catalogue.py`; `explain.py` (seven lines);
  `api/checks.py` (two lines).
- The web interface needs no change: the model runs on any network without
  weights; the directed random network of the network builder is the
  source's ensemble.
## 21.F roadflow package

Three models of traffic on a road as a continuum: PM-152 Kinematic wave
(LWR), PM-153 Cell transmission model, PM-280 Aw-Rascle-Zhang traffic.
`source_access.json` lists all three sources as closed. One was read as
the authors' preprint and is implemented; two could not be read and are
blocked. All requests were plain (no browser or crawler identification),
on 14 December 2026.

### 21.F.1 PM-152 Kinematic wave (LWR): blocked, the source could not be read

- **Source.** Lighthill and Whitham, "On kinematic waves II. A theory of
  traffic flow on long crowded roads", Proceedings of the Royal Society A
  229 (1178), 317-345 (1955), doi 10.1098/rspa.1955.0089.
- **What was tried.** The publisher's PDF address answers HTTP 403 with an
  automated-access check ("Just a moment..."). OpenAlex, Unpaywall and
  Semantic Scholar list no open copy. The paper was reprinted in Highway
  Research Board Special Report 79 (1964), which the Transportation
  Research Board has online
  (`onlinepubs.trb.org/Onlinepubs/sr/sr79/79-002.pdf`); that server closed
  the connection without an answer at every attempt (five, over about
  fifteen minutes, with two clients). An archive snapshot of the same file
  was refused by the session's permission system and was not tried another
  way. The paper predates preprint servers; no author copy was found.
- **Not used.** Richards (1956), Whitham's book and later reviews state
  the model, and the equation is quoted as Eq. 1.1 of the source of PM-280;
  these are other texts and were not used.
- **To unblock.** Supply the paper, or allow the reprint in Special
  Report 79 to be used (it is the same text, reprinted with permission;
  whether it is complete was not seen). Note for whoever implements it:
  the model is one conservation law on a road, with no network; the
  registry's "static graph" would not be used.

### 21.F.2 PM-153 Cell transmission model: blocked, the source could not be read

- **Source.** Daganzo, "The cell transmission model: a dynamic
  representation of highway traffic consistent with the hydrodynamic
  theory", Transportation Research Part B 28(4), 269-287 (1994), doi
  10.1016/0191-2615(94)90002-7.
- **What was tried.** The publisher's page answers HTTP 403. The author's
  report versions are in the University of California eScholarship
  repository: "The Cell Transmission Model. Part I: A Simple Dynamic
  Representation of Highway Traffic" (UCB-ITS-PRR-93-7, item `0b6612tk`)
  and an item under the title of the article (`9pz309w7`). Every address
  of that repository (the item pages and the PDF files) answers HTTP 202
  with an empty body and the header `x-amzn-waf-action: challenge`, an
  automated-access check; it was not circumvented. (The same repository
  could be read in batch 16, see 19.F.2.) A copy of the printed article in
  a public code repository of the University of Antwerp
  (`msdl.uantwerpen.be/git/jens/researchProject`, found by search) answers
  HTTP 503 at every address of that service. The Institute of
  Transportation Studies' own page for the article has the abstract only.
  CORE did not answer; Semantic Scholar and OpenAlex list no other copy.
  Archive snapshots were not tried (see 21.F.1).
- **Not used.** The model is described in many later texts and in the
  author's second paper (network traffic, 1995); these are other texts.
- **To unblock.** Supply the article or the report UCB-ITS-PRR-93-7. If
  the report is supplied, it should be confirmed that it is the same
  paper: its title differs from the article's ("Part I: a simple dynamic
  representation ..."), and the repository holds a second item under the
  article's own title.

### 21.F.3 PM-280 Aw-Rascle-Zhang traffic: implemented from the authors' preprint; no relaxation term; misprints

- **Source and version.** Aw and Rascle, "Resurrection of 'second order'
  models of traffic flow", SIAM Journal on Applied Mathematics 60(3),
  916-938 (2000). The article is closed. Read in full: the authors'
  preprint 1999-008 of the Conservation Laws Preprint Server
  (`www.math.ntnu.no/conservation/1999/008.html`, PostScript, 28 pages,
  title ending in a question mark, marked "To appear in SIAM Appl. Math.").
  The text was extracted from the file; Greek letters are lost in the
  extraction, so the equations of Sec. 2 were read from the page images.
  Whether the printed article differs from the preprint was not seen.
- **What the source contains.** The equations, the solution of the Riemann
  problem (two constant states) in five cases, and a discussion of
  stability near the vacuum. It contains no numerical example, no
  parameter value, no computed figure (all figures are sketches without
  scales) and no network.
- **Registry and source.**
  - The registry lists "pressure function, relaxation time" as key
    parameters. The source has no relaxation: "Assuming no diffusion and -
    in this paper - no relaxation" (Sec. 1), and Sec. 5 only proposes a
    term (V(ρ) - v)/τ for later work, without giving V. The model without
    relaxation is implemented; there is no relaxation time.
  - The registry's name includes Zhang. The cited source is Aw and Rascle
    alone; Zhang's paper (2002) was not read. The registry's name is kept
    as the model's name.
  - The registry files the model on a static graph. The source has one
    road and no network; the model runs without a network.
  - The registry says "continuous time, continuous state": the model is a
    pair of partial differential equations in space and time. What the
    engine runs is a discretisation (below).
- **What is implemented.** Eq. 2.10 with p(ρ) = ρ^γ (Eq. 2.2) for Riemann
  data, the only initial condition the source treats. The exact solution
  (Sec. 3, Cases 1 to 5) is in `unde.analytic` (`aw_rascle_riemann` and
  others). The engine advances cell averages with the Godunov scheme,
  which the source names in Sec. 4 ("construct an approximate solution by
  using the Riemann Problem and taking averages, e.g. by the Godunov
  scheme") without writing it out; the flux between two cells is that of
  the exact solution of their Riemann problem.
- **Chosen here (the source is silent).** All parameter defaults: γ = 1,
  left state (0.4, 0.5), right state (0.6, 0.2) (a Case 1: shock at speed
  -0.2, middle density 0.7, contact discontinuity at 0.2), 400 cells. The
  road from -1/2 to 1/2, continued in the two states beyond its ends; the
  time step 0.8 cell widths over the bound max(1, γ) v_m on the wave
  speeds; the end of a run after cells / 2 steps (nothing that started at
  the jump has then reached an end of the road); a cell below 10^-12 of
  the larger initial density counted as empty; at most 20 000 cells.
- **Checks.** The five cases by hand; the Rankine-Hugoniot relations
  (Eq. 2.24) and the Lax inequalities (Eq. 2.28) for 200 random braking
  cases; that the sampled exact solution conserves ρ and y in every wedge
  a < x/t < b (an identity that uses Eq. 2.10 alone) for eight data sets;
  the bounds of Eq. 4.4 and Principle C for 300 random data sets; the
  perturbations (v), (vi) and (vii) of Sec. 4; one Godunov step by hand;
  convergence of the engine to the exact solution; conservation of cars to
  rounding; the invariant region at every step; the plateau and the
  positions of the two fronts.
- **Measured.** Mean distance of the density from the exact solution at
  the end of a run, for 100, 400, 1600 and 6400 cells: default data
  0.0032, 0.0015, 0.00063, 0.00031; the same with γ = 0.5: 0.0067, 0.0035,
  0.0015, 0.00085; Case 2 (0.6, 0.2 | 0.3, 0.5): 0.0034, 0.0013, 0.00046,
  0.00015; (0.9, 0.1 | 0.3, 0.6) with γ = 3: 0.016, 0.0094, 0.0052,
  0.0026; Case 3 (0.3, 0.2 | 0.4, 0.9) with γ = 2: 0.014, 0.0054, 0.0018,
  0.00060. Orders between 0.4 and 1, as expected of a first-order scheme
  with a contact discontinuity. Only "falls at every refinement and by
  more than half over a sixteenfold one" is asserted.
- **A property of the scheme, not of the model.** In the cells over which
  a contact discontinuity is smeared the computed velocity differs from
  the velocity of the cars ahead, which the exact solution keeps: with
  the left state (0.4, 0.5), right state (0.6, 0.7), γ = 1 the largest
  velocity of a run is 0.74; next to an empty stretch (right velocity 1.2)
  it is 1.62, close to the bound 1.8 of Eq. 4.4. The values stay inside
  the invariant region, as the source says the Godunov scheme does. The
  mean distance of the velocity from the exact solution does not always
  fall from one grid to the next (γ = 0.5, default data: 1.03e-4 with 1600
  cells, 1.07e-4 with 6400) and is not asserted.
- **Misprints in the preprint** (none affects the implementation):
  - Fig. 2 is captioned "for γ > 1" and the text below it says the
    concavity "would be the opposite if γ > 1". The curve drawn (v = w -
    ρ^γ, convex) is that of γ < 1, as in Fig. 8b ("0 < γ < 1"); one of the
    two statements should read γ < 1.
  - After Eq. 2.7: "the associated waves are contact discontinuities in
    the former case, rarefactions or shocks ... in the latter case";
    "former" (genuinely nonlinear) and "latter" (linearly degenerate) are
    exchanged, as the next paragraph shows.
  - Case 3 of Sec. 3: "the solution consists of a 1-shock connecting U- to
    U0, followed by a fake vacuum wave"; it is a 1-rarefaction (the case
    is "similar to Case 2", Fig. 8 and perturbation (i) of Sec. 4 say
    rarefaction).
  - Fig. 13 and Fig. 14 are captioned "Perturbation ... of M+ in Case 5";
    the text treats them under Case 4.
  - Reference 19 gives "Proc. Royal Soc. Edinburgh" for Lighthill and
    Whitham; the journal is the Proceedings of the Royal Society of
    London.
- **Run time.** One run with the defaults (400 cells, 200 steps): 0.2 s.
  20 000 cells: 2 ms per step, 10 000 steps.

### 21.F.4 Shared code touched by the package

- `spec.py`: one new rule kind, `RoadRiemannRule` (`road-riemann`), and
  its name in the union of rules. No existing rule describes fields along
  a road.
- New modules: `engines/e4_roadflow.py`, `analytic_roadflow.py`,
  `models/catalogue_roadflow.py`, `explain_roadflow.py`.
- One-line hooks in `analytic.py`, `engines/__init__.py` (two lines),
  `models/catalogue.py` (three lines) and `explain.py` (seven lines).
- The web interface needs no change to run the model (it runs without a
  network, like PM-279). It shows the series; the profile along the road
  (node values 'density' and 'velocity' against 'position') is in the
  result but the interface has no plot of node values against position
  for a model without a network.
## 21.D chains package

Three rows: PM-171 implemented, PM-216 and PM-170 blocked because their
sources could not be obtained.

### 21.D.1 PM-171 Frenkel–Kontorova: implemented

- **Source.** Braun and Kivshar, "Nonlinear dynamics of the
  Frenkel-Kontorova model", Physics Reports 306, 1–108 (1998), the
  registry's DOI. `source_access.json` lists no open copy and the
  publisher's page did not give the PDF; the published article was read
  from the first author's page at the Institute of Physics, Kiev
  (`http://www.iop.kiev.ua/~obraun/myreprints/surveyfk.pdf`, 108 pages,
  with text layer). It is a review. Read in full: Secs. 1 and 2
  (pages 4–26), Secs. 5.1–5.2 and the paragraph on incommensurable chains
  of Sec. 8; Figs. 3 and 6 and Eqs. 2.50, 2.62–2.67 and 2.79 were also
  looked at as page images, because the text layer garbles formulas. Not
  read: Secs. 3, 4, 5.3–5.5, 6 and 7; nothing of them is implemented.
- **What is implemented.** The classical model of Sec. 2, which the review
  states in full: the dimensionless Hamiltonian (Eq. 2.11), the equation of
  motion (Eq. 2.13), the closed chain with p kinks (Eq. 2.15), and the
  viscous friction of Eq. 5.7 without its random force. Not implemented:
  temperature (the random force), external forces, free ends, other
  substrate or spring potentials.
- **Registry against source.** The row claims a static network; the model
  is a chain, runs without a network, and the number of atoms is a
  parameter. The row's key parameters are "spring constant, substrate
  amplitude, period ratio". In the source's units the substrate amplitude
  is scaled away (Eqs. 2.9–2.12) and g is the only parameter of the
  equation. The source treats only the case in which the spring length
  equals the substrate period (Sec. 2.1; Sec. 8 says so again), so there is
  no period ratio; a different number of atoms and wells enters as the
  number of kinks in the closed chain.
- **Numbers of the source that were not reproduced** (none is asserted in
  a test):
  1. Sec. 2.4.3: "at g = 1 the PN frequency is calculated to be
     ω_PN ≈ 0.18". The smallest eigenfrequency of the static kink at g = 1
     is 0.2458, and a run with a kink displaced by 0.02 sites gives 0.2456
     (the small difference is that of a pendulum at that amplitude). 0.18
     would be the value at g of about 1.2.
  2. Eq. 2.79 prints ω_PN² with the prefactor 2π⁶/3. Eqs. 2.74, 2.50 and
     2.33 combined give 8π⁴ (ω_PN² = E_PN / 2m with E_PN of Eq. 2.50 and
     m = 2/(π²√g)). At g = 1 the printed form gives 0.264, the combined one
     0.291; neither is 0.18 nor the 0.2458 of the chain. Probably a
     misprint; `fk_pn_frequency_bare` implements the combination and says
     so.
  3. Sec. 2.4.2: for √g = 0.75 a kink launched at 0.8 c "cannot propagate
     through the lattice more than for two lattice spacings". Started as
     the sine-Gordon kink of Eq. 2.31 with that velocity, the kink is
     trapped after 6.8 sites (start midway between two atoms), 7.4 (a
     quarter of a site on) or 7.7 (on an atom); the same on 400 and 1600
     atoms. That it is trapped at once is reproduced and tested. The
     statement is from Peyrard and Kruskal (1984), whose start may differ;
     that paper is a different one and was not consulted.
  4. Eq. 2.67 (energy of the saddle state for g < 1, after Furuya and
     Ozorio de Almeida) as printed gives 2.300 at g = 0.05 where the saddle
     state has 2.471, and for g → 0 it tends to 2 + (π² + 1) g / 2 where
     an atom on top of the substrate with both springs stretched by π
     gives 2 + π² g. Probably a misprint. Eq. 2.66 for the lowest state
     agrees (0.897 against 0.900 at g = 0.05, 1.642 against 1.663 at
     g = 0.1). Neither is implemented.
- **Reproduced.** Fig. 6 (√g = 0.95, v0 = 0.8 c): mean velocity 0.14 c
  over τ = 170–510, still above 0.10 c at τ = 1020–1190, the fall to the
  second plateau between τ = 1190 and 1530, 0.08 c over τ = 1530–1700; the
  figure shows v1 ≈ 0.14, v2 ≈ 0.08 and t2 ≈ 1350 (read off the figure).
  A run to τ = 2500 on 4000 atoms ended at 0.067 c (the figure ends near
  0.06 c).
  The prefactor A = 712.26784 of Eq. 2.62: 712.06 from the barrier at
  √g = 2, 2.5 and 3 in double precision (tested), and 712.27 from
  √g = 5, 6 and 7 in 60-digit arithmetic (a scratch calculation with
  another library, not in the repository). The "1.13 times" of the
  sentence after Eq. 2.62 is A / 64π² = 1.128. At g = 4 the barrier of the
  chain (6.25e-6) is still below the bare one of Eq. 2.50 (6.85e-6): the
  ratio 1.13 is reached only for much larger g.
- **Defaults.** g = 0.9025 and v = 0.8: caption of Fig. 6. start = kinks:
  Sec. 2.4.1. η = 0: Eq. 2.13. Chosen here, with the reason in the spec:
  400 atoms, one kink, position 49.5, Ω = 0.5, A = 0.01, mode 1.
- **Limits.** At most 20 000 atoms and g up to 10⁴. A run needs a time
  limit; the work is proportional to atoms × time × √(1 + 4g).
- **Run time.** Default chain (400 atoms) for 200 time units: 0.5 s. The
  run of Fig. 6 in the tests (1200 atoms, 1790 time units): 6 s.
- **Shared code touched.** `spec.py`: one name added to the systems of the
  existing `ode` rule (`frenkel-kontorova`) and one entry in its docstring.
  No new rule kind, engine or hook. New modules: `engines/e4_chains.py`,
  `models/catalogue_chains.py`, `explain_chains.py`, `analytic_chains.py`.
  One-line hooks in `engines/__init__.py`, `analytic.py`,
  `models/catalogue.py` (three lines) and `explain.py` (seven lines). The
  web interface needs no change for the model to run (no network). It has
  no view of the displacement of every atom along the chain, which is what
  one would want to look at; the values are stored with a single run.

### 21.D.2 PM-216 Toda lattice: blocked, source not obtained

The registry's source is Toda, "Vibration of a chain with nonlinear
interaction", J. Phys. Soc. Jpn. 22, 431–436 (1967),
doi 10.1143/JPSJ.22.431. `source_access.json` lists no open copy.

- `https://doi.org/10.1143/jpsj.22.431` leads to journals.jps.jp, which
  answers a plain request with an automated-access check (HTTP 403, a
  "Just a moment..." page). Not pursued (no disguised requests).
- The J-STAGE record
  (`https://www.jstage.jst.go.jp/article/jpsj1946/22/2/22_2_431/_article`)
  shows the abstract; a request for its PDF is sent to a subscriber login.
- OpenAlex, Unpaywall and Semantic Scholar list no open copy; two web
  searches found none. There is no preprint of a 1967 paper.
- A look-up of archive snapshots (archive.org) was refused by the
  session's permission system and was not tried another way.

Only the abstract was seen. Later papers, reviews and textbooks state the
model, but they are different texts. Nothing was implemented.

### 21.D.3 PM-170 Discrete nonlinear Schrödinger: blocked, source not obtained

The registry's source is Eilbeck, Lomdahl and Scott, "The discrete
self-trapping equation", Physica D 16, 318–338 (1985),
doi 10.1016/0167-2789(85)90012-0. `source_access.json` lists no open copy.

- The DOI leads to Elsevier's linking page; a plain request for the PDF at
  sciencedirect.com is answered with HTTP 403.
- OpenAlex and Semantic Scholar list no open copy; two web searches found
  none.
- The first author's page on the equation
  (`https://www.macs.hw.ac.uk/~chris/dst/`) cites the paper and offers a
  bibliography and scans of two other papers (conference papers of 1986 and
  1987), not this one.
- A search of osti.gov for a Los Alamos report version found only other
  papers (among them a 1984 conference paper by the same three authors
  with another title).
- A look-up of archive snapshots was refused by the session's permission
  system (the same request as in 21.D.2) and was not tried another way.

Texts that state the equation and were seen in passing (the author's web
page; the review by Eilbeck and Johansson, arXiv:nlin/0211049, which
appeared in the search results and was not opened; Sec. 6.2 of the review
read for PM-171, which was not read) are different texts and were not
used. Nothing was implemented.
## 21.C oscillators3 package

PM-059 (Winfree), PM-061 (Stuart–Landau network) and PM-183 (coupled chaotic
oscillators). PM-061 is implemented; PM-059 and PM-183 are blocked because
their sources could not be read.

### 21.C.1 PM-059 Winfree: blocked, source not accessible

- **Source.** Winfree, "Biological rhythms and the behavior of populations of
  coupled oscillators", J. Theor. Biol. 16, 15–42 (1967),
  doi 10.1016/0022-5193(67)90051-3. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to
  linkinghub.elsevier.com; the article's PDF address at sciencedirect.com
  answered HTTP 403 and the publisher's text-mining address HTTP 400 (it
  needs a key). OpenAlex, Unpaywall, Semantic Scholar and Europe PMC
  (PMID 6035757) list no open copy and no repository copy. Four web searches
  for the title, with and without phrases of the paper, found only the
  publisher's page, PubMed and other papers.
- **Not used.** Ariaratnam and Strogatz, "Phase diagram for the Winfree model
  of coupled nonlinear oscillators" (arXiv:nlin/0012017), and later papers on
  the model are open, but they are different papers that restate the model
  with their own choice of pulse and response functions. No substitute is
  approved, so nothing was implemented.

### 21.C.2 PM-183 Coupled chaotic oscillators: blocked, source not accessible

- **Source.** Pecora and Carroll, "Synchronization in chaotic systems", Phys.
  Rev. Lett. 64, 821–824 (1990), doi 10.1103/PhysRevLett.64.821.
  `source_access.json` lists no open copy.
- **What was tried (plain requests only).** link.aps.org and journals.aps.org
  (abstract and PDF addresses) answered HTTP 403. OpenAlex, Unpaywall,
  Semantic Scholar and Europe PMC (PMID 10042089) list no open copy. Four web
  searches, one with the first sentence of the abstract, found no copy on an
  author's or institution's page.
- **Not used.** Open texts by the same authors on the same subject were
  found (Pecora, Carroll, Johnson, Mar, Heagy, "Fundamentals of
  synchronization in chaotic systems, concepts, and applications", Chaos 7,
  520 (1997), on a university page; Pecora and Carroll, "Synchronization of
  chaotic systems", Chaos 25, 097611 (2015)); they are different papers. No
  substitute is approved, so nothing was implemented.
- **Note on the registry row.** The row's mechanism names "a drive signal or
  diffusive coupling" and its substrates include multilayer and adaptive
  networks. The abstract of the cited paper (the only part seen) speaks of
  subsystems linked "with common signals", that is the drive–response
  arrangement of two systems; whether the paper contains any network could
  not be checked.

### 21.C.3 PM-061 Stuart–Landau network: implemented, without a network

- **Source read.** Matthews, Mirollo, Strogatz, "Dynamics of a large system
  of coupled nonlinear oscillators", Physica D 52, 293–331 (1991),
  doi 10.1016/0167-2789(91)90129-W. `source_access.json` lists no open copy.
  The published article (a scan of the journal pages with a text layer,
  39 pages) was fetched by a plain request from the third author's web page
  (stevenstrogatz.com, article page "dynamics-of-a-large-system-of-coupled-
  nonlinear-oscillators", which links the file) and read in full. The text
  layer garbles the displayed equations; Table 1 and Eqs. 5.1, 6.1.12–6.1.14
  and 7.7.6–7.7.7 were read from the page images, Fig. 7 was measured on the
  page image.
- **What is implemented.** Eq. 2.2: N oscillators z_j in the complex plane,
  dz_j/dt = (1 − |z_j|² + iω_j) z_j + (K/N) Σ_i (z_i − z_j), with the
  frequencies ω_j at the quantiles of one of the four distributions of
  Table 1 and the three kinds of start of Sec. 3. A new system
  `stuart-landau` of the existing differential-equation rule and engine; no
  new rule kind, engine or hook.
- **Registry and source.** (1) The registry calls the model a network and
  lists static and multilayer substrates. The source defines it for
  all-to-all coupling only (Sec. 8: "each oscillator is coupled equally to
  all the others") and names coupling on a random net or a lattice as
  another author's work and as future research. The model therefore runs
  without a network; no network version was invented. (2) The registry's
  key parameters are "ω, coupling K". In the source ω is not a free
  parameter: the frequencies follow from the distribution, its width Δ and
  N. The parameters are K, Δ, the distribution, N and the start. (3) The
  registry's name suggests the general Stuart–Landau oscillator. The source
  uses the normal form of the Hopf bifurcation "neglecting the term
  corresponding to amplitude-dependent frequency" (Eq. 2.1), scaled so that
  the limit cycle is the unit circle and the growth rate is 1; that is what
  is implemented. The catalogue name is "Stuart–Landau oscillators
  (all-to-all)".
- **Numerical method.** The source used a fourth-order Runge–Kutta scheme
  with a step of 0.25 (some results checked with 0.125). The engine's
  adaptive scheme (DOP853, relative tolerance 1e-10) is used instead; the
  model's equation is tested against Runge–Kutta of step 0.002 written in the
  test.
- **Limits.** At most 100 000 oscillators. The solver's steps shorten with
  the fastest natural frequency, and the outermost Lorentzian quantiles grow
  in proportion to N (255 Δ for N = 800), so the system drives the solver
  itself (same scheme and tolerances), counts oscillator updates and ends a
  run with the reason size-limit after 5e9 of them (a few minutes).
- **Run time.** Default run (800 oscillators, 100 time units, locking):
  0.3 s, 4.5e6 oscillator updates. Chaotic state for 500 time units: 0.6 s.
  Lorentzian, 800 oscillators, 100 time units: 4.7 s.
- **Defaults.** All from the source: K = 0.8, Δ = 0.4, uniform distribution
  (caption of Fig. 1); N = 800 (Sec. 3); start at random in the square
  |x| < 1, |y| < 1 (Sec. 3, initial condition (a); Fig. 1 starts off the
  circle |z|² = 1 − K, which excludes (c)).
- **Not reproduced: accuracy of the locking series (Eq. 7.7.6).** Sec. 7.7
  says the three-term series Δ = K/2 + K²/12 + (7/72 − π/128)K³ gives the
  boundary of frequency locking for the uniform distribution "correct to 1%
  for any K up to 0.7, when compared with our numerical results". Here the
  largest width at which a locked state exists (every oscillator on the
  largest root of the cubic 7.1.5, the self-consistency sum 7.1.9 solved for
  the N oscillators), as a fraction of the series, is 0.998, 0.995, 0.991,
  0.985, 0.980, 0.974, 0.969 at K = 0.1, 0.2, …, 0.7 for N = 800, and 0.999,
  0.992, 0.980, 0.970 at K = 0.1, 0.3, 0.5, 0.7 for N = 3200. For N = 800 the
  linearisation about that state is stable up to the same widths, and runs
  from the aligned start lock 0.4% below them and do not lock 0.4% above
  them. The series is therefore within 1% up to about K = 0.3 and 2 to 3%
  too high at K = 0.5 to 0.7. Whether the authors' simulations differed
  (their step of 0.25, a hysteretic region near K = 0.5 that they mention)
  cannot be told. The test asserts the series at K = 0.1, 0.2 and 0.3 only.
- **Could not be followed: the comparison with Satoh (Sec. 8.2).** "when
  n = 10 and Δ = 2/7, he found a sudden transition to locking at a coupling
  strength corresponding to K = 0.580; our three-term power series (7.7.6)
  predicts the onset of locking at K = 0.573". The series as printed gives
  Δ = 0.328 at K = 0.573 and K = 0.509 at Δ = 2/7. Satoh's paper was not
  read, so how his width and coupling translate is not known; nothing rests
  on this.
- **Reproduced.** Death boundary (Eq. 5.1) and the decay rate of R beyond it;
  locked states of Figs. 2–3 against Eqs. 7.1.1–7.1.9; partial locking of
  Fig. 7 (centroid at 0.370, figure 0.37; arc reaching x = 0.765 and
  |y| = 0.574, figure 0.76 and 0.57); symmetric large oscillations of Fig. 8
  (period 27.9; the figure shows half a cycle in eight snapshots 2 apart;
  the text's "smaller than Δ by a factor of 3" is 3.3 here); radial
  oscillations of Fig. 10 with the frequency of the unstable pair of the
  linearised locked state; chaos at K = 0.8, Δ = 0.65 with a largest
  Lyapunov exponent of 0.042 from three perturbations (source: "typically
  around 0.04").

### 21.C.4 PM-061: the factor of two of Sec. 3.7 holds only early in a run

- Sec. 3.7, test (iii): "When the number of oscillators is increased from
  800 to 3200, the amplitude of the motion of the centroid falls by a factor
  of two for the incoherent state but remains constant for the chaotic
  state."
- Chaotic state (K = 0.8, Δ = 0.64): root-mean-square R 0.186 for 800 and
  0.191 for 3200 oscillators (t = 100 to 600, three starts): constant, as
  stated.
- Incoherent state (K = 0.8, Δ = 0.76, the values of Fig. 5; the boundary of
  Eq. 6.1.14 is at Δ = 0.713): over t = 20 to 100, the span of Fig. 5, the
  root-mean-square R of 12 random starts is 0.071 for 800 and 0.034 for
  3200, a factor of 2.10 ± 0.18. R keeps sinking slowly afterwards: over
  t = 100 to 400 the factor is 1.89 ± 0.16, and over t = 300 to 1500 (eight
  starts) 0.028 against 0.017, a factor of 1.6. Further from the boundary,
  at Δ = 0.8, the factor is 1.64 ± 0.06 over t = 20 to 100 and 1.33 ± 0.04
  over t = 100 to 400; at Δ = 0.85 and t = 300 to 1500 it is 1.4, and
  12 800 oscillators give 0.012 where random phases alone would give
  sqrt((1 − K)/N) = 0.004. The late motion of the centroid is slow (its
  spectrum peaks at the lowest frequencies) and falls more slowly than
  N^(-1/2).
- The equation is not in doubt (it is tested against an independent
  integration). The test asserts the factor of two over the span of Fig. 5
  to within three standard errors, and that R falls with N; the later
  factors are recorded here and in the notes of the model, not asserted.

### 21.C.5 Shared code touched by the package

- `spec.py`: one name added to the systems of the existing `ode` rule
  (`stuart-landau`) and one entry in its docstring.
- New modules: `engines/e4_oscillators3.py`, `models/catalogue_oscillators3.py`,
  `explain_oscillators3.py`, `analytic_oscillators3.py`.
- One-line hooks in `engines/__init__.py` and `analytic.py`, four lines in
  `models/catalogue.py`, and seven lines in `explain.py`.
- The web interface needs no change: the model runs without a network.

## 22. Found while extending the catalogue (batch 19)

## 22.A spins2 package

Three models, all blocked because the cited source could not be read. All
requests below were made on 14 December 2026. Nothing was built for any of
them, and no shared code changed apart from four lines at the end of
`models/catalogue.py` that add the reasons to `BLOCKED` (new module
`models/catalogue_spins2.py`).

Common to the three: the sources are articles of the American Physical
Society from 1975 to 1984, older than arXiv. `source_access.json` lists no
open copy of any of them. OpenAlex (`open_access`, `locations`) and Semantic
Scholar (`openAccessPdf`) list each as closed, with the publisher's page as
the only location. A query to the CORE index gave no usable answer (the reply
was not the expected data), so CORE says nothing either way. Web searches
turned up a full-text address for the Potts review on the publisher's
text-mining server (`harvest.aps.org/v2/journals/articles/<doi>/fulltext`);
one request for the three articles at that server was refused by the
session's permission system (not by the server: the request was not sent),
and, as instructed, the server was not tried another way. Whether it would
have answered without an agreement with the publisher is not known.

### 22.A.1 PM-177 Potts model: source not obtained; blocked

The registry cites F. Y. Wu, "The Potts model", Rev. Mod. Phys. 54, 235–268
(1982), doi 10.1103/RevModPhys.54.235.

- The publisher (the doi address, which leads to link.aps.org, and
  link.aps.org/pdf/...): HTTP 403 for both.
- Four web searches (two standard, two extended). No author's page or
  repository copy was found. Found: the publisher's text-mining address
  (above, refused by the session); two uploads on scribd.com (its robots.txt
  allows document pages and disallows downloads), requested once together
  with a record at scienceopen.com: that request too was refused by the
  session's permission system and was not tried another way.
- The searches also show an erratum, Rev. Mod. Phys. 55, 315 (1983), which
  would have to be read with the article.

The row itself raises questions that only the text can settle and that were
therefore not decided: the review is, by its abstract, about equilibrium
properties (mean-field theory, duality, series, critical behaviour), while
the row asks for a process in continuous time on engine E1; if the review
states no dynamics, the row cannot be implemented from it as written.

### 22.A.2 PM-178 Sherrington–Kirkpatrick spin glass: source not obtained; blocked

The registry cites D. Sherrington and S. Kirkpatrick, "Solvable model of a
spin-glass", Phys. Rev. Lett. 35, 1792–1796 (1975),
doi 10.1103/PhysRevLett.35.1792.

- The publisher (journals.aps.org/prl/pdf/...): HTTP 403.
- The Oxford University Research Archive holds a record of the article
  (ora.ox.ac.uk, uuid b49f66ed-823b-48f6-b9c2-2d7cc4dae1df): bibliographic
  details and a pointer to the publisher's copy, no file.
- A publication page of the second author's former employer
  (researcher.draco.res.ibm.com), found by the searches: HTTP 404.
- Four web searches (two standard, two extended). No author's copy. Found:
  a listing at academia.edu, whose robots.txt disallows everything for
  unnamed clients, so nothing was fetched from it; a listing at
  researchgate.net (its robots.txt allows publication pages), whose request
  was refused by the session's permission system and not tried another way.
- The authors' own review "50 years of spin glass theory"
  (arXiv:2505.24432) is open, but it is a different paper: a substitute.

As for PM-177, the abstract describes an equilibrium calculation (the model
and its phases); the row asks for continuous-time dynamics. Not decided
without the text.

### 22.A.3 PM-179 Fredrickson–Andersen model: source not obtained; blocked

The registry cites G. H. Fredrickson and H. C. Andersen, "Kinetic Ising
model of the glass transition", Phys. Rev. Lett. 53, 1244–1247 (1984),
doi 10.1103/PhysRevLett.53.1244.

- The publisher (journals.aps.org/prl/pdf/...): HTTP 403.
- Four web searches (two standard, two extended): no copy of the letter of
  any kind. They found later papers on arXiv that restate the model, a
  course essay at a university by another author, and a listing of the
  authors' longer paper of 1985 (J. Chem. Phys. 83, 5822), which is a
  different paper and has no open copy listed either. All are substitutes.

If the owner supplies the letter, the model as later papers restate it (a
spin may flip only when enough neighbours are up) looks like a small addition
to the single-node update rules of engine E1; this was not examined further.
## 22.B media package

PM-044 (excitable-media cellular automaton), PM-067 (Boolean regulatory
network) and PM-284 (ZGB surface reaction). All three are blocked: none of
the three sources could be read. Each is a journal article from before
preprint servers (1978, 1969, 1986); `source_access.json` lists no open copy
of any of them, and OpenAlex, Unpaywall and Semantic Scholar, asked again on
14 December 2026, list each as closed, without a repository copy. No code, no
spec, no explanation text and no verification test was written for them. The
package adds only the three reasons (`models/catalogue_media.py`, three lines
in `models/catalogue.py`) and a test that the service reports the models as
blocked. No request was refused by the session's permission system; every
refusal below came from the site asked.

### 22.B.1 PM-044 Excitable-media cellular automaton: source not obtained; blocked

The registry cites Greenberg, Hastings, "Spatial patterns for discrete models
of diffusion in excitable media", SIAM J. Appl. Math. 34, 515–523 (1978),
doi 10.1137/0134040.

Tried, each with one plain request on 14 December 2026:

- The DOI and the publisher's PDF address (epubs.siam.org): HTTP 403.
- The JSTOR page of the article (jstor.org/stable/2100765): a 3 kB
  automated-access check page, no text.
- Four web searches for a copy kept by an author or an institution: none.
  They return only the publisher's page, pages about the automaton, and other
  papers: Greenberg, Hassard, Hastings, "Pattern formation and periodic
  structures in systems modeled by reaction-diffusion equations", Bull. AMS
  84 (1978), which is open, and later papers by other authors. These are
  different texts, so substitutes; none was opened.

Nothing was built. Not examined, because the paper was not read: whether the
registry's "excited and refractory durations" are parameters of the paper's
automaton or of later generalisations of it. One of the search results
reports the volume as 54 on an encyclopaedia page; the registry's DOI and the
publisher's record give volume 34.

### 22.B.2 PM-067 Boolean regulatory network: source not obtained; blocked

The registry cites Kauffman, "Metabolic stability and epigenesis in randomly
constructed genetic nets", J. Theor. Biol. 22, 437–467 (1969),
doi 10.1016/0022-5193(69)90015-0.

Tried, each with one plain request on 14 December 2026:

- The DOI: an Elsevier linking page (linkinghub.elsevier.com) without the
  text. The PDF address at sciencedirect.com: HTTP 403.
- Four web searches for a copy kept by the author or an institution: none.
  They return the abstract records (ADS, PubMed, Scilit, ScienceOpen), the
  author's letter "Homeostasis and differentiation in random genetic control
  networks", Nature 224, 177–178 (1969), and later reviews of random Boolean
  networks on arXiv. These are different texts, so substitutes; none was
  opened.

Nothing was built. Not examined, because the paper was not read: the
registry's "update schedule" parameter (the abstract records describe only
nets of binary genes with two or three inputs each).

### 22.B.3 PM-284 ZGB surface reaction: source not obtained; blocked

The registry cites Ziff, Gulari, Barshad, "Kinetic phase transitions in an
irreversible surface-reaction model", Phys. Rev. Lett. 56, 2553–2556 (1986),
doi 10.1103/PhysRevLett.56.2553.

Tried, each with one plain request on 14 December 2026:

- The DOI and the publisher's PDF address (link.aps.org, journals.aps.org):
  HTTP 403.
- The first author's pages at the University of Michigan
  (websites.umich.edu/~rziff/, also reached from www-personal.umich.edu):
  HTTP 403, so whether a copy is kept there is not known.
- The search page of that university's repository (deepblue.lib.umich.edu):
  HTTP 403.
- The ResearchGate page of the paper (its robots.txt allows the address):
  HTTP 403. An academia.edu page found by a search was not requested: that
  site's robots.txt disallows its attachment addresses.
- api.core.ac.uk: no usable answer.
- Four web searches: besides the above, only later papers that restate the
  model (for example arXiv cond-mat/9710211, 0908.0758, 2003.10493). These
  are different texts, so substitutes; none was opened.

Nothing was built. The model is short and widely restated, but every
restatement is another text; the owner's rule does not allow it.
## 22.F economy package

Three rows: PM-092 Leontief input–output, PM-139 Inoperability input-output
model, PM-093 ARIO. None of the three sources could be read, so all three
are blocked and no model code was written. `source_access.json` lists all
three as closed without an open copy. All requests below were plain ones,
made on 14 December 2026; nothing was done to get past a refusal.

### 22.F.1 PM-092 Leontief input–output: source not obtained; blocked

The registry cites doi 10.2307/1927837: Leontief, "Quantitative Input and
Output Relations in the Economic System of the United States", Review of
Economics and Statistics 18 (3), 105–125 (1936).

- The DOI resolves to the JSTOR page of the article, which returned a
  3 kB page without the text; the address of its PDF returned the same
  page. The article is served to subscribers only.
- OpenAlex and the Semantic Scholar API list the article as closed, without
  a repository copy.
- A web search reported that Semantic Scholar's page links a copy on a
  university host (orion.math.iastate.edu). The search did not give its
  address; the Semantic Scholar page returned an empty answer (HTTP 202);
  the host itself now answers every address, including a course directory
  tried, with the mathematics department's home page. The copy was not
  obtained.
- The Internet Archive's Wayback Machine could not be reached from the
  build environment (no answer to the request for its robots.txt), so
  nothing was asked of it.
- Other texts found and not used, because they are different texts
  (substitutes, not approved): Leontief, "Input-Output Economics",
  Scientific American (1951), on a university course page; Bjerkholt,
  "Wassily Leontief and the discovery of the input-output approach",
  University of Oslo Memorandum 18/2016; a user upload on a document-sharing
  site, not fetched.
- What the owner could decide: supply the article, or approve a named
  substitute. The demand-driven model x = (I − A)⁻¹ d that the registry row
  describes is textbook material, but the rules of this catalogue do not
  allow building it from a textbook, and whether the 1936 article states
  the model in that open form (with final demand given from outside) could
  not be checked without the text.

### 22.F.2 PM-139 Inoperability input-output model: source not obtained; blocked

The registry cites doi 10.1061/(asce)1076-0342(2001)7:1(1): Haimes and
Jiang, "Leontief-Based Model of Risk in Complex Interconnected
Infrastructures", Journal of Infrastructure Systems 7 (1), 1–12 (2001).

- The DOI resolves to the publisher's library, which refused the request
  (HTTP 403).
- OpenAlex and the Semantic Scholar API list the article as closed, without
  a repository copy or preprint. Three web searches found only the
  publisher's page, bibliographic records and a page on a researchers'
  network that offers no file (and was not fetched).
- Other texts found and not used, because they are different texts
  (substitutes, not approved): Jiang's dissertation "Input-output
  Inoperability Risk Model and Beyond: A Holistic Approach" (University of
  Virginia, 2003); Jiang and Haimes, Risk Analysis 24, 1215–1229 (2004);
  a 2007 book chapter by Haimes and others; later articles on the model.
- Only the abstract was read (from OpenAlex). It says that the article has
  a linear model, a generalisation of it into a "generic risk model" and "a
  preliminary study of the dynamics"; which of these the registry row means
  ("Static", "interdependency matrix, perturbation vector") is clear enough
  for the linear model, but its definitions and examples could not be read.

### 22.F.3 PM-093 ARIO: source not obtained; blocked

The registry cites doi 10.1111/j.1539-6924.2008.01046.x: Hallegatte, "An
Adaptive Regional Input-Output Model and its Application to the Assessment
of the Economic Cost of Katrina", Risk Analysis 28 (3), 779–799 (2008).

- The DOI resolves to the publisher's library, which refused the request
  (HTTP 403).
- OpenAlex and the Semantic Scholar API list the article as closed. The
  author's record in the HAL repository (hal-00716550) holds metadata only,
  no file (the address of its document returned HTTP 404). arXiv has two
  papers by the author, neither of them this one.
- The record of the conference where the model was presented (International
  Input-Output Meeting, Seville 2008, on iioa.org, whose robots.txt allows
  the request) holds a one-page abstract only; the two likely addresses of
  a full paper returned HTTP 404, and the conference's own site (upo.es)
  refused the request (HTTP 403). The abstract was not used.
- The author's page at his institute (centre-cired.fr) did not answer
  (HTTP 503; no answer to the request for robots.txt). CORE's page for the
  article refused the request (HTTP 403). A university page listing the
  article (hats.arizona.edu) could not be reached.
- Other texts found and not used, because they are different texts
  (substitutes, not approved): Hallegatte, "Modeling the Roles of
  Heterogeneity, Substitution, and Inventories in the Assessment of Natural
  Disaster Economic Costs", World Bank Policy Research Working Paper 6047
  (2012), and its journal version, Risk Analysis 34, 152–167 (2014). Their
  abstracts describe a modified version of the model (with inventories),
  not the 2008 one.
- Only the abstract of the source was read (from OpenAlex).

### 22.F.4 Shared code touched by the package

- New module `models/catalogue_economy2.py` (the reasons only) and three
  lines appended to `models/catalogue.py`. The name is `economy2` because
  `catalogue_economy.py` already exists (batch 14, PM-140).
- New test `tests/unit/test_api_batch19_economy.py`: the three models are
  reported as blocked by the catalogue and by the service.
- No engine, rule, explain text or analytic function was added, and no
  existing test was changed.
## 22.D neural package

PM-123 (Neural field), PM-218 (Random recurrent rate network) and PM-220
(Jansen–Rit neural mass). All three are blocked because their sources could
not be read; nothing was implemented. The reasons are in
`src/unde/models/catalogue_neural.py`.

### 22.D.1 PM-123 Neural field: blocked, source not accessible

- **Source.** Amari, "Dynamics of pattern formation in lateral-inhibition
  type neural fields", Biol. Cybern. 27, 77–87 (1977),
  doi 10.1007/BF00337259. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to
  link.springer.com; the article address and the PDF address
  (`/content/pdf/10.1007/BF00337259.pdf`) both answered HTTP 200 with an
  HTML page that has no full text (the access page). OpenAlex, Unpaywall,
  Semantic Scholar and CORE list the paper as closed, with no repository
  copy and no download address. Three web searches found one copy: a scan
  in a database of the author's institute,
  `bsi-ni.brain.riken.jp/database/file/64/050_2.pdf`. It could not be
  fetched: in five attempts over about ten minutes the connection was reset
  during the TLS handshake (the same for the host's root address and its
  robots.txt, while www.riken.jp answered). web.archive.org could not be
  reached either (its robots.txt was asked for first and the connection was
  reset), so no snapshot was requested.
- **Not used.** A summarising page reader was not used to read the scan in
  place of the text. Later papers that restate the field equation (reviews
  and analyses on arXiv, lecture notes) are different texts. No substitute
  is approved, so nothing was implemented.
- **For whoever takes this up.** The scan at the address above is, by the
  search engine's description, the journal article itself; from a network
  that can reach that host the model can probably be unblocked.

### 22.D.2 PM-218 Random recurrent rate network: blocked, source not accessible

- **Source.** Sompolinsky, Crisanti, Sommers, "Chaos in random neural
  networks", Phys. Rev. Lett. 61, 259–262 (1988),
  doi 10.1103/PhysRevLett.61.259. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** link.aps.org answered HTTP 403.
  OpenAlex, Unpaywall and Semantic Scholar list the paper as closed with no
  repository copy. The record of the Hebrew University (cris.huji.ac.il)
  answered HTTP 403, the page of its brain-science centre (elsc.huji.ac.il)
  links no file, and the record of the University of Rome (iris.uniroma1.it)
  has, by the search engine's description, no file. A search named a page of
  the first author's group (neurophysics.huji.ac.il/node/500) as attaching
  the article; the host could not be reached (two attempts, no answer).
  Three web searches found no other copy.
- **Not used.** The second author's lecture notes "Chaos in Random Neural
  Networks: the missing details" (Göttingen 2016, on his university page)
  and later papers on the same model (several on arXiv) are open, but they
  are different texts. No substitute is approved, so nothing was implemented.
- **Note on the registry row.** Only the abstract was seen (through
  OpenAlex). The row lists the randomness as "Deterministic"; the abstract
  speaks of "random asymmetric couplings", so the couplings are drawn at
  random and the motion that follows is deterministic. Whether the row's
  "coupling variance" is a parameter separate from the gain in the paper
  could not be checked.

### 22.D.3 PM-220 Jansen–Rit neural mass: blocked, source not accessible

- **Source.** Jansen and Rit, "Electroencephalogram and visual evoked
  potential generation in a mathematical model of coupled cortical columns",
  Biol. Cybern. 73, 357–366 (1995), doi 10.1007/BF00199471.
  `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to
  link.springer.com; the article address and the PDF address both answered
  HTTP 200 with an HTML page that has no full text. OpenAlex, Unpaywall,
  Semantic Scholar and CORE list the paper as closed, with no repository
  copy and no download address. Four web searches found the publisher's
  page, the ACM and DBLP records and other papers, and no copy on an
  author's or institution's page.
- **Not used.** Grimbert and Faugeras, "Analysis of Jansen's model of a
  single cortical column" (INRIA report, open), David and Friston's
  neural-mass paper, a master's thesis, software documentation that
  reproduces the equations and a review on arXiv are open, but they are
  different texts with their own notation and parameter tables. No
  substitute is approved, so nothing was implemented.

### 22.D.4 Module name

- The package's catalogue module is `models/catalogue_neural.py`. No explain
  module was added (there is nothing to explain); note that
  `explain_neural.py` already exists and belongs to an earlier batch
  (Wilson–Cowan, Morris–Lecar, Hodgkin–Huxley), so a later implementation of
  these three models needs another name for its explain module.
## 22.E swarms package

PM-063 (Boids), PM-288 (particle swarm optimization) and PM-194
(Lux–Marchesi). All three are blocked; the package adds no model. The
catalogue module is `models/catalogue_swarms2.py`, because
`catalogue_swarms.py` already holds the flocking package of batch 15 (18.D).

### 22.E.1 PM-063 Boids: blocked, the source states no rule that can be implemented

- **Source read.** Reynolds, "Flocks, Herds, and Schools: A Distributed
  Behavioral Model", Computer Graphics 21(4), 25–34 (1987),
  doi 10.1145/37402.37406. `source_access.json` lists no open copy and the
  publisher's page answered a plain request with HTTP 403. The published
  article (a scan of the journal pages with a text layer, 10 pages) was
  fetched by a plain request from a Princeton course page
  (`cs.princeton.edu/courses/archive/spr01/cs598b/papers/reynolds87.pdf`; a
  University of Utah course page has a file with the same text) and read in
  full except the reference list. The author's own site answered HTTP 403 to
  a request for its `robots.txt`; nothing was fetched from it.
- **What it states.** In words: three behaviours in order of precedence
  (collision avoidance, velocity matching, flock centering towards the
  centroid of nearby flockmates); each gives an acceleration request
  "truncated to unit magnitude or less" and scaled by a "strength" between 0
  and 1; the requests are added in priority order until the sum of their
  magnitudes exceeds a maximum acceleration, the last one being trimmed
  ("prioritized acceleration allocation"); the neighbourhood is "a spherical
  zone of sensitivity" whose "magnitude ... is defined as an inverse
  exponential of distance", with "two parameters: a radius and exponent";
  attraction and repulsion are weighted by "an inverse square of the
  distance"; flight has a maximum speed, "a simple model of viscous speed
  damping", a maximum acceleration "expressed as a fraction of the maximum
  speed", and banking; three dimensions.
- **What it does not state.** The paper has no equation. It gives no formula
  for the acceleration request of any of the three behaviours, for the
  sensitivity as a function of distance, or for the damping; and no value of
  any parameter (radius, exponent, the three strengths, maximum speed,
  maximum acceleration, time step, starting region and velocities). Its only
  numbers are a flock of 80 boids and a motion test of 300 frames. Its
  result is the appearance of the animation ("it is difficult to objectively
  measure how valid these simulations are"), so no published number or
  figure value exists against which an implementation could be checked.
- **Decision.** Every formula and every default would be the implementer's,
  or taken from a later text (the author's later papers and web page, or the
  common two-dimensional "boids" programs), which are different sources. No
  trial was built: there is no literal reading to try. Nothing was
  implemented.
- **Registry and source.** The row's key parameters ("separation, alignment
  and cohesion weights, radius") are the vocabulary of later descriptions;
  the paper's words are collision avoidance, velocity matching and flock
  centering, each with a strength, and a neighbourhood with a radius and an
  exponent. The row says the behaviours combine as "pairwise additive"; the
  paper says a weighted average was used in an early version and was
  replaced by the prioritized allocation, which is not additive. The row
  says deterministic, which agrees with the paper apart from the random
  start.

### 22.E.2 PM-288 Particle swarm optimization: blocked, the printed rule diverges and does not give the paper's result

- **Source read.** Kennedy and Eberhart, "Particle Swarm Optimization",
  Proceedings of ICNN'95, vol. 4, 1942–1948 (1995),
  doi 10.1109/ICNN.1995.488968. `source_access.json` lists no open copy; the
  publisher's page returned an empty answer (HTTP 202) to a plain request.
  The published paper (a scan with a text layer, 7 pages, with the IEEE
  copyright line and the page numbers 1942–1948) was fetched by a plain
  request from an Ohio State University page
  (`asc.ohio-state.edu/statistics/comp_exp/jour.club/KenEbe1995.pdf`) and
  read in full; the cornfield equation and the formulas of Secs. 3.5–3.7
  were read from the page images.
- **What it states.** Sec. 3.2: agents on a pixel plane evaluate
  Eval = √((presentx − 100)²) + √((presenty − 100)²), remember their best
  position (pbest) and know the best of the flock (gbest); velocities are
  changed by rand()·p_increment and rand()·g_increment in the direction of
  each best position (an inequality test per coordinate). Sec. 3.5: the
  change is made proportional to the distance. Sec. 3.6, the "current
  simplified version":
  vx[][] = vx[][] + 2·rand()·(pbestx[][] − presentx[][]) +
  2·rand()·(pbestx[][gbest] − presentx[][]).
  Results: the XOR network (13 weights) trained "to an e < 0.05 criterion,
  in an average of 30.7 iterations with 20 agents" (Sec. 3.4, the inequality
  version); Sec. 5: the Iris network in "an average of 284 epochs", and on
  Schaffer's f6 the swarm "found the global optimum each run".
- **What it leaves open.** (1) How positions follow from velocities is not
  printed (only the velocity formulas are). (2) The start: positions and
  velocities are "randomly initialized", no ranges; flocks of "usually 15 to
  30 individuals". (3) No limit on the velocity is mentioned. (4) The values
  of p_increment and g_increment of the versions before Sec. 3.6. (5) The
  test problems: f6 is cited from a book and not written out; the networks'
  activation function, error measure and starting weights are not given.
- **Trial, most literal reading.** Each step, for every agent and
  coordinate: the formula of Sec. 3.6 with two fresh uniform numbers, then
  position plus velocity, then evaluation and the update of pbest (strictly
  better) and gbest; no velocity limit. Measured:
  - About a fixed best point (pbest = gbest = p, which holds for an agent
    that sits on the optimum) the rule is the linear map v ← v − φ(x − p),
    x ← x + v with φ = 2(r₁ + r₂), E φ = 2, E φ² = 14/3. The mean returns
    after 4 steps; the second moments (E(x−p)², E(x−p)v, E v²) follow a 3 × 3
    matrix whose largest eigenvalue is 1.387, so the mean square velocity
    grows by that factor every step. A simulation of 200 000 such agents
    agreed (E v² = 3.07, 11.3, 41.7, 155, 555 after 4, 8, 12, 16, 20 steps
    from v = 1).
  - Cornfield of Sec. 3.2, 20 agents started uniformly in [0, 200]² with
    velocities in [−1, 1], 200 runs: median best value 4.7 after 10 steps and
    2.9 after 50 and after 200 (no further improvement); largest velocity
    component about 1.5·10⁵ after 50 steps and 10¹² after 200. The swarm
    does not gather at the target.
  - f6, written from general knowledge as 0.5 + (sin²√(x²+y²) − 0.5) /
    (1 + 0.001(x²+y²))² because the paper does not print it: 20 agents,
    200 runs per case. Start in [−100, 100]²: within 10⁻⁵ of the optimum in
    4000 steps, 0 of 200 (with zero or with random starting velocities);
    below 0.009 (inside the innermost ring of local optima, whose value is
    0.0097) in 400 steps, 0 of 200. Start in [−10, 10]²: within 10⁻⁵ in 4000
    steps, 0 of 200; below 0.009 in 400 steps, 11 of 200. The paper's "found
    the global optimum each run" is not reproduced.
  - XOR, 2-3-1 network with logistic units and the mean squared error over
    the four patterns (both assumed), 20 agents, weights started uniformly
    in ±0.5, ±1, ±5 or ±10: the Sec. 3.6 version reaches e < 0.05 after 115
    to 162 iterations on average (medians 31 to 56; up to 4 of 300 runs not
    within 2000). The inequality version of Sec. 3.4, to which the published
    30.7 belongs, gives averages of 55 to 116 for increments from 0.1 to 5
    (medians 34 to 54); its increments are not in the paper, so this is not
    a test of the number.
- **Decision (D-050).** The source leaves rules open and its most literal
  reading does not reproduce its result, so the model is not kept. The
  trial code is outside the repository
  (`batch19/swarms/trial_code/trial_pso*.py` in the scratch directory); no
  code of it is in the package.
- **Registry and source.** The row's key parameters are "inertia, cognitive
  and social coefficients, neighbourhood topology", its substrate a static
  network, its engine E4. The cited paper has none of the three: no inertia
  weight, both coefficients fixed at 2 (Sec. 3.6: "these terms were also
  stripped out"), and one best position known to the whole flock, with no
  neighbourhood and no network. Those belong to later papers. The row says
  the neighbourhood's best; the paper says the flock's. A velocity limit,
  which is commonly described with this algorithm, is not in this paper.
- **Garbled in the copy.** The text layer of the scan loses the cornfield
  equation and parts of the formulas; they are legible in the page images
  and were read there. Sec. 5 ends a sentence with "an average of 284
  epochs,," in the scan; nothing seems to be missing after it.

### 22.E.3 PM-194 Lux–Marchesi: blocked, source not accessible

- **Source.** Lux and Marchesi, "Scaling and criticality in a stochastic
  multi-agent model of a financial market", Nature 397, 498–500 (1999),
  doi 10.1038/17290. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to nature.com,
  which serves the abstract, the three figure captions and an offer to buy
  the text ("This is a preview of subscription content"). OpenAlex and
  Semantic Scholar list no open copy; OpenAlex's only other location is the
  RePEc record of the authors' discussion paper of the same title (SFB 303,
  University of Bonn, No. B-438, July 1998), whose page at the institute
  says "Unfortunately this paper is not available online. Please contact us
  to order a hardcopy." The EconBiz record links no file. Four web searches
  for the title, with and without words of the model and restricted to
  university sites, found no copy on an author's or institution's page. A
  ResearchGate page that lists the paper (its `robots.txt` allows the
  address) answered HTTP 403; it was not tried another way.
- **Not used.** Open texts that restate the model were found (a lecture text
  by the first author, "Microscopic Models of Financial Markets"; working
  papers of the first author at Warwick; several arXiv papers by others);
  the authors' longer account (Lux and Marchesi, Int. J. Theor. Appl.
  Finance 3, 675 (2000)) is another paper. They are different texts. No
  substitute is approved, so nothing was implemented.
- **Note on the registry row.** Could not be checked beyond the abstract,
  which speaks of a "news arrival process" without power-law scaling or
  dependence in volatility, in agreement with the row's "fundamental value
  process".
## 22.C lattices package

PM-060 (coupled map lattice), PM-032 (reaction–diffusion) and PM-186
(Hindmarsh–Rose network). PM-032 is implemented; PM-060 and PM-186 are
blocked because their sources could not be read.

### 22.C.1 PM-060 Coupled map lattice: blocked, source not accessible

- **Source.** Kaneko, "Period-doubling of kink-antikink patterns,
  quasiperiodicity in antiferro-like structures and spatial intermittency in
  coupled logistic lattice: towards a prelude of a 'field theory of chaos'",
  Prog. Theor. Phys. 72, 480–486 (1984), doi 10.1143/PTP.72.480.
  `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to
  academic.oup.com, which answered HTTP 403 (an automated-access check) for
  the article page and for the PDF address that Semantic Scholar lists as
  free to read ("bronze"). OpenAlex and Unpaywall list the paper as closed;
  CORE has a record without a file. The author's laboratory site
  (chaos.c.u-tokyo.ac.jp) did not answer. Three web searches found no copy on
  an author's or institution's page.
- **Not fetched.** A copy is listed on typeset.io. That site is neither a
  publisher nor a repository, and its robots.txt disallows automated agents
  (several by name), so nothing was fetched from it.
- **Not used.** Later papers on coupled map lattices on arXiv (several by
  the same author) and the Scholarpedia article "Coupled maps" are open, but
  they are different texts. No substitute is approved, so nothing was
  implemented.

### 22.C.2 PM-186 Hindmarsh–Rose network: blocked, source not accessible

- **Source.** Hindmarsh and Rose, "A model of neuronal bursting using three
  coupled first order differential equations", Proc. R. Soc. Lond. B 221,
  87–102 (1984), doi 10.1098/rspb.1984.0024. `source_access.json` lists no
  open copy.
- **What was tried (plain requests only).** royalsocietypublishing.org
  answered HTTP 403 for the article page and for its PDF address. OpenAlex,
  Unpaywall, Semantic Scholar and Europe PMC (PMID 6144106, not in PMC) list
  no open copy. Two web searches found no copy on an author's or
  institution's page.
- **Not fetched.** A copy is listed on typeset.io; see 22.C.1.
- **Not used.** Later papers that restate the equations (several on arXiv),
  encyclopaedia articles and a code example of a simulator's distribution
  are different texts. No substitute is approved, so nothing was
  implemented.
- **Registry row.** The row asks for a network of such neurons; the title
  and abstract of the source describe a single model neuron. Not examined
  further, since the text could not be read.

### 22.C.3 PM-032 Reaction–diffusion: registry row against the source

- **Source read.** Turing, "The chemical basis of morphogenesis", Phil.
  Trans. R. Soc. Lond. B 237, 37–72 (1952): the published article, as the
  JSTOR scan on a course page of the Massachusetts Institute of Technology
  (https://www.mit.edu/~kardar/research/seminars/EPB/Turing.pdf; the same
  scan is on course pages of two other universities). The publisher's page
  answered HTTP 403. Read in full; every equation and table used was checked
  against the page images, because the text layer of the scan garbles them.
- **"Fisher–KPP fronts are the standard case".** The source contains no
  such equation and no travelling front of one substance; its subject is the
  instability of a uniform state of two (or three) substances. Fronts are
  not implemented. The row's "absorbs #51" was not examined.
- **Substrates.** The row lists static and multilayer networks. The source
  defines the model for cells that exchange substances with their neighbours
  (Sec. 3) and works out two cells, a ring and a sphere. The model runs on
  any undirected static network (the ring is the network `ring`); nothing in
  the source corresponds to a multilayer network, and none is offered.
- **What is implemented.** The deterministic equations 6.1 for two
  morphogens with the three reaction systems the source states in full (the
  two examples of Sec. 10; linear rates, Eq. 6.2, which include the two
  cells of Sec. 4), the rule that keeps concentrations from going below zero
  as the source states it for each system, and the ramp of the catalyst
  parameter γ of Sec. 10 (vi).
- **Not implemented.** The continuing molecular noise of Sec. 10 (v): the
  source gives its root-mean-square size per reaction and per cell wall but
  not how the computation applied it. The model displaces the cells once, at
  the start, which is the assumption of the source's Sec. 6; the size of
  that displacement is a parameter whose default (0.05) is the
  implementer's. On a ring of 20 cells with the source's ramp, 0 of 100
  starts ended patterned with a displacement of 0.004, 72 of 100 with 0.02,
  100 of 100 with 0.05 (99 three-lobed, 1 four-lobed) and with 0.1 (95 and
  5). Also not implemented: three morphogens (cases (e), (f)), the
  continuous ring and the sphere.

### 22.C.4 PM-032: misprint in the equations for the final equilibria (p. 64)

- The source says the final equilibria of Table 1 are solutions of Eq. 6.1
  with "32f(X, Y) = 57 − 50XY − 7Y², 32g(X, Y) = 50XY + 7Y² − 2Y − 55".
  Seven lines below, f and g are printed with 7X², and the reactions of
  Sec. 10 (iv) (2X → W at the rate (7/64)X²), the marginal rates printed
  (a = −2, c = 2) and the three-lobed pattern of Table 1 all need 7X².
  Implemented with 7X².

### 22.C.5 PM-032: Table 1 and the values of p. 64, reproduced in part

- **Three-lobed final pattern (columns 3 and 4).** Started from the printed
  values at γ = 0, the equations settle on an equilibrium with the same six
  empty cells (3, 4, 9, 10, 16, 17). Largest difference from the printed
  values 0.044, mean difference 0.008. The equilibrium is regular (lobes of
  5, 4 and 5 cells, mirror-symmetric); the printed values are not, which
  fits a pattern recorded while the noise was still acting. The test
  asserts the empty cells and that the largest difference lies between
  0.040 and 0.045.
- **Four-lobed equilibrium (last two columns).** The Y column (0, 0, 2.5,
  2.5, 0, repeated) is reproduced exactly: it follows from the balance of X
  + Y alone. The X column is not. The equations give X = 2.119, 2.056,
  0.619, 0.619, 2.056 (in closed form: the root of 7X² + 125X − 80 = 0, that
  plus 23/16, that plus 24/16); printed are 1.747, 1.685, 1.445, 0.445,
  1.685. The printed X values do not balance the printed equations whichever
  of X² and Y² is read (cell 1 would need X = 0.248 in cell 2), and the
  printed column is not periodic: cell 2 has 1.445 where cells 7, 12 and 17
  have 0.445. The test asserts the Y column and the closed-form X values.
- **Roots printed on p. 64.** p₀ = −0.25 ± 0.25i is exact. Printed
  p₂ = −0.0648, p₃ = −0.0034, p₄ = −0.0118 and p₃ − p₄ = 0.0084; Eq. 6.8
  with the printed rates gives −0.0663, −0.0035, −0.0120 and 0.0085. The
  test asserts agreement to 0.0016 and says so.
- **Not checked.** The incipient patterns of Table 1 and Fig. 3 and the
  "slow cooking" column: they depend on the noise.

### 22.C.6 PM-032: the instability range printed for the second example (p. 65)

- For f = (16 − XY)/16, g = (XY − Y − β)/16, μ = 1/4, ν = 1/16 the source
  prints: case (d) applies if 4/k + k/4 < 2.75, "i.e. if k lies between
  1.725 and 9.257"; there is instability if in addition 8/k + k/8 > √3 + 1/2,
  "i.e. if k does not lie between 4.98 and 12.8"; the wave-length at
  k = 4.98 is 4.86 cell diameters.
- The first condition is what Eq. 9.4a gives; its upper end is 9.275 (the
  root of k² − 11k + 16), so 9.257 is a transposition.
- The second is not what Eq. 9.4b gives. With a = −k/16, b = −1/k, c = k/16,
  d = (16/k − 1)/16 the left side of 9.4b is 8/k + k/8 − 1/2, so the
  condition is 8/k + k/8 > 5/2: instability for k below 4 only (k above 16
  is outside case (d), and stable). Eq. 9.3 gives a wave-length of 2π = 6.28
  cells at k = 4 in continuous tissue and exactly 6 cells on a ring.
- Simulation agrees with the equations, not with the printed range: on a
  ring of 24 cells the uniform state is stable at k = 4.5 (a displacement of
  0.01 decays to below 1e-9) and breaks into four lobes at k = 3.8. The
  source's own Table 2 (six cells, β = 12, i.e. k = 4) fits the corrected
  values: the uniform state is then exactly marginal for a wave of six
  cells. Table 2 itself is reproduced exactly (every rate is zero in the
  printed state, and the state attracts).
- The explanation text of the model states the corrected range and that the
  source prints another.

### 22.C.7 PM-032: instability condition printed for case (c) (Sec. 9)

- Sec. 9 gives for case (c) (one morphogen does not diffuse) "there is
  instability if, in addition, a + d > 0". That is the condition for the
  uniform mode. The example of case (c) in Sec. 8 (ν = 0, μ = 1, d = I,
  a = I − 1, b = −c = 1) has roots that approach I for short waves, so it is
  unstable for I > 0, i.e. for d > 0, while a + d > 0 would need I > 1/2.
  `turing_case` computes the case and the largest growth rate from Eq. 9.2
  itself; for two diffusing morphogens it agrees with the printed
  conditions of cases (a), (b) and (d) (tested on 400 random sets of rates).

### 22.C.8 Shared code touched by the package

- `spec.py`: one name added to the systems of the existing `ode` rule
  (`morphogens`) and one entry in its docstring.
- New modules: `engines/e4_lattices.py`, `models/catalogue_lattices.py`,
  `explain_lattices.py`, `analytic_lattices.py`.
- One-line hooks in `engines/__init__.py` and `analytic.py`, four lines in
  `models/catalogue.py`, and seven lines in `explain.py`.
- The web interface needs no change to run the model, but it draws only the
  time series: the concentrations of the single cells, which are the
  pattern, are returned with a single run (`node`) and not drawn live.

## 23. Found while extending the catalogue (batch 20)

## 23.B transport package

PM-034 (advection on a directed network) is implemented; PM-028
(continuous-time random walk) and PM-042 (telegraph equation) are blocked
because their sources could not be read. No request was refused by the
session's permission system; every refusal below came from the site asked.

### 23.B.1 PM-034: registry row against the source; copy read

- Source read in full: Chapman, Mesbahi, "Advection on graphs", CDC-ECC 2011,
  pp. 1461–1466. `source_access.json` lists no open copy and the DOI leads to
  IEEE Xplore (no text returned to a plain request). The copy read is the
  conference paper itself as kept on the authors' laboratory pages at the
  University of Washington
  (depts.washington.edu/uwrainlab/.../2019/02/Advection_on_Graphs_2011.pdf,
  six pages, with the conference header, the IEEE copyright line and the page
  numbers 1461–1466; SHA-256 0f2542dc…5a747da5). The laboratory's
  publication list links the same paper at an older address
  (rain.aa.washington.edu), which answered HTTP 503.
- Not used: A. Chapman's dissertation (University of Washington, 2013), whose
  Chapter 1 has the same title; it is a different text. Its first pages were
  opened only to identify the file. A copy on typeset.io was not fetched:
  that site's robots.txt disallows this kind of automated client.
- The registry names the row "Advection–diffusion", mechanism "directed drift
  along edges plus diffusion". The source defines advection only,
  dx/dt = −L_out x (Eq. 3); it has no separate diffusion term. Diffusion is
  its special case of a balanced network (Proposition 2), which includes
  every undirected network. The paper wins: the model is the source's Eq. 3
  and is listed as "Advection on a directed network".
- The registry's key parameter "directed flow weights" is the link weights
  of the network, not a model parameter; the source has no other parameter,
  so the model has none. Time is in the inverse unit of the weights.
- The registry's engine (E3) fits: the rule is the existing linear flow with
  the transposed Laplacian matrix (the rule of PM-031) on a directed,
  weighted network. One general option was added to that rule,
  `nonnegative_weights`, which refuses a negative link weight (the source's
  weights are flows; its Proposition 8 needs them non-negative).

### 23.B.2 PM-034: misprints and an example that does not reproduce

- Eq. (1) prints both summation ranges with mismatched indices
  ("{∀j | i → k}", "{∀j | j → i}"), and the sentence before it gives the flow
  along the link i → j as w_ij x_i. By the definitions that follow (w_ij is
  the weight of the link from j to i; [A]_ij = w_ij) and by Eq. (2) it is
  w_ji x_i. Eq. (2) is implemented.
- Proposition 10 prints the limit as (1/√n)(1ᵀx0) v with v of unit length
  (and the same in Figure 1). That vector sums to (1ᵀx0)(1ᵀv)/√n, which is
  the starting sum required by Proposition 1 only if 1ᵀv = √n. The limit is
  (1ᵀx0) v / (1ᵀv); `advection_equilibrium` returns that, and a test shows
  that the printed form has another sum.
- Example 1 (Sec. IV.A), x direction: reproduced. With the printed weights
  (1, 1/2, 1, 1/3, 1/2, 1) as the weights of the links leaving vehicles
  1…6, the end state is the printed shape x_s = (1, 2, 1, 3, 2, 1) times
  1ᵀx0/10, as the source's formula x̃_i = α_x / w_(i,i+1) says (tested). This
  takes w_(i,i+1) as the weight of the link leaving vehicle i. Footnote 2
  with the paper's adjacency convention would make it the link leaving
  vehicle i+1, and the same formula would then give the shape moved on by
  one vehicle; the source's own formula decides.
- Example 1, y direction: does not reproduce. The printed weights are
  √2 (1, 1/2, 0, 0, −1/2, −1) + 2 = (3.414, 2.707, 2, 2, 1.293, 0.586). By
  the source's formula the end state is proportional to their reciprocals,
  (0.293, 0.369, 0.5, 0.5, 0.773, 1.707): shares (0.071, 0.089, 0.121,
  0.121, 0.187, 0.412) of the sum, computed both from the formula and by a
  run to t = 200. That rises from vehicle 1 to vehicle 6 and is not the
  printed y_s = (1, 2, 0, 0, −2, −1)/√2 shifted or scaled by any constants.
  (The printed row is the entry-wise reciprocal of √2 y_s with 0 kept as 0,
  plus 2.) Not asserted in any test.
- Figure 2 (positions after 8 s from a random start) and Example 2's numbers
  (advection needs 1.25 times the optimal power, a uniform allocation 2.5
  times; Figures 3 and 4) depend on random positions that are not given;
  they were not reproduced and nothing is asserted about them. Measured for
  the x weights: the slowest decay rate is 0.361 per second, and from three
  random starts in [0, 8] the largest distance from the final x shape after
  8 s was 0.03, 0.09 and 0.23 of the scale α_x. For Example 2 a test checks
  the equilibrium condition x̃_i = (1/δ_i) Σ x̃_k on a graph built by the
  stated rule from the test's own sensor positions.
- The remark that unit out-weights give the PageRank ranking is checked
  against the stationary distribution of the random walk (PageRank without
  damping, which is what the source's equation states).

### 23.B.3 PM-028 Continuous-time random walk: source not obtained; blocked

The registry cites Montroll, Weiss, "Random walks on lattices. II",
J. Math. Phys. 6, 167–181 (1965), doi 10.1063/1.1704269.

Tried, each with one plain request on 14 December 2026:

- The DOI (pubs.aip.org) and the publisher's PDF address: HTTP 403 with an
  automated-access check page. The older address aip.scitation.org: HTTP 403.
- OpenAlex, Unpaywall and Semantic Scholar: closed, no repository copy.
- Two web searches for a copy kept by an author or an institution: none.
  They return abstract records, later papers and a 2017 review of the
  Montroll–Weiss walk; these are different texts, so substitutes; none was
  opened.

Nothing was built. Not examined, because the paper was not read: the
abstract record describes first-passage times and the number of distinct
sites visited on lattices, so how much of the paper defines the walk with
random waiting times, and whether the registry's parameters ("P,
waiting-time distribution") and its network substrates match it, is unknown.

### 23.B.4 PM-042 Telegraph equation: source not obtained; blocked

The registry cites Goldstein, "On diffusion by discontinuous movements, and
on the telegraph equation", Q. J. Mech. Appl. Math. 4, 129–156 (1951),
doi 10.1093/qjmam/4.2.129.

Tried, each with one plain request on 14 December 2026:

- The DOI (academic.oup.com) and the publisher's PDF address: HTTP 403 with
  an automated-access check page.
- OpenAlex, Unpaywall and Semantic Scholar: closed, no repository copy.
- A page at scienceopen.com that a search returned: HTTP 403.
- Two web searches for a copy kept by an institution: none. They return
  abstract records and later papers that cite the article; these are
  different texts, so substitutes; none was opened.

Nothing was built. Not examined, because the paper was not read: whether the
paper defines anything on a network (the registry lists a static-graph
substrate with low confidence and engine E4); its title suggests a walk on
a line and its continuum limit.

### 23.B.5 Shared code touched by the package

- `spec.py`: one optional field of the existing linear rule
  (`nonnegative_weights`) and one sentence in its docstring;
  `engines/e3_linear.py` and `api/checks.py`: two lines each that apply it.
- New modules: `models/catalogue_transport2.py`, `explain_transport2.py`,
  `analytic_transport2.py` (the names `explain_transport.py` and a
  `transport` service test exist from batch 7, hence the digit).
- One-line hook in `analytic.py`, four lines in `models/catalogue.py`, seven
  lines in `explain.py`.
- The web front end (`web/`) was not examined or changed. Through the
  service the model runs on generated and uploaded networks (tested); the
  source's examples need a directed network with link weights and a start
  with one amount per node, which the service accepts as an uploaded edge
  list and `initial` values.
## 23.A rumours package

PM-007 (Daley–Kendall rumor), PM-009 (SIHR rumor, forgetting–remembering) and
PM-100 (two-factor worm model). PM-100 is implemented; PM-007 and PM-009 are
blocked because their sources could not be read. For the two blocked models
no code, no spec, no explanation text and no verification test was written;
the package adds only their reasons (`models/catalogue_rumours.py`) and a
test that the service reports them as blocked. No request was refused by the
session's permission system; every refusal below came from the site asked.
All requests were plain and were made on 14 December 2026.

### 23.A.1 PM-007 Daley–Kendall rumor: source not obtained; blocked

The registry cites Daley, Kendall, "Epidemics and rumours", Nature 204, 1118
(1964), doi 10.1038/2041118a0, a one-page letter. `source_access.json` lists
it as closed.

Tried:

- The DOI (nature.com): the article page, which shows the abstract and the
  three references behind "This is a preview of subscription content". The
  PDF address (nature.com/articles/2041118a0.pdf) returned the same page, not
  a PDF.
- OpenAlex and Semantic Scholar: closed, no repository copy. Europe PMC
  (PMID 14243408) has no full text and lists only the publisher's PDF
  address above as "free", which it is not.
- arXiv: no version (the letter is from 1964).
- One web search for a copy kept by an author or an institution: the only
  repository entry found, at the Harvard T.H. Chan School of Public Health,
  holds the abstract and a link to the DOI.

Not used: the abstract itself says the work is "to be published in detail
elsewhere"; that paper (Daley and Kendall, "Stochastic rumours", J. Inst.
Math. Appl. 1, 42–55, 1965) and the later books and reviews that state the
model are different texts, so substitutes. None was opened. Nothing was
built.

Not examined, because the letter was not read: whether the registry's
"spreading rate, stifling rate" are parameters of the letter's model (the
model usually given under this name has a single contact rate), and whether
the letter defines the model on a network at all (the registry claims a
static graph with medium confidence).

### 23.A.2 PM-009 SIHR rumor: source not obtained; blocked

The registry cites doi 10.1016/j.physa.2011.12.008: Zhao, Wang, Chen, Wang,
Cheng, Cui, "SIHR rumor spreading model in social networks", Physica A 391,
2444–2453 (2012). `source_access.json` lists it as closed.

Tried:

- The DOI: an Elsevier linking page without the text. The article page
  (sciencedirect.com/science/article/pii/S0378437111009058): HTTP 403.
- OpenAlex and Semantic Scholar: closed, no repository copy.
- arXiv (title search): no version.
- Two web searches: bibliographic records only (RePEc, EconBiz) and other
  papers.

Not used: later papers that restate or extend the SIHR model (several are
open) are different texts, so substitutes. None was opened. Nothing was
built.

Not examined, because the paper was not read: the registry's mechanism
("spreaders can hibernate and later resume spreading") against the paper's
rules. The abstract, as indexed, also mentions "a direct link from ignorants
to stiflers", which the registry row does not.

### 23.A.3 PM-100 Two-factor worm model: implemented; Fig. 7 is not the solution of the printed equations

- **Source.** Zou, Gong, Towsley, "Code Red worm propagation modeling and
  analysis", CCS 2002, pp. 138–147, doi 10.1145/586110.586130. The ACM copy
  is closed; the ten pages of the conference paper were read in full as the
  copy on the first author's page (cs.ucf.edu/~czou/research/codered.pdf),
  which carries the CCS'02 copyright notice.
- **What is implemented.** Eq. (17), the differential equations of Section 6,
  as a new system `two-factor-worm` of the existing `ode` rule of engine E4
  (`engines/e4_worm.py`). No new rule kind and no engine change. Defaults are
  the values the source gives for its Fig. 7 (N = 1,000,000, I0 = 1, η = 3,
  γ = 0.05, µ = 0.06/N, β0 = 0.8/N). The library's parameters
  `infection_rate` and `immunisation_rate` are β0·N and µ·N.
- **Not implemented.** The discrete-time simulation of Section 5 (Eqs.
  10–13): a different, stochastic procedure. The source does not say in what
  order infection attempts and immunisation happen, which hosts are
  immunised, or how the delay D(t) of a worm copy that is already waiting
  changes; it was not attempted.
- **Registry against source.** No disagreement: the registry row (aggregate
  curve, deterministic, continuous time, no substrate claimed) matches the
  paper. The paper states that the model has no topology.
- **Fig. 7 does not reproduce with the printed equations.** With Eq. (17) as
  printed and the values above, at t = 80: J = 7.63×10^5, Q = 2.36×10^5,
  I = 0.51×10^5, peak of I 3.95×10^5 at t = 27.55. Read from the figure
  (page rendered at 300 dpi, curves located by colour; about ±0.03×10^5):
  J = 8.18×10^5, Q = 1.79×10^5 at the right edge, peak of I 4.0×10^5.
  The differences in J and Q are 0.55×10^5 and 0.57×10^5, far beyond the
  reading precision.
- **What the figure is.** The same equations with dQ/dt = µ S(t) I(t) in
  place of the printed dQ/dt = µ S(t) J(t) (Eq. 15, repeated in Eq. 17) give
  J = 8.18×10^5 and Q = 1.79×10^5 at t = 80 and a peak of 3.99×10^5, and
  eleven further points read along the three curves agree within 0.06×10^5
  once the figure's time axis is taken to be shifted by one unit (next
  item). Two other readings were tried and do not match: β depending on J
  instead of I (J(80) = 5.99×10^5), and forward-Euler integration of the
  printed equations with steps 1 and 0.5 (J(80) = 7.66×10^5 and 7.65×10^5).
  So either Eq. (15) is misprinted (J for I) or the figure was computed
  with a different equation from the one printed; the paper cannot settle
  which. The printed equation is the default (`immunisation_driver =
  "infected"`); the other is offered as `"infectious"` and is labelled in
  the spec, the explanation and the hints as the implementers' reading of
  the figure, not as the source's text. Both are verified against closed
  forms and an independent integration; the figure's values are asserted
  only for `"infectious"`.
- **Time axis of Fig. 7, and "maximum value at t = 29".** The figure's
  dotted curve (the simple epidemic model, Eq. 1) passes N/2 at about
  t = 18.3; the solution of Eq. (1) with β0·N = 0.8 and J(0) = 1 passes N/2
  at ln(10^6 − 1)/0.8 = 17.27. The solid J curve is displaced by the same
  amount (levels 3, 5 and 7×10^5 at 20.3, 25.1 and 36.1 in the figure, at
  19.3, 24.1 and 35.1 in the `"infectious"` solution), and the curves start
  at t = 1 on the axis. The axis therefore seems to count from 1 (a plot
  against the sample index). The text's "I(t) reaches its maximum value at
  t = 29" agrees with that: the maximum is at t = 27.9 (`"infectious"`) or
  27.5 (printed equation), 28.9 or 28.5 on the shifted axis. The peak time
  is not asserted in any test.
- **Not checked.** "Only roughly 60% of all susceptible IIS servers online
  have been infected around [19:00 UTC]" and Fig. 9: the source does not
  give the mapping between t and the hours of 19 July. Fig. 5 (the
  simulation of Section 5) was not reproduced.
- **Tests.** `tests/verification/test_batch20_worm.py` (10 cases),
  `tests/unit/test_api_batch20_rumours.py` (7 cases).
- **Web interface.** No change is needed to run the model; the choice
  parameter and the seven series use existing controls.
## 23.C aggregates package

PM-244 (diffusion-limited aggregation), PM-285 (diffusion-limited
annihilation) and PM-259 (Yule–Simon process). PM-259 is implemented; PM-244
and PM-285 are blocked because their sources could not be read.

### 23.C.1 PM-244 Diffusion-limited aggregation: blocked, source not accessible

- **Source.** Witten and Sander, "Diffusion-limited aggregation, a kinetic
  critical phenomenon", Phys. Rev. Lett. 47, 1400–1403 (1981),
  doi 10.1103/PhysRevLett.47.1400. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to link.aps.org,
  which answered HTTP 403; harvest.aps.org (the publisher's full-text
  address a search listed) answered HTTP 401. OpenAlex, Unpaywall and
  Semantic Scholar list the paper as closed; CORE and OSTI have no record.
  A web search named one copy on a page of a research institute
  (ifisc.uib-csic.es, `~tomas/MFCS/EdenDLA/PhysRevLett.47.1400.pdf`; the
  site's robots.txt does not disallow it): the address answered HTTP 404, as
  did its parent directories. Four web searches found no other copy on an
  author's or institution's page. The paper predates arXiv.
- **Not fetched.** The record at cds.cern.ch answered with an
  automated-access check ("Making sure you're not a bot"); it was left alone.
- **Not used.** Sander's article "Diffusion-limited aggregation: a kinetic
  critical phenomenon?" (Contemporary Physics 41, 2000), the authors' 1993
  "Citation Classic" note and encyclopaedia pages are open, but they are
  different texts. No substitute is approved, so nothing was implemented.
- **Registry row, for when the source is read.** The row gives one key
  parameter, a "sticking probability"; whether the 1981 letter has such a
  parameter could not be checked.

### 23.C.2 PM-285 Diffusion-limited annihilation: blocked, source not accessible

- **Source.** Toussaint and Wilczek, "Particle–antiparticle annihilation in
  diffusive motion", J. Chem. Phys. 78, 2642–2647 (1983),
  doi 10.1063/1.445022. `source_access.json` lists no open copy.
- **What was tried (plain requests only).** The DOI resolves to
  pubs.aip.org, which answered HTTP 403. OpenAlex, Unpaywall and Semantic
  Scholar list the paper as closed; OSTI has no record. The authors'
  preprint exists (NSF-ITP-82-117, October 1982, 19 pages; INSPIRE record
  180835), but the record holds no file. The scanned-preprint library at KEK
  (lib-extopc.kek.jp) rejected a plain request ("Request Rejected"). The
  second author's publication page (frankwilczek.mit.edu), which lists the
  paper, could not be reached from this environment (the connection failed
  three times with HTTP 502 from the outbound proxy). Four web searches
  found no copy on an author's or institution's page.
- **Not used.** Later papers on arXiv that restate the model and its decay
  law (for example cond-mat/9412063, math-ph/0003022, arXiv 1309.4387) are
  different texts. No substitute is approved, so nothing was implemented.
- **Worth a second attempt.** If frankwilczek.mit.edu holds a file of the
  paper, it would be the author's own copy and acceptable; it could not be
  checked here.

### 23.C.3 PM-259 Yule–Simon process: implemented; registry and source notes

- **Source read.** Simon, "On a class of skew distribution functions",
  Biometrika 42(3/4), 425–440 (1955): the published article, in full, as the
  scan of the journal pages (JSTOR copy) kept on a course page of Stanford
  University (snap.stanford.edu/class/cs224w-readings/). The publisher's
  page (academic.oup.com) answered HTTP 403. The text layer of the scan
  garbles some formulae; the pages with Eqs. 2.3–2.12 and with Table 1 were
  read as images.
- **Engine.** The registry files the row under E6 (branching in
  generations) with a static network. The source has no network and the
  process is not a branching process in generations (already noted in §4.3).
  It is implemented under E6 as a rule of its own
  (`proportional-growth`), without a network.
- **Which assumption is run.** The source derives its results from
  assumption I (the probability that the next word is one of those that
  have occurred i times is proportional to i f(i, k)), which does not say
  which word of a class recurs. It also states the stronger assumption I′
  (each word recurs with probability proportional to its own count) and
  identifies it with Yule's process (Sec. IV E). The engine runs I′ with II
  (a new word with constant probability α); I alone is not a complete rule.
- **Starting state.** The source analyses a steady state and names no
  starting state. A run starts from the first unit, which is necessarily
  new: k = 1, f(1, 1) = 1. The limits do not depend on it.
- **Not implemented.** α varying with k (cases I and II of Sec. II), the
  process of Sec. III with removal of classes (assumption III), its
  generalisation Eq. 3.7, and the association-and-imitation mixture of
  Sec. IV A (Eq. 4.2).
- **Default.** The source names no single α. The default 0.1 is a row of its
  Table 1, the one nearest its two word-count estimates (0.115 and 0.136,
  Table 2); marked "chosen".
- **Table 1, two last-digit discrepancies.** Eqs. 2.11, 2.12 and 2.21
  reproduce the printed ρ and 19 of the 21 printed shares to the printed
  three decimals. f*(1)/n_k at α = 0.1 is printed 0.527; 1/(2 − 0.1) =
  0.52632. f*(2)/n_k at α = 0.3 is printed 0.171; the formulae give 0.17157.
  Both differ by less than one unit of the last digit. The test asserts the
  formulae and names the two entries.
- **Tables 2 and 3, estimates for sizes 2 and 3 not reproduced.** The text
  says the "estimate" columns come from Eqs. 2.11 and 2.21 with α = n_k/k.
  With the printed α the estimates for size 1 are reproduced where n_k is
  printed (Table 3: 4053.5 against 4,050; 823.0 against 824; 453.5 against
  453), but those for sizes 2 and 3 are not; the printed values are lower
  than the formulae give:

  | Count | α | printed f(2), f(3) | Eq. 2.11 from the printed f(1) |
  | --- | --- | --- | --- |
  | Ulysses | 0.115 | 4,870; 2,220 | 5,064; 2,452 |
  | Eldridge | 0.136 | 977; 400 | 1,020; 491 |
  | Chem. Abstracts | 0.30 | 1,160; 522 | 1,181; 533 |
  | Physicists | 0.39 | 217; 94 | 226; 98 |
  | Econometrica | 0.41 | 119; 51 | 123; 52 |

  The printed ratios f(2)/f(1) (0.307, 0.303, 0.286, 0.263, 0.263) do not
  match (1 − α)/(1 + 2(1 − α)) (0.320, 0.317, 0.292, 0.275, 0.271) for the
  printed α, and no single ρ fits both printed ratios of a row. How the
  columns were computed is not stated beyond the two equation numbers.
  These are fits to data, not results of the process; no test asserts them.
  (The Chicago column of Table 3 uses a different estimate, Eqs. 2.31–2.32,
  and was not examined.)
- **Service and web interface.** The model runs through the service without
  a network. The web interface needs no change to run it, but it draws only
  the time series; the distribution of class sizes, which is the result the
  model is about, is returned with a single run (`node`, `class_size`) and
  is not drawn.
## 23.E ecology2 package

Three rows: PM-160 Levins patch occupancy and PM-309 Macroparasite burden
model are implemented; PM-251 MacArthur consumer-resource is blocked because
its source could not be read. `source_access.json` lists all three sources as
closed without an open copy. All requests were plain ones, made on
14 December 2026; nothing was done to get past a refusal.

### 23.E.1 PM-160 Levins patch occupancy: implemented from a scan on a college course page

- **Source.** Levins, "Some demographic and genetic consequences of
  environmental heterogeneity for biological control", Bulletin of the
  Entomological Society of America 15, 237–240 (1969),
  doi 10.1093/besa/15.3.237. The publisher (academic.oup.com) answered
  HTTP 403. A scan of the four journal pages is on a course page of Lake
  Forest College (campus.lakeforest.edu, found by a web search); it carries
  the publisher's download stamp of January 2016. It is the published
  article, not a preprint; a copy that is not the publisher's page, to be
  accepted or rejected as in D-045. Its text layer is OCR and garbles the
  formulas, so the pages were read as images, all four.
- **What is implemented.** Eq. 1, dN/dt = mN(1 − N/T) − EN, with constant m
  and E, without a network (the source has none; the registry lists no
  substrate).
- **Registry and source.** The registry names the parameters "colonization
  rate c, extinction rate e" and normalises to a fraction of patches; the
  source writes m (migration rate), E and a number N of local populations
  among T sites. The source's form is used. The registry lists the domain
  "Disease" and the causal measure "Effective information"; the source is
  about the control of crop pests and has neither.
- **Defaults.** m = 0.1 per day is the source's worked example after Eq. 4
  ("reinvaded on the average in 10 days, so that m is 0.1"). The source
  prints no value of E, T or N(0); E = 0.05, T = 100 and N(0) = 1 are
  chosen here and marked so.
- **Not implemented.** (a) Eq. 3, the peak N = T(m − Ē − σ_E²)/m of the
  distribution of N when E varies in time. The source obtains it from a
  diffusion approximation (its Eqs. 22–23) and gives only the mean and
  variance of E, not its distribution or correlation time; a simulation would
  need both, and the result depends on how the noise is read (Eq. 23 with a
  variance of the change σ_E²N² gives Eq. 3 only when the noise is taken in
  the Itô sense). The registry row is deterministic. (b) Eqs. 4–5, the decay
  of m with the distance between sites: a formula for the parameter, not a
  spatial model. (c) Eqs. 6–10, a single local population under predation.
- **A statement of the source that holds only in relative terms.** The
  caption of Fig. 1 says that the same change of E "has a greater effect"
  near the flat part of the migration curve than where N is large. By the
  source's own Eq. 2 the equilibrium is linear in E: the same step of E
  removes the same number of local populations, T·ΔE/m, everywhere. What
  grows towards E = m is the loss as a share of the populations that remain
  (ΔE/(m − E)). The verification test checks both.
- **Misprint.** Appendix I says "Dividing (1) by −x²"; the equation divided
  is Eq. 11 of the appendix (the same as Eq. 6), not Eq. 1.
- **Checks.** The run against the solution of the appendix (Eq. 16, with its
  integrals evaluated numerically in the test), the equilibrium of Eq. 2 from
  below and from above, extinction for E ≥ m (with the exponential rate
  E − m and the slower decline at E = m), and the statement about Fig. 1.
  The source prints no simulated curve to compare with.

### 23.E.2 PM-251 MacArthur consumer-resource: source not obtained; blocked

The registry cites doi 10.1016/0040-5809(70)90039-0: MacArthur, "Species
packing and competitive equilibrium for many species", Theoretical
Population Biology 1 (1), 1–11 (1970).

- The DOI resolves to the publisher's linking page (2.7 kB, no text); the
  address of the article's PDF on sciencedirect.com answered HTTP 403. The
  article is served to subscribers only.
- OpenAlex, Unpaywall and the Semantic Scholar API list the article as
  closed, without a repository copy. Four web searches found no copy on an
  author's or a university's page (the author died in 1972; there is no
  preprint).
- Not fetched: an upload on a document-sharing site (scribd.com), whose
  robots.txt disallows automated agents, several by name.
- Not used, because it is a different paper (a substitute, not approved):
  MacArthur, "Species packing, and what competition minimizes", PNAS (1969),
  which is open on PubMed Central. Later reviews and lecture notes on
  consumer-resource models (several on arXiv) are different texts as well.
- What the owner could decide: supply the article, or approve the 1969 PNAS
  note or a named review as a substitute.

### 23.E.3 PM-309 Macroparasite burden model: implemented; misprints and a figure mix-up in the source

- **Source.** Anderson and May, "Regulation and stability of host-parasite
  population interactions: I. Regulatory processes", Journal of Animal
  Ecology 47, 219–247 (1978), doi 10.2307/3933. JSTOR returned a 3 kB page
  without the text. The scan of the 29 journal pages was fetched from the
  journal publisher's own site (blackwellpublishing.com/pdf/47-1-pp-219-247.pdf,
  found by a web search; HTTP 200). Two other copies were not used: one on a
  university course page (zoology.ubc.ca) answered HTTP 403, and one on
  phthiraptera.myspecies.info was not fetched because that site's robots.txt
  disallows automated agents by name. The text layer of the scan is OCR and
  loses the Greek letters, so every formula was read from page images. The
  whole article was read except the reference list.
- **What is implemented.** The equations for the totals H and P of the Basic
  model and model A (Eqs. 7, 8, 9, 13), model B (Eqs. 18–19) and model C
  (Eqs. 7, 20), each with the three distributions of Appendix 1 (negative
  binomial, Poisson, positive binomial), as one system with two choice
  parameters. They are integrated in the variables ln H and P/H, which is
  only a change of variables; a test compares the runs with an integration of
  the printed equations in H and P.
- **Registry and source.** The registry describes a model that "tracks how
  many parasites each host carries", with state type "Count" on a static
  network. The source follows only the two totals, assumes the distribution
  of parasites among hosts and has no network. What the source defines is
  implemented; no network version and no host-by-host version was invented.
- **Defaults.** a = 3, b = 1, μ = 0.1, H0 = 10, α = 0.5, λ = 6, k = 2 are
  the caption of Fig. 4. The source prints no starting values; H(0) = 100
  and P(0) = 200 are chosen here, about where the curves of Fig. 4 begin
  (read by eye). With them the run of the default parameters has its
  parasite peak at 639 at time 0.9 and its host peak at 135 at time 0.6, and
  the Basic model (Fig. 2) cycles with parasite peaks of about 706, host
  peaks of about 122 and a period of 4.5; the printed curves show about 635
  and 130, and about 700, 120 and 4.4. These are comparisons by eye with a
  start read by eye, so they are reported here and not asserted in a test.
  The equilibrium of Fig. 4, which does not depend on the start, is asserted
  (H* = 32.86, P* = 131.4 against about 30 and 125 read off the figure).
- **Misprint 1: Eqs. 15 and 16.** The main text prints
  H* = H0{μ + a + α + (a − b)(k + 1)/k}/[λ − {…}] and the condition
  λ > μ + a + α + (a − b)(k + 1)/k. Setting Eqs. 7 and 13 to zero gives
  μ + b + α + (a − b)(k + 1)/k, with the host death rate b in place of the
  birth rate a; so do the source's own Eqs. 3.5, 3.8 and 3.9. With the
  printed form the parameters of Fig. 4 give 6.6 > λ = 6, no equilibrium,
  while Fig. 4 shows one; the derived form gives 4.6. The printed form also
  does not reduce to Eq. 12 for k → ∞, and the boundary of Fig. 5(c)
  (below k = 1, read by eye) agrees with the derived form (k = 0.83; the
  printed form would give k = 5). The derived form is implemented;
  `macroparasite_threshold_as_printed` keeps the printed one for the test
  that shows the difference.
- **Misprint 2: Eq. 14** prints H*/P* = (a − b)/α; Eqs. 10, 17 and 3.7 show
  that P*/H* is meant.
- **Misprint 3: Appendix 3** prints dV/dt = (c2 − c4)(c1 − c2P/H)²/c2 for
  the potential V it defines. Differentiating V gives this expression for
  (dV/dt)/V. The sign, which is all the source uses, is the same. The
  appendix to model A also refers to "the global result established in
  Appendix 3" where Appendix 2 is meant.
- **Figures 7 and 9 appear interchanged in the printed article.** The
  artwork above the caption of Fig. 7 (model B) shows regions in the plane
  of μ and α; the artwork above the caption of Fig. 9 (model C, "boundaries
  shown in terms of μ and α") shows H* against α. The caption of Fig. 7
  gives μ = 0.1 and that of Fig. 9 gives no μ, which fits the other
  figure's artwork in each case. The formulas agree with the artwork when
  the two are exchanged: for model C with a Poisson distribution Eq. 21
  gives the region μ < α(3 − α)/(α + 2), a dome from α = 0 to 3 with its top
  0.675 at α = 1.2, as panel (c) printed as Fig. 7 shows, and for k′ = 6 the
  line μ = α/5 of Eq. 3.21, as in its panel (a); for model B Eqs. 3.24–3.27
  put the end of the regulated range at α = 0.94 (Poisson), 0.65 (k = 8),
  0.09 (k = 2) and 1.41 (k′ = 6), as panels (c), (d), (e) and (a) printed as
  Fig. 9 show. This was read by eye from the scan and is not asserted in a
  test. Nothing in the implementation depends on it.
- **A statement of the source that holds only in part.** The source says
  that when the parasite cannot regulate the host, the host grows
  exponentially and "the mean number of parasites per host will tend to
  zero", for the Basic model and, "as discussed previously", for model A.
  The equations give this for λ < a + μ + α (the threshold of the Basic
  model). For a + μ + α < λ < the threshold of models A, B or C the hosts
  still grow without bound, more slowly than at a − b, and the mean burden
  tends to a constant above zero ((λ − c3 − c1)/(c4 − c2) for models A and
  C; own algebra from Eqs. 3.1–3.2 with H/(H0 + H) → 1). The verification
  test checks both cases and the hint of the service says which applies.
- **Formulas of the source confirmed without change.** Appendix 1 (the
  moments, against sums over the three distributions), the potential of
  Appendix 2 (constant along runs of the Basic model to 1 part in 10^7),
  Eqs. 3.7–3.8, 3.14–3.15, 3.24–3.26 and 3.28–3.29 (against the zeros and a
  numerical matrix of derivatives of the printed equations), Eqs. 3.19–3.21
  and 3.30 (against runs started beside the equilibrium).
- **Choices made here.** A run ends with the reason `size-limit` when the
  hosts reach 10^12 (unregulated hosts grow exponentially; the source's
  equations hold no other limit) or the mean burden reaches 10^9 (with
  under-dispersed parasites the equations let it become infinite in a
  finite time). For the positive binomial distribution k′ ≥ 1 is required;
  the equations do not keep the mean burden below k′, as in the source.
- **Not implemented.** Density-dependent parasite fecundity (mentioned at
  the end of the section on model C without equations) and models D to F of
  the companion paper (May and Anderson 1978), which is a different paper.
- **Front end.** No change is needed; the two choice parameters use the
  existing kind of input.
## 23.F supply package

Three registry rows: PM-141 and PM-207 implemented from the printed papers,
each under a name that says what the paper defines; PM-025 blocked.

### 23.F.1 PM-141 Bullwhip (beer game): implemented as the source's one-retailer model; no chain, no beer game; an error in the source

- **Source read.** Lee, Padmanabhan and Whang, "Information Distortion in
  a Supply Chain: The Bullwhip Effect", Management Science 43(4), 546-558
  (1997), doi 10.1287/mnsc.43.4.546. The publisher's page answers HTTP 403;
  OpenAlex lists no open copy. Read: the printed article as a scan with a
  JSTOR cover page (14 pages with the cover), hosted on a course page of
  Bilkent University (`courses.ie.bilkent.edu.tr/ie102/wp-content/uploads/
  sites/12/2019/02/Lee-Padmanabhan-Whang-1997-MS.pdf`; the site's
  robots.txt allows it). It is neither the publisher's copy nor an
  author's; it is the printed text. All of it was read from the text
  layer; pp. 549-550 (Sec. 3.1) also as page images, because the text
  layer garbles the equations. For the owner to accept or reject, as in
  D-045.
- **Registry against source.** The registry names the row "Bullwhip (beer
  game)", claims a static network and lists "lead times, ordering policy,
  demand process". The source is an analysis, not a simulation: four
  separate models of one retailer (or N retailers) and one supplier, one
  per cause of the effect (demand signal processing, rationing game, order
  batching, price variations). It has no network and no chain of stages.
  The beer game is Sterman's experiment (1989), which the source discusses
  in Secs. 2 and 3.1 and does not define. Of a chain it says only that the
  effect "will propagate in an amplified form upwards the supply chain if
  each member in the supply chain processes order signals coming from
  below", without an ordering rule for an upstream member, whose incoming
  orders no longer follow the demand process the rule of Eq. 3.3 is
  derived for. The source is clear about what it defines, so it wins:
  the model of Sec. 3.1 is implemented, under the name "Bullwhip:
  order-up-to retailer with correlated demand", with no network. No chain
  and no beer game were invented. If the owner wants the beer game or a
  multi-stage chain, the row needs another source (for the beer game,
  Sterman 1989, which this paper cites).
- **What is implemented.** Demand D_t = d + ρ D_(t-1) + u_t with normal
  u_t; the order of Eq. 3.3, z_t = D_(t-1) + a (D_(t-1) − D_(t-2)) with
  a = ρ(1 − ρ^(ν+1))/(1 − ρ); the engine reports the measured variances of
  demand and orders next to Eq. 3.5. The other three causes (Secs. 3.2 to
  3.4) are different models (a one-period game, a counting argument, a
  dynamic program whose solution is only characterised) and are not
  implemented.
- **Left out, with the reason.** The stock itself and the constant part of
  the order-up-to level (Eq. 3.2: the safety stock K*σ√(...), with K* from
  the costs h, π, c and the discount factor β). It cancels in the orders,
  the source gives no values for the four costs, and its formula for the
  variance is wrong (next item).
- **Error in the source (Sec. 3.1, above Eq. 3.2).** The variance of the
  total demand of the next ν + 1 periods is printed as Σ = Σ_(k=1..ν+1)
  Σ_(i=1..k) ρ^(2(k−i)) σ². That is the sum of the variances of the single
  demands; the demands of different periods share noise terms and their
  covariances are missing. The variance is σ² Σ_(i=1..ν+1)
  ((1 − ρ^(ν+2−i))/(1 − ρ))². For ρ = 0.5, σ = 10, ν = 3: printed 489.06,
  correct 982.81; the forecast errors of a run of 100 000 periods have the
  second (test `test_printed_variance_of_lead_time_demand_omits_covariances`).
  The two agree for ν = 0 and for ρ = 0. Eq. 3.3 and Eq. 3.5, and with
  them everything implemented, do not depend on Σ. Both values are in
  `unde.analytic.lead_time_demand_variance`.
- **Misprint.** After Eq. 3.5: "when 0 < ρ < 1 and ν = 0, we have Var(z_1)
  = Var(D_0) + 2ρ"; Eq. 3.5 gives Var(D_0) + 2ρσ².
- **Checked.** Eq. 3.5 follows from Eq. 3.4 with the three moments printed
  below it (worked through). Measured order variances agree with Eq. 3.5
  within five standard errors for (ρ, ν) = (0.5, 3), (0.3, 0), (0.8, 5),
  (0.9, 1) and (−0.4, 2); the standard errors are below 2 % of the value.
- **Chosen here because the source is silent.** All numerical defaults
  (the source works in symbols): d = 100, ρ = 0.5, σ = 10, ν = 3 (the
  lead time the source names for the beer game), 1000 periods. The start:
  the two demands before the first period are drawn from the long-run
  distribution, so that the variances of Eq. 3.5 hold from the first
  period. The normal demand is not cut off at zero and orders may be
  negative, as in the source ("excess inventory can be returned without
  cost"); both are counted in the output.
- **Outside the source.** For ρ < 0 the rule gives orders that vary less
  than the demand; the source's theorem is for 0 < ρ < 1. The engine
  accepts −1 < ρ < 1, the range of the source's demand process.

### 23.F.2 PM-207 NK fitness landscape: the cited paper has no NK landscape; its uncorrelated landscape is implemented; two estimates do not hold as printed

- **Source read.** Kauffman and Levin, "Towards a general theory of
  adaptive walks on rugged landscapes", Journal of Theoretical Biology
  128, 11-45 (1987), doi 10.1016/s0022-5193(87)80029-2. Closed at the
  publisher; OpenAlex lists no open copy. Read: the printed article as a
  scan (35 pages) kept among the papers of the public code repository of
  the book "Think Complexity", 2nd edition
  (`raw.githubusercontent.com/AllenDowney/ThinkComplexity2/master/papers/
  kauffman87towards.pdf`, fetched with a plain request; the host has no
  robots.txt). A copy of the same file on cocalc.com redirected to a page
  its robots.txt disallows and was not fetched. Neither the publisher's
  copy nor an author's; it is the printed text. Read from the text layer:
  abstract, introduction, framework, examples and questions (pp. 11-19),
  "Adaptation on an uncorrelated landscape" and "Branching probabilities"
  (pp. 19-24), "Some implications" (pp. 24-27), the long-jump theory
  (pp. 27-29), most of the section on correlated landscapes (pp. 34-38),
  "Two limitations on adaptation" (pp. 38-43); pp. 21-23 and Table 1 also
  as page images. Skimmed: the numerical tests (pp. 29-34) and the
  conclusions. For the owner to accept or reject, as in D-045.
- **Registry against source.** The registry names the row "NK fitness
  landscape", mechanism "adaptive walks on a landscape whose ruggedness is
  set by K interacting traits", parameters "N traits, K interactions".
  The cited paper contains no such landscape. Its "N" and "K" are the
  number of genes and of inputs per gene of random Boolean networks ("NK
  Boolean models"), which serve as one of two numerical examples of
  adaptation on correlated landscapes. The landscape with ruggedness tuned
  by K was published later (Kauffman and Weinberger 1989; Kauffman's 1993
  book); those texts were not read and are not approved. What the cited
  paper states in full is its baseline case, the uncorrelated landscape
  (which in the later family is the extreme K = N − 1, a statement from
  outside the source). The source is clear about what it defines, so it
  wins: the uncorrelated landscape is implemented, under the name
  "Adaptive walk on an uncorrelated fitness landscape", with the
  parameters N (positions) and B (letters) of the source and no K. If the
  owner wants the NK landscape itself, the row needs the 1989 paper as
  its source.
- **What is implemented.** B^N sequences, neighbours at one change,
  fitness independent and uniform (the source's stated assumption); the
  walk through fitter neighbours with the source's two moves (one of the
  fitter neighbours with equal probability; the fittest) from the least
  fit sequence or from a random one. No network: the registry claims no
  substrate.
- **Reproduced.** Eqs. 1, 2 and 4 (number of local optima: agreement
  within five standard errors, each below 1 % of the value, for (N, B) =
  (10, 2), (6, 4), (4, 8)); Eq. 5b (chance of being a local optimum by rank, in
  four bands of rank, N = 6); that walks are short and lengthen with the
  logarithm of the number of neighbours D; that greedy walks are shorter
  and average less than 2 steps (measured 1.59 to 1.67).
- **Does not hold as printed, recorded and not asserted.** (1) The source
  calls R = log2(D − 1) "the upper bound on average walk length" from the
  least fit sequence. Measured means (1500 to 4000 runs, standard error
  0.02 to 0.04): D = 3: 2.09 against 1.00; D = 4: 2.44 against 1.58;
  D = 8: 3.16 against 2.81; D = 12: 3.53 against 3.46; D = 16: 3.83
  against 3.91; D = 18 (B = 4): 3.95 against 4.09; D = 28 (B = 8): 4.39
  against 4.75. It is not an upper bound for D up to 12, and the mean
  grows by about 0.7 of a step per doubling of D where log2 gives 1. The
  source derives the value by placing the walk at its average rank after
  every step and says that this ignores the spread. The small cases are
  confirmed by an exact calculation over all orderings (N = 2: 5/3 by
  hand; N = 3 and (N, B) = (2, 3) by enumeration), which the engine
  matches. The test asserts only that the mean is within one step of
  log2(D − 1) for D = 12, 18 and 28. (2) The source estimates that a
  greedy walk from the least fit sequence ends after one step with
  probability ((D − 1)/D)^(D−1), "which tends to 1/e", 0.37. Measured
  0.52 for D = 12 (two letters). The estimate again puts the fittest
  neighbour at its average rank; integrating over its rank gives
  D/(2D − 1), which tends to 1/2 (worked out here, not in the source; the
  finite-size form is in the test, and the runs match it). With more than
  two letters the measured share is higher still (0.53 for B = 4, D = 18;
  0.58 for B = 8, D = 28), because some neighbours of the fittest
  neighbour are neighbours of the start too. The 0.37 is not asserted;
  the explanation text gives both values.
- **Not implemented.** Long-jump adaptation (Eqs. 8a, 8b), the Boolean
  network and travelling salesman experiments (Figs. 2 to 8, Table 1),
  the "random Boolean hypercube" with binomial fitness values, and the
  population-genetic limits of the last section. Table 1 prints 0.448
  for N = 50 at generation 50, between 0.724 at generation 20 and 0.766
  at generation 100, although the best network is kept from one
  generation to the next; probably a misprint (seen on the page image);
  nothing here depends on it.
- **Chosen here.** N = 10 (the source treats general N; its drawing has
  N = 4). From the source: B = 2 (its concrete example), the random move
  (its stated assumption) and the start at the least fit sequence (the
  start of its estimates). The landscape is held in memory, so B^N is
  limited to 2^20; a run then takes about 0.4 s, most of it counting the
  local optima of the whole landscape for the output.

### 23.F.3 PM-025 Generalized Bass: source not obtained; blocked

- **Source.** Bass, Krishnan and Jain, "Why the Bass Model Fits without
  Decision Variables", Marketing Science 13(3), 203-223 (1994), doi
  10.1287/mksc.13.3.203.
- **What was tried.** The publisher's page answers HTTP 403. OpenAlex,
  Unpaywall and Semantic Scholar list the paper as closed with no
  repository copy; CORE has the record without a file. The first author's
  own site (bassbasement.org), which used to host his papers, answers
  "Error 403 - This web app is stopped" over plain HTTP and has a
  certificate that does not match over HTTPS (not overridden).
  ResearchGate lists a copy; its page refused the plain request (HTTP 403)
  and was not tried another way. Four web searches (title; title with
  "jstor"; title with the journal's issue; title with phrases expected in
  the text) found no copy on an author's, course or repository page. Archive snapshots were
  not tried (see 21.F.1).
- **Not used.** The open texts that state the generalized Bass model are
  other papers: a chapter of a Padova thesis, a 2020 CEIBS working paper
  by one of the authors that reviews diffusion models, and Fruchter and
  Van den Bulte (2011) on the model's advertising policies. None is the
  cited paper; no substitute approved.
- **To unblock.** Supply the article. Note for whoever implements it: the
  registry's row (continuous time, deterministic, no substrate, parameters
  p, q, m and covariate coefficients) describes an aggregate curve with no
  network; the plain Bass model is in the catalogue as PM-024.

### 23.F.4 Shared code touched by the package

- `spec.py`: two rule classes appended (`OrderUpToRule`, `AdaptiveWalkRule`)
  and added to the union of rules.
- New modules: `engines/e4_supply.py`, `engines/e12_landscape.py`,
  `models/catalogue_supply.py`, `explain_supply.py`, `analytic_supply.py`.
- Hooks: five lines in `engines/__init__.py`, one in `analytic.py`, four in
  `models/catalogue.py`, seven in `explain.py`.
- The web interface needs no change to run the two models. It draws the
  time series (demand and orders; fitness, relative rank and fitter
  neighbours). The two choice parameters of PM-207 (`move`, `start`) use
  the existing kind of parameter for choices.
- One existing test changed, by one word:
  `tests/unit/test_e12_unit.py::test_every_agent_rule_has_rule_functions`
  assumes that every E12 model uses the `agent` rule except the kinds it
  lists as having engines of their own; `adaptive-walk` was added to that
  list.
## 23.D points2 package

### 23.D.1 PM-098 ETAS: the cited paper has no spatial part

- The registry describes the model as "Marked spatiotemporal Hawkes with
  magnitude-dependent productivity and power-law decay" with the key
  parameters "μ, K, α, c, p, spatial kernel". The cited source (Ogata,
  J. Amer. Statist. Assoc. 83, 9-27, 1988) models occurrence times and
  magnitudes only: its conditional intensity, Eq. 17, is a function of
  time, and the last section names the modelling of space as a task for
  the future. The paper wins: PM-098 is implemented without places.
- The registry writes α for the effect of magnitude. The source writes β
  (Eq. 16) and uses the same letter for the magnitude-frequency law of
  Eq. 2 (β = b ln 10 there). The implementation calls the first `beta` and
  the slope of the second `b`.
- The source's name for the model is "epidemic-type model"; the name ETAS
  is later. The catalogue shows "ETAS (epidemic-type aftershock model)".
- Source read: the published article, as a scan (a JSTOR copy, page images
  without a text layer) kept on a server of the author's institute
  (bemlar.ism.ac.jp), which has no robots.txt. The publisher's page
  answered a plain request with status 403. All pages were read as images.
- The best model of the source has p = 1.0 (Table 3). The integral of
  K / (t + c)^p over all time is then infinite: the expected number of
  direct aftershocks of a shock grows as the logarithm of the time since
  it, and the process has no stationary state. A shock of the reference
  magnitude at the start of the span of the data (35,064 days) has 0.249
  direct aftershocks on average by its end. This is a property of the
  printed estimates and is stated in the explanation text.

### 23.D.2 PM-098: number of shocks with the printed estimates, and the magnitudes

- The source does not print the slope b of the magnitude-frequency law for
  its data, and its simulations (Fig. 16) reuse the magnitudes of the
  catalogue (Table 1) in their order. The implementation draws magnitudes
  from the exponential law of Eqs. 2-3 with b = 1 (marked as chosen): the
  source says b is "near unity", and its counts of Sec. 4 (47, 19 and 6 of
  the 483 shocks with M ≥ 7.0, 7.4 and 7.7) agree with b = 1 within the
  scatter of such counts.
- Comparison with the data, not asserted in any test: the catalogue has
  483 shocks in 35,064 days. 2000 runs with the defaults over that span
  gave a mean of 783 shocks (standard error 17; the renewal equation gives
  804), a median of 627, quartiles 526 and 801, and 15% of the runs had
  483 or fewer. The mean is carried by rare runs with a very large shock:
  the exponential law has no upper bound and the median of the largest
  magnitude of a run was 8.9, against 8.2 in the catalogue. The 7% of the
  runs whose largest magnitude was at most 8.2 had 461 shocks on average
  (median 460). So the printed estimates with catalogue-like magnitudes
  give about the observed number, and the unbounded law gives more.
- With β = 1.61 and b ln 10 = 2.30 the productivity exp(β (M − M_r)) has a
  finite mean (3.34) and an infinite variance.
- Not attempted: the log-likelihoods and AIC values of Table 2 and the
  re-estimation of Table 3. They need the catalogue of Table 1 (483 rows,
  available only as page images), which is data and was not transcribed.
- The simulation method the source refers to (Ogata 1981, thinning with
  the conditional intensity) is a different paper and was not read; the
  engine's thinning is written from the principle and is tested against
  the time-change property of the source's own Sec. 3.3.

### 23.D.3 PM-293 Log-Gaussian Cox process: version read, what is left out

- Source read: the authors' manuscript of the same paper (PostScript dated
  21 September 1997, 50 pages) from the third author's university page.
  The publisher's page answered a plain request with status 403. The
  link on the author's page names a `.ps.gz` file that does not exist;
  the file without `.gz` does. Differences from the journal text are
  unknown.
- The registry gives the substrate as a static network (confidence Low)
  and the time as continuous. The source has neither a network nor time:
  it is a pattern of points in the plane. It is implemented on the unit
  square without a network; a run sweeps the square column by column only
  so that it can be watched.
- Of the seven correlation functions of Table 1, five can be chosen.
  (a) Cardinal sine, sin(a/β)/(a/β): with the method of Sec. 6.1 the
  covariance matrix on the extended grid has negative eigenvalues of about
  −0.07 to −0.14 of the largest one at extensions of 128 to 1024 points
  per side (β = 0.094 and 0.027, 65 cells), so the method does not apply.
  The source used this function in Figs. 1 to 3 and names the turning
  bands method as its alternative, without describing it. The function is
  kept in `lgcp_correlation` for the comparison of 23.D.4.
  (b) Bessel: the table prints "exp(−(a/β)²)J0(a/ β)" with a gap before the
  last β in the copy read; a symbol may be missing, so it is left out.
- Sec. 6.1 says the smallest extension, 2(M − 1) points per side, may not
  give a positive semi-definite matrix and that a larger one may help. The
  engine doubles the side up to 2048 points and refuses the parameters if
  none works (for example the exponential function with β = 50). The
  tolerance for "negative" is 10⁻⁹ of the largest eigenvalue (an
  implementation choice; the Gaussian function gives values of −10⁻¹⁶ from
  rounding).
- Not implemented: the multivariate process (Sec. 5), simulation
  conditional on the number of points (Sec. 6.2, used for Figs. 2 and 3),
  estimation (Sec. 7) and prediction (Sec. 8). Sec. 8 was read only at its
  end (the simulation study that supplies the defaults).

### 23.D.4 PM-293: the scales of Fig. 3 and equal variances

- Fig. 3 says the scales β of its four columns are chosen so that the mean
  and the variance of the number of points are equal within a row. With
  the variance formula of Sec. 2 and each printed scale taken as known to
  ±0.0005, 17 of the 18 pairs of columns in the three rows are consistent.
  One is not, by a hair: in the first row (σ² = 1) the exponential function
  with β = 0.143 gives the integral 0.10251 (0.10193 to 0.10309 over the
  rounding interval) and the cardinal sine with β = 0.094 gives 0.10091
  (0.09988 to 0.10193); the intervals miss by 6·10⁻⁶. The same holds with
  the variance of the process on a grid of 65 or 129 cells. The pair is
  left out of the test and nothing is asserted about it.
- The printed intensity ρ = 148.41 of the simulation study of Sec. 8
  (μ = 4, σ² = 2) is exp(5) and is reproduced.
- Not reproduced because not attempted: the estimates of the simulation
  studies (Sec. 7: means .0513 and 2.08 over 20 simulations; Sec. 8: 3.78,
  2.46, .077) and of the two data sets; they need the estimation
  procedure, which is not part of the model, and the data.

### 23.D.5 PM-085 Branching random walk: blocked, source not readable

- The registry's source is Biggins, "Martingale convergence in the
  branching random walk", J. Appl. Probab. 14(1), 25-37 (1977),
  doi:10.2307/3213258. `source_access.json` lists the DOI as not found.
- Tried with plain requests: the DOI (resolves to the publisher's page at
  cambridge.org, which shows the abstract and "Get access"; the PDF address
  in the page's metadata returns an HTML page, not a PDF); the article's
  page at jstor.org (answers with an automated-access check, "Client
  Challenge"; not pursued); OpenAlex, Unpaywall and Semantic Scholar (all:
  closed, no open copy, no repository copy); guesses at a page of the
  author at Sheffield (no answer or not found). Two web searches found no
  copy either.
- What exists openly are later papers that restate the theorem (Lyons,
  arXiv math/9803100; Kyprianou 2000). They are different papers and not
  approved substitutes, so nothing is implemented.
- Note for a later attempt: the paper is about the convergence of a
  martingale of the branching random walk; the walk itself is defined
  there in a few lines, and the registry row ("offspring are displaced
  from the parent's position") names no offspring or displacement law, so
  defaults would have to come from the paper.

### 23.D.6 Shared code touched by the package

- `spec.py`: two rule classes (`MarkedHawkesRule`, `LogGaussianCoxRule`)
  after `SpatialHawkesRule`, and one line in the union of rules.
- New modules: `engines/e5_marked.py`, `engines/e5_cox.py`,
  `models/catalogue_points2.py`, `explain_points2.py`,
  `analytic_points2.py`.
- Hooks: five lines in `engines/__init__.py`, one in `analytic.py`, four
  in `models/catalogue.py`, seven in `explain.py`, two in `api/checks.py`
  (so that the check before a run reports parameters the simulation
  method of PM-293 cannot handle).
- The web interface needs no change to run the two models, but it draws
  only the time series. The points of PM-293 (their places) and the shocks
  of PM-098 (times and magnitudes) are returned with a single run
  (`events`) and are not drawn; for PM-293 the pattern is the result, so a
  scatter plot of the events would be needed to see it. The horizontal
  axis of a PM-293 run is labelled "Position".

## 24. Found while extending the catalogue (batch 21)

## 24.A persuasion package

PM-008 (Maki–Thompson rumor), PM-022 (Stochastic Threshold) and PM-172
(Social impact model). All three are blocked: one row names only a book that
could not be read, one cites no source, and one cites a paper of which no
readable copy was found. No code, no spec, no explanation text and no
verification test was written; the package adds only the reasons
(`models/catalogue_persuasion.py`, hooked into `models/catalogue.py` with
two lines) and a test that the service reports the three as blocked
(`tests/unit/test_api_batch21_persuasion.py`). No request was refused by the
session's permission system; the one refusal below came from the site asked.
All requests were plain and were made on 15 December 2026.

### 24.A.1 PM-008 Maki–Thompson rumor: the named book was not readable; blocked

The registry's source cell reads "Maki & Thompson 1973 (book, no DOI)": D. P.
Maki, M. Thompson, "Mathematical Models and Applications, with Emphasis on
the Social, Life, and Management Sciences", Prentice-Hall, 1973.

Tried:

- The Internet Archive's search interface (its robots.txt was read and does
  not disallow it): one scan of the book exists there (identifier
  `mathematicalmode00maki`), marked `access-restricted-item: true` and
  available only by borrowing, which needs a member's sign-in. It was not
  opened.
- One web search for the full text: only later papers that cite the book.

Not used: the later papers that restate the model (for example the arXiv
papers on its limit theorems) are different texts, so substitutes. Nothing
was built.

Not examined, because the book was not read: whether the registry's two
parameters ("spreading rate, stifling rate") are the book's (the model
usually given under this name has one contact rate), whether the book states
the model in continuous time as the registry says, and whether it defines it
on a network at all (the registry claims a static graph with medium
confidence).

### 24.A.2 PM-022 Stochastic Threshold: the registry cites no source; blocked

The source cell of the row is empty and its description check reads "No
source DOI". The row gives a mechanism in one line ("Adoption probability
rises smoothly around a threshold"), the parameters "threshold, slope" and a
draft entry "#18", and names no author, year or title. There is therefore no
text to read, and the mechanism line does not fix the function (logistic,
probit or another), what the threshold is compared with (a count or a
fraction of neighbours), or the update. Picking a paper that fits the
description would be a substitute. Nothing was fetched and nothing was
built. A source for the row is needed from the registry's owner.

### 24.A.3 PM-172 Social impact model: source not obtained; blocked

The registry cites doi 10.1037/0033-295x.97.3.362: Nowak, Szamrej, Latané,
"From private attitude to public opinion: a dynamic theory of social
impact", Psychological Review 97(3), 362–376 (1990). `source_access.json`
lists it as closed.

Tried:

- The DOI: redirects to doi.apa.org, which answered HTTP 403 with an
  automated-access check page. The request was not repeated in another
  form.
- OpenAlex, Unpaywall and Semantic Scholar: closed, no repository copy, no
  open PDF.
- Two web searches for a copy kept by an author or an institution: only
  index pages (abstract and citation) were found.

Not used: the searches did turn up open copies of other texts on the same
theory (Latané, "Dynamic social impact: the creation of culture by
communication", 1996; later reviews and physics papers that restate the
model). They are different papers, so substitutes; none was opened. Nothing
was built.

Not examined, because the paper was not read: the registry's parameters
("individual strengths, distance exponent, noise") and its claim of a
static graph (the model is usually described on a square grid with
distance-weighted influence of all others).
## 24.B routing package

The package adds no model. All three sources are closed at their publishers
and no copy of the same paper could be fetched by a plain request. All
requests were made on 2026-12-15 with the default client of the command-line
fetch tool, no user-agent string set.

### 24.B.1 PM-036 Dynamic network flow: blocked, source not readable

- The registry's source is Ford and Fulkerson, "Constructing Maximal Dynamic
  Flows from Static Flows", Operations Research 6(3), 419-433 (1958),
  doi:10.1287/opre.6.3.419. `source_access.json` lists it as closed.
- Tried: the DOI (pubsonline.informs.org, HTTP 403) and the publisher's PDF
  address (HTTP 403); OpenAlex (closed, no open copy); the RAND page of the
  authors' memorandum of the same title, RM-1981 (1957), the guessed
  address of its PDF and the RAND page of their paper P-1079, "Construction
  of Maximal Dynamic Flows in Networks" (all HTTP 403, as was rand.org's
  robots.txt). A scan of P-1079 is listed on a government report server
  whose robots.txt also answered HTTP 403; since the site's rules for
  automated access could not be read, nothing was fetched from it. Three
  web searches found no other copy.
- Entry 8.4 records that the memorandum RM-1981 was retrieved in an earlier
  phase as 37 scanned pages without a text layer and was not read. That
  copy is not in the repository and could not be fetched again, so whether
  it is the same text as the journal paper was not examined.
- P-1079 has a different title and, by the search result's description,
  gives the algorithm without proofs; whether it would count as the same
  paper was not decided because it was not fetched. The authors' book
  ("Flows in Networks", 1962) and later texts on flows over time are
  different texts and not approved substitutes.
- Only the abstract was read (from OpenAlex): arcs carry an integer
  traversal time and an integer capacity; the question is the maximal
  amount shipped from one node to another in T periods; the solution is a
  set of chain flows repeated to the end of the horizon. That is not enough
  to implement the paper's algorithm or to take a test case from it.

### 24.B.2 PM-197 Wardrop traffic assignment: blocked, source not readable

- The registry's source is Wardrop, "Some Theoretical Aspects of Road
  Traffic Research" (Road Paper No. 36), Proceedings of the Institution of
  Civil Engineers 1(3), 325-362 (1952), doi:10.1680/ipeds.1952.11259.
  `source_access.json` lists it as closed.
- Tried: the DOI (now resolves to emerald.com, HTTP 403), the publisher's
  PDF address and its PDF viewer (HTTP 403), the former publisher address
  at icevirtuallibrary.com (HTTP 403); OpenAlex (closed, no open copy; its
  abstract field holds keywords only).
- A scan of the paper is listed by web search on a personal page at
  people.irisa.fr. That site's robots.txt disallows everything for a list
  of named automated agents that includes this kind of client, so nothing
  was fetched from it. A copy once listed at its.uci.edu returns HTTP 404.
  Three web searches found no other copy.
- Note for a later attempt (from the catalogue record and keywords, not
  from the paper): the paper is long and covers speed distributions, overtaking, signals and
  before-and-after studies; the two criteria for the distribution of
  traffic over alternative routes are one section of it. The registry row
  asks for origin-destination demands and link cost functions on a
  network; what example and what cost function the paper itself gives is
  not known to me and would decide whether defaults exist.

### 24.B.3 PM-319 Muskingum flood routing: blocked, source not readable

- The registry's source is Cunge, "On the Subject of a Flood Propagation
  Computation Method (Muskingum Method)", Journal of Hydraulic Research
  7(2), 205-230 (1969), doi:10.1080/00221686909500264.
  `source_access.json` lists it as closed.
- Tried: the DOI (tandfonline.com, HTTP 403) and the publisher's PDF
  address (HTTP 403); OpenAlex (closed, no open copy, no abstract). The
  document library of the journal's association (iahr.org) has a page for
  the paper with a download address under `/library/download-paper-file`,
  which its robots.txt disallows; it was not fetched. Three web searches
  found no other copy.
- What exists openly are later explanations of the Muskingum-Cunge method
  by other authors and an agency's training text. They are different texts
  and not approved substitutes, so nothing is implemented.
- Note: the registry row names "storage constant K, weighting factor x",
  which is the classical Muskingum method; the cited paper is known for
  deriving those two coefficients from channel properties. Which of the
  two the row means would have to be settled from the paper.

### 24.B.4 Shared code touched by the package

- New module `models/catalogue_routing.py` (reasons only) and two lines at
  the end of `models/catalogue.py`. No engine, rule, explain or analytic
  code, no tests, since no model was added.
## 24.C mechanics package

Three rows: PM-035, PM-133, PM-231. None is implemented; the reasons are in
`src/unde/models/catalogue_mechanics.py` (`BLOCKED_MECHANICS`). Files
fetched for the package are kept outside the repository.

### 24.C.1 PM-035 Nonlinear diffusion: the row cites no source; blocked

The source cell of the row is empty and its description check reads "No
source DOI" (the row is one of the seven that section 5 lists as
having no DOI). The row says only "Diffusion rate depends on the local state" and
names one key parameter, "state-dependent diffusivity D(x)". It does not
give the form of D, the equation on a network (whether D is taken at the
node, at the neighbour or on the link), or any value. By the rule in force
(DECISIONS D-079) a row without a source is blocked; no other text was
looked for, since any text would be a substitute chosen by the implementer.
Nothing was implemented.

What would unblock it: a source named by the owner.

### 24.C.2 PM-133 Burridge–Knopoff spring-block: source not obtained; blocked

The registry cites R. Burridge and L. Knopoff, "Model and theoretical
seismicity", Bull. Seismol. Soc. Am. 57(3), 341–371 (1967),
doi 10.1785/bssa0570030341. `source_access.json` lists no open copy.

- The publisher: the doi address leads to pubs.geoscienceworld.org, which
  answered HTTP 403 with an automated-access check page ("Just a
  moment..."), both for the article page and for the PDF address that
  Crossref lists. The check was not worked around.
- OpenAlex and Unpaywall: closed, no repository copy. Semantic Scholar's
  API: no record under the DOI.
- Three web searches (two standard, one extended): no author's page or
  repository copy. They returned later papers and reviews that restate the
  model (for example Carlson, Langer and Shaw, Rev. Mod. Phys. 66, 657),
  and index pages (scispace.com, semanticscholar.org) with the citation
  only. The later papers are substitutes and none was used.

Only the bibliographic record (Crossref) was obtained; not a line of the
article was read. Nothing was implemented.

A point for whoever reads the article: by the summaries the searches
returned, the article describes both a laboratory model and a numerical
one, and viscosity is added to the numerical model to obtain aftershocks.
The friction law and the parameter values of the numerical model are what
the row needs ("spring constants, friction law, drive velocity"); the form
usually simulated today (velocity-weakening friction, uniform blocks) is
that of the later papers and may differ from the article's. This was not
checked.

### 24.C.3 PM-231 XY model: source read; it states a Hamiltonian and no process; blocked

- **Source read.** The registry cites doi 10.4324/9780429494116-24, a
  chapter (pages 493–515) of the book "Basic Notions of Condensed Matter
  Physics" (CRC Press, 2018 reissue). By its Crossref record the chapter is
  J. M. Kosterlitz and D. J. Thouless, "Ordering, metastability and phase
  transitions in two-dimensional systems", that is the reprint of J. Phys.
  C: Solid State Phys. 6, 1181–1203 (1973), doi 10.1088/0022-3719/6/7/010.
  The chapter is closed (the publisher's page shows the title only). The
  journal's own PDF address, which OpenAlex lists as open, answered HTTP
  403 with an automated-access check. The journal article was fetched by a
  plain request from a page of the University of California, Irvine
  (`physics.uci.edu/~taborek/publications/other/jcv6i7p1181.pdf`, a scan of
  the 23 journal pages with a text layer; the site's robots.txt does not
  disallow the path). That the reprint in the book has the same text as the
  journal article was not compared, since the chapter could not be opened.
  Read in full: Sections 1 to 3 (introduction, the model system of charges,
  the two-dimensional xy model), with Eqs. 42–44 and 53–60 also looked at
  as page images because the text layer garbles formulas. Read as text
  only, formulas mostly lost: Sections 4 to 6 (crystal, neutral superfluid,
  Heisenberg model). The Appendix (solution of dy/dx = −exp(−xy)) was not
  read beyond its first lines.
- **What it states.** Spins of unit length confined to the plane on a
  simple square lattice, with H = −J Σ_⟨ij⟩ cos(φ_i − φ_j), J > 0, nearest
  neighbours only (Eq. 42). Everything after that is an approximate
  equilibrium theory: the Hamiltonian is expanded to quadratic order and
  split into spin waves and vortices (Eqs. 43–50); the vortices are treated
  as the dilute two-dimensional Coulomb gas of Section 2 with an iterated
  mean field for the dielectric constant; the spin-wave correlation
  function decays as a power, exponent k_B T / 4πJ (Eq. 53); the energy of
  two vortices one lattice spacing apart is 2μ with μ = π²J (Eq. 57); the
  estimate for a single free vortex is k_B T_c = πJ (Eq. 4), and with the
  screening by pairs T_c solves πJ/k_B T_c − 1 ≈ π ỹ_c(0) exp(−π²J/k_B T_c)
  ≈ 0.12 (Eq. 58).
- **What it does not state.** Any dynamics: there is no update rule, no
  sampling method, no equation of motion, no time. There is no simulation
  and no number measured on a finite lattice.
- **Registry against source.** The row files the model as a stochastic
  process in continuous time on engine E1 (with the continuous node state
  already noted in entry 4.2 as a broader reading of that engine). The
  source has no process. The row claims a static network; the source has
  the square lattice only. The row's key parameters, "coupling J,
  temperature", are the source's.
- **Why nothing was built.** To run the model a rule must be chosen whole:
  Metropolis with some proposal width, a heat bath, or Langevin dynamics,
  with a clock. Each samples the same equilibrium distribution, but the
  rule, its parameters and what "time" means would come from no source,
  and the texts that give such rules for this model are other papers. The
  earlier note on a like case (22.A.1) took the same line. The
  source's own numbers would also not serve as a check of a simulation: Eq.
  58 is a mean-field estimate which the authors themselves call unlikely
  to have the correct form of singularity, and it is stated for an infinite
  system.
- **What would unblock it.** The owner's choice of a sampling rule (or a
  source that gives one). With a rule fixed, independent checks exist that
  need no further paper: for two spins the exact ⟨cos(φ_1 − φ_2)⟩ =
  I_1(J/k_B T) / I_0(J/k_B T), and at low temperature the power-law
  exponent of Eq. 53.
## 24.E partners package

The package adds no model: both of its sources could not be read.

### 24.E.1 PM-224 Production and inventory avalanches: blocked, source not accessible

- **Source.** Bak, Chen, Scheinkman and Woodford, "Aggregate fluctuations
  from independent sectoral shocks: self-organized criticality in a model of
  production and inventory dynamics", Ricerche Economiche 47(1), 3–30
  (1993), doi 10.1016/0035-5054(93)90023-V. `source_access.json` lists no
  open copy.
- **What was tried (plain requests only, 2026-12-15).**
  - The DOI resolves to the publisher (linkinghub.elsevier.com, then
    sciencedirect.com); the PDF address answered HTTP 403.
  - The authors' working paper of the same title, NBER Working Paper 4241
    (1992), doi 10.3386/w4241, which OpenAlex lists as open: nber.org
    answered HTTP 403 ("Error 403 Forbidden", from its cache server) for
    the paper's page, for `w4241.pdf` and for the file address; the SSRN
    record of the same working paper (abstract 227052) answered HTTP 403
    for the page and for the delivery address. Not tried another way.
  - The same working paper is listed by the Santa Fe Institute as working
    paper 93-01-004, and a web search shows a PDF address for it in the
    institute's file store. The institute's `robots.txt` has
    `Disallow: *.pdf` for all agents, so the file was not fetched (the
    file store's own `robots.txt` answers "Access Denied").
  - OpenAlex lists a CiteSeerX record (10.1.1.37.7059). citeseerx.ist.psu.edu
    redirects to a web.archive.org snapshot, and the session's network
    refused that connection; not tried another way.
  - OpenAlex and Semantic Scholar list no further copy; two web searches
    found none on an author's or university page.
- **Not used.** A web search listed a file in Columbia's Academic Commons
  (doi 10.7916/D8902DW6) next to this title. It was fetched and is a
  different paper: Scheinkman and Woodford, "Self-Organized Criticality and
  Economic Fluctuations", Am. Econ. Rev. 84(2), 417–421 (1994), a
  six-page summary. Only its first page was looked at, to identify it; it
  is a substitute and no substitute is approved. Also seen and not used:
  Bak, Chen, Scheinkman, Woodford, "Self-organized criticality and
  fluctuations in economics" (Santa Fe working paper 92-04-018), another
  text. Nothing was implemented.
- **Note for a later attempt.** If the owner can supply the article or the
  working paper (NBER 4241 / Santa Fe 93-01-004 are the same text as far
  as the listings say), the model can be attempted. The registry row
  (engine E7, static substrate, "inventory threshold, production batch
  size") could not be checked against the paper.

### 24.E.2 PM-308 Pair-formation epidemic: blocked, source not accessible

- **Source.** Dietz and Hadeler, "Epidemiological models for sexually
  transmitted diseases", J. Math. Biol. 26, 1–25 (1988),
  doi 10.1007/BF00280169. `source_access.json` lists no open copy.
- **What was tried (plain requests only, 2026-12-15).** The DOI resolves to
  link.springer.com, which serves the abstract and "Access this article" /
  "Buy article"; the PDF address (`/content/pdf/10.1007/BF00280169.pdf`,
  also at rd.springer.com) returns the article page, not a PDF. OpenAlex,
  Unpaywall and Semantic Scholar: closed, no open location, no repository
  copy (OpenAlex's only other location is the PubMed record, which has no
  text). Two web searches (title with the authors; with "repository
  Tübingen") found no copy on an author's or institution's page.
- **Not used.** Open texts that describe the model exist (Dietz, "The
  epidemiological models of Karl-Peter Hadeler", a 2018 review in PubMed
  Central; later chapters by the authors on pair formation). They are
  different texts; no substitute is approved, so nothing was implemented.
- **Note on the registry row.** Checked against the abstract only: the
  abstract speaks of pair formation giving temporary protection to a pair
  of two susceptibles and of the classical models as the limit of an
  infinite separation rate, which agrees with the row's mechanism. The
  row claims static, temporal and adaptive network substrates; whether the
  paper has any network (its abstract describes compartments of singles
  and pairs) could not be checked.

### 24.E.3 Shared code touched by the package

- New module `models/catalogue_partners.py` (the two reasons) and three
  lines at the end of `models/catalogue.py`. No engine, rule, explain or
  analytic code. New test `tests/unit/test_api_batch21_partners.py`.
## 24.D agents package

### 24.D.1 PM-095 Marked Hawkes: blocked, the row cites no source

- The source cell of the row is empty and its check column reads "No
  source DOI" (the row is one of the seven listed without a DOI in §5). Its
  draft entry is "#141", which names no text. The key parameters are given
  as "baseline, kernel, mark distribution and impact", with no form and no
  value for any of them.
- The catalogue already has a rule kind `marked-hawkes`, built for PM-098
  from Ogata (1988), the paper that row cites: a power-law kernel, an
  exponential impact of the magnitude and that paper's estimates. Running
  it under PM-095 would put the source of another row in the place of a
  missing one, and the choice of kernel, mark law and impact function for
  a general "marked Hawkes" row would be the implementer's. Nothing was
  implemented and no paper was looked for in its place.
- To unblock: a source for the row (the owner's choice), from which the
  kernel, the mark distribution, the impact function and the defaults can
  be taken. If that source's model is the one of PM-098 with other
  functions, the existing rule and engine (`engines/e5_marked.py`) are
  the place to extend.

### 24.D.2 PM-276 Spreading activation: blocked, the source has no equations

- Source read, in full (22 pages, text layer of the scan): Collins and
  Loftus, Psychological Review 82(6), 407-428 (1975), the published
  article, from the second author's page at her university
  (faculty.sites.uci.edu, which redirects to the university's file host).
  The publisher's page answered a plain request with status 403;
  `source_access.json` lists no open copy.
- The paper is a theory in words. Its "local processing assumptions" are:
  (1) activation spreads from a processed concept "in a decreasing
  gradient", the decrease "inversely proportional to the accessibility or
  strength of the links in the path"; (2) activation is released from the
  node "at a fixed rate" for as long as the concept is processed, one
  concept at a time; (3) activation "decreases over time and/or
  intervening activity", which the authors call "a noncommittal
  assumption"; (4) activation from different sources sums, and an
  intersection is evaluated when the sum "reaches threshold". None of
  these has an equation. There is no decay law, no value of a rate, a
  threshold or a link strength, and no statement of whether a node passes
  on what it receives once or continuously. The only network is the
  sketch of Fig. 1 (line length stands for relatedness, no numbers). The
  remaining assumptions (5 to 13) concern the layout of memory and the
  weighing of evidence in a decision, also without numbers.
- The paper contains no simulation and no computed result. Its results
  are accounts in words of reaction times measured by others (for example
  1.52 s, 1.22 s and 1.29 s from Loftus 1973a), which the theory explains
  by direction only. The conclusion says that as a prescription for a
  computer "many details are omitted". There is nothing in the source to
  check an implementation against.
- The registry describes the row as discrete time, deterministic, with
  the key parameters "decay per step, firing threshold, link strengths"
  (and §4 lists it as "E3 with a nonlinear term"). The source has the
  three notions but no time step and no numbers; a rule of the form
  "activation ← decay × activation + sum over links of strength × output
  above a threshold" is that of later texts (not read, not approved as
  substitutes). Nothing was implemented and no trial code was written.
- To unblock: a source that states the update rule and its constants, as
  the owner's choice.

### 24.D.3 PM-287 Contract net protocol: blocked, the source leaves the decisions to the application

- Source read, in full (10 pages with the five appendices): Smith, IEEE
  Transactions on Computers C-29(12), 1104-1113 (1980), the published
  article, from a course page of a university (cs.ucf.edu). This is a
  copy of the same paper but not the author's own: the author's site
  (reidgsmith.com), which a search lists as holding the same file,
  reset every plain connection (three tries; its robots.txt could not be
  read either, so nothing was fetched from it). The publisher's page
  gives no text (status 202 with an empty page to a plain request);
  `source_access.json` lists no open copy. If a course-page copy is not
  an acceptable reading of the source, the row is blocked for that reason
  instead; the outcome is the same.
- What the paper specifies: the message types and their slots (task
  announcement, bid, announced and directed award, acknowledgment, report,
  termination, node available, request, information; BNF in Fig. 5), the
  states of a contract (Appendix C) and the contract and task records
  (Appendix D).
- What it leaves open, in its own words: ranking an announcement is "in
  general, a task-specific operation"; at each opportunity a node makes "a
  (task-specific) decision whether to submit a bid"; "the definition of
  satisfactory is task-specific"; at the expiration time "the appropriate
  action is task-specific". It says of itself that it "offers a framework
  that specifies the type of information that is to fill a message slot"
  and that "it remains the difficult task of the user to specify the
  actual content". Appendix E lists the defaults of the author's
  simulator CNET for these procedures; for the bid procedure it says "No
  default action is taken", so the defaults alone give a system in which
  no node bids and every announcement is reissued. Sec. IV-A.6 calls the
  choices of the negotiation process "only tentative".
- The paper has no workload: no rate or number of tasks, no execution
  times, no message delays, no number of nodes, no eligibility or bid
  contents beyond the wording of the three example messages of Figs. 1
  to 3 (the distributed sensing example, whose rule for choosing "a set of
  bidders that covers its area" is not stated). It reports no measurement
  of CNET, so there is no published number or figure to compare with.
- A simulator would therefore need a task generator, durations, a bidding
  rule and an award rule made up by the implementer, checked against
  nothing in the source. Nothing was implemented and no trial code was
  written.
- Registry against source: the row says "Deterministic", "Discrete" and
  claims a static network substrate with high confidence. The source
  assumes asynchronous nodes each of which "can communicate with every
  other node" (no network structure), and a global clock only for
  expiration times.
- To unblock: a source that fixes an application of the protocol with its
  rules and a measured result (the paper cites its own references 7 and
  10 for the sensing and search applications; they were not read).

### 24.D.4 Shared code touched by the package

- New module `models/catalogue_agents.py` (reasons only) and two lines at
  the end of `models/catalogue.py`. New test
  `tests/unit/test_api_batch21_agents.py` (the service lists the three
  rows as blocked with their reasons and refuses to run them). No engine,
  rule, explanation or analytic text was added, and no existing test was
  changed.

## 25. Registry expanded to 579 rows (2026-12-17)

The owner supplied an expanded workbook with 256 new rows, PM-324 to
PM-579, in the same 26 families and 13 engines. Rows PM-001 to PM-323 are
unchanged apart from Priority score, which the workbook recomputes when
rows are added. None of the 102 blocked rows gained a new source.

### 25.1 Static graph corrected on 27 rows

Static graph was Yes on every new row, including models that have no
network. With the owner's approval it was set to No in the workbook on 27
rows that describe a whole population, one market or one system:
PM-332, PM-343, PM-359, PM-362, PM-378, PM-397, PM-401, PM-402, PM-414,
PM-421, PM-422, PM-426, PM-442, PM-444, PM-452, PM-463, PM-474, PM-481,
PM-504, PM-515, PM-519, PM-524, PM-525, PM-542, PM-550, PM-553, PM-573.
Borderline rows (for example the turbulence shell model, the hypercycle
and iterated learning, which run on a chain or ring) were left as Yes. Each
row's substrate is checked again against its source when it is built.

### 25.2 Known gaps in the new rows

- Absorbs, Known library, Draft priority rank, Interaction order, Scale
  coupling and Causal measure are empty on all 256 new rows.
- Description check is "Not checked" on all 256 new rows.
- 53 new rows have Low substrate confidence.
- Some rows are algorithms more than spreading processes (PM-405, PM-494,
  PM-495, PM-496, PM-526, PM-560). They are kept.
- The Reclassified tab still sends "Belief Propagation" (#145) to the
  inference layer, while PM-289 is a registry row (older than this
  expansion).

### 25.3 Source access for the new rows

Open-access status of the 256 new DOIs was looked up through the OpenAlex
connector on 2026-12-17 and added to `source_access.json`. All 256 were
found; 126 list an open copy and 130 do not. The connector gives open or
not and a link, but not the open-access type or version, so those fields
are empty for the new rows.

## 26. Batch B01: engine E1 models PM-338 to PM-543

Batch B01 holds the twenty new rows of the first build wave on engine E1.
Nine sources could be read and their models are built; section 26.A lists
the others.

### 26.B.1 PM-389 Second-order biased walk (node2vec)

- Read from the authors' arXiv version (1607.00653v1). Only the walk is
  built; the feature learning is not a spreading process.
- The source defines the bias through the step just made, so the first
  step has none. It is drawn in proportion to the link weights, the
  source's own first-order case (Sec. 3.2.2).
- The source's walks have length l = 80; here the length is the run's step
  limit.

### 26.B.2 PM-390 Elephant random walk

- Read from the authors' arXiv version (cond-mat/0406593v2).
- The registry lists a static network with Low confidence. The source's
  walk is on the infinite line, so the model runs on a ring or a path whose
  node i is linked to i - 1 and i + 1. The steps never depend on the
  network; on a ring the walk is the source's for any length, and on a path
  the run stops when the next step would leave it.
- The source gives no parameter values. p = 3/4 (its critical value) and
  q = 1/2 (its unbiased start) are chosen defaults.
- Its d-dimensional generalisation is only sketched and is not built.

### 26.B.3 PM-534 Chase-escape

- Read from the author's arXiv version (math/0412392v1) of the paper the
  registry cites. The registry's title "Chase-escape" is the later name;
  the source calls it the Escape model.
- Built with the existing compartmental rule of engine E1 (three states,
  three contact transitions). The first initial node holds type 1 and the
  second type 2; with one initial node it is the source's Richardson model.
- The source's results are limits on the infinite homogeneous tree. The
  tests check the rule against the exact Markov chain on a small tree, the
  Richardson level counts of Sec. 3 exactly, and the change at lambda_c on
  trees cut at depth 12. The registry also lists a temporal substrate; the
  source has a fixed tree only.
- The source gives no value of lambda; lambda = 2 is a chosen default.

### 26.B.4 PM-386 Limited imitation contagion

- Read from the authors' arXiv version (1208.0255v2). The main rule is the
  source's D-F class (deterministic on-off thresholds, fixed network), which
  the registry row describes; the P-F class (tent map) is the variant
  'probabilistic'.
- Not built: the rewiring classes P-R and D-R, because the source does not
  say whether a node can sample itself or the same node twice.
- Not stated in the source: what a node without neighbours does. Here it
  keeps its state.
- Not reproduced: in Fig. 3 the source reports that 7515 of 10^4 seeds
  give lasting spreading on its one network (N = 10^4, k_avg = 30). On
  networks built the same way, with fresh thresholds per run, about 83% of
  seeds do here. Almost all failures happen at the first update, and their
  rate matches the exact first-step probability that follows from the rule
  (tested). The source's network and thresholds are not available, so the
  gap cannot be traced further.

### 26.B.5 PM-352 Social balance dynamics

- Read from the authors' arXiv version (cond-mat/0506476v1). The main rule
  is local triad dynamics; constrained triad dynamics is the variant
  'constrained'.
- Read from Fig. 1 and the remark on p = 1/3, not stated in words: which
  link of an imbalanced triad flips. A type-1 triad going to type 2 picks
  each of its two friendly links with equal chance; a type-3 triad picks
  each of its three links with equal chance.
- The source studies complete graphs. Here any network without weights can
  be given, and its triangles are the triads. A network without triangles
  is refused.
- The registry lists higher-order and adaptive substrates. The network is
  fixed here; only the link signs change.

### 26.B.6 PM-415 Target-centred gossip

- Read from the authors' arXiv version (0705.3224v1). The main rule spreads
  among the victim's first neighbours with certain spreading (Sec. II).
  Variants: 'second-neighbours' (Sec. III, first regime) and
  'single-attempt' (Sec. IV, second way); q applies to all three, and the
  main rule with q < 1 is Sec. IV's first way (repeated attempts).
- Sec. IV calls q 'a probability that a node has to spread the gossip' and
  does not say whether it applies per node or per link. Here a node that
  succeeds tells all its uninformed neighbours in the neighbourhood at once.
- For the second-neighbour regime the source does not restate the
  denominator of f. Here f = n_f / (nodes within two links of the victim).
- The source's whole-network regime (Sec. III, F_N) is not offered: it is
  plain spreading from one node.
- Apollonian network: the source gives degree 2^(n+1) for the three first
  nodes. Built as the source describes (Fig. 4a), they have 2^(n+1) + 1,
  and the source's node and link counts N_n, L_n still hold. Fitting
  tau = A + B ln k on n = 8 with one random originator per node gives
  A = -0.29, B = 1.23 (the source: -0.28 and 1.1).

### 26.B.7 PM-384 Synergistic contagion

- Read from the authors' arXiv version (1106.0848v1) with its appendices.
  Recipient synergy is the main rule, donor synergy the variant 'donor'.
- Donor synergy: the main text calls n_d the number of infected neighbours
  connected to the donor, Fig. 1(b) shows the connection as an edge, and
  Appendix F counts these connections as transmission bonds. Here n_d counts
  infected hosts joined to the donor by a transmission (its infector and
  the hosts it infected). Counting every infected neighbour instead gave
  invasion probability 0.015 for Fig. 3(b) d-synergy (source: 0.5).
- The source's simulation algorithm (an extended n-fold way) is not given
  in detail. Here the rates are constant between events and the run is
  exact (next infection drawn from the total rate, racing the next removal).
- Fig. 3 gives four (alpha, beta) pairs with invasion probability 0.5 on a
  31 x 31 lattice (invasion: the outbreak reaches all four edges, Appendix
  B). Here, from 300 runs each: d-synergy beta = 5, alpha = 0.18: 0.51
  (agrees); r-synergy beta = 5, alpha = 0.47: 0.40; r-synergy beta = -5,
  alpha = 0.81: 0.15; d-synergy beta = -5, alpha = 5.22: 0.19. The gap for
  the three was not traced; the exact checks (beta = 0 against bond
  percolation, fixed neighbourhoods, the self-avoiding-walk regime, the
  pure-birth master equation for a donor star) all agree.
- Invasion is defined for the lattice only and is not reported by the
  engine; the number of hosts ever infected is.

### 26.B.8 PM-417 Emperor's dilemma

- Read from the published article (University of Pennsylvania repository
  copy). Eq. 1 to 3 with asynchronous updating in random order; the
  synchronous variant is the source's robustness check (n. 7).
- True believers are the run's initial nodes, so 'random' and 'nodes'
  give the source's dispersed and clustered believers.
- Not offered: conversion of false enforcers (Eq. 4, 5), the stochastic
  logistic decisions (slope not given) and the 'diehard' disbelievers.
- Fig. 1 on the 40 x 25 Moore torus, reproduced here: five random
  believers leave the population deviant in about 89 of 100 runs; in the
  other 11 two or more land close enough together to start a cascade (the
  source's dark line, averaged over 100 runs, shows no cascade at five). A
  3 x 3 block of believers cascades in 38 of 40 runs; 50 random believers
  cascade; a fully connected population gives the U shape (about 1% of
  disbelievers comply with 5 believers, all with 333, fewer with 600). The
  1% at 5 global believers are the disbelievers with conviction below
  5/999; the source says none are compelled.

### 26.B.9 PM-516 Multilevel selection (group splitting)

- Read from the main article (Harvard DASH copy). The Supporting Text,
  which holds the derivations, was not read.
- Read from the formulas, not stated in words: the payoff (a cooperator
  gets b (i - 1) / (k - 1) - c, a defector b i / (k - 1), in a group of k
  with i cooperators) with fitness 1 - w + w * payoff, and that a group
  holds n between events and splits or loses a member when an offspring
  takes it to n + 1. With these, the exact one-group fixation probability
  has the source's phi_C as its weak-selection limit, phi_C is 1/n at
  neutrality, and the population stays between m and mn as the source
  says. Reading 'reaches n' as splitting at n instead gives 1/(n - 1).
- Daughter groups: each member goes to either at random, redrawn until
  both are non-empty (the source says only 'randomly distributed').
- Migration follows Fig. 3's caption (the offspring moves); the main text
  says a random individual moves.
- The source's Fig. 2 and 3 thresholds come from very many runs at weak
  selection and were not rerun; the tests check the exact one-group chain,
  the group-level Moran limit and the analytic conditions instead.
- The registry lists this as a static-graph model; it has no network and
  runs on the 'none' substrate.

## 27. Batch B02: engine E1 models PM-339 to PM-579

Batch B02 holds the twenty-five new rows of the second build wave on engine
E1. Ten sources could be read and their models are built; section 27.A
lists the others.

### 27.B.1 PM-339 Coalescence-fragmentation herding

- Read from the authors' arXiv version (cond-mat/9908069v4).
- There is no given network: the links are made and removed by the model
  itself, so it runs on the 'none' substrate.
- The source's "average connectivity" is read as the mean degree 2L/N; its
  critical value c* = 1 is the random-graph percolation point. A new link
  may join two agents that are already linked; it then adds a link but no
  member.
- The source gives no value of the liquidity lambda; lambda = N is a chosen
  default (an order by every agent moves the log price by 1).
- Reproduced: the mean connectivity at a = 0.01 is about 0.76 against the
  source's 0.78 (Fig. 1), and at a = 0.1 the tail of the order sizes falls
  with slope about -1.65 on a log-log histogram, near the source's 1.5
  (Fig. 2). The exact two-agent chain is tested too.

### 27.B.2 PM-379 Coherent-noise model

- Read from the authors' arXiv version (cond-mat/9606066v1).
- The source computes N = infinity directly; here N is finite (default
  10^4, chosen). There is no network: the registry's other substrates do
  not apply, and the lattice version that also removes neighbours is only
  mentioned in the source and is not built.
- "Gaussian" stresses are read as the density proportional to
  exp(-(eta/sigma)^2) on eta >= 0 (variant 'gaussian'). For the M-stress
  version of Sec. IV the source does not say how the M stresses are drawn;
  here M independent levels are drawn at every step. The fraction f is
  rounded to a whole number of agents.
- The source's Eq. (5) balances the two steps as if they happened at once.
  Taken in the order the steps are done, the exact time-averaged density is
  (S + f(1 - e)) / (f + e - f e) with e = exp(-x/sigma); the tests check the
  simulated density against it (within 5%) and its gap from Eq. (5).
- Reproduced: with f = 10^-3 and sigma = 1/20 the avalanche exponent is
  about 1.85 (source 1.9 +- 0.1) and 2.17 for Gaussian stresses (source
  2.2 +- 0.1).
- Not reproduced: the source says the exponent grows towards 3 as M grows.
  Here the fitted slope depends on the size range: over the same range as
  M = 1 it is shallower for M = 4 (about 1.4), and only at larger sizes is
  it steeper (about 2.4 against 2.2). The test checks the exact
  independent-stress law instead.

### 27.B.3 PM-451 Spin model of markets

- Read from the author's arXiv version (cond-mat/0105224v2). The main rule
  tracks the strategy spins (Eqs. 2 and 3); the variant 'instant' is
  Eq. (4). The text layer of the PDF drops the bars of |M| in Eq. (4); they
  are visible on the page, and with them Eq. (4) and the tracked rule give
  the same dynamics (tested).
- The source uses a 32 x 32 square lattice; any network without link
  weights can be given. Starting spins and strategies are not stated; here
  both are random.
- The return ln M(t) - ln M(t-1) is taken of |M|, since M can be negative,
  and set to 0 when M is 0 at either end.
- Reproduced: the Ising limit (alpha = 0, Onsager's magnetisation at
  T = 1.5), fat-tailed returns with clustered volatility at the source's
  parameters (Figs. 2 to 4), and more chartists in volatile phases
  (Fig. 5). The power-law slope of Fig. 3 is not given as a number in the
  source and is not tested.

### 27.B.4 PM-473 Backgammon model

- Read from the author's arXiv version (cond-mat/9504081v2).
- There is no network: the boxes are not arranged in space (the source
  calls it a mean-field model), so it runs on the 'none' substrate.
- Not stated in the source: how a Metropolis trial picks the new box. Here
  it is drawn uniformly from all N boxes. A run is at one fixed temperature;
  the source's anneals (Fig. 1) are not built in. The default T = 0.2 is
  chosen, near the specific-heat maximum the source reports.
- Reproduced: the exact static energy of Eq. (8) at T = 0.3 to 5 (within
  0.005), and the time to reach the ground state at T = 0, whose
  <log tau> grows with slope about 0.65 in N against the source's 0.67.
- Not reproduced: Eq. (10) for the energy decay at T = 0. Over the decade
  from 10^3 to 10^4 sweeps (N = 20000) the measured time grows at about the
  rate Eq. (10) gives, but it is about 6 times longer than Eq. (10); the
  equation is an approximation with no fitted prefactor. The aging scaling
  of Fig. 3 and the Vogel-Fulcher fit of Fig. 2 are not tested.

### 27.B.5 PM-485 Interdependency model of ageing

- Read from the authors' arXiv version (1301.6375v3, titled 'Increased
  network interdependency leads to aging'), with its supplement.
- The registry lists a dependency graph as a parameter. In the source every
  organism grows its own network (step 1), so the model runs on the 'none'
  substrate and grows a network at the start of each run: uniform choice
  (main rule, the source's neutral scheme) or choice in proportion to the
  total degree (variant 'preferential'; the source does not say whether
  "degree" counts in- and out-links, here both).
- "Majority" is read as strictly more than half of a part's providers.
  The run stops at death (vitality at most eta = 1%) instead of when every
  part is broken.
- Reproduced: P(1) = 0.50 and <a> = 1.75 for the neutral networks; the
  first-step decay <a> gamma0; collapse near phi_c = P(1); lifetimes of
  about 40 to 85 steps at the Fig. 1 parameters; sharper lifetimes for
  larger N; death even with gamma1 = gamma0.
- Close but not exact: for the preferential networks P(1) is about 0.64
  and <a> about 1.83 against the source's 0.6 and 1.80 (tests allow 0.04).
- Not tested: the fits to mortality data (Fig. 2) and the event-size
  distribution (Fig. 4c).

### 27.B.6 PM-489 Random-circuit operator spreading

- Read from the authors' arXiv version (1705.08975v2).
- What is built is the source's classical Markov process for the
  gate-averaged operator (Secs. II A and III A), which the source shows
  gives the averaged OTOC exactly; the quantum circuit itself is not
  simulated. It runs on an open chain (main rule) or square (variant '2d')
  of side L with no given network, and stops when the operator reaches the
  edge; the source's system is infinite.
- In 1D the first layer pairs the origin with its left neighbour; with that
  order the simulated profile matches the source's exact Eq. (48) at the
  sites where its sums run to whole numbers, and lies in [-t, t - 1] as the
  source states. At the other sites the half-integer limits of Eq. (48) are
  not defined in the text; the profile there follows from the mirror
  symmetry about x = -1/2.
- Reproduced: v_B and D of Eqs. (5), (6) and (26) for q = 2 and 3; the
  interior occupation (q^2 - 1)/q^2; in 2D the light-cone speed of the
  front along an axis without roughening (Fig. 8, bottom).
- Partly reproduced: along the diagonal the front roughens with a fitted
  exponent of about 0.25 between 50 and 400 layers (80 runs), against the
  source's 0.33 +- 0.03 fitted up to t = 1000. The test only asks for an
  exponent between 0.1 and 0.42, below the 1D value 1/2.
- Not built: the Clifford-circuit and entanglement parts (Secs. IV C, V).

### 27.B.7 PM-567 Triadic percolation

- Read from the open-access Nature Communications PDF (the supplement was
  not read).
- The regulatory network is drawn in each run, in the uncorrelated Poisson
  case the source's figures use: each link gets Poisson(c+) positive and
  Poisson(c-) negative regulators drawn uniformly from all nodes. The
  source does not say whether a link's own end nodes may regulate it; here
  they may. A node never regulates one link with both signs.
- The "giant component" is the largest connected component of the active
  links. Defaults are from Fig. 3 (c+ = 10, c- = 2.1, p = 0.8) and Fig. 5
  (p0 = 0.1); the structural network is the one given.
- Reproduced on a Poisson network with c = 30 (Fig. 4b, c parameters):
  the fixed point of Eq. (2) at p = 0.85 and 0.95, extinction at p = 0.3,
  the period-two orbit at p = 0.5 (0.94 and 0.28 against the map's 0.937 and
  0.282), plain bond percolation when regulation is switched off, and the
  steady state of Fig. 6 with positive regulators only.
- Not built: the time-delay models, node percolation, and real-network
  runs of Fig. 5. Chaos is not tested.

### 27.B.8 PM-571 Schumpeterian creative-destruction model

- Read from the authors' arXiv version (0909.3482v1), whose title differs
  slightly from the published one ('... a quantifiable minimum model of
  evolution').
- Random rule tables as in Sec. 2.6: each of the C(N, 2) pairs of distinct
  goods is a productive (destructive) pair for a given good with
  probability r+ / C(N, 2) (r- / C(N, 2)). The source does not say whether
  a pair may contain the good it acts on; here it may. The spontaneous flip
  is applied right after the good's rule update.
- Defaults are the Fig. 4 settings (N = 100, r+ = 10, r- = 15, p = 2e-4,
  20 starting goods).
- Reproduced: the three regimes of Fig. 6 (never settling at p = 0.01,
  plateaus at 1e-4, frozen at 1e-6); the kurtosis of the diversity
  increments, about 3.7 at p = 0.01 (Table 1: 3.77) and about 13 averaged
  over 5 runs at 1e-4 (Table 1: 9.63; single runs range from 7 to 21);
  low and high diversity when destruction or production dominates. With
  production rules only the run ends in the exact closure of the start.
- Not built: the variants of Sec. 4 and the active production network
  analysis of Sec. 5.

### 27.B.9 PM-579 Self-organized dragon kings

- Read from the authors' arXiv version (1705.10831v3, the preprint of the
  registry's Phys. Rev. E paper), supplement included.
- The registry lists 'rate of weakening' as a parameter, but the source
  has none: a strong node degrades only when it is the node picked in a
  time step, so every node degrades at rate 1/N per time step. Only
  epsilon is a parameter; the inoculation (IN) model is a variant of the
  complex-contagion (CC) default.
- One engine step is N time steps. Defaults: epsilon = 3.2e-4 (Fig. 1);
  all nodes start weak, as in the source. The control strategy of Fig. 4
  is not built.
- Reproduced on random 3-regular graphs of 20 000 nodes (the source uses
  10^6): IN failures stay in the weak-node cluster that was hit and the
  reinforcement-degradation balance holds to 1%; the IN weak share is
  about 0.61 for both epsilon = 1e-3 and 3.2e-4 (Fig. S6), the CC share
  about 0.52; the CC model has dragon kings (more than 99.9% of nodes)
  far above the failures between 30% and 99.9%; the small-failure
  exponents are about -1.14 (IN, source -1.11) and -1.22 at epsilon =
  1e-3 (CC, source -1.24 at 3.2e-4; at 3.2e-4 the 20 000-node graph gives
  -1.39).
- Gap in the source's theory: the birthday-problem estimate of a one-step
  cascade (Eqs. S4, S5) counts only strong nodes with three weak
  neighbours as bridges. A strong node with two weak neighbours also fails
  when both are in the failing cluster; with those counted, N_eff =
  N (1 - <p>) <k>^2 / (6 q + 2 q2), and Eq. S4 matches the simulated
  chance in every cluster-size bin (within 0.03 or 10%). With Eq. S5 as
  printed the chance comes out about 1.6 times too small (the source says
  theory and simulation match well; its Fig. S8 could not be checked
  numerically). `dragon_effective_days` takes q2 as an optional argument,
  0 by default, which gives the printed Eq. S5.

### 27.B.10 PM-377 Arid vegetation with local facilitation

- Read from the authors' copy in the Utrecht repository (all pages with
  the Methods); the online supplement was not read. Equation symbols were
  checked on the page image, since the text extract garbles them.
- The source lists c without defining it; from G(rho+) = epsilon - g rho+
  and b = beta epsilon it is beta g. The Fig. 3 parameter list gives
  'r = 0.9' and 'r = 0.0001'; the first is read as f = 0.9.
- Not stated in the source and chosen here: the grid boundary (any
  network can be given; the tests use a periodic 100 x 100 grid), the
  starting state (cover0 vegetated, a share degraded0 of the rest
  degraded), and the asynchronous scheme (k rounds of N random picks per
  time unit, each change with probability rate / k).
- Reproduced: the well-mixed limit (delta = 1, f = 0) settles at the
  equilibrium of the rate equations derived from the source's rates; the
  power laws of Fig. 2a and 2d (exponents about 1.85 and 1.76; source
  1.77 and 1.75); truncation with weaker facilitation (Fig. 2c) and with
  more grazing (Figs. 2e, f); the switch from power law to truncated power
  law just before the desert, at b = 0.34 for m = 0.05 (source 0.34) and
  between b = 0.50 and 0.52 for m = 0.1 (source 0.50).
- Not reproduced: the bistability of Fig. 3b. The source draws it from a
  correlation (pair) approximation; in the stochastic simulation with
  m = 0.1 the vegetation regrows from 2% cover on fully degraded soil at
  every b where it survives from 90% cover. Also, well above the switch
  (b above about 0.6 for m = 0.1) a spanning patch forms and the other
  patches fall off faster than a power law, which Fig. 3 does not show.
