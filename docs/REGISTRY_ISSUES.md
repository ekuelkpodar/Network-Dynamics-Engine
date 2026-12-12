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

