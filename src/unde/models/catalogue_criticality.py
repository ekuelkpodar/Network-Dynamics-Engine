"""Specification of the Olami-Feder-Christensen earthquake automaton (PM-087,
engine E7), and the reasons why the forest-fire model (PM-131) and the
Bak-Sneppen model (PM-132) are blocked.  Added to
:data:`unde.models.catalogue.SPECS` and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, ThresholdReleaseRule

_T = "tests/verification/test_batch17_stress_release.py::"

OLAMI_FEDER_CHRISTENSEN = ModelSpec(
    id="PM-087", name="Olami–Feder–Christensen", engine="E7",
    summary="Blocks on a square grid are pulled slowly and evenly. When the force on a block "
            "reaches a threshold the block slips: its force drops to zero and each neighbour "
            "receives a fixed share of it, which can make the neighbours slip too. The shares add "
            "up to less than the whole, so force is lost in every slip; all the same, the chain "
            "reactions (earthquakes) come in all sizes, with a power-law distribution whose "
            "exponent depends on the share.",
    rule=ThresholdReleaseRule(alpha="alpha", threshold="threshold", warmup="warmup"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="share of the force of a slipping block that each of its four neighbours "
                          "receives (the elastic ratio K/(4K + K_L)); 4α is the level of "
                          "conservation, and α = 0.25 loses nothing except at the edge",
                  lower=0.0, upper=0.25, default=0.2, default_origin="source",
                  default_reason="p. 1246: 'If we assume that all elastic constants are on the same "
                                 "scale (K1 ≈ K2 ≈ KL) then α ≈ 0.20'; Fig. 3 is for α = 0.20. The "
                                 "upper bound 0.25 is Eq. 6 with K_L = 0"),
        ParamSpec(name="threshold", symbol="F_th", source_symbol="F_th",
                  meaning="force at which a block slips (the maximal static friction); it sets the "
                          "unit of force and changes nothing else",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no value; every force in the algorithm scales "
                                 "with F_th, so its value only fixes the unit"),
        ParamSpec(name="warmup", symbol="n0", source_symbol="",
                  meaning="number of earthquakes carried out before the run is recorded, to leave "
                          "the random starting values behind",
                  lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="the source's algorithm starts from the random values (step 1) and "
                                 "does not say how many earthquakes it leaves out of its "
                                 "statistics; 0 shows the algorithm from its first step"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.68.1244",
        implemented_from="Olami, Feder, Christensen, 'Self-Organized Criticality in a Continuous, "
                         "Nonconservative Cellular Automaton Modeling Earthquakes', Physical Review "
                         "Letters 68(8), 1244-1247 (1992); read as the scan of the published "
                         "article on the third author's Imperial College page",
        url="https://zeeman.cmth.ph.ic.ac.uk/people/k.christensen/papers/published/prl68_1992a.pdf",
        read="full",
        locations="p. 1245: Eqs. 4 to 6 (the spring-block model and the elastic ratios), the "
                  "boundary condition ('rigid, implying that F = 0 on the boundary'), the algorithm "
                  "steps (1) to (4) with Eq. 7, and the measured quantity ('the total number of "
                  "relaxations'); p. 1246: α ≈ 0.20 for equal elastic constants, Fig. 2 (35 x 35; "
                  "α = 0.25, 0.20, 0.15, 0.10; exponent B against α), Fig. 3 (α = 0.20, L = 15, "
                  "25, 35, 50, B ≈ 0.91, cutoff ~ L^2.2), the transitions at α ≈ 0.05 and "
                  "α ≈ 0.07; p. 1247: B between 0.22 (conservative) and 2.5",
        notes="The whole letter was read (four pages; the scan is an image, read page by page). "
              "Implemented: the isotropic model (α1 = α2 = α) on an L x L array with the rigid "
              "boundary, exactly as the algorithm of p. 1245 prints it. The array may also be "
              "rectangular. Not implemented: the anisotropic case α1 ≠ α2, which Eq. 6 defines but "
              "the source leaves to a later paper, and the test with noise added at each relaxing "
              "site (p. 1246), which is described in one sentence without its distribution. The "
              "source does not say whether the sites at the threshold relax together or one by "
              "one; here all relax together, sweep after sweep, and on the square lattice this "
              "leaves nothing open within a sweep, since the sites of one sweep are never "
              "neighbours. The source gives no number of earthquakes left out before measuring, "
              "and no value of F_th. Compared with the source on 35 x 35: B = 0.91 measured at "
              "α = 0.20 (source: ≈ 0.91) and B = 0.20 at α = 0.25 (source: 0.22); both are "
              "asserted in tests, within 0.05 (the range of sizes over which the slope is fitted "
              "is ours, the source states none). Not compared: the other points of Fig. 2(b), which are given "
              "only as a plot, and the L^2.2 scaling of the cutoff. With floating-point numbers "
              "two sites that are equal in exact arithmetic can differ in the last digit and "
              "then slip in two earthquakes instead of one; this affects about 1 earthquake in "
              "2000 at α = 0.20 on 35 x 35: REGISTRY_ISSUES 20.A.1.",
    ),
    verification=(
        _T + "test_small_array_worked_by_hand",
        _T + "test_matches_an_independent_implementation",
        _T + "test_force_is_accounted_for_exactly",
        _T + "test_exponent_at_alpha_0_20_matches_fig_3",
        _T + "test_exponent_of_the_conservative_case_matches_the_paper",
        _T + "test_without_coupling_every_earthquake_is_one_slip",
        _T + "test_runs_are_reproducible_and_ensembles_agree_with_single_runs",
        _T + "test_refusals_and_limits",
    ),
    notes="Runs on a two-dimensional square lattice with open edges: lattice([a, b], "
          "periodic=False). There is no initial condition to choose: every block starts with a "
          "random force between 0 and the threshold. One step is one earthquake (the slow pull up "
          "to the next slip, then the whole chain reaction). A run has no natural end: it stops at "
          "the step limit, 10000 earthquakes unless another limit is given; no time limit is "
          "needed. The power laws of the source belong to the state reached after many "
          "earthquakes (of the order of a million on 35 x 35); use 'warmup' to start there. "
          "Series: 'size' is the number of slips in the earthquake, 'sites' the number of "
          "different blocks that slipped, 'loading' the force added to every block before it "
          "(in units of the threshold). An earthquake that would need more than 1000 slips per "
          "block is cut off and ends the run ('size-limit'); this is a guard and does not occur "
          "for α up to 0.25.",
)

CRITICALITY_SPECS = (OLAMI_FEDER_CHRISTENSEN,)

BLOCKED_CRITICALITY: dict[str, str] = {
    "PM-131": "Forest-fire model: the registry's source is Drossel, Schwabl, 'Self-organized "
              "critical forest-fire model', Physical Review Letters 69(11), 1629-1632 (1992), "
              "doi 10.1103/PhysRevLett.69.1629. No copy could be read. OpenAlex, Unpaywall, "
              "Semantic Scholar and CORE list the letter as closed with no repository file; no "
              "arXiv version and no author copy was found. The publisher's PDF address answers "
              "403 (seen for the companion letter of PM-132). A search led to a text copy on a "
              "publisher host (harvest.aps.org); the session's permission system refused that "
              "request and nothing was tried to get round the refusal. What is openly available "
              "is other papers (the 1996 review by Clar, Drossel and Schwabl, arXiv "
              "cond-mat/9610201, and later papers by the same authors): different papers, not "
              "approved as sources. Nothing was implemented; see REGISTRY_ISSUES 20.A.2.",
    "PM-132": "Bak-Sneppen: the registry's source is Bak, Sneppen, 'Punctuated equilibrium and "
              "criticality in a simple model of evolution', Physical Review Letters 71(24), "
              "4083-4086 (1993), doi 10.1103/PhysRevLett.71.4083. No copy could be read. "
              "OpenAlex, Unpaywall, Semantic Scholar and CORE list the letter as closed with no "
              "repository file; OSTI holds only its bibliographic record (id 5207364, no full "
              "text); no arXiv version was found; the publisher's PDF address answers 403. "
              "What is openly available is other papers (Flyvbjerg, Sneppen, Bak 1993; Sneppen "
              "et al., PNAS 1995; the review by Bak and Boettcher; de Boer et al. 1994) and "
              "teaching hand-outs: different texts, not approved as sources. Nothing was "
              "implemented; see REGISTRY_ISSUES 20.A.3.",
}
