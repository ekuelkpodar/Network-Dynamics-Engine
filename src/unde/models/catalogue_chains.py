"""Spec of the Frenkel-Kontorova model (PM-171, engine E4, no network to
give), and the reasons why the two other models of the same work package are
not implemented (PM-216 and PM-170).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_FK = "tests/verification/test_e4_frenkel_kontorova.py::"
_FIG6 = "caption of Fig. 6"
_NOT_GIVEN = "the source gives no value. "

FRENKEL_KONTOROVA = ModelSpec(
    id="PM-171", name="Frenkel–Kontorova", engine="E4",
    summary="A chain of atoms joined by springs lies in a periodic substrate potential with one "
            "well per atom. The springs favour equal distances, the substrate favours the well "
            "bottoms. Where one atom too many is squeezed in, the chain carries a kink: a "
            "compact defect that can travel along the chain, sheds waves as it passes the atoms "
            "one by one, and is finally caught between two atoms by the Peierls-Nabarro barrier.",
    rule=OdeRule(system="frenkel-kontorova", variables=("displacement", "velocity")),
    params=(
        ParamSpec(name="coupling", symbol="g", meaning="strength of the springs between neighbouring "
                  "atoms, in the source's dimensionless units (Eq. 2.12): the spring constant times "
                  "(a_s / 2π)² over half the height of the substrate potential. A kink is about √g "
                  "lattice sites wide", lower=0.0, upper=1.0e4, default=0.9025,
                  default_origin="source", default_reason=_FIG6 + " (√g = 0.95)"),
        ParamSpec(name="atoms", symbol="N", meaning="number of atoms in the closed chain",
                  lower=3.0, upper=20000.0, default=400.0, default_origin="chosen",
                  default_reason="the source's chain is infinite. On 400 atoms the waves a kink "
                                 "sheds need about 400 time units to come around the ring, and "
                                 "a run of 200 time units takes about half a second"),
        ParamSpec(name="kinks", symbol="p", meaning="number of kinks minus number of antikinks in "
                  "the chain (the boundary condition of Eq. 2.15): going once around the ring "
                  "the displacement falls by 2π p. With start 'kinks' this many kinks (antikinks "
                  "if negative) are put in; the other starts need 0",
                  default=1.0, default_origin="chosen",
                  default_reason="a single kink, the case of the source's Secs. 2.3 and 2.4"),
        ParamSpec(name="friction", symbol="η", meaning="viscous friction on every atom (Eq. 5.4); "
                  "0 is the isolated chain", unit="1/time", lower=0.0, default=0.0,
                  default_origin="source",
                  default_reason="Eq. 2.13, the equation of motion of the isolated chain, has no "
                                 "friction term"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("kinks", "breather", "wave"),
                  default="kinks", default_origin="source",
                  default_reason="Sec. 2.4.1: 'as an initial state, a single kink of the SG equation "
                                 "with some initial velocity is taken usually'",
                  meaning="the state at time 0: 'kinks', sine-Gordon kinks (Eq. 2.31) equally "
                          "spaced and moving at the given velocity; 'breather', a sine-Gordon "
                          "breather (Eq. 2.36) at its largest excursion; 'wave', a small standing "
                          "wave. 'breather' and 'wave' need kinks = 0"),
        ParamSpec(name="position", symbol="X", meaning="where the first kink, or the breather, is "
                  "centred at time 0, in lattice sites (atoms are numbered from 0; a value ending "
                  "in .5 is midway between two atoms)", unit="sites", default=49.5,
                  default_origin="chosen",
                  default_reason="the chain is the same everywhere, so only the place between or on "
                                 "the atoms matters: midway between two atoms is where a kink at "
                                 "rest has its lowest energy (Fig. 2a). 49.5 keeps the profile away "
                                 "from where the numbering of the ring starts"),
        ParamSpec(name="velocity", symbol="v", meaning="velocity of the kinks at time 0, in units of "
                  "the sound velocity c (√g sites per unit of time); between -1 and 1",
                  lower=-1.0, upper=1.0, default=0.8, default_origin="source",
                  default_reason=_FIG6 + " (v0 = 0.8 c)"),
        ParamSpec(name="breather_frequency", symbol="Ω", meaning="internal frequency of the "
                  "breather of start 'breather'; between 0 and 1, the lower the larger its swing",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason=_NOT_GIVEN + "The middle of the allowed range"),
        ParamSpec(name="amplitude", symbol="A", meaning="amplitude of the standing wave of start "
                  "'wave' (the next well is 2π away)", default=0.01, default_origin="chosen",
                  default_reason=_NOT_GIVEN + "Small enough for the wave to follow the linear "
                                 "equation (2.16): the next term of sin u is smaller by A²/6"),
        ParamSpec(name="mode", symbol="k", meaning="number of wavelengths of the standing wave "
                  "around the ring (wavenumber κ = 2π k / N); from 0 to N/2", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason=_NOT_GIVEN + "The longest wave that is not uniform"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0370-1573(98)00029-5",
        implemented_from="Braun, Kivshar, 'Nonlinear dynamics of the Frenkel-Kontorova model', "
                         "Physics Reports 306, 1-108 (1998); the published article, as the copy on "
                         "the first author's page at the Institute of Physics, Kiev",
        url="http://www.iop.kiev.ua/~obraun/myreprints/surveyfk.pdf",
        read="sections",
        locations="Sec. 2.1 (the model: Eqs. 2.1-2.5, the dimensionless form 2.9-2.13, the "
                  "displacements 2.14, the boundary condition 2.15, the wave spectrum 2.16-2.19); "
                  "Sec. 2.2 (sine-Gordon kink and breather, Eqs. 2.31-2.38); Sec. 2.3 (static "
                  "kinks, Fig. 2, the kink coordinate Eq. 2.46, the Peierls-Nabarro barrier "
                  "Eqs. 2.48-2.50, 2.58 and 2.62-2.67, Figs. 3-4); Sec. 2.4 (moving and trapped "
                  "kinks, Eqs. 2.69-2.79, Figs. 6-7); Secs. 5.1-5.2 (viscous friction, Eqs. 5.4 "
                  "and 5.7)",
        notes="The source is a review of 108 pages. Read in full: Secs. 1 and 2 (pages 4-26), "
              "Secs. 5.1-5.2 and the paragraph on incommensurable chains of Sec. 8; Figs. 3 and 6 "
              "were looked at. Not read: Secs. 3 and 4 (other substrate and spring potentials), "
              "5.3-5.5, 6 and 7 (localised modes, disorder); nothing of them is implemented. "
              "Implemented is the classical model of Sec. 2 as the source states it in full "
              "(Eqs. 2.11, 2.13, 2.15), with the viscous friction of Eq. 5.7. Not implemented: "
              "the random force of Eq. 5.7 (temperature), external forces, free ends. "
              "The registry lists a static network and the parameters 'spring constant, "
              "substrate amplitude, period ratio'. The source's model is a chain, so it runs "
              "without a network and the number of atoms is a parameter. In the source's units "
              "the substrate amplitude is scaled away (Eqs. 2.9-2.12) and g is the only "
              "parameter of the equation; the source treats only the case in which the spring "
              "length equals the substrate period (Sec. 2.1 and Sec. 8), so there is no period "
              "ratio: a different number of atoms and wells enters as the number of kinks. "
              "Numbers of the source that were not reproduced (none is asserted in a test): "
              "(1) Sec. 2.4.3 says that at g = 1 the Peierls-Nabarro frequency is about 0.18; "
              "the smallest eigenfrequency of the static kink at g = 1 is 0.2458, and a run "
              "gives the same. Eq. 2.79 as printed (prefactor 2π⁶/3) gives 0.264, and Eqs. 2.74, "
              "2.50 and 2.33 combined (prefactor 8π⁴) give 0.291. "
              "(2) Sec. 2.4.2 says that for √g = 0.75 a kink launched at 0.8 c 'cannot propagate "
              "through the lattice more than for two lattice spacings'; started as the "
              "sine-Gordon kink of Eq. 2.31 it is trapped after 6.8 to 7.7 sites, depending on "
              "where between the atoms it starts. The statement is from Peyrard and Kruskal "
              "(1984), whose start may differ; that paper was not consulted. "
              "(3) Eq. 2.67 (energy of the saddle state for g < 1) as printed gives 2.300 at "
              "g = 0.05, where the saddle state has 2.471; for g to 0 it tends to "
              "2 + (π² + 1) g / 2 instead of 2 + π² g. Eq. 2.66 for the lowest state agrees "
              "(0.897 against 0.900 at g = 0.05). "
              "Reproduced: Fig. 6 (plateaus near 0.14 c and 0.08 c, the fall between them near "
              "τ = 1350) and the prefactor 712.27 of Eq. 2.62. See REGISTRY_ISSUES 21.D.1.",
    ),
    analytic=("fk_phonon_frequency", "fk_sg_kink_energy", "fk_sg_kink_mass", "fk_sg_breather_energy",
              "fk_static_kink", "fk_kink_energy", "fk_kink_energy_weak_coupling", "fk_pn_barrier",
              "fk_pn_barrier_bare", "fk_pn_barrier_strong_coupling", "fk_pn_barrier_weak_coupling",
              "fk_pn_frequency", "fk_pn_frequency_bare"),
    verification=(
        _FK + "test_force_is_minus_the_gradient_of_the_hamiltonian_of_eq_2_11",
        _FK + "test_small_waves_follow_the_dispersion_relation_of_eq_2_17",
        _FK + "test_friction_damps_a_small_wave_as_eq_5_7_says",
        _FK + "test_energy_is_conserved_without_friction",
        _FK + "test_a_kink_with_friction_comes_to_rest_in_the_static_states_of_eq_2_58",
        _FK + "test_kink_energy_and_barrier_in_the_limits_of_the_source",
        _FK + "test_barrier_at_strong_coupling_has_the_prefactor_of_eq_2_62",
        _FK + "test_a_trapped_kink_swings_with_the_peierls_nabarro_frequency",
        _FK + "test_fast_kink_slows_down_as_in_figure_6",
        _FK + "test_narrow_kink_is_trapped_at_once",
        _FK + "test_sine_gordon_kink_and_breather_energies_for_strong_springs",
        _FK + "test_kink_coordinate_of_eq_2_46",
    ),
    notes="Runs without a network: the closed chain of atoms is the system. Units are the source's "
          "dimensionless ones: atoms of mass 1, substrate potential 1 − cos x with period 2π, so "
          "that small oscillations of one atom in its well have frequency 1. Positions along the "
          "chain are given in lattice sites, velocities of kinks in units of the sound velocity "
          "√g sites per unit of time. There is no randomness: every realisation is the same. A "
          "run needs a time limit. The sine-Gordon shapes used as starts are not exact solutions "
          "of the chain; what they shed stays on the ring and meets the kink again after about "
          "N/√g time units.",
)

CHAINS_SPECS = (FRENKEL_KONTOROVA,)

#: PM-216 and PM-170: the cited sources could not be obtained
BLOCKED_CHAINS: dict[str, str] = {
    "PM-216": "Toda lattice: the registry's source (Toda, 'Vibration of a chain with nonlinear "
              "interaction', J. Phys. Soc. Jpn. 22, 431-436 (1967), doi 10.1143/JPSJ.22.431) could "
              "not be obtained. The publisher's page (journals.jps.jp) answers a plain request "
              "with an automated-access check (HTTP 403); the J-STAGE copy "
              "(jstage.jst.go.jp/article/jpsj1946/22/2/22_2_431) sends a request for the PDF to "
              "a subscriber login; OpenAlex, Unpaywall and Semantic Scholar list no open copy, "
              "and a paper of 1967 has no preprint. A look-up of archive snapshots was refused "
              "by the session's permission system and was not tried another way. Only the "
              "abstract was seen. Later papers, reviews and textbooks that state the model are "
              "different texts and were not used. Nothing was implemented; see REGISTRY_ISSUES "
              "21.D.2.",
    "PM-170": "Discrete nonlinear Schrödinger: the registry's source (Eilbeck, Lomdahl, Scott, "
              "'The discrete self-trapping equation', Physica D 16, 318-338 (1985), doi "
              "10.1016/0167-2789(85)90012-0) could not be obtained. The publisher's page "
              "(sciencedirect.com) answers a plain request for the PDF with HTTP 403; OpenAlex "
              "and Semantic Scholar list no open copy; the first author's page on the equation "
              "(macs.hw.ac.uk/~chris/dst/) cites the paper and offers a bibliography and two "
              "other, later papers, not this one; a search of the U.S. Department of Energy's "
              "report server (osti.gov) for a Los Alamos preprint of it found none. A look-up "
              "of archive snapshots was refused by the session's permission system and was "
              "not tried another way. Texts that state the equation (the author's web page, the "
              "review of Eilbeck and Johansson, arXiv:nlin/0211049, and Sec. 6.2 of the review "
              "read for PM-171) are different texts and were not used. Nothing was implemented; "
              "see REGISTRY_ISSUES 21.D.3.",
}
