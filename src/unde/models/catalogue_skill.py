"""Specification of Henrich's skill transmission model of batch B12 (PM-334, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SkillTransmissionRule, SourceRef
from ._b12 import p, wiring

_T = "tests/verification/test_b12_skill.py::"
_R = wiring("alpha", "beta", "learners", "vertical_share", "initial", "generations")

SKILL = ModelSpec(
    id="PM-334", name="Demographic skill-transmission model", engine="E6",
    summary="Each generation learns a skill by copying the most skilled person of the last "
            "one, but copies are usually a little worse than the original and only now and "
            "then better. The more people there are to learn from, the likelier a lucky "
            "copy, so a large, well-connected population builds up skill while a small or "
            "cut-off one slowly loses it: Henrich's account of the technological losses in "
            "Tasmania after the island was cut off from Australia.",
    rule=SkillTransmissionRule(**_R),
    variants={"logistic": SkillTransmissionRule(**_R, noise="logistic")},
    substrates=("none",),
    params=(
        p("alpha", "alpha", "how much worse than the model a copy is, at the mode", 8.0,
          "eight, a hard-to-learn skill (with beta = 1 the threshold N* is about 1,700, "
          "between the source's 1,000 and 4,000 for complex skills, Fig. 3)", lower=0.0,
          upper=1e4),
        p("beta", "beta", "spread of the copying errors", 1.0, "one", lower=1e-9, upper=1e4),
        p("learners", "N", "pool of social learners", 4000.0,
          "4,000, the source's pool before the drop to 1,000 (Fig. 3)", origin="source",
          lower=1.0, upper=1e7),
        p("vertical_share", "p", "share of learners who copy the most skilled rather than a "
          "parent (1 in the basic model)", 1.0,
          "one, the basic model; below 1 adds vertical transmission (Eq. 4)", upper=1.0),
        p("initial", "z_0", "skill the first generation copies from", 0.0, "zero; only "
          "changes matter", lower=-1e9, upper=1e9),
        p("generations", "generations", "generations simulated", 200.0, "two hundred",
          lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/4128416",
        implemented_from="J. Henrich, 'Demography and cultural evolution: how adaptive "
                         "cultural processes can produce maladaptive losses: the Tasmanian "
                         "case', American Antiquity 69 (2004) 197-214",
        url="https://doi.org/10.2307/4128416",
        read="full",
        locations="Fig. 1 and Eqs. 2-3 for the model and its threshold, Figs. 2-3 for the "
                  "drop in N, Eq. 4 for vertical transmission, Appendices A-C for the "
                  "derivation and the logistic check (Eqs. A1-A9)",
        substitute=False,
        notes="Read from a scan of the published article (gwern.net), whose text layer runs "
              "the two columns together; the author's final manuscript of 19 January 2004 "
              "was used only to read the garbled passages and equations, which agree. The "
              "source derives Eq. 2 analytically and runs no simulation; here the learners "
              "are simulated one by one. Reproduced: Eq. 2 (mean change per generation "
              "-alpha + beta(eps + ln N)), the threshold of Eq. 3 and the drop from 4,000 to "
              "1,000 learners turning gain into loss, and the logistic result of Appendix C "
              "(-alpha + beta(psi(N) + eps)). Gap: in the vertical variant, where learners "
              "copy a parent (a random member of the last generation, with the same copying "
              "error) a share 1 - p of the time, gain and loss keep their signs far from the "
              "threshold but the rate is not p times Eq. 2 (1.5 against 1.09 at N = 100, "
              "alpha = 3, p = 0.5): Eq. 4 treats the population as staying Gumbel, which "
              "parent copying breaks.",
    ),
    analytic=("skill_change_rate", "critical_learners", "skill_change_rate_logistic"),
    verification=(
        _T + "test_mean_skill_changes_by_eq_2",
        _T + "test_threshold_of_eq_3_and_the_tasmanian_drop",
        _T + "test_logistic_errors_follow_appendix_c",
        _T + "test_vertical_transmission_keeps_the_regimes",
    ),
)

SKILL_SPECS = (SKILL,)
