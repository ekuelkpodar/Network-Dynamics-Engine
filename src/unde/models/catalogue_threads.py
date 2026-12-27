"""Specification of the discussion-thread growth model of batch B12 (PM-388, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DiscussionThreadRule, ModelSpec, SourceRef
from ._b12 import p, wiring

_T = "tests/verification/test_b12_threads.py::"
_R = wiring("alpha", "beta", "tau", "size", "threads")

THREADS = ModelSpec(
    id="PM-388", name="Discussion-thread growth", engine="E6",
    summary="An online discussion grows one comment at a time. Each new comment replies to "
            "an earlier one, chosen by how many replies it already has (popularity), how "
            "recent it is (novelty, fading by a factor tau per comment) and whether it is "
            "the original post (a bias towards starting new sub-threads). The three "
            "weights, fitted by maximum likelihood, tell platforms apart: Slashdot replies "
            "follow popularity, Wikipedia talk pages follow novelty.",
    rule=DiscussionThreadRule(**_R),
    variants={"no_popularity": DiscussionThreadRule(**_R, form="no_alpha"),
              "no_novelty": DiscussionThreadRule(**_R, form="no_tau"),
              "no_root_bias": DiscussionThreadRule(**_R, form="no_bias")},
    substrates=("none",),
    params=(
        p("alpha", "alpha", "weight of a comment's degree (popularity)", 0.31,
          "0.31, the source's Slashdot estimate (Table 3)", origin="source", upper=100.0),
        p("beta", "beta", "extra attractiveness of the root post (bias)", 10.9,
          "e^2.39 = 10.9, the source's Slashdot estimate (Table 3 gives log beta = 2.39)",
          origin="source", upper=1e6),
        p("tau", "tau", "novelty decay per comment", 0.98,
          "0.98, the source's Slashdot estimate (Table 3)", origin="source", upper=1.0),
        p("size", "N", "nodes per thread, the post included", 207.0,
          "207, the mean Slashdot thread (2,028,518 nodes in 9,820 threads, Table 2)",
          lower=1.0, upper=1e5),
        p("threads", "threads", "number of threads grown", 100.0, "a hundred", lower=1.0,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s11280-012-0162-8",
        implemented_from="V. Gomez, H. J. Kappen, N. Litvak and A. Kaltenbrunner, 'A "
                         "likelihood-based framework for the analysis of discussion threads', "
                         "World Wide Web 16 (2013) 645-675",
        url="https://arxiv.org/abs/1203.0652v1",
        read="full",
        locations="Section 2 (Eqs. 1-5, Table 1) for the model, Eq. 6 and Appendix A for "
                  "the degree tail, Section 3 (Eqs. 7-8, Fig. 3) for maximum likelihood and "
                  "its validation, Tables 2-3 for the data and estimates",
        substitute=False,
        notes="Read from arXiv 1203.0652v1, the authors' manuscript in the journal's template, "
              "posted when the open-access article came out (the publisher's PDF answers "
              "only a bot check). Eq. 8 prints phi(pi_t) where log phi(pi_t) is meant. "
              "Reproduced: Eq. 5 at every step, maximum-likelihood recovery of the "
              "parameters from synthetic threads (Fig. 3) at the Slashdot, Barrapunto and "
              "Meneame estimates, and the 2 + 1/alpha degree tail of the model without "
              "novelty, roughly (local slopes -3.3 and -4.4 against -3 and -4 between "
              "degrees 16 and 32 in threads of 3,000 comments; the law is asymptotic). Not built: the four data sets (Tables 2-3, Figs. 4-9) and the "
              "likelihood-ratio tests between models. Eq. 6 (bounds c1 x^-2 <= P(degree >= "
              "x) <= c2 x^-2 for the full model) is not checked: its constants differ by "
              "orders of magnitude, as the source says.",
    ),
    analytic=("thread_normaliser", "thread_negative_log_likelihood", "fit_thread_model"),
    verification=(
        _T + "test_normaliser_matches_eq_5",
        _T + "test_maximum_likelihood_recovers_the_parameters",
        _T + "test_root_bias_and_novelty_shape_the_threads",
        _T + "test_degree_tail_without_novelty",
    ),
)

THREAD_SPECS = (THREADS,)
