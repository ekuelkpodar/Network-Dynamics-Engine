"""Specification of the BitTorrent fluid model of batch B10 (PM-406,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import BitTorrentRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_bittorrent.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "arrival", "upload", "download", "abort", "seed_departure", "efficiency", "pieces",
    "max_peers", "start_downloaders", "start_seeds", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


BITTORRENT = ModelSpec(
    id="PM-406", name="BitTorrent fluid model", engine="E4",
    summary="Peers downloading a file also serve the pieces they already hold, so a swarm's "
            "capacity grows with its own crowd. The average download time turns out not to "
            "depend on how fast people arrive at all: it is set by one bottleneck, either a "
            "peer's own download link or the sharing among downloaders, whichever is slower.",
    rule=BitTorrentRule(**_R),
    variants={"fluctuations": BitTorrentRule(**_R, fluctuations=True),
              "piece-sharing": BitTorrentRule(**_R, piece_sharing=True)},
    substrates=("none",),
    params=(
        _p("arrival", "lambda", "rate at which peers arrive wanting the file", 20.0,
           "twenty arrivals a unit of time, large enough that the fluid model is a fair "
           "description of a real swarm, which the source says needs many peers", unit="1/time",
           upper=1e9),
        _p("upload", "mu", "files a peer could upload in a unit of time", 2.0,
           "a peer can send the whole file twice in a unit of time; the source fixes no value, "
           "and the file size is scaled to one", unit="1/time", upper=1e6),
        _p("download", "c", "files a peer could download in a unit of time", 6.0,
           "three times the upload bandwidth, the asymmetry the source points to in DSL and "
           "cable connections", unit="1/time", upper=1e6),
        _p("abort", "theta", "rate at which downloaders give up", 0.1,
           "a twentieth of the download rate, so a few per cent of peers leave unfinished",
           unit="1/time", upper=1e6),
        _p("seed_departure", "gamma", "rate at which seeds leave", 4.0,
           "seeds stay a quarter of a unit of time, which leaves the sharing between "
           "downloaders as the bottleneck, the case the source treats first", unit="1/time",
           lower=1e-9, upper=1e6),
        _p("efficiency", "eta", "share of its bandwidth a downloader can actually give away",
           0.985, "Eq. 7 with four hundred pieces and one connection; the source argues this is "
                  "close to one for any real file, and it rises with the number of connections",
           origin="source", upper=1.0),
        _p("pieces", "N", "pieces the file is cut into", 400.0,
           "a file of a hundred megabytes in the source's 256 kB pieces", origin="source",
           lower=2.0, upper=1e7),
        _p("max_peers", "K", "most downloaders a peer connects to", 40.0,
           "K = 40, the source's typical maximum number of connections", origin="source",
           lower=1.0, upper=1e5),
        _p("start_downloaders", "x(0)", "downloaders at the start", 1.0,
           "one peer, so the run shows the swarm filling up", upper=1e9),
        _p("start_seeds", "y(0)", "seeds at the start", 1.0,
           "the one peer that published the file", upper=1e9),
        _p("step", "dt", "integration step", 0.001,
           "a thousandth of a unit of time, short against the quarter unit a seed stays",
           unit="time", upper=100.0),
        _p("block", "block", "time between recorded rows", 0.05,
           "twenty rows per unit of time", unit="time", upper=1000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/1015467.1015508",
        implemented_from="D. Qiu and R. Srikant, 'Modeling and performance analysis of "
                         "BitTorrent-like peer-to-peer networks', ACM SIGCOMM Computer "
                         "Communication Review 34 (2004) 367-378, the copy on the Cornell "
                         "course pages",
        url="https://www.cs.cornell.edu/people/egs/714-spring05/bt-analysis.pdf",
        read="full",
        locations="Section 3 for the fluid model (Eq. 1), Section 3.1 for the equilibrium and "
                  "the download time (Eqs. 2-6), Section 3.2 for the sharing efficiency (Eq. 7), "
                  "Section 3.3 for the local stability (Eqs. 8-11) and Section 3.4 for the "
                  "Gaussian fluctuation (Eqs. 12-14)",
        notes="The fluid model, the equilibrium and download time of Eqs. 5-6, the efficiency of "
              "Eq. 7, both Jacobians and their eigenvalues, and the Ornstein-Uhlenbeck "
              "fluctuation with its Lyapunov covariance are built. The source gives no numerical "
              "example for this part, so the bandwidths, arrival rate and departure rates are "
              "chosen; every result checked here is an identity between the run and the source's "
              "own formulae. Section 4 on the incentive mechanism and the game between peers, "
              "and Section 5 on free-riding under optimistic unchoking, are not built.",
    ),
    analytic=("bittorrent_rate", "bittorrent_dies", "bittorrent_upload_limited",
              "bittorrent_equilibrium", "bittorrent_download_time", "bittorrent_piece_miss",
              "bittorrent_efficiency", "bittorrent_jacobian", "bittorrent_eigenvalues",
              "bittorrent_noise", "bittorrent_variance"),
    verification=(
        _T + "test_the_swarm_settles_where_the_formula_says",
        _T + "test_the_download_time_does_not_depend_on_the_arrival_rate",
        _T + "test_which_bandwidth_is_the_bottleneck",
        _T + "test_a_swarm_without_sharing_dies_when_its_seeds_leave_quickly",
        _T + "test_the_sharing_efficiency_of_equation_seven",
        _T + "test_the_equilibrium_is_locally_stable",
        _T + "test_the_fluctuation_matches_its_lyapunov_variance",
    ),
)

BITTORRENT_SPECS = (BITTORRENT,)
