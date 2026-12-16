"""Profiling (capability D01): statistics, data-quality findings and recommendations.

Everything here is descriptive. Tests are reported with their assumptions: Fisher's g
periodicity test runs only on regularly sampled series, correlation p-values are
Benjamini-Hochberg adjusted over all pairs, and the drift measure is a plain difference
of means with no test attached. Expensive analyses are capped (:data:`MAX_PAIR_COLUMNS`
numeric columns, :data:`MAX_SAMPLE_ROWS` rows); what was skipped is listed in
``DataProfile.not_run``, what cannot apply in ``DataProfile.cannot_assess``.
"""

from __future__ import annotations

import math
import random
import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from ..ingestion.readers import LoadedData, infer_dtype
from .records import (
    ColumnProfile,
    CorrelationPair,
    DataProfile,
    Finding,
    NetworkProfile,
    Periodicity,
    Recommendation,
    TimeProfile,
)

#: correlations, VIF, autocorrelation and periodicity use at most this many numeric columns
MAX_PAIR_COLUMNS = 50
#: correlations and VIF use a random sample (seeded) of at most this many rows
MAX_SAMPLE_ROWS = 100_000
#: robust outlier rule: |x - median| > OUTLIER_Z * 1.4826 * MAD
OUTLIER_Z = 3.5
#: |Pearson r| above this between two columns is reported as possible leakage
LEAKAGE_R = 0.999
#: missing fraction above which a column is flagged (serious above 0.5)
HIGH_MISSING = 0.2
#: coefficient of variation of time steps up to which sampling counts as regular
REGULAR_CV = 0.01
#: a step longer than this many median steps is a gap
GAP_FACTOR = 3.0
#: significance level of Fisher's g, Bonferroni-divided by the number of columns tested
PERIODICITY_ALPHA = 0.01
#: variance inflation factor above which collinearity is flagged
VIF_FLAG = 10.0
#: an all-unique column with at least this many values is flagged as identifier-like
ID_MIN_COUNT = 10
MAX_LAG = 10


def _num(x: Any) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------ columns


def _numeric_values(s: pd.Series) -> NDArray[np.float64]:
    return np.asarray(pd.to_numeric(s, errors="coerce"), dtype=np.float64)


def _column_profile(name: str, s: pd.Series) -> ColumnProfile:
    dtype = infer_dtype(s)
    count = int(s.notna().sum())
    missing = int(len(s) - count)
    try:
        unique = int(s.nunique(dropna=True))
    except TypeError:
        unique = int(s.astype(str)[s.notna()].nunique())
    prof = ColumnProfile(name=name, dtype=dtype, count=count, missing=missing, unique=unique)
    if dtype in ("numeric", "integer", "boolean"):
        v = _numeric_values(s.astype(np.float64) if dtype == "boolean" else s)
        inf = np.isinf(v)
        prof.n_infinite = int(inf.sum())
        x = v[np.isfinite(v)]
        if x.size:
            q = np.quantile(x, [0.0, 0.25, 0.5, 0.75, 1.0])
            prof.mean = float(x.mean())
            prof.min, prof.q25, prof.median, prof.q75, prof.max = (float(a) for a in q)
            if x.size >= 2:
                prof.sd = float(x.std(ddof=1))
            if x.size >= 3 and (prof.sd or 0.0) > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    prof.skew = _num(stats.skew(x, bias=False))
            mad = float(np.median(np.abs(x - q[2])))
            if mad > 0:
                prof.n_outliers = int((np.abs(x - q[2]) > OUTLIER_Z * 1.4826 * mad).sum())
    elif dtype in ("categorical", "text"):
        top = s.dropna().astype(str).value_counts().head(5)
        prof.top_values = {str(k): int(v) for k, v in top.items()}
    return prof


def _column_findings(cols: list[ColumnProfile], n_rows: int, time_col: str | None) -> list[Finding]:
    out: list[Finding] = []
    for c in cols:
        frac = c.missing / n_rows if n_rows else 0.0
        if n_rows and c.count == 0:
            out.append(Finding(code="all-missing", severity="serious",
                               message=f"'{c.name}' has no values.", columns=[c.name]))
            continue
        if c.unique == 1:
            out.append(Finding(code="constant", severity="warning",
                               message=f"'{c.name}' takes a single value; it carries no information.",
                               columns=[c.name]))
        if frac > HIGH_MISSING:
            out.append(Finding(code="high-missingness",
                               severity="serious" if frac > 0.5 else "warning",
                               message=f"'{c.name}' is missing in {c.missing} of {n_rows} rows "
                                       f"({100 * frac:.1f}%).", columns=[c.name]))
        elif c.missing:
            out.append(Finding(code="missing-values", severity="info",
                               message=f"'{c.name}' is missing in {c.missing} of {n_rows} rows "
                                       f"({100 * frac:.1f}%).", columns=[c.name]))
        if c.n_infinite:
            out.append(Finding(code="non-finite", severity="warning",
                               message=f"'{c.name}' holds {c.n_infinite} infinite values "
                                       "(left out of the statistics).", columns=[c.name]))
        if c.name != time_col and c.count >= ID_MIN_COUNT and c.missing == 0 \
                and c.unique == c.count and c.dtype in ("integer", "text", "categorical"):
            text = c.dtype != "integer"
            out.append(Finding(
                code="identifier-like", severity="warning" if text else "info",
                message=f"every value of '{c.name}' is different; it looks like an identifier"
                        + ("" if text else " (or a counter)") + " and should not be a model input.",
                columns=[c.name]))
        if c.n_outliers:
            out.append(Finding(code="outliers", severity="info",
                               message=f"'{c.name}' has {c.n_outliers} values more than "
                                       f"{OUTLIER_Z} robust standard deviations (1.4826 x MAD) "
                                       "from its median.", columns=[c.name]))
    return out


# ------------------------------------------------------------ dependence


def _r_and_p(r: float, n: int) -> tuple[float | None, float | None]:
    """A correlation and its two-sided p-value (t test with n - 2 degrees of freedom)."""
    if not math.isfinite(r):
        return None, None
    r = max(-1.0, min(1.0, r))
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    return r, float(2.0 * stats.t.sf(abs(t), n - 2))


def _standardize(v: NDArray[np.float64]) -> NDArray[np.float64] | None:
    sd = float(v.std())
    return None if sd == 0 or not math.isfinite(sd) else (v - v.mean()) / sd


def _correlations(x: NDArray[np.float64], names: list[str]) -> list[CorrelationPair]:
    """Pearson and Spearman correlations of all column pairs, on pairwise-complete rows.

    Columns without missing values are standardized (and ranked) once, so the common case
    costs one dot product; pairs involving missing values are computed on their own rows.
    """
    pairs: list[CorrelationPair] = []
    n_all, k = x.shape
    finite = np.isfinite(x)
    full = finite.all(axis=0)
    z: dict[int, NDArray[np.float64] | None] = {}
    zr: dict[int, NDArray[np.float64] | None] = {}
    for i in (int(c) for c in np.flatnonzero(full)):
        z[i] = _standardize(x[:, i])
        zr[i] = _standardize(stats.rankdata(x[:, i]))
    for i in range(k):
        for j in range(i + 1, k):
            p = CorrelationPair(a=names[i], b=names[j], n=0)
            n: int
            if full[i] and full[j]:
                n = n_all
                a, b, ra, rb = z[i], z[j], zr[i], zr[j]
            else:
                m = finite[:, i] & finite[:, j]
                n = int(m.sum())
                a = _standardize(x[m, i]) if n >= 3 else None
                b = _standardize(x[m, j]) if n >= 3 else None
                ra = _standardize(stats.rankdata(x[m, i])) if a is not None else None
                rb = _standardize(stats.rankdata(x[m, j])) if b is not None else None
            p.n = n
            if n >= 3 and a is not None and b is not None and ra is not None and rb is not None:
                p.pearson_r, p.pearson_p = _r_and_p(float(a @ b) / n, n)
                p.spearman_r, p.spearman_p = _r_and_p(float(ra @ rb) / n, n)
            pairs.append(p)
    for which in ("pearson", "spearman"):
        ps = [getattr(p, f"{which}_p") for p in pairs]
        idx = [i for i, v in enumerate(ps) if v is not None]
        if idx:
            q = stats.false_discovery_control(np.array([ps[i] for i in idx], dtype=np.float64),
                                              method="bh")
            for i, qi in zip(idx, q, strict=True):
                setattr(pairs[i], f"{which}_q", _num(qi))
    return pairs


def _vif(x: NDArray[np.float64], names: list[str]) -> tuple[dict[str, float | None], str | None]:
    rows = np.all(np.isfinite(x), axis=1)
    z = x[rows]
    n, k = z.shape
    if k < 2:
        return {}, "variance inflation factors: fewer than two numeric columns"
    if n <= k + 1:
        return {}, f"variance inflation factors: {n} complete rows for {k} columns"
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    out: dict[str, float | None] = {}
    ones = np.ones((n, 1))
    for j in range(k):
        y = z[:, j]
        a = np.hstack([ones, np.delete(z, j, axis=1)])
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        resid = y - a @ coef
        sst = float(y @ y)
        r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else 1.0
        out[names[j]] = 1.0 / (1.0 - r2) if r2 < 1.0 - 1e-12 else None
    return out, None


def _duplicate_columns(df: pd.DataFrame, cols: list[str]) -> list[tuple[str, str]]:
    buckets: dict[int, list[str]] = {}
    for c in cols:
        try:
            h = int(pd.util.hash_pandas_object(df[c], index=False).to_numpy().sum())
        except TypeError:
            continue
        buckets.setdefault(h, []).append(c)
    out: list[tuple[str, str]] = []
    for group in buckets.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if df[group[i]].equals(df[group[j]]):
                    out.append((group[i], group[j]))
    return out


# --------------------------------------------------------------------- time


def fisher_g_pvalue(g: float, m: int) -> float:
    """P(G >= g) under Gaussian white noise, for ``m`` Fourier frequencies (Fisher 1929).

    The exact alternating sum is used while its terms are small enough to add without
    cancellation; otherwise (only for small g, where p is near 1) the approximation
    ``1 - (1 - (1 - g)^(m-1))^m`` for the maximum of m independent ordinates.
    """
    if not (0.0 < g <= 1.0) or m < 2:
        return 1.0
    jmax = min(m, math.floor(1.0 / g))
    logs = [math.lgamma(m + 1) - math.lgamma(j + 1) - math.lgamma(m - j + 1)
            + (m - 1) * math.log1p(-j * g) for j in range(1, jmax + 1) if j * g < 1.0]
    if logs and max(logs) < math.log(1e10):
        p = sum((-1) ** j * math.exp(lv) for j, lv in enumerate(logs))
    else:
        p = 1.0 - (1.0 - (1.0 - g) ** (m - 1)) ** m
    return float(min(1.0, max(0.0, p)))


def _acf(x: NDArray[np.float64], max_lag: int) -> list[float | None]:
    x = x - x.mean()
    denom = float(x @ x)
    out: list[float | None] = []
    for k in range(1, max_lag + 1):
        if denom <= 0 or x.size <= k + 2:
            out.append(None)
        else:
            out.append(float(x[:-k] @ x[k:]) / denom)
    return out


def _time_profile(df: pd.DataFrame, time_col: str, numeric: list[str], prof: DataProfile) -> None:
    t_raw = df[time_col]
    if pd.api.types.is_datetime64_any_dtype(t_raw):
        t = np.asarray((t_raw - t_raw.min()).dt.total_seconds(), dtype=np.float64)
    else:
        t = _numeric_values(t_raw)
    ok = np.isfinite(t)
    if int(ok.sum()) < 3:
        prof.cannot_assess.append(f"time structure: fewer than three valid values in '{time_col}'")
        return
    order = np.argsort(np.where(ok, t, np.inf), kind="stable")[: int(ok.sum())]
    is_sorted = bool(np.all(np.diff(t[ok]) >= 0))
    ts = t[order]
    dt = np.diff(ts)
    n_dup = int((dt == 0).sum())
    median = float(np.median(dt))
    cv = float(dt.std() / dt.mean()) if dt.mean() > 0 else None
    regular = cv is not None and cv <= REGULAR_CV and n_dup == 0
    gap_idx = np.flatnonzero(dt > GAP_FACTOR * median) if median > 0 else np.array([], dtype=np.int64)
    tp = TimeProfile(column=time_col, n_steps=int(dt.size), median_step=median, step_cv=cv,
                     regular=regular, sorted=is_sorted, n_gaps=int(gap_idx.size),
                     gap_rows=[int(order[i + 1]) for i in gap_idx[:20]])
    if not is_sorted:
        prof.findings.append(Finding(code="time-not-sorted", severity="warning",
                                     message=f"'{time_col}' is not in increasing order; the time "
                                             "analyses sort the rows by it.", columns=[time_col]))
    if n_dup:
        prof.findings.append(Finding(code="duplicate-times", severity="warning",
                                     message=f"{n_dup} rows repeat an earlier time of '{time_col}'.",
                                     columns=[time_col]))
    if gap_idx.size:
        prof.findings.append(Finding(code="gaps", severity="warning",
                                     message=f"{gap_idx.size} steps of '{time_col}' are longer than "
                                             f"{GAP_FACTOR:g} times the median step.",
                                     columns=[time_col]))
    if not regular:
        prof.findings.append(Finding(
            code="irregular-sampling", severity="info",
            message=f"sampling of '{time_col}' is irregular (cv of steps "
                    f"{'undefined' if cv is None else f'{cv:.3g}'}, regular means <= {REGULAR_CV:g}).",
            columns=[time_col]))
    cols = numeric[:MAX_PAIR_COLUMNS]
    if len(numeric) > MAX_PAIR_COLUMNS:
        prof.not_run.append("autocorrelation, periodicity and drift for columns beyond the first "
                            f"{MAX_PAIR_COLUMNS}: " + ", ".join(numeric[MAX_PAIR_COLUMNS:]))
    if not regular:
        why = "duplicate times" if n_dup else f"cv of steps = {'undefined' if cv is None else f'{cv:.3g}'}"
        prof.cannot_assess.append(
            f"periodicity (Fisher's g): sampling of '{time_col}' is irregular ({why}); the test "
            "assumes equally spaced samples")
    tested: list[Periodicity] = []
    for c in cols:
        x_all = _numeric_values(df[c])[order]
        fin = np.isfinite(x_all)
        x = x_all[fin]
        tp.autocorrelation[c] = _acf(x, MAX_LAG) if x.size else [None] * MAX_LAG
        if x.size >= 6 and x.std() > 0:
            third = x.size // 3
            tp.drift[c] = _num((x[-third:].mean() - x[:third].mean()) / x.std(ddof=1))
        else:
            tp.drift[c] = None
        if not regular:
            continue
        if not fin.all():
            prof.cannot_assess.append(f"periodicity (Fisher's g) of '{c}': it has missing values, "
                                      "so its samples are not equally spaced")
            continue
        if x.size < 16 or x.std() == 0:
            prof.cannot_assess.append(f"periodicity (Fisher's g) of '{c}': fewer than 16 values "
                                      "or a constant series")
            continue
        n = x.size
        idx = np.arange(n, dtype=np.float64)
        slope, intercept = np.polyfit(idx, x, 1)
        resid = x - (slope * idx + intercept)
        m = (n - 1) // 2
        spec = np.abs(np.fft.rfft(resid)[1:m + 1]) ** 2
        total = float(spec.sum())
        if total <= 0:
            continue
        k = int(np.argmax(spec))
        g = float(spec[k]) / total
        tested.append(Periodicity(column=c, g=g, p_value=fisher_g_pvalue(g, m),
                                  period=n * median / (k + 1)))
    alpha = PERIODICITY_ALPHA / max(1, len(tested))
    for p in tested:
        p.significant = p.p_value is not None and p.p_value < alpha
        if p.significant:
            prof.findings.append(Finding(
                code="periodicity", severity="info",
                message=f"'{p.column}' has a periodic component with period about {p.period:.4g} "
                        f"(Fisher's g = {p.g:.3g}, p = {p.p_value:.2g}; linear trend removed).",
                columns=[p.column]))
    tp.periodicity = tested
    for c, d in tp.drift.items():
        if d is not None and abs(d) > 1.0:
            prof.findings.append(Finding(
                code="drift", severity="info",
                message=f"the mean of '{c}' in the last third differs from the first third by "
                        f"{d:.3g} standard deviations (descriptive; not a test).", columns=[c]))
    prof.time = tp


# ------------------------------------------------------------------- tables


def _profile_frame(data: LoadedData, prof: DataProfile, seed: int) -> None:
    df = data.frame
    assert df is not None
    time_col = data.schema.time_column
    prof.columns = [_column_profile(str(c), df[c]) for c in df.columns]
    prof.findings += _column_findings(prof.columns, len(df), time_col)
    if 0 < len(df) < 20:
        prof.findings.append(Finding(code="few-rows", severity="warning",
                                     message=f"only {len(df)} rows; statistics and any fitted "
                                             "model will be very uncertain."))
    numeric = [c.name for c in prof.columns
               if c.dtype in ("numeric", "integer") and c.name != time_col
               and c.unique > 1 and c.count >= 3]
    use = numeric[:MAX_PAIR_COLUMNS]
    if len(numeric) > MAX_PAIR_COLUMNS:
        prof.not_run.append(f"correlations and VIF for columns beyond the first {MAX_PAIR_COLUMNS}: "
                            + ", ".join(numeric[MAX_PAIR_COLUMNS:]))
    sample = df
    if len(df) > MAX_SAMPLE_ROWS:
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(len(df), size=MAX_SAMPLE_ROWS, replace=False))
        sample = df.iloc[rows]
        prof.findings.append(Finding(code="sampled", severity="info",
                                     message=f"correlations and VIF use a random sample of "
                                             f"{MAX_SAMPLE_ROWS} of {len(df)} rows (seed {seed})."))
    leak_pairs: set[tuple[str, str]] = set()
    if len(use) >= 2:
        x = np.column_stack([_numeric_values(sample[c]) for c in use])
        x[~np.isfinite(x)] = np.nan
        prof.correlations = _correlations(x, use)
        for p in prof.correlations:
            if p.pearson_r is not None and abs(p.pearson_r) > LEAKAGE_R:
                leak_pairs.add((p.a, p.b))
                prof.findings.append(Finding(
                    code="leakage", severity="serious",
                    message=f"'{p.b}' is (nearly) a linear function of '{p.a}' (r = {p.pearson_r:.6f}); "
                            "if one of them is the target, the other leaks it, and as inputs they "
                            "are redundant.", columns=[p.a, p.b]))
        vif, why = _vif(x, use)
        prof.vif = vif
        if why:
            prof.cannot_assess.append(why)
        high = [k for k, v in vif.items() if v is None or v > VIF_FLAG]
        if high:
            prof.findings.append(Finding(code="multicollinearity", severity="warning",
                                         message=f"variance inflation factor above {VIF_FLAG:g} for "
                                                 + ", ".join(high) + ".", columns=high))
    else:
        prof.cannot_assess.append("correlations and VIF: fewer than two non-constant numeric columns")
    for a, b in _duplicate_columns(df, [str(c) for c in df.columns]):
        if (a, b) in leak_pairs or (b, a) in leak_pairs:
            continue
        leak_pairs.add((a, b))
        prof.findings.append(Finding(code="leakage", severity="serious",
                                     message=f"'{b}' is identical to '{a}'.", columns=[a, b]))
    if time_col is not None:
        _time_profile(df, time_col, numeric, prof)


def _profile_array(data: LoadedData, prof: DataProfile) -> None:
    arr = data.array
    assert arr is not None
    flat = pd.Series(arr.reshape(-1))
    prof.columns = [_column_profile("values", flat)]
    prof.findings += _column_findings(prof.columns, int(flat.size), None)
    prof.cannot_assess.append(f"correlations, VIF and time structure: the data is an array of shape "
                              f"{tuple(arr.shape)} with no named columns")


# ------------------------------------------------------------------ networks


def _profile_network(data: LoadedData, prof: DataProfile, seed: int) -> None:
    import igraph as ig

    g = data.graph
    assert g is not None
    n = g.n_nodes
    a = g.to_scipy().tocoo()
    src, dst = a.row.astype(np.int64), a.col.astype(np.int64)
    w = a.data.astype(np.float64)
    if not g.directed:
        keep = src < dst
        src, dst, w = src[keep], dst[keep], w[keep]
    weighted = g.weights is not None
    graph = ig.Graph(n=n, edges=np.column_stack([src, dst]).tolist(), directed=g.directed)
    if weighted:
        graph.es["weight"] = w.tolist()
    m = graph.ecount()
    pairs = n * (n - 1) if g.directed else n * (n - 1) / 2
    comps = graph.connected_components(mode="weak")
    sizes = sorted(comps.sizes(), reverse=True)
    deg = np.asarray(graph.degree(), dtype=np.float64)
    und = graph.copy()
    if g.directed:
        und.to_undirected(mode="collapse", combine_edges="sum" if weighted else "first")
    np_ = NetworkProfile(
        n_nodes=n, n_edges=m, directed=g.directed, weighted=weighted,
        density=m / pairs if pairs else None, n_components=len(sizes),
        largest_component=sizes[0] if sizes else 0, n_isolated=int((deg == 0).sum()),
        degree_mean=float(deg.mean()) if n else None,
        degree_sd=float(deg.std(ddof=1)) if n > 1 else None,
        degree_min=float(deg.min()) if n else None, degree_max=float(deg.max()) if n else None,
        average_clustering=_num(und.transitivity_avglocal_undirected(mode="zero")) if n else None,
        degree_assortativity=_num(graph.assortativity_degree(directed=g.directed)) if m else None,
    )
    if m:
        ig.set_random_number_generator(random.Random(seed))
        try:
            comm = und.community_multilevel(weights="weight" if weighted else None)
        finally:
            ig.set_random_number_generator(random)
        np_.n_communities = len(comm)
        np_.modularity = _num(comm.modularity)
        np_.community_sizes = sorted(comm.sizes(), reverse=True)
        np_.community_method = (f"Louvain (igraph community_multilevel on the undirected view, "
                                f"vertex order from random.Random({seed}))")
    else:
        prof.cannot_assess.append("communities: the network has no edges")
    prof.network = np_
    if np_.n_components > 1:
        prof.findings.append(Finding(code="disconnected", severity="info",
                                     message=f"the network has {np_.n_components} components; the "
                                             f"largest has {np_.largest_component} of {n} nodes."))
    if np_.n_isolated:
        prof.findings.append(Finding(code="isolated-nodes", severity="info",
                                     message=f"{np_.n_isolated} nodes have no links."))
    for note in data.schema.notes:
        if "self-loop" in note or "duplicate edge" in note:
            prof.findings.append(Finding(code="graph-cleaned", severity="info", message=note + "."))


# ---------------------------------------------------------- recommendations


def _statuses() -> dict[str, str]:
    try:
        from ..discovery.catalogue import catalogue

        return {s.id: s.status for s in catalogue()}
    except Exception:  # a broken optional engine must not break profiling
        return {}


def _recommend(prof: DataProfile, time_col: str | None) -> None:
    status = _statuses()

    def rec(text: str, engine: str | None) -> None:
        avail = engine is None or status.get(engine) == "implemented"
        prof.recommendations.append(Recommendation(text=text, engine_id=engine, available=avail))

    codes = {f.code for f in prof.findings}
    flagged = {c for f in prof.findings
               if f.code in ("identifier-like", "constant", "all-missing", "leakage")
               for c in f.columns}
    candidates = [c.name for c in prof.columns if c.dtype in ("numeric", "integer")
                  and c.name != time_col and c.unique > 1 and c.name not in flagged]
    if "leakage" in codes:
        rec("Drop one column of each leaking or duplicate pair before fitting any model.", None)
    if codes & {"high-missingness", "all-missing"}:
        rec("Decide how to handle the heavily missing columns (drop, or impute and say so) "
            "before modelling.", None)
    if prof.kind in ("table", "time-series") and len(candidates) >= 2:
        rec(f"D11 symbolic regression: look for a closed-form equation for '{candidates[-1]}' "
            "(the last numeric column; choose the target that matters) from the other numeric "
            "columns.", "D11")
    if prof.kind == "table" and len(candidates) >= 2:
        rec("D02 dependence analysis: partial correlations and mutual information beyond the "
            "pairwise correlations here.", "D02")
    if prof.kind == "time-series" and candidates:
        rec("D12 system identification: identify dx/dt = f(x) for the numeric columns over "
            f"'{time_col}'.", "D12")
        if "irregular-sampling" in codes:
            rec("Sampling is irregular: use methods that accept uneven steps, or resample and "
                "say so.", None)
        if "periodicity" in codes:
            rec("D06 time-series decomposition: separate the periodic component from trend and "
                "remainder.", "D06")
        if "drift" in codes:
            rec("D04 change-point detection: test whether the level shift is abrupt.", "D04")
    if prof.kind == "network":
        rec("D16 community and structure inference: model the community structure beyond "
            "Louvain's partition.", "D16")
        rec("D14 network dynamics discovery: needs node time series on this network.", "D14")


# --------------------------------------------------------------------- entry


def profile(data: LoadedData, *, seed: int = 0) -> DataProfile:
    """Profile loaded data: statistics, findings, and recommended next steps.

    ``seed`` fixes the row sample used for correlations on large tables and the vertex
    order of the Louvain community search, so a profile is reproducible.
    """
    if data.kind == "network":
        g = data.graph
        assert g is not None
        prof = DataProfile(kind="network", n_rows=g.n_edges, n_columns=0)
        _profile_network(data, prof, seed)
    elif data.frame is not None:
        prof = DataProfile(kind=data.kind, n_rows=len(data.frame), n_columns=len(data.frame.columns))
        _profile_frame(data, prof, seed)
    elif data.array is not None:
        prof = DataProfile(kind=data.kind, n_rows=int(data.array.shape[0]) if data.array.ndim else 1,
                           n_columns=0)
        _profile_array(data, prof)
    else:
        raise ValueError("nothing to profile: the data has no frame, graph or array")
    _recommend(prof, data.schema.time_column)
    return prof
