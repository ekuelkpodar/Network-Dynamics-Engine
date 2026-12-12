import { useEffect, useMemo, useState } from "react";
import { Button } from "react-aria-components";
import { fmt, get, post, resultTitle, send, when, type EarlyWarning, type Extremes, type ResultDetail, type ResultMeta } from "../api";
import { baseOption, Chart, type EOption } from "../components/Chart";
import { Check, Num, Pick } from "../components/ui";
import { cssVar, SLOT_LETTER, stateColor, stateName, useApp } from "../state";
import { histogram, Reproduce, scalarLabel, STOP_TEXT } from "./LiveRun";

const legend = () => ({ top: 0, left: 0, icon: "roundRect", itemWidth: 12, itemHeight: 4, textStyle: { color: cssVar("--text"), fontSize: 12 } });
export const SERIES_NAME: Record<string, string> = { min: "Lowest node", max: "Highest node", std: "Spread (standard deviation)", sum: "Total over nodes" };
export const seriesName = (k: string): string => SERIES_NAME[k] ?? stateName(k);
const INDICATOR: Record<string, string> = { variance: "Variance", autocorrelation: "Lag-1 autocorrelation", skewness: "Skewness" };

function pct(v: number): string {
  return `${fmt(100 * v, 3)} %`;
}

// ------------------------------------------------------------------ single run
function EarlyWarningCard({ result, names }: { result: ResultDetail; names: string[] }) {
  const [series, setSeries] = useState(names.includes("I") ? "I" : names[0]!);
  const [windowPct, setWindowPct] = useState<number | null>(50);
  const [until, setUntil] = useState<number | null>(null);
  const [data, setData] = useState<EarlyWarning | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const compute = async () => {
    setBusy(true);
    setError("");
    try {
      setData(await post<EarlyWarning>(`/api/results/${result.id}/early-warning`, { series, window: (windowPct ?? 50) / 100, until, n_surrogates: 200 }));
    } catch (e) {
      setData(null);
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const tl = result.time_label ?? "Time";
  return (
    <details className="more card">
      <summary>Early-warning indicators</summary>
      <div className="stack">
        <p className="small muted">
          A system close to a tipping point recovers slowly from disturbances, which shows as rising variance and rising autocorrelation in its fluctuations.
          The series is detrended, the indicators are computed in a sliding window, and their trend is compared with 200 artificial series that have the same overall variance and memory but no approaching transition.
          Use the part of the run before any transition. A rising indicator is a warning, not a forecast.
        </p>
        <div className="cols two">
          <Pick label="Series" value={series} onChange={setSeries} options={names.map((n) => ({ id: n, label: seriesName(n) }))} />
          <Num label="Window (% of the series)" value={windowPct} onChange={setWindowPct} min={10} max={90} step={5} />
          <Num label={`Use the run up to ${tl.toLowerCase()} (empty: all)`} value={until} onChange={setUntil} min={0} />
        </div>
        <div className="row"><Button className="btn primary" isDisabled={busy} onPress={compute}>{busy ? "Computing…" : "Compute indicators"}</Button></div>
        {error && <p className="note bad">{error}</p>}
        {data && (
          <>
            <table className="plain num">
              <thead><tr><th>Indicator</th><th className="r">Trend (Kendall τ)</th><th className="r">Chance of a trend this strong without a transition</th><th>Reading</th></tr></thead>
              <tbody>
                {Object.keys(INDICATOR).map((k) => {
                  const tau = data.tau[k] ?? null, p = data.p_value[k] ?? null;
                  const reading = tau === null || p === null ? "not defined" : p < 0.05 && tau > 0 ? "rising more than chance explains" : "no trend beyond chance";
                  return <tr key={k}><td>{INDICATOR[k]}</td><td className="r">{fmt(tau, 2)}</td><td className="r">{p === null ? "–" : pct(p)}</td><td>{reading}</td></tr>;
                })}
              </tbody>
            </table>
            {Object.keys(INDICATOR).map((k) => (
              <div key={k}>
                <h4>{INDICATOR[k]} in a sliding window</h4>
                <Chart
                  deps={[data, k]} label={`${INDICATOR[k]} of ${seriesName(series)} against ${tl.toLowerCase()}`}
                  table={{ head: [tl, INDICATOR[k]!], rows: data.t_indicator.map((t, i) => [fmt(t), fmt(data.indicators[k]![i] ?? null)]) }}
                  build={() => {
                    const base = baseOption() as Record<string, any>;
                    return {
                      ...base, grid: { ...base.grid, top: 10 },
                      xAxis: { ...base.xAxis, type: "value", name: `${tl} (end of window)`, min: data.t[0], max: data.t[data.t.length - 1] },
                      yAxis: { ...base.yAxis, type: "value", name: INDICATOR[k], scale: true },
                      series: [{ type: "line", showSymbol: false, lineStyle: { width: 2 }, color: cssVar("--series-blue"), data: data.t_indicator.map((t, i) => [t, data.indicators[k]![i]]) }],
                    };
                  }}
                />
              </div>
            ))}
          </>
        )}
      </div>
    </details>
  );
}

function SingleView({ result }: { result: ResultDetail }) {
  const series = result.series ?? {};
  const t = result.t ?? [];
  const states = Array.isArray(result.scalars["states"]) ? (result.scalars["states"] as string[]) : null;
  const isValues = !states && "min" in series && "max" in series;
  // quantities with different units (models without a network) get one chart each
  const separate = !states && !isValues;
  // with node states: the node counts share one chart; every other recorded quantity gets its own
  const names = states ? [...states, "largest component"].filter((k) => k in series) : Object.keys(series).filter((k) => k !== "sum");
  const others = states ? Object.keys(series).filter((k) => !names.includes(k)) : [];
  const tl = result.time_label ?? "Time";
  const buildOne = (n: string) => (): EOption => {
    const base = baseOption() as Record<string, any>;
    return {
      ...base,
      xAxis: { ...base.xAxis, type: "value", name: tl, min: 0 },
      yAxis: { ...base.yAxis, type: "value" },
      series: [{ name: seriesName(n), type: "line", showSymbol: false, lineStyle: { width: 2 }, sampling: "lttb", color: cssVar("--series-blue"), data: t.map((x, j) => [x, series[n]![j]]) }],
    };
  };
  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const other = [cssVar("--series-blue"), cssVar("--series-orange"), cssVar("--series-aqua")];
    return {
      ...base, grid: { ...base.grid, top: 34 }, legend: legend(),
      xAxis: { ...base.xAxis, type: "value", name: tl, min: 0 },
      yAxis: { ...base.yAxis, type: "value", name: states ? "Nodes" : "Value on a node", scale: !states },
      series: names.map((n, i) => ({
        name: seriesName(n), type: "line", showSymbol: false, lineStyle: { width: 2, type: states && !states.includes(n) ? "dashed" : "solid" }, sampling: "lttb",
        color: states ? stateColor(n, states.includes(n) ? states.indexOf(n) : i) : other[i % 3], data: t.map((x, j) => [x, series[n]![j]]),
      })),
    };
  };
  return (
    <>
      {(separate ? names : []).map((n, i) => (
        <div key={n} className="card">
          <h3>{seriesName(n)} over time</h3>
          <Chart build={buildOne(n)} deps={[result.id, n]} label={`${seriesName(n)} against ${tl.toLowerCase()}`}
            table={{ head: [tl, seriesName(n)], rows: t.map((x, j) => [fmt(x), fmt(series[n]![j])]) }} />
          {i === names.length - 1 && <p className="small muted">{STOP_TEXT[result.stop_reason ?? ""] ?? ""} One point per frame of the live run.</p>}
        </div>
      ))}
      {!separate && names.length > 0 && <div className="card">
        <h3>{states ? "Nodes in each state over time" : "Range of node values over time"}</h3>
        <Chart build={build} deps={[result.id]} label={`${names.map(seriesName).join(", ")} against ${tl.toLowerCase()}`}
          table={{ head: [tl, ...names.map(seriesName)], rows: t.map((x, j) => [fmt(x), ...names.map((n) => fmt(series[n]![j]))]) }} />
        <p className="small muted">{STOP_TEXT[result.stop_reason ?? ""] ?? ""} One point per frame of the live run.</p>
      </div>}
      {others.map((n) => (
        <div key={n} className="card">
          <h3>{seriesName(n)} over time</h3>
          <Chart build={buildOne(n)} deps={[result.id, n]} label={`${seriesName(n)} against ${tl.toLowerCase()}`}
            table={{ head: [tl, seriesName(n)], rows: t.map((x, j) => [fmt(x), fmt(series[n]![j])]) }} />
        </div>
      ))}
      <div className="card">
        <h3>Result</h3>
        <div className="stats">
          {Object.entries(result.scalars).filter(([k, v]) => typeof v === "number" && k !== "n_nodes").map(([k, v]) => (
            <div key={k} className="stat"><div className="v">{fmt(v as number)}</div><div className="k">{scalarLabel(k)}</div></div>
          ))}
        </div>
      </div>
      {t.length >= 60 && <EarlyWarningCard result={result} names={Object.keys(series)} />}
    </>
  );
}

// ------------------------------------------------------------------ ensemble
function TailCard({ result, metric, values }: { result: ResultDetail; metric: string; values: number[] }) {
  const [data, setData] = useState<Extremes | null>(null);
  const [error, setError] = useState("");
  const [boot, setBoot] = useState(0);
  const [busy, setBusy] = useState(false);
  const [exceed, setExceed] = useState<number | null>(null);
  const [logAxes, setLogAxes] = useState(true);
  useEffect(() => { setBoot(0); setExceed(null); }, [result.id, metric]);
  useEffect(() => {
    const ctl = new AbortController();
    setBusy(true);
    setError("");
    post<Extremes>(`/api/results/${result.id}/extremes`, { scalar: metric, n_boot: boot, exceed }, ctl.signal)
      .then((d) => { setData(d); setBusy(false); })
      .catch((e: Error) => { if (e.name !== "AbortError") { setError(e.message); setBusy(false); } });
    return () => ctl.abort();
  }, [result.id, metric, boot, exceed]);
  const name = scalarLabel(metric);
  const positive = data ? data.min > 0 : false;
  const useLog = logAxes && positive && data !== null && data.max > data.min;
  const tail = data?.tail;
  const buildCcdf = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const d = data!;
    const pts = d.ccdf.x.map((x, i) => [x, d.ccdf.p[i]!]);
    const series: any[] = [{ name: "These runs", type: "line", step: "start", showSymbol: false, lineStyle: { width: 2 }, color: cssVar("--series-blue"), data: pts }];
    if (tail && !tail.error) {
      series.push({ name: "Fitted power-law tail", type: "line", showSymbol: false, lineStyle: { width: 2, type: "dashed" }, color: cssVar("--series-orange"), data: tail.line.x.map((x, i) => [x, tail.line.p[i]!]) });
    }
    const type = useLog ? "log" : "value";
    return {
      ...base, grid: { ...base.grid, top: 34, left: 64 }, legend: legend(),
      tooltip: { ...base.tooltip, valueFormatter: (v: number) => fmt(v, 3) },
      xAxis: { ...base.xAxis, type, name, scale: true },
      yAxis: { ...base.yAxis, type, name: "Share of runs at least this large", nameGap: 50, max: 1, ...(useLog ? { min: 10 ** Math.floor(Math.log10(1 / d.n)) } : { min: 0 }) },
      series,
    };
  };
  const hist = useMemo(() => histogram(values, 40), [values]);
  const buildHist = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const w = hist.edges.length > 1 ? hist.edges[1]! - hist.edges[0]! : 1;
    return {
      ...base,
      tooltip: { ...base.tooltip, formatter: (items: any[]) => { const i = items[0].dataIndex as number; const a = hist.edges[i]!, b = hist.edges[i + 1]!; const r = hist.integer && w === 1 ? fmt(a) : `${fmt(a)} to ${fmt(hist.integer ? b - 1 : b)}`; return `${name}: ${r}<br/>${items[0].value[1]} realisations`; } },
      xAxis: { ...base.xAxis, type: "value", name, scale: true },
      yAxis: { ...base.yAxis, type: "value", name: "Realisations", minInterval: 1 },
      series: [{ type: "bar", data: hist.counts.map((c, i) => [(hist.edges[i]! + hist.edges[i + 1]!) / 2, c]), color: cssVar("--series-blue"), barMaxWidth: 24, barCategoryGap: "8%", itemStyle: { borderRadius: [4, 4, 0, 0] } }],
    };
  };
  const nNodes = result.n_nodes;
  const bounded = metric === "cascade_size" || metric.startsWith("final_") || (metric.startsWith("peak_") && !metric.startsWith("peak_time"));
  return (
    <>
      <div className="card">
        <h3>Spread of outcomes</h3>
        <Chart build={buildHist} deps={[result.id, metric, values.length]} label={`Histogram of ${name} over ${values.length} realisations`}
          table={{ head: [name, "Realisations"], rows: hist.counts.map((c, i) => [`${fmt(hist.edges[i]!)} to ${fmt(hist.edges[i + 1]!)}`, c]) }} />
      </div>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h3>How often are outcomes at least this large?</h3>
          {positive && <Check checked={logAxes} onChange={setLogAxes}>Logarithmic axes</Check>}
        </div>
        {error && <p className="note bad">{error}</p>}
        {data && (
          <Chart tall build={buildCcdf} deps={[data, useLog]} label={`Share of runs with ${name} at least x`}
            table={{ head: [name, "Share of runs at least this large"], rows: data.ccdf.x.map((x, i) => [fmt(x), fmt(data.ccdf.p[i]!, 3)]) }} />
        )}
        {!positive && data && <p className="small muted">Some values are zero, so logarithmic axes are not available for this quantity.</p>}
        <div className="cols two" style={{ alignItems: "end" }}>
          <Num label={`Share of runs with ${name.toLowerCase()} at least`} value={exceed} onChange={setExceed} help="Type a level to count the runs that reach it." />
          {data?.exceed && (
            <p role="status">
              <b>{fmt(data.exceed.n_hits)} of {fmt(data.exceed.n)}</b> runs ({pct(data.exceed.estimate)}).
              With this many runs the true share is between {pct(data.exceed.interval[0])} and {pct(data.exceed.interval[1])} (95 % interval).
            </p>
          )}
        </div>
      </div>
      <div className="card">
        <h3>Is the tail a power law?</h3>
        {busy && !data && <p className="muted">Fitting…</p>}
        {tail?.error && <p className="note info">No tail fit: {tail.error}.</p>}
        {tail && !tail.error && (
          <div className="stack tight">
            <p>
              Best fit: exponent <b>α = {fmt(tail.alpha, 3)}</b> (standard error {fmt(tail.alpha_se, 2)}{tail.alpha_ci ? `; 95 % interval ${fmt(tail.alpha_ci[0], 3)} to ${fmt(tail.alpha_ci[1], 3)}, including the uncertainty in where the tail starts` : ""}),
              on the <b>{fmt(tail.n_tail)}</b> of {fmt(tail.n)} values at or above <b>{fmt(tail.xmin)}</b>
              {tail.xmin_ci ? ` (start of the tail between ${fmt(tail.xmin_ci[0])} and ${fmt(tail.xmin_ci[1])})` : ""}.
            </p>
            {tail.n_tail < 0.05 * tail.n && <p className="note warn">The fitted tail holds less than 5 % of the runs. A fit that retreats this far usually means the bulk of the distribution is not a power law.</p>}
            {tail.p_value !== null ? (
              <p className={`note ${tail.p_value < 0.1 ? "warn" : "info"}`}>
                Goodness of fit: p {tail.p_value === 0 ? `< ${fmt(1 / tail.n_boot, 1)}` : `= ${fmt(tail.p_value, 2)}`} from {tail.n_boot} synthetic samples.{" "}
                {tail.p_value < 0.1 ? "A power law is ruled out for this tail (p below 0.1)." : "A power law is not ruled out. That is not proof: other distributions may fit as well, see below."}
              </p>
            ) : (
              <div className="row">
                <Button className="btn" isDisabled={busy} onPress={() => setBoot(100)}>{busy ? "Working…" : "Test the fit and add intervals"}</Button>
                <span className="small muted">Repeats the fit on 200 resampled and synthetic samples; takes longer.</span>
              </div>
            )}
            {tail.comparisons.length > 0 && (
              <table className="plain num">
                <thead><tr><th>Compared with</th><th className="r">Log-likelihood ratio</th><th className="r">p</th><th>Better description of the tail</th></tr></thead>
                <tbody>
                  {tail.comparisons.map((c) => (
                    <tr key={c.alternative}><td>{c.alternative === "exponential" ? "Exponential (thin tail)" : "Lognormal"}</td><td className="r">{fmt(c.loglik_ratio, 3)}</td><td className="r">{fmt(c.p_value, 2)}</td><td>{c.favours === "neither" ? "cannot tell from these runs" : c.favours}</td></tr>
                  ))}
                </tbody>
              </table>
            )}
            <p className="small muted">
              Method: Clauset, Shalizi and Newman (2009). Positive ratios favour the power law; "cannot tell" means p ≥ 0.1.
              {bounded && nNodes ? ` This quantity cannot exceed the network's ${fmt(nNodes)} nodes, so any tail is cut off there.` : ""}
            </p>
          </div>
        )}
      </div>
      <div className="card">
        <h3>How large is the once-in-many-runs outcome?</h3>
        {data?.gpd.error && <p className="note info">No fitted levels: {data.gpd.error}.</p>}
        {data && (
          <table className="plain num">
            <thead><tr><th>Exceeded once in</th><th className="r">Seen in these runs</th><th className="r">Fitted level</th><th className="r">95 % interval</th><th /></tr></thead>
            <tbody>
              {[10, 100, 1000, 10000, 100000, 1000000].map((m) => {
                const e = data.empirical_levels.find((l) => l.m === m);
                const f = data.gpd.error ? undefined : data.gpd.levels.find((l) => l.m === m);
                if (!e && !f) return null;
                return (
                  <tr key={m}>
                    <td>{fmt(m)} runs</td><td className="r">{e ? fmt(e.value) : "–"}</td><td className="r">{f ? fmt(f.estimate) : "–"}</td>
                    <td className="r">{f && f.low !== null && f.high !== null ? `${fmt(f.low)} to ${fmt(f.high)}` : "–"}</td>
                    <td>
                      {f?.extrapolated ? <span className="badge warn">beyond the data</span> : ""}
                      {f && bounded && nNodes && f.estimate > nNodes ? <> <span className="badge bad">more than the network holds</span></> : ""}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        {data && !data.gpd.error && (
          <p className="small muted">
            "Seen" is read directly from the runs (shown where at least 10 runs lie beyond the level). "Fitted" uses a generalised Pareto distribution fitted to the {fmt(data.gpd.n_exceed)} runs above {fmt(data.gpd.threshold)} (the top 10 %): shape ξ = {fmt(data.gpd.xi, 3)}
            {data.gpd.xi_se !== null ? ` ± ${fmt(data.gpd.xi_se, 2)}` : ""}; positive means a heavy tail. Levels marked "beyond the data" are rarer than anything observed and rest entirely on the fitted shape.
            {bounded && nNodes ? ` The fit does not know that this quantity cannot exceed ${fmt(nNodes)} nodes; a fitted level above that only says the largest possible outcome is within reach at that rarity.` : ""}
          </p>
        )}
      </div>
    </>
  );
}

function EnsembleView({ result }: { result: ResultDetail }) {
  const metrics = Object.keys(result.scalars).filter((k) => Array.isArray(result.scalars[k]) && k !== "n_nodes");
  const [metric, setMetric] = useState(metrics.includes("cascade_size") ? "cascade_size" : metrics[0]!);
  const chosen = metrics.includes(metric) ? metric : metrics[0]!;
  const values = (result.scalars[chosen] as number[]) ?? [];
  const summary = result.summary ?? {};
  return (
    <>
      <div className="card">
        <Pick label="Quantity" value={chosen} onChange={setMetric} options={metrics.map((m) => ({ id: m, label: scalarLabel(m) }))} />
      </div>
      <TailCard key={`${result.id}-${chosen}`} result={result} metric={chosen} values={values} />
      <div className="card">
        <h3>Summary of all quantities</h3>
        <table className="plain num">
          <thead><tr><th>Quantity</th><th className="r">Mean</th><th className="r">± s.e.</th><th className="r">Median</th><th className="r">Min</th><th className="r">Max</th></tr></thead>
          <tbody>
            {Object.entries(summary).map(([k, s]) => (
              <tr key={k}><td>{scalarLabel(k)}</td><td className="r">{fmt(s.mean)}</td><td className="r">{fmt(s.sem, 2)}</td><td className="r">{fmt(s.median)}</td><td className="r">{fmt(s.min)}</td><td className="r">{fmt(s.max)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

// ------------------------------------------------------------------ page
function ResultView({ id, onChanged }: { id: string; onChanged: (deleted?: string) => void }) {
  const app = useApp();
  const [result, setResult] = useState<ResultDetail | null>(null);
  const [error, setError] = useState("");
  const [name, setName] = useState<string | null>(null);
  const [confirm, setConfirm] = useState(false);
  useEffect(() => {
    let live = true;
    setResult(null);
    setError("");
    setName(null);
    setConfirm(false);
    get<ResultDetail>(`/api/results/${id}`).then((r) => live && setResult(r)).catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, [id]);
  if (error) return <div className="card"><p className="note bad">{error}</p></div>;
  if (!result) return <div className="card"><p className="muted">Loading…</p></div>;
  const params = Object.entries(result.params).map(([k, v]) => `${k} = ${v}`).join(", ");
  const slot = app.compare.indexOf(id);
  const full = slot < 0 && !app.compare.includes(null);
  const rename = async () => {
    const m = await send<ResultMeta>("PATCH", `/api/results/${id}`, { name: name ?? "" });
    setResult({ ...result, name: m.name });
    setName(null);
    onChanged();
  };
  const remove = async () => {
    await send("DELETE", `/api/results/${id}`);
    if (slot >= 0) app.toggleCompare(id);
    onChanged(id);
    app.openResult(null);
  };
  return (
    <div className="stack">
      <div className="card">
        <div className="page-head" style={{ marginBottom: 0 }}>
          <div>
            <h2>{resultTitle(result)}</h2>
            <p>
              {result.model_name} · {params || "no parameters"} · seed {result.seed} · {result.kind === "single" ? "one realisation" : `${fmt(result.n_realisations)} realisations`}
              {result.n_nodes ? ` · ${result.network || "network"}, ${fmt(result.n_nodes)} nodes` : ""} · {when(result.created)}
            </p>
          </div>
          <div className="row">
            <Button className="btn" onPress={() => app.explain({ model: result.model, params: result.params, variant: result.variant })}>? Explain this model</Button>
            <Button className="btn" isDisabled={full} onPress={() => app.toggleCompare(id)}>{slot >= 0 ? `In comparison as ${SLOT_LETTER[slot]} ✓` : full ? "Comparison is full (4)" : "Add to comparison"}</Button>
          </div>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          {name === null ? (
            <Button className="btn small quiet" onPress={() => setName(result.name)}>Rename</Button>
          ) : (
            <>
              <input className="input" aria-label="Name of this result" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && rename()} maxLength={200} style={{ maxWidth: 320 }} autoFocus />
              <Button className="btn small primary" onPress={rename}>Save name</Button>
              <Button className="btn small quiet" onPress={() => setName(null)}>Cancel</Button>
            </>
          )}
          {confirm ? (
            <>
              <span className="small">Delete this saved result? This cannot be undone.</span>
              <Button className="btn small" onPress={remove}>Yes, delete</Button>
              <Button className="btn small quiet" onPress={() => setConfirm(false)}>Keep</Button>
            </>
          ) : (
            <Button className="btn small quiet" onPress={() => setConfirm(true)}>Delete…</Button>
          )}
        </div>
      </div>
      {result.kind === "single" ? <SingleView result={result} /> : <EnsembleView result={result} />}
      <Reproduce base={`/api/results/${id}`} />
    </div>
  );
}

export function Results() {
  const app = useApp();
  const [list, setList] = useState<ResultMeta[] | null>(null);
  const [where, setWhere] = useState("");
  const [version, setVersion] = useState(0);
  useEffect(() => {
    let live = true;
    get<{ location: string; results: ResultMeta[] }>("/api/results").then((d) => {
      if (!live) return;
      setList(d.results);
      setWhere(d.location);
    }).catch(() => live && setList([]));
    return () => { live = false; };
  }, [version]);
  const current = app.resultId && list?.some((m) => m.id === app.resultId) ? app.resultId : null;
  useEffect(() => {
    if (list && list.length > 0 && !current) app.openResult(list[0]!.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [list, current]);
  if (list && list.length === 0) {
    return (
      <div className="page"><div className="card"><div className="empty">
        <h3>No saved results yet</h3>
        <p>Every run that finishes is kept here, so you can study its rare outcomes and compare it with others later.</p>
        <Button className="btn primary" onPress={() => app.go(app.network ? "experiment" : "models")}>Set up a run</Button>
      </div></div></div>
    );
  }
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Results</h2>
          <p>Finished runs are kept on this computer{where ? <> in <code>{where}</code></> : ""}. Tick up to four to compare them.</p>
        </div>
        <Button className="btn" isDisabled={app.compare.filter(Boolean).length < 2} onPress={() => app.go("compare")}>Compare the ticked results</Button>
      </div>
      <div className="results">
        <div className="card flush">
          <ul className="result-list" aria-label="Saved results" style={{ listStyle: "none", margin: 0, padding: 8 }}>
            {(list ?? []).map((m) => {
              const slot = app.compare.indexOf(m.id);
              const full = slot < 0 && !app.compare.includes(null);
              return (
                <li key={m.id} className="result-item" data-current={m.id === current}>
                  <span title={full ? "Four results are already ticked" : undefined}>
                    <Check checked={slot >= 0} onChange={() => !full && app.toggleCompare(m.id)}><span className="sr-only">Compare {resultTitle(m)}</span>{slot >= 0 ? SLOT_LETTER[slot] : ""}</Check>
                  </span>
                  <button className="open" aria-current={m.id === current ? "true" : undefined} onClick={() => app.openResult(m.id)}>
                    <span className="title">{resultTitle(m)}</span><br />
                    <span className="small muted">{m.kind === "single" ? "One run" : `${fmt(m.n_realisations)} runs`}{m.n_nodes ? ` · ${fmt(m.n_nodes)} nodes` : ""} · {when(m.created)}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
        {current ? <ResultView key={current} id={current} onChanged={(deleted) => { if (deleted) setList((l) => (l ?? []).filter((m) => m.id !== deleted)); setVersion((v) => v + 1); }} /> : <div className="card"><p className="muted">Loading…</p></div>}
      </div>
    </div>
  );
}
