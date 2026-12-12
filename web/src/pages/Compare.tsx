import { useEffect, useMemo, useState } from "react";
import { Button } from "react-aria-components";
import { fmt, get, resultTitle, when, type ResultDetail } from "../api";
import { baseOption, Chart, type EOption } from "../components/Chart";
import { Check, Pick } from "../components/ui";
import { cssVar, SLOT_DASH, SLOT_LETTER, SLOT_VARS, useApp } from "../state";
import { scalarLabel } from "./LiveRun";
import { seriesName } from "./Results";

interface Entry {
  slot: number;
  r: ResultDetail;
}

function ccdf(values: number[]): [number, number][] {
  const v = [...values].sort((a, b) => a - b);
  const pts: [number, number][] = [];
  for (let i = 0; i < v.length; i++) if (i === 0 || v[i] !== v[i - 1]) pts.push([v[i]!, 1 - i / v.length]);
  if (pts.length <= 2000) return pts;
  const k = Math.ceil(pts.length / 2000);
  return pts.filter((_, i) => i % k === 0 || i === pts.length - 1);
}

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "number") return fmt(v, 6);
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function Swatch({ slot }: { slot: number }) {
  return <span className={`swatch line d${slot}`} style={{ borderTopColor: cssVar(SLOT_VARS[slot]!) }} aria-hidden="true" />;
}

function Differences({ entries }: { entries: Entry[] }) {
  const rows = useMemo(() => {
    const keys = Array.from(new Set(entries.flatMap((e) => Object.keys(e.r.params))));
    const out: { label: string; values: unknown[] }[] = [
      { label: "Model", values: entries.map((e) => e.r.model_name || e.r.model) },
      { label: "Formulation", values: entries.map((e) => e.r.variant ?? "standard") },
      ...keys.map((k) => ({ label: `Parameter ${k}`, values: entries.map((e) => e.r.params[k]) })),
      { label: "Network", values: entries.map((e) => e.r.network || (e.r.config.graph ? e.r.config.graph.generator : "supplied directly")) },
      { label: "Network recipe", values: entries.map((e) => (e.r.config.graph ? { ...e.r.config.graph.args, seed: e.r.config.graph.seed } : null)) },
      { label: "Nodes", values: entries.map((e) => e.r.n_nodes) },
      { label: "Start", values: entries.map((e) => (e.r.config.init.mode === "random" ? `${e.r.config.init.count} random node(s)` : e.r.config.init.mode)) },
      { label: "Time limit", values: entries.map((e) => e.r.config.stop.max_time) },
      { label: "Seed", values: entries.map((e) => e.r.seed) },
      { label: "Realisations", values: entries.map((e) => e.r.n_realisations) },
      { label: "Run on", values: entries.map((e) => when(e.r.created)) },
    ];
    return out.map((row) => ({ ...row, text: row.values.map(show) })).map((row) => ({ ...row, differs: new Set(row.text).size > 1 }));
  }, [entries]);
  const [onlyDiff, setOnlyDiff] = useState(true);
  const shown = rows.filter((r) => !onlyDiff || r.differs || r.label === "Model");
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3>What differs between them</h3>
        <Check checked={onlyDiff} onChange={setOnlyDiff}>Only show what differs</Check>
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="plain">
          <thead><tr><th>Setting</th>{entries.map((e) => <th key={e.slot}><Swatch slot={e.slot} /> {SLOT_LETTER[e.slot]}</th>)}</tr></thead>
          <tbody>
            {shown.map((row) => (
              <tr key={row.label}><td>{row.label}</td>{row.text.map((t, i) => <td key={i} className={row.differs ? "diff" : ""}>{t}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      {onlyDiff && shown.length <= 1 && <p className="small muted">These results have identical settings.</p>}
    </div>
  );
}

function Ensembles({ entries }: { entries: Entry[] }) {
  const metrics = useMemo(() => {
    const sets = entries.map((e) => Object.keys(e.r.scalars).filter((k) => Array.isArray(e.r.scalars[k]) && k !== "n_nodes"));
    return sets[0]!.filter((k) => sets.every((s) => s.includes(k)));
  }, [entries]);
  const [metric, setMetric] = useState("cascade_size");
  const [logAxes, setLogAxes] = useState(true);
  const [relative, setRelative] = useState(false);
  const chosen = metrics.includes(metric) ? metric : metrics[0];
  if (!chosen) return <div className="card"><p className="note info">These ensembles have no quantity in common.</p></div>;
  const sameSize = new Set(entries.map((e) => e.r.n_nodes)).size === 1;
  const canScale = entries.every((e) => e.r.n_nodes) && (chosen === "cascade_size" || chosen.startsWith("final_") || (chosen.startsWith("peak_") && !chosen.startsWith("peak_time")));
  const scale = (e: Entry) => (relative && canScale ? 1 / e.r.n_nodes! : 1);
  const curves = entries.map((e) => ccdf((e.r.scalars[chosen] as number[]).map((v) => v * scale(e))));
  const positive = curves.every((c) => c.length > 0 && c[0]![0] > 0);
  const useLog = logAxes && positive;
  const name = scalarLabel(chosen) + (relative && canScale ? " (share of the network)" : "");
  const nMax = Math.max(...entries.map((e) => e.r.n_realisations));
  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const type = useLog ? "log" : "value";
    return {
      ...base, grid: { ...base.grid, top: 12, left: 64 },
      tooltip: { ...base.tooltip, trigger: "item", formatter: (p: any) => `${p.seriesName}<br/>${name}: ${fmt(p.value[0])}<br/>share of runs at least this large: ${fmt(p.value[1], 3)}` },
      xAxis: { ...base.xAxis, type, name, scale: true },
      yAxis: { ...base.yAxis, type, name: "Share of runs at least this large", nameGap: 50, max: 1, min: useLog ? 10 ** Math.floor(Math.log10(1 / nMax)) : 0 },
      series: entries.map((e, i) => ({
        name: `${SLOT_LETTER[e.slot]}: ${resultTitle(e.r)}`, type: "line", step: "start", showSymbol: false, triggerLineEvent: true,
        lineStyle: { width: 2, type: SLOT_DASH[e.slot] }, color: cssVar(SLOT_VARS[e.slot]!), data: curves[i],
      })),
    };
  };
  const first = entries[0]!;
  const s0 = first.r.summary?.[chosen];
  return (
    <>
      <div className="card">
        <div className="cols two" style={{ alignItems: "end" }}>
          <Pick label="Quantity" value={chosen} onChange={setMetric} options={metrics.map((m) => ({ id: m, label: scalarLabel(m) }))} />
          <div className="row">
            {positive && <Check checked={logAxes} onChange={setLogAxes}>Logarithmic axes</Check>}
            {canScale && <Check checked={relative} onChange={setRelative}>As a share of each network</Check>}
          </div>
        </div>
        {!sameSize && canScale && !relative && <p className="note info">These networks differ in size. Tick "As a share of each network" to compare like with like.</p>}
      </div>
      <div className="card">
        <h3>How often are outcomes at least this large?</h3>
        <Chart tall build={build} deps={[entries.map((e) => e.r.id).join(), chosen, useLog, relative]} label={`Share of runs with ${name} at least x, one line per result`}
          table={{ head: ["Result", name, "Share of runs at least this large"], rows: entries.flatMap((e, i) => curves[i]!.map((p) => [SLOT_LETTER[e.slot]!, fmt(p[0]), fmt(p[1], 3)])) }} />
        <p className="small muted">A line further to the right means larger outcomes are more common. Lines that separate only at the far right differ in their rare outcomes, where few runs inform them.</p>
      </div>
      <div className="card">
        <h3>{name}: summary</h3>
        <div style={{ overflowX: "auto" }}>
          <table className="plain num">
            <thead><tr><th>Result</th><th className="r">Runs</th><th className="r">Mean</th><th className="r">± s.e.</th><th className="r">Median</th><th className="r">Largest</th><th className="r">Mean minus A's</th></tr></thead>
            <tbody>
              {entries.map((e) => {
                const s = e.r.summary?.[chosen];
                const k = scale(e), k0 = scale(first);
                let diff = "–";
                if (e !== first && s && s0 && s.sem !== null && s0.sem !== null) {
                  const d = s.mean * k - s0.mean * k0, se = Math.hypot(s.sem * k, s0.sem * k0);
                  diff = `${fmt(d, 3)} ± ${fmt(se, 2)}`;
                }
                return (
                  <tr key={e.slot}>
                    <td><Swatch slot={e.slot} /> {SLOT_LETTER[e.slot]}: {resultTitle(e.r)}</td>
                    <td className="r">{fmt(e.r.n_realisations)}</td>
                    <td className="r">{s ? fmt(s.mean * k) : "–"}</td><td className="r">{s ? fmt(s.sem === null ? null : s.sem * k, 2) : "–"}</td>
                    <td className="r">{s ? fmt(s.median * k) : "–"}</td><td className="r">{s ? fmt(s.max * k) : "–"}</td><td className="r">{diff}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted">± is one standard error. A difference of means larger than about twice its ± is unlikely to be chance. Means describe skewed distributions poorly: read the chart first.</p>
      </div>
    </>
  );
}

function Singles({ entries }: { entries: Entry[] }) {
  const names = useMemo(() => {
    const sets = entries.map((e) => Object.keys(e.r.series ?? {}));
    return sets[0]!.filter((k) => sets.every((s) => s.includes(k)));
  }, [entries]);
  const [series, setSeries] = useState("I");
  const chosen = names.includes(series) ? series : names[0];
  const labels = Array.from(new Set(entries.map((e) => e.r.time_label ?? "Time")));
  const scalars = useMemo(() => {
    const sets = entries.map((e) => Object.keys(e.r.scalars).filter((k) => typeof e.r.scalars[k] === "number" && k !== "n_nodes"));
    return sets[0]!.filter((k) => sets.every((s) => s.includes(k)));
  }, [entries]);
  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    return {
      ...base, grid: { ...base.grid, top: 12 },
      xAxis: { ...base.xAxis, type: "value", name: labels.join(" / "), min: 0 },
      yAxis: { ...base.yAxis, type: "value", name: seriesName(chosen!), scale: true },
      series: entries.map((e) => ({
        name: `${SLOT_LETTER[e.slot]}: ${resultTitle(e.r)}`, type: "line", showSymbol: false, sampling: "lttb",
        lineStyle: { width: 2, type: SLOT_DASH[e.slot] }, color: cssVar(SLOT_VARS[e.slot]!),
        data: (e.r.t ?? []).map((t, j) => [t, e.r.series![chosen!]![j]]),
      })),
    };
  };
  return (
    <>
      {chosen ? (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-end" }}>
            <h3>{seriesName(chosen)} over time</h3>
            {names.length > 1 && <div style={{ minWidth: 220 }}><Pick label="Series" value={chosen} onChange={setSeries} options={names.map((n) => ({ id: n, label: seriesName(n) }))} /></div>}
          </div>
          <Chart tall build={build} deps={[entries.map((e) => e.r.id).join(), chosen]} label={`${seriesName(chosen)} against time, one line per result`}
            table={{ head: ["Result", labels.join(" / "), seriesName(chosen)], rows: entries.flatMap((e) => (e.r.t ?? []).map((t, j) => [SLOT_LETTER[e.slot]!, fmt(t), fmt(e.r.series![chosen]![j])])) }} />
          {labels.length > 1 && <p className="note warn">These runs measure time differently ({labels.join(", ")}), so the horizontal axis is not the same unit for all lines.</p>}
          <p className="small muted">Each line is a single realisation. Two runs can differ this much by chance alone: compare ensembles before drawing conclusions.</p>
        </div>
      ) : <div className="card"><p className="note info">These runs record no series in common.</p></div>}
      {scalars.length > 0 && (
        <div className="card">
          <h3>Results side by side</h3>
          <div style={{ overflowX: "auto" }}>
            <table className="plain num">
              <thead><tr><th>Quantity</th>{entries.map((e) => <th key={e.slot} className="r"><Swatch slot={e.slot} /> {SLOT_LETTER[e.slot]}</th>)}</tr></thead>
              <tbody>
                {scalars.map((k) => <tr key={k}><td>{scalarLabel(k)}</td>{entries.map((e) => <td key={e.slot} className="r">{fmt(e.r.scalars[k] as number)}</td>)}</tr>)}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

export function Compare() {
  const app = useApp();
  const ids = app.compare;
  const [loaded, setLoaded] = useState<Record<string, ResultDetail>>({});
  const [error, setError] = useState("");
  const key = ids.join(",");
  useEffect(() => {
    let live = true;
    setError("");
    for (const id of ids) {
      if (!id || loaded[id]) continue;
      get<ResultDetail>(`/api/results/${id}`)
        .then((r) => live && setLoaded((l) => ({ ...l, [id]: r })))
        .catch((e: Error) => { if (live) { setError(`A chosen result could not be loaded (${e.message}); it was removed from the comparison.`); app.toggleCompare(id); } });
    }
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const chosen = ids.filter(Boolean).length;
  const entries: Entry[] = ids.flatMap((id, slot) => (id && loaded[id] ? [{ slot, r: loaded[id]! }] : []));
  if (chosen < 2) {
    return (
      <div className="page"><div className="card"><div className="empty">
        <h3>Choose at least two results to compare</h3>
        <p>On the Results page, tick the results you want side by side (up to four){chosen === 1 ? ". One is ticked so far" : ""}.</p>
        {error && <p className="note warn">{error}</p>}
        <Button className="btn primary" onPress={() => app.go("results")}>Go to Results</Button>
      </div></div></div>
    );
  }
  const kinds = new Set(entries.map((e) => e.r.kind));
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Compare</h2>
          <p>Each result keeps its letter, colour and line style while you add or remove others.</p>
        </div>
        <Button className="btn" onPress={() => app.go("results")}>Change the selection</Button>
      </div>
      {error && <p className="note warn">{error}</p>}
      <div className="stack">
        <div className="card">
          <div className="legend" style={{ flexDirection: "column", gap: 8 }}>
            {entries.map((e) => (
              <span key={e.slot} className="item" style={{ justifyContent: "space-between" }}>
                <span className="item"><Swatch slot={e.slot} /><b>{SLOT_LETTER[e.slot]}</b> {resultTitle(e.r)} <span className="small muted">· {e.r.kind === "single" ? "one run" : `${fmt(e.r.n_realisations)} runs`} · {when(e.r.created)}</span></span>
                <span className="row">
                  <Button className="btn small quiet" onPress={() => app.openResult(e.r.id)}>Open</Button>
                  <Button className="btn small quiet" aria-label={`Remove ${SLOT_LETTER[e.slot]} from the comparison`} onPress={() => app.toggleCompare(e.r.id)}>Remove</Button>
                </span>
              </span>
            ))}
          </div>
        </div>
        {entries.length < chosen ? <div className="card"><p className="muted">Loading…</p></div> : (
          <>
            <Differences entries={entries} />
            {kinds.size > 1 ? (
              <div className="card"><p className="note info">The selection mixes single runs and ensembles, so their outcomes cannot be drawn on one chart. Choose results of the same kind to compare outcomes.</p></div>
            ) : kinds.has("ensemble") ? <Ensembles entries={entries} /> : <Singles entries={entries} />}
          </>
        )}
      </div>
    </div>
  );
}
