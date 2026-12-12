import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "react-aria-components";
import { decode, fmt, getText, post, streamUrl, type Job, type StreamMessage, type Summary } from "../api";
import { baseOption, Chart, type EOption } from "../components/Chart";
import { NetworkCanvas, type CanvasHandle } from "../components/NetworkCanvas";
import { Check, Pick, Segmented } from "../components/ui";
import { cssVar, stateColor, stateName, useApp } from "../state";

const SPEEDS: Record<string, number> = { slow: 0.4, normal: 0.06, fast: 0 };
export const STOP_TEXT: Record<string, string> = {
  absorbed: "Finished: nothing more can change.",
  "time-limit": "Stopped at the time limit.",
  "step-limit": "Stopped at the step limit.",
  "size-limit": "Stopped: the population grew past the largest size that is tracked.",
};
const SCALAR_LABEL: Record<string, string> = {
  cascade_size: "Nodes ever reached",
  duration: "Time of last change",
  n_events: "Events",
  n_steps: "Iterations",
  residual: "Last change per step",
  final_node: "Final node",
  start_node: "Start node",
  distinct_nodes: "Distinct nodes visited",
  sum: "Total over nodes",
  G: "Largest component, relative to before (G)",
  largest_component: "Nodes in the largest component",
  n_overloaded: "Nodes failed by overload",
  n_rounds: "Rounds",
  n_stages: "Stages",
  giant_size: "Nodes in the giant component",
  giant_fraction: "Share of nodes in the giant component",
  core_size: "Nodes in the core",
  core_fraction: "Share of nodes in the core",
  n_occupied: "Nodes kept at the start",
  n_bonds: "Links kept",
  extinct: "Died out (1 yes, 0 no)",
  extinction_generation: "Generation of extinction",
  final_population: "Individuals in the last generation",
  total_progeny: "Individuals in all generations",
  generations: "Generations simulated",
  peak_sales: "Highest sales rate",
  peak_sales_time: "Time of highest sales rate",
  // Phase 5 models
  final_mean_opinion: "Average opinion at the end",
  final_mean_conviction: "Average strength of opinion at the end",
  final_positive_share: "Share with a positive opinion at the end",
  final_negative_share: "Share with a negative opinion at the end",
  n_time_steps: "Time steps",
  n_contacts: "Contacts made",
  contacts_kept_from: "Contacts recorded from time",
  support: "Share in favour at the end",
  all_in_favour: "Everyone in favour (1 yes, 0 no)",
  all_against: "Everyone against (1 yes, 0 no)",
  cycles: "Cycles until everyone agreed",
  n_particles: "Particles",
  order_parameter: "Order parameter at the end",
  late_mean_order_parameter: "Order parameter, average over the second half",
  steps: "Steps",
  n_agents: "Agents",
  n_opinions: "Different opinions at the end",
  consensus: "Consensus (1 yes, 0 no)",
  n_groups: "Opinion groups at the end",
  mean_opinion: "Average opinion at the end",
  periods: "Periods until nothing changed",
  n_background: "Events from the background rate",
  n_triggered: "Events triggered by earlier events",
  mean_rate: "Average event rate",
  final_r: "Order parameter r at the end",
  late_mean_r: "Order parameter r, average over the second half",
  mean_time: "Average time in the system",
  variance_time: "Variance of the time in the system",
  customers_served: "Customers served",
  mean_customers_per_server: "Customers per server, time average",
  share_1_or_more: "Share of servers with 1 or more customers",
  share_2_or_more: "Share of servers with 2 or more customers",
  share_3_or_more: "Share of servers with 3 or more customers",
  share_4_or_more: "Share of servers with 4 or more customers",
  share_5_or_more: "Share of servers with 5 or more customers",
  longest_queue: "Longest queue seen",
  tasks_done: "Tasks done",
  mean_wait: "Average wait of a task (steps)",
  share_done_at_once: "Share of tasks done one step after they were added",
  longest_wait: "Longest wait (steps)",
  oldest_task_on_list: "Age of the oldest task left on the list",
  n_lines: "Lines",
  n_parts: "Separate parts of the network",
  total_supply: "Total power fed in",
  largest_flow: "Largest flow on a line",
  largest_angle_difference: "Largest angle difference across a line",
  balance_error: "Largest imbalance left at a node",
  n_fuses: "Fuses at the start",
  n_burnt: "Fuses burnt",
  length: "Links between the bars",
  conductance_first: "Conductance before any fuse burns",
  conductance_last: "Conductance before the last fuse burns",
  voltage_first: "Voltage that burns the first fuse (per link of length)",
  voltage_last: "Voltage that burns the last fuse (per link of length)",
  n_persons: "Persons",
  n_assigned: "Persons holding an object",
  total_value: "Total value",
  total_price: "Sum of the final prices",
  n_bids: "Bids made",
  value_shortfall_bound: "Largest possible shortfall from the best total (N × ε)",
  n_default: "Nodes in default",
  default_fraction: "Share of nodes in default",
  total_obligations: "Total owed",
  total_payments: "Total paid",
  shortfall: "Owed but not paid",
  default_costs: "Value lost to default costs",
  debtrank: "DebtRank",
  initial_distress: "Value in distress at the start (share)",
  n_affected: "Other nodes that received distress",
  n_defaulted: "Nodes whose distress reached 1",
};
export function scalarLabel(k: string): string {
  if (SCALAR_LABEL[k]) return SCALAR_LABEL[k]!;
  if (k.startsWith("final_")) return `${stateName(k.slice(6))} at the end`;
  if (k.startsWith("peak_time_")) return `Time of peak ${stateName(k.slice(10)).toLowerCase()}`;
  if (k.startsWith("peak_")) return `Peak ${stateName(k.slice(5)).toLowerCase()}`;
  return k;
}

export function Reproduce({ base }: { base: string }) {
  const [format, setFormat] = useState("python");
  const [code, setCode] = useState("");
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    setCopied(false);
    getText(`${base}/export?format=${format}`).then(setCode).catch(() => setCode("could not load"));
  }, [base, format]);
  return (
    <details className="more card">
      <summary>Reproduce this run</summary>
      <div className="stack">
        <p className="small muted">Everything needed to repeat this run exactly: model, parameters, network recipe and seeds.</p>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <Segmented label="Format" value={format} onChange={setFormat} options={[{ id: "python", label: "Python script" }, { id: "json", label: "JSON" }]} />
          <Button className="btn small" onPress={() => navigator.clipboard?.writeText(code).then(() => setCopied(true))}>{copied ? "Copied ✓" : "Copy"}</Button>
        </div>
        <pre className="code" tabIndex={0}>{code}</pre>
      </div>
    </details>
  );
}

function ramp(v: number, dark: boolean): string {
  // sequential blue, light -> dark (reversed on the dark theme so that high values stand out)
  const stops = dark
    ? [[14, 61, 126], [35, 112, 205], [106, 171, 241], [204, 227, 253]]
    : [[204, 227, 253], [106, 171, 241], [35, 112, 205], [14, 61, 126]];
  const x = (Math.round(Math.min(1, Math.max(0, v)) * 31) / 31) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i]!, b = stops[i + 1]!;
  return `rgb(${Math.round(a[0]! + f * (b[0]! - a[0]!))},${Math.round(a[1]! + f * (b[1]! - a[1]!))},${Math.round(a[2]! + f * (b[2]! - a[2]!))})`;
}

function Single({ job }: { job: Job }) {
  const app = useApp();
  const net = job.network_id ? app.network : null;
  const kind = job.frame_kind!;
  const states = job.states ?? [];
  const canvas = useRef<CanvasHandle>(null);
  const ws = useRef<WebSocket | null>(null);
  const nodeState = useRef<Int8Array | Float32Array | null>(null);
  const range = useRef<[number, number]>([0, 1]);
  const walker = useRef<number>(-1);
  const hist = useRef<{ t: number[]; rows: number[][] }>({ t: [], rows: [] });
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState<"connecting" | "playing" | "paused" | "done" | "stopped" | "error">("connecting");
  const [speed, setSpeed] = useState("normal");
  const [result, setResult] = useState<Extract<StreamMessage, { type: "done" }> | null>(null);
  const [canvasReady, setCanvasReady] = useState(false);
  const [follow, setFollow] = useState(true);
  const followRef = useRef(true);
  const fixedRange = useRef<[number, number]>([0, 1]);
  const [error, setError] = useState("");
  const raf = useRef(0);
  // "states", "walker": node counts (plus, for load cascades, the largest component, also in nodes);
  // "values": lowest, highest and spread of a node value; "series": quantities with different units
  const isCounts = kind === "states" || kind === "walker";
  const isSeries = kind === "series";
  const labels = kind === "values" ? ["min", "max", "std"] : job.series_labels?.length ? job.series_labels : states;
  const timeName = job.time_label ?? "Time";
  // of a model with node states: which recorded series are node counts (one shared chart),
  // and which are other quantities (one chart each, because their units differ)
  const sameUnit = (name: string) => states.includes(name) || name === "largest component";
  const countCols = isCounts ? labels.map((name, i) => (sameUnit(name) ? i : -1)).filter((i) => i >= 0) : [];
  const otherCols = kind === "states" ? labels.map((name, i) => (sameUnit(name) ? -1 : i)).filter((i) => i >= 0) : [];

  const colorOf = useCallback((i: number): string => {
    const s = nodeState.current;
    if (!s) return cssVar("--node-neutral");
    if (kind === "values") {
      const [lo, hi] = range.current;
      return ramp(hi > lo ? (s[i]! - lo) / (hi - lo) : 0.5, app.theme === "dark");
    }
    if (kind === "walker" && i === walker.current) return cssVar("--series-blue");
    return stateColor(states[s[i]!] ?? "", s[i]!, true);
  }, [kind, states, app.theme]);

  const repaintAll = useCallback(() => canvas.current?.paintAll(colorOf), [colorOf]);
  useEffect(() => { if (canvasReady) repaintAll(); }, [canvasReady, repaintAll]);

  const bump = () => {
    if (raf.current) return;
    raf.current = window.setTimeout(() => { raf.current = 0; setTick((t) => t + 1); }, 120);
  };

  useEffect(() => {
    const sock = new WebSocket(streamUrl(job.id));
    ws.current = sock;
    sock.onmessage = (ev) => {
      const m = JSON.parse(ev.data as string) as StreamMessage;
      if (m.type === "init" && m.kind !== "ensemble") {
        const arr = decode(m.node);
        nodeState.current = arr as Int8Array | Float32Array;
        if (kind === "values") {
          let lo = Infinity, hi = -Infinity;
          for (const v of arr) { if (v < lo) lo = v; if (v > hi) hi = v; }
          range.current = [lo, hi];
          fixedRange.current = [lo, hi];
          const lastRow = m.history[m.history.length - 1];
          if (followRef.current && lastRow && m.history.length > 1) range.current = [lastRow[0]!, lastRow[1]!];
        }
        hist.current = { t: [...m.history_t], rows: m.history.map((r) => [...r]) };
        sock.send(JSON.stringify({ cmd: "speed", delay: SPEEDS[speed] }));
        setStatus("playing");
        repaintAll();
        bump();
      } else if (m.type === "frame") {
        const s = nodeState.current;
        if (!s) return;
        if (m.kind === "states" && m.nodes && m.codes) {
          const nodes = decode(m.nodes), codes = decode(m.codes);
          for (let i = 0; i < nodes.length; i++) s[nodes[i]!] = codes[i]!;
          canvas.current?.paint(nodes, (i) => stateColor(states[codes[i]!] ?? "", codes[i]!, true));
        } else if (m.kind === "walker" && m.nodes) {
          const nodes = decode(m.nodes);
          const prev = walker.current;
          for (let i = 0; i < nodes.length; i++) s[nodes[i]!] = 1;
          walker.current = nodes.length ? nodes[nodes.length - 1]! : prev;
          canvas.current?.paint(nodes, () => stateColor("visited", 1, true));
          if (prev >= 0) canvas.current?.paint([prev], [stateColor("visited", 1, true)]);
          if (walker.current >= 0) canvas.current?.paint([walker.current], [cssVar("--series-blue")]);
        } else if (m.kind === "values" && m.values) {
          nodeState.current = decode(m.values) as Float32Array;
          if (followRef.current && m.stats) range.current = [m.stats["min"] ?? 0, m.stats["max"] ?? 1];
          canvas.current?.paintAll(colorOf);
        }
        hist.current.t.push(m.t);
        const st = m.stats;
        hist.current.rows.push(st && labels.every((k) => k in st) ? labels.map((k) => st[k]!) : m.counts ?? ["min", "max", "std", "sum"].map((k) => st?.[k] ?? NaN));
        bump();
      } else if (m.type === "done") {
        setResult(m);
        setStatus(m.finished ? "done" : "stopped");
        bump();
      } else if (m.type === "error") {
        setError(m.message);
        setStatus("error");
      }
    };
    sock.onerror = () => { setError("The connection to the service was lost."); setStatus("error"); };
    return () => { sock.onmessage = null; sock.onerror = null; sock.close(); window.clearTimeout(raf.current); raf.current = 0; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id]);

  const setFollowing = (v: boolean) => {
    setFollow(v);
    followRef.current = v;
    const lastRow = hist.current.rows[hist.current.rows.length - 1];
    range.current = v && lastRow ? [lastRow[0]!, lastRow[1]!] : fixedRange.current;
    repaintAll();
  };
  const send = (cmd: string, extra: object = {}) => ws.current?.readyState === 1 && ws.current.send(JSON.stringify({ cmd, ...extra }));
  const h = hist.current;
  const last = h.rows[h.rows.length - 1];
  const tNow = h.t[h.t.length - 1] ?? 0;

  const labelOf = (name: string) => (kind !== "values" ? stateName(name) : name === "std" ? "Spread (standard deviation)" : name === "min" ? "Lowest node" : "Highest node");
  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const series = (isCounts ? countCols : labels.map((_, i) => i)).map((i) => [labels[i]!, i] as const).map(([name, i]) => ({
      name: labelOf(name),
      type: "line", showSymbol: false, step: job.event_driven ? "end" : undefined,
      lineStyle: { width: 2, type: isCounts && !states.includes(name) ? "dashed" : "solid" }, color: isCounts ? stateColor(name, states.includes(name) ? states.indexOf(name) : i) : [cssVar("--series-blue"), cssVar("--series-orange"), cssVar("--series-aqua")][i],
      data: h.t.map((t, j) => [t, h.rows[j]![i]!]), sampling: "lttb",
    }));
    return {
      ...base,
      grid: { ...base.grid, top: 34 },
      legend: { top: 0, left: 0, icon: "roundRect", itemWidth: 12, itemHeight: 4, textStyle: { color: cssVar("--text"), fontSize: 12 } },
      xAxis: { ...base.xAxis, type: "value", name: timeName, min: 0, minInterval: timeName === "Time" ? 0 : 1 },
      yAxis: { ...base.yAxis, type: "value", name: isCounts ? "Nodes" : "Value on a node", scale: !isCounts },
      series,
    };
  };

  // one quantity per chart: the series of a model without a network have different units
  const buildOne = (i: number) => (): EOption => {
    const base = baseOption() as Record<string, any>;
    return {
      ...base,
      xAxis: { ...base.xAxis, type: "value", name: timeName, min: 0, minInterval: timeName === "Time" ? 0 : 1 },
      yAxis: { ...base.yAxis, type: "value", scale: false },
      series: [{ name: labelOf(labels[i]!), type: "line", showSymbol: false, lineStyle: { width: 2 }, color: cssVar("--series-blue"), data: h.t.map((t, j) => [t, h.rows[j]![i]!]), sampling: "lttb" }],
    };
  };

  const table = useMemo(() => ({
    head: [timeName, ...(isCounts ? countCols : labels.map((_, i) => i)).map((i) => labelOf(labels[i]!))],
    rows: h.t.map((t, j) => [fmt(t), ...(isCounts ? countCols : labels.map((_, i) => i)).map((i) => fmt(h.rows[j]![i]!))]),
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [tick, job.id]);

  const running = status === "playing" || status === "paused";
  // nodes in each state now, counted from the picture's own data so that it is right for every model
  const nowCounts = useMemo(() => {
    const c = new Array<number>(states.length).fill(0);
    const s = nodeState.current;
    if (isCounts && s) for (let i = 0; i < s.length; i++) c[s[i]!] = (c[s[i]!] ?? 0) + 1;
    return c;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, job.id]);
  return (
    <div className="cols wide-right">
      {isSeries ? (
        <div className="stack">
          {labels.map((name, i) => (
            <div key={name} className="card">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <h3>{labelOf(name)}</h3>
                <span className="num small muted">{fmt(last?.[i] ?? 0)} at {timeName.toLowerCase()} {fmt(tNow)}</span>
              </div>
              <Chart build={buildOne(i)} deps={[tick, job.id, i]} label={`${labelOf(name)} against ${timeName.toLowerCase()}`}
                table={{ head: [timeName, labelOf(name)], rows: h.t.map((t, j) => [fmt(t), fmt(h.rows[j]![i]!)]) }} />
            </div>
          ))}
        </div>
      ) : (
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div className="legend" aria-hidden={false}>
            {isCounts ? states.map((s, i) => (
              <span key={s} className="item"><span className="swatch" style={{ background: stateColor(s, i, true) }} />{stateName(s)} <b className="num">{fmt(nowCounts[i] ?? 0)}</b></span>
            )) : (
              <span className="item"><span className="num">{fmt(range.current[0], 3)}</span><span className="ramp" style={{ background: `linear-gradient(90deg, ${ramp(0, app.theme === "dark")}, ${ramp(0.5, app.theme === "dark")}, ${ramp(1, app.theme === "dark")})` }} /><span className="num">{fmt(range.current[1], 3)}</span> value on each node</span>
            )}
            {!isCounts && (
              <Check checked={follow} onChange={setFollowing}>Stretch colours to the current range</Check>
            )}
            {kind === "walker" && <span className="item"><span className="swatch" style={{ background: cssVar("--series-blue") }} />Walker now</span>}
          </div>
          <span className="num small muted">{timeName} {fmt(tNow)}</span>
        </div>
        {net && <NetworkCanvas key={`${net.id}-${job.id}`} ref={canvas} networkId={net.id} drawable={net.drawable} onReady={() => setCanvasReady(true)}
          label={`The network during the run. ${isCounts ? states.map((s, i) => `${stateName(s)}: ${nowCounts[i] ?? 0}`).join(", ") : ""}`} />}
        {net?.kind === "multilayer" && <p className="small muted">The picture shows the links of network A. Each node also depends on its partner in network B, which is not drawn.</p>}
        {net?.kind === "adaptive" && <p className="small muted">Only the nodes are drawn: in this network the links are redrawn at every time step.</p>}
        {net?.kind === "higher-order" && <p className="small muted">Links join nodes that sit in the same group.</p>}
      </div>
      )}

      <div className="stack">
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <div className="row">
              <Button className="btn primary" isDisabled={!running} onPress={() => { if (status === "playing") { send("pause"); setStatus("paused"); } else { send("resume"); setStatus("playing"); } }}>
                {status === "playing" ? "❚❚ Pause" : "▶ Play"}
              </Button>
              <Button className="btn" isDisabled={status !== "paused"} onPress={() => send("step")}>Step</Button>
              <Button className="btn" isDisabled={!running} onPress={() => send("stop")}>Stop</Button>
            </div>
            <Segmented label="Speed" value={speed} onChange={(v) => { setSpeed(v); send("speed", { delay: SPEEDS[v] }); }} options={[{ id: "slow", label: "Slow" }, { id: "normal", label: "Normal" }, { id: "fast", label: "Fast" }]} />
          </div>
          <p className="small" role="status">
            {status === "connecting" && "Connecting…"}
            {status === "playing" && "Running."}
            {status === "paused" && "Paused. Press Step to advance one slice."}
            {status === "done" && (STOP_TEXT[result?.stop_reason ?? ""] ?? "Finished.")}
            {status === "stopped" && "Stopped by you before the end."}
            {status === "error" && <span className="note bad">{error}</span>}
          </p>
        </div>

        {!isSeries && (!isCounts || countCols.length > 0) && <div className="card">
          <h3>{isCounts ? "Nodes in each state over time" : "Range of node values over time"}</h3>
          <Chart build={build} deps={[tick, job.id]} label={`${isCounts ? "Number of nodes in each state" : "Lowest, highest and spread of node values"} against ${timeName.toLowerCase()}`} table={table} />
        </div>}
        {otherCols.map((i) => (
          <div key={labels[i]} className="card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3>{labelOf(labels[i]!)}</h3>
              <span className="num small muted">{fmt(last?.[i] ?? 0)} at {timeName.toLowerCase()} {fmt(tNow)}</span>
            </div>
            <Chart build={buildOne(i)} deps={[tick, job.id, i]} label={`${labelOf(labels[i]!)} against ${timeName.toLowerCase()}`}
              table={{ head: [timeName, labelOf(labels[i]!)], rows: h.t.map((t, j) => [fmt(t), fmt(h.rows[j]![i]!)]) }} />
          </div>
        ))}

        {result?.scalars && (
          <div className="card">
            <h3>Result</h3>
            <div className="stats">
              {Object.entries(result.scalars).filter(([k, v]) => typeof v === "number" && k !== "n_nodes").map(([k, v]) => (
                <div key={k} className="stat"><div className="v">{fmt(v as number)}</div><div className="k">{scalarLabel(k)}</div></div>
              ))}
            </div>
            <p className="small muted">This is one realisation. Run many to see how much the outcome varies.</p>
            {result.result_id && <div className="row"><Button className="btn" onPress={() => app.openResult(result.result_id!)}>Open in Results</Button><span className="small muted">Saved. Results keeps finished runs for later analysis and comparison.</span></div>}
          </div>
        )}
        <Reproduce base={`/api/runs/${job.id}`} />
      </div>
    </div>
  );
}

export function histogram(values: number[], bins: number): { edges: number[]; counts: number[]; integer: boolean } {
  let lo = Infinity, hi = -Infinity, integer = true;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; if (!Number.isInteger(v)) integer = false; }
  if (!values.length || lo === hi) return { edges: [lo, hi], counts: [values.length], integer };
  let nb = bins;
  let width = (hi - lo) / nb;
  if (integer) { width = Math.max(1, Math.ceil((hi - lo + 1) / bins)); nb = Math.ceil((hi - lo + 1) / width); }
  const counts = new Array<number>(nb).fill(0);
  for (const v of values) counts[Math.min(nb - 1, Math.floor((v - lo) / width))]!++;
  return { edges: Array.from({ length: nb + 1 }, (_, i) => lo + i * width), counts, integer };
}

function Ensemble({ job }: { job: Job }) {
  const app = useApp();
  const data = useRef<Record<string, number[]>>({});
  const [tick, setTick] = useState(0);
  const [done, setDone] = useState(0);
  const [status, setStatus] = useState<"running" | "done" | "stopped" | "error">("running");
  const [result, setResult] = useState<Extract<StreamMessage, { type: "done" }> | null>(null);
  const [metric, setMetric] = useState("");
  const ws = useRef<WebSocket | null>(null);
  const total = job.n ?? 0;

  useEffect(() => {
    data.current = {};
    const sock = new WebSocket(streamUrl(job.id));
    ws.current = sock;
    sock.onmessage = (ev) => {
      const m = JSON.parse(ev.data as string) as StreamMessage;
      if (m.type === "batch") {
        for (const [k, v] of Object.entries(m.scalars)) (data.current[k] ??= []).push(...v);
        setDone(m.done);
        setTick((t) => t + 1);
      } else if (m.type === "done") {
        setResult(m);
        setStatus(m.finished ? "done" : "stopped");
      } else if (m.type === "error") setStatus("error");
    };
    sock.onerror = () => setStatus("error");
    return () => { sock.onmessage = null; sock.onerror = null; sock.close(); };
  }, [job.id]);

  const metrics = Object.keys(data.current);
  const chosen = metric && metrics.includes(metric) ? metric : metrics.includes("cascade_size") ? "cascade_size" : metrics[0] ?? "";
  const values = data.current[chosen] ?? [];
  const hist = useMemo(() => histogram(values, 40), [tick, chosen]); // eslint-disable-line react-hooks/exhaustive-deps

  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const centers = hist.counts.map((c, i) => [(hist.edges[i]! + hist.edges[i + 1]!) / 2, c]);
    const w = hist.edges.length > 1 ? hist.edges[1]! - hist.edges[0]! : 1;
    return {
      ...base,
      tooltip: { ...base.tooltip, formatter: (items: any[]) => { const i = items[0].dataIndex as number; const a = hist.edges[i]!, b = hist.edges[i + 1]!; const rangeText = hist.integer && w === 1 ? fmt(a) : `${fmt(a)} to ${fmt(hist.integer ? b - 1 : b)}`; return `${scalarLabel(chosen)}: ${rangeText}<br/>${items[0].value[1]} realisations`; } },
      xAxis: { ...base.xAxis, type: "value", name: scalarLabel(chosen), scale: true },
      yAxis: { ...base.yAxis, type: "value", name: "Realisations", minInterval: 1 },
      series: [{ type: "bar", data: centers, color: cssVar("--series-blue"), barMaxWidth: 24, barCategoryGap: "8%", itemStyle: { borderRadius: [4, 4, 0, 0] } }],
    };
  };
  const summary: Summary | undefined = result?.summary;
  return (
    <div className="cols wide-right">
      <div className="stack">
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h3>{status === "running" ? "Running" : status === "done" ? "Finished" : status === "stopped" ? "Stopped early" : "Connection lost"}</h3>
            <div className="row">
              <span className="num" role="status">{fmt(done)} of {fmt(total)} realisations</span>
              <Button className="btn small" isDisabled={status !== "running"} onPress={() => ws.current?.send(JSON.stringify({ cmd: "stop" }))}>Stop</Button>
            </div>
          </div>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done} aria-label="Realisations completed"><div style={{ width: `${total ? (100 * done) / total : 0}%` }} /></div>
          {result?.wall_seconds !== undefined && <p className="small muted">Took {fmt(result.wall_seconds, 3)} s on {result.threads} thread{result.threads === 1 ? "" : "s"}. {Object.entries(result.stop_reasons ?? {}).map(([k, v]) => `${v} ${k === "absorbed" ? "ran to the end" : `stopped at the ${k.replace("-", " ")}`}`).join(", ")}.</p>}
        </div>
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-end" }}>
            <h3>Spread of outcomes</h3>
            {metrics.length > 1 && <div style={{ minWidth: 240 }}><Pick label="Quantity" value={chosen} onChange={setMetric} options={metrics.map((m) => ({ id: m, label: scalarLabel(m) }))} /></div>}
          </div>
          <Chart tall build={build} deps={[tick, chosen, job.id]} label={`Histogram of ${scalarLabel(chosen)} over ${values.length} realisations`}
            table={{ head: [scalarLabel(chosen), "Realisations"], rows: hist.counts.map((c, i) => [`${fmt(hist.edges[i]!)} to ${fmt(hist.edges[i + 1]!)}`, c]) }} />
          <p className="small muted">Each realisation is one independent run. Two separate humps usually mean the process either dies out early or takes off.</p>
        </div>
      </div>
      <div className="stack">
        {summary && (
          <div className="card">
            <h3>Summary</h3>
            <table className="plain num">
              <thead><tr><th>Quantity</th><th className="r">Mean</th><th className="r">± s.e.</th><th className="r">Median</th><th className="r">Min</th><th className="r">Max</th></tr></thead>
              <tbody>
                {Object.entries(summary).map(([k, s]) => (
                  <tr key={k}><td>{scalarLabel(k)}</td><td className="r">{fmt(s.mean)}</td><td className="r">{fmt(s.sem, 2)}</td><td className="r">{fmt(s.median)}</td><td className="r">{fmt(s.min)}</td><td className="r">{fmt(s.max)}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">s.e. is the standard error of the mean: how far the mean would typically move if you repeated the whole ensemble.</p>
            {result?.result_id && <div className="row"><Button className="btn primary" onPress={() => app.openResult(result.result_id!)}>Tails and rare outcomes in Results</Button></div>}
          </div>
        )}
        <Reproduce base={`/api/runs/${job.id}`} />
      </div>
    </div>
  );
}

export function LiveRun() {
  const app = useApp();
  const { job, request } = app;
  const [busy, setBusy] = useState(false);
  if (!job || (job.network_id && !app.network)) {
    return (
      <div className="page"><div className="card"><div className="empty">
        <h3>Nothing is running</h3>
        <p>Set up an experiment and press Run to watch it here.</p>
        <Button className="btn primary" onPress={() => app.go(app.network ? "experiment" : "network")}>{app.network ? "Go to the experiment builder" : "Start with a network"}</Button>
      </div></div></div>
    );
  }
  const again = async (newSeed: boolean) => {
    if (!request) return;
    setBusy(true);
    try {
      const req = newSeed ? { ...request, seed: request.seed + 1 } : request;
      app.startRun(req, await post<Job>("/api/runs", req));
    } finally {
      setBusy(false);
    }
  };
  const params = Object.entries((job.config["params"] as Record<string, unknown>) ?? {}).map(([k, v]) => `${k} = ${Array.isArray(v) ? `(${v.map((x) => fmt(x as number)).join(", ")})` : v}`).join(", ");
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>{job.model.name} <span className="muted" style={{ fontWeight: 400 }}>· {job.kind === "single" ? "one realisation" : `${fmt(job.n ?? 0)} realisations`}</span></h2>
          <p>{params || "No parameters"} · seed {String(job.config["seed"])}{job.network_id && app.network ? ` · ${fmt(app.network.n_nodes)} nodes` : " · no network"}</p>
        </div>
        <div className="row">
          <Button className="btn" onPress={() => app.go("experiment")}>Change settings</Button>
          <Button className="btn" isDisabled={busy} onPress={() => again(false)}>Run again</Button>
          <Button className="btn" isDisabled={busy} onPress={() => again(true)}>Run with a new seed</Button>
        </div>
      </div>
      {job.kind === "single" ? <Single key={job.id} job={job} /> : <Ensemble key={job.id} job={job} />}
    </div>
  );
}
