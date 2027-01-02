import { useEffect, useState } from "react";
import { fmt, get, post } from "../api";
import { baseOption, Chart, type EOption } from "../components/Chart";
import { Num } from "../components/ui";
import { cssVar, SLOT_DASH, SLOT_VARS } from "../state";

// Mirrors /api/lab in src/unde/api/lab.py.
interface PolicyRow {
  policy: string;
  outstanding: number;
  completed: number;
  peak_local: number;
  peak_transit: number;
  load_hours: number;
  transit_load_hours: number;
}

interface FreightResult {
  values: {
    outstanding: number;
    max_ledger_error: number;
    series: { t: number[]; queues: number[][]; transit: number[] };
  };
}

const LABEL: Record<string, string> = {
  "no-transfers": "No transfers",
  "transfers-2h": "Transfers, mean 2 h in transit",
  "transfers-6h": "Transfers, mean 6 h in transit",
  "transfers-6h-fixed": "Transfers, exactly 6 h in transit",
};

/** The two-hub freight experiment: policies compared on identical inputs, transit always counted. */
export function Lab() {
  const [cap2, setCap2] = useState<number | null>(100);
  const [rows, setRows] = useState<PolicyRow[]>([]);
  const [series, setSeries] = useState<Record<string, FreightResult>>({});
  const [error, setError] = useState("");

  useEffect(() => {
    if (cap2 === null) return;
    const ctl = new AbortController();
    setError("");
    get<PolicyRow[]>(`/api/lab/freight/compare?capacity2=${cap2}`, ctl.signal)
      .then(async (r) => {
        setRows(r);
        const out: Record<string, FreightResult> = {};
        for (const p of r) {
          out[p.policy] = await post<FreightResult>("/api/lab/freight",
            { policy: p.policy, keep_series: true, config: { capacity: [100, cap2] } }, ctl.signal);
        }
        setSeries(out);
      })
      .catch((e: unknown) => { if (!ctl.signal.aborted) setError(String(e)); });
    return () => ctl.abort();
  }, [cap2]);

  const names = rows.map((r) => r.policy).filter((p) => series[p]);
  const build = (): EOption => {
    const base = baseOption();
    return {
      ...base,
      legend: { bottom: 0, textStyle: { color: cssVar("--text-2") } },
      grid: { ...(base["grid"] as object), bottom: 64 },
      xAxis: { ...(base["xAxis"] as object), type: "value", name: "Hours" },
      yAxis: { ...(base["yAxis"] as object), type: "value", name: "Loads outstanding (queues + transit)" },
      series: names.map((p, i) => {
        const s = series[p]!.values.series;
        return {
          name: LABEL[p] ?? p, type: "line", showSymbol: false, color: cssVar(SLOT_VARS[i % 4]!),
          lineStyle: { width: 2, type: SLOT_DASH[i % 4] },
          data: s.t.map((t, j) => [t, s.queues[j]!.reduce((a, b) => a + b, 0) + s.transit[j]!]),
        };
      }),
    };
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Freight lab</h2>
          <p>Two connected hubs, 48 hours. Arrivals are 120 and 80 loads an hour. Hub 1 serves 100 loads an hour, and hub 2 serves the capacity you set. Every policy uses the same inputs.</p>
        </div>
      </div>
      {error && <p className="note warn" role="alert">{error}</p>}
      <div className="stack">
        <div className="card">
          <div style={{ maxWidth: 260 }}>
            <Num label="Hub 2 capacity (loads an hour)" value={cap2} onChange={setCap2} min={0} max={1000} step={10} />
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="plain">
              <thead><tr><th>Policy</th><th>Outstanding at 48 h</th><th>Completed</th><th>Peak local queue</th><th>Peak in transit</th><th>Load-hours</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.policy}><td>{LABEL[r.policy] ?? r.policy}</td><td>{fmt(r.outstanding, 6)}</td><td>{fmt(r.completed, 6)}</td>
                    <td>{fmt(r.peak_local, 6)}</td><td>{fmt(r.peak_transit, 6)}</td><td>{fmt(r.load_hours, 6)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted">Outstanding work includes loads in transit. A lower local queue reached by moving loads into transit is not an improvement by itself. Every run checks that queues plus transit equal arrivals minus completions, and it stops if they don't.</p>
        </div>
        {names.length > 0 && (
          <div className="card">
            <h3>Outstanding work over time</h3>
            <Chart tall build={build} deps={[names.join(), cap2]} label="Loads outstanding, queues plus transit, against hours, one line per policy"
              table={{ head: ["Policy", "Hours", "Loads outstanding"], rows: names.flatMap((p) => {
                const s = series[p]!.values.series;
                return s.t.map((t, j) => [LABEL[p] ?? p, fmt(t), fmt(s.queues[j]!.reduce((a, b) => a + b, 0) + s.transit[j]!)]);
              }) }} />
          </div>
        )}
      </div>
    </div>
  );
}
