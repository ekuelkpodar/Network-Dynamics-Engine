import { useState } from "react";
import { Button } from "react-aria-components";
import { fmt } from "../api";
import { baseOption, Chart } from "../components/Chart";
import { Num, Segmented } from "../components/ui";
import { cssVar, SLOT_DASH, SLOT_VARS } from "../state";
import { CANDIDATE_LABEL, U, type Configuration, type DiscoveryResult, type LrgDetails } from "../usde";

/** Settings for the D16 Laplacian renormalization group (task laplacian-rg). */
export function ScalesSetup({ datasetId, version, name, ready, running, onSubmit }: {
  datasetId: string; version: string; name: string; directed: boolean; ready: boolean; running: boolean;
  onSubmit: (configuration: Configuration, name: string) => void;
}) {
  const [steps, setSteps] = useState<number | null>(4);
  const [rule, setRule] = useState("halve");
  const [fingerprint, setFingerprint] = useState("on");
  const run = () => onSubmit({
    engine_id: "D16", dataset: { dataset_id: datasetId, version },
    objective: { task: "laplacian-rg" }, backends: [], split: "random", seed: 0, time_limit_s: 1800,
    options: { steps: steps ?? 4, rule, fingerprint: fingerprint === "on" ? 1 : 0 },
  }, `${name}: across scales`);
  return (
    <>
      <p className="muted">The network is coarse-grained step by step: nodes that diffusion mixes fastest are merged into one, and the merged network is compared with the original. A network that looks the same at every scale keeps its mean degree and the shape of its degree distribution, and its specific heat is flat over a range of scales (Laplacian renormalization group, Villegas et al. 2023).</p>
      <div className="row">
        <Num label="Coarse-graining steps" value={steps} onChange={setSteps} integer min={1} max={8} />
        <Segmented label="Scale of each step" value={rule} onChange={setRule} options={[
          { id: "halve", label: "Halve the nodes" }, { id: "peak", label: "Peak of the specific heat" }]} />
        <Segmented label="Fingerprint each scale" value={fingerprint} onChange={setFingerprint} options={[
          { id: "on", label: "Yes" }, { id: "off", label: "No (faster)" }]} />
      </div>
      <p className="small muted">Only the largest connected part is analysed, as an undirected network without weights. Networks above 5,000 nodes are refused: every scale needs all eigenvalues of the Laplacian.</p>
      <div className="row">
        <Button className="btn primary" isDisabled={!ready || running} onPress={run}>Look across scales</Button>
      </div>
    </>
  );
}

const VERDICT_TEXT: Record<string, string> = {
  "invariant under LRG": "Looks the same across scales",
  "not invariant": "Changes across scales",
  mixed: "Partly the same across scales",
};

/** The flow of a laplacian-rg result: the specific heat of each scale, a table of scales and the verdict. */
export function ScalesResults({ result, experimentId }: { result: DiscoveryResult; experimentId: string }) {
  const d = result.details as unknown as LrgDetails;
  const v = d.invariance;
  const plotted = d.scales.filter((s) => s.curve).slice(0, SLOT_VARS.length);
  const pl = d.specific_heat.plateau;
  const notes = result.warnings.filter((w) => w.code !== "lrg-gate-failed");
  const gate = result.warnings.find((w) => w.code === "lrg-gate-failed");
  return (
    <section className="card" aria-labelledby="discover-scales">
      <h3 id="discover-scales">How does the network look across scales?</h3>
      <div className="verdict">
        <div className="verdict-main">
          <h4>{VERDICT_TEXT[v.label] ?? v.label}</h4>
          <ul className="reasons">{v.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          <p><span className="badge warn">{CANDIDATE_LABEL}</span></p>
        </div>
      </div>
      {gate && <div className="note warn"><b>Benchmark caution.</b> {gate.message}</div>}
      <Chart deps={[experimentId]} label="Specific heat C against diffusion time tau, one line per scale"
        build={() => ({
          ...baseOption(), legend: { top: 0, textStyle: { color: cssVar("--text-2") } },
          grid: { left: 56, right: 20, top: 36, bottom: 44 },
          tooltip: { ...(baseOption().tooltip as object), trigger: "axis", valueFormatter: (x: unknown) => fmt(Number(x)) },
          xAxis: { ...(baseOption().xAxis as object), type: "log", name: "diffusion time τ", min: "dataMin", max: "dataMax" },
          yAxis: { ...(baseOption().yAxis as object), type: "value", name: "specific heat C", min: 0 },
          series: plotted.map((s, k) => {
            const color = cssVar(SLOT_VARS[k]!);
            return {
              name: `scale ${s.step} (${s.n_nodes} nodes)`, type: "line", showSymbol: false,
              lineStyle: { width: 2, color, type: SLOT_DASH[k] }, itemStyle: { color },
              data: s.curve!.taus.map((t, i) => [t, s.curve!.specific_heat[i]]),
              ...(k === 0 && pl ? { markLine: { silent: true, symbol: "none", label: { show: true, formatter: `C1 = ${fmt(pl.c1)}`, color: cssVar("--text-2") },
                lineStyle: { color: cssVar("--text-2"), type: "dashed", width: 1 }, data: [{ yAxis: pl.c1 }] } } : {}),
            };
          }),
        })}
        table={{ head: ["τ", ...plotted.map((s) => `C, scale ${s.step}`)],
          rows: (plotted[0]?.curve?.taus ?? []).filter((_, i) => i % 10 === 0).map((t, j) => [fmt(t), ...plotted.map((s) => fmt(s.curve!.specific_heat[j * 10] ?? NaN))]) }} />
      <p className="small muted">{pl
        ? `Scale 0: C stays within 10 % of ${fmt(pl.c1)} for τ from ${fmt(pl.tau_from)} to ${fmt(pl.tau_to)} (${fmt(pl.decades)} decades)${pl.scale_invariant ? "" : ", less than the one decade that counts as scale invariance"}.`
        : "Scale 0: C has no flat stretch."} Each scale has its own τ axis; curves are not rescaled.</p>
      <div className="table-wrap">
        <table className="plain num structure">
          <caption className="sr-only">Each scale of the coarse-graining</caption>
          <thead><tr>
            <th scope="col">Scale</th><th scope="col" className="r">Nodes</th><th scope="col" className="r">Links</th>
            <th scope="col" className="r">Mean degree</th><th scope="col" className="r">Degree spread (CV)</th>
            <th scope="col" className="r">Clustering</th><th scope="col" className="r">Distance of k/⟨k⟩ to scale 0</th>
            <th scope="col" className="r">τ of the next step</th><th scope="col" className="r">Largest merged group</th>
          </tr></thead>
          <tbody>
            {d.scales.map((s) => {
              const c = v.comparisons.find((x) => x.step === s.step);
              return (
                <tr key={s.step}>
                  <th scope="row">{s.step}</th><td className="r">{s.n_nodes}</td><td className="r">{s.n_edges}</td>
                  <td className="r">{fmt(s.mean_degree)}</td><td className="r">{fmt(s.degree_cv ?? NaN)}</td>
                  <td className="r">{fmt(s.average_clustering ?? NaN)}</td><td className="r">{c ? fmt(c.degree_shape_w1) : "–"}</td>
                  <td className="r">{s.next ? fmt(s.next.tau) : "–"}</td><td className="r">{s.next ? s.next.largest_block : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="small muted">The flow stopped: {d.stopped}. Rule: {v.rule}.</p>
      {notes.length > 0 && <ul className="small">{notes.map((w, i) => <li key={i}><code>{w.code}</code>: {w.message}</li>)}</ul>}
      <p><a href={`${U}/experiments/${experimentId}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${experimentId}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
    </section>
  );
}
