import { useEffect, useState } from "react";
import { Button } from "react-aria-components";
import { fmt } from "../api";
import { Check, Num, Segmented } from "../components/ui";
import {
  CANDIDATE_LABEL, U, fingerprintOf,
  type AcceptanceRow, type Configuration, type DiscoveryResult, type Fingerprint, type FittedParam, type StructureDetails,
} from "../usde";

/** The seven graph generators D16 compares, in plain language. `alias` is the short name the engine accepts. */
export const GENERATORS: { id: string; alias: string; name: string; what: string }[] = [
  { id: "erdos_renyi", alias: "er", name: "Random links", what: "Erdős–Rényi: every pair of nodes is linked with the same probability" },
  { id: "barabasi_albert", alias: "ba", name: "Preferential attachment", what: "Barabási–Albert: new nodes link to well-connected ones, which grows hubs" },
  { id: "watts_strogatz", alias: "ws", name: "Small world", what: "Watts–Strogatz: a ring of neighbours with some links rewired; clustered, with short paths" },
  { id: "power_law_configuration_es", alias: "pl", name: "Power-law degrees", what: "Configuration model: links placed at random between nodes whose degrees follow a power law" },
  { id: "stochastic_block_model", alias: "sbm", name: "Communities", what: "Stochastic block model: groups of nodes, densely linked inside and sparsely between" },
  { id: "random_regular", alias: "rr", name: "Random regular", what: "Every node has the same number of links, placed at random" },
  { id: "directed_random", alias: "dr", name: "Directed random links", what: "Directed links placed at random (directed networks only)" },
  { id: "random_geometric", alias: "rgg", name: "Spatial (random geometric)", what: "Nodes at random places in a square, linked when they are closer than a fixed distance" },
];
const GEN = Object.fromEntries(GENERATORS.map((g) => [g.id, g]));
const genName = (id: string | null | undefined) => (id ? GEN[id]?.name ?? id : "–");

/** Readable names for the fingerprint patterns the acceptance test compares. */
const PATTERNS: Record<string, string> = {
  mean_degree: "Mean degree", degree_cv: "Spread of degrees (coefficient of variation)", max_degree_share: "Largest hub (share of nodes it links to)",
  average_clustering: "Average clustering", transitivity: "Transitivity", degree_assortativity: "Degree assortativity",
  spectral_radius_per_mean_degree: "Spectral radius / mean degree", algebraic_connectivity: "Algebraic connectivity", spectral_gap: "Spectral gap",
  mean_shortest_path: "Mean shortest path", diameter: "Diameter", max_core_per_mean_degree: "Deepest k-core / mean degree",
  modularity: "Modularity", n_communities: "Number of communities", rich_club_rho_p90: "Rich club (top 10 % of degrees)",
};
const patternName = (p: string) => {
  if (PATTERNS[p]) return PATTERNS[p];
  const ht = /^heat_trace_norm_empty@t=(.+)$/.exec(p);
  if (ht) return `Heat trace at t = ${ht[1]}`;
  const sp = /^sp:undirected-(\d):(.+)$/.exec(p) ?? /^sp:(directed-triads):(.+)$/.exec(p);
  if (sp) return `Motif profile: ${sp[2]}`;
  return p;
};

const PRESETS: Record<string, { n_members: number; n_boot: number; abc_reference: number; label: string; help: string }> = {
  quick: { n_members: 20, n_boot: 5, abc_reference: 60, label: "Quick look", help: "20 simulated graphs per generator and 60 reference graphs for the forest. Good for a first answer." },
  standard: { n_members: 30, n_boot: 10, abc_reference: 200, label: "Standard", help: "The settings of the D16 benchmark: 30 simulated graphs per generator and 200 reference graphs. About 1 to 6 minutes at 500 nodes." },
};

/** A first look at an uploaded network: size, degrees, clustering, paths and communities (fingerprint without null models). */
export function NetworkGlance({ datasetId }: { datasetId: string }) {
  const [fp, setFp] = useState<Fingerprint | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    setFp(null);
    setErr("");
    fingerprintOf(datasetId).then(setFp).catch((e) => setErr((e as Error).message));
  }, [datasetId]);
  if (err) return <div className="note warn">The network summary could not be computed: {err}</div>;
  if (!fp) return <p className="small muted" role="status">Summarising the network…</p>;
  const k = fp.degree;
  const tiles: [string, string][] = [
    [fmt(fp.n_nodes), "nodes"], [fmt(fp.n_edges), fp.directed ? "directed links" : "links"],
    [fmt(k?.mean ?? null, 3), "mean degree"], [fmt(k?.max ?? null), "largest degree"],
    [fmt(fp.average_clustering, 2), "average clustering"], [fmt(fp.mean_shortest_path, 3), "mean shortest path"],
    [fmt(fp.modularity, 2), `modularity (${fp.n_communities} communities)`], [fmt(fp.degree_assortativity, 2), "degree assortativity"],
  ];
  return (
    <div className="stack tight">
      <h4>The network at a glance</h4>
      <div className="stats glance">{tiles.map(([v, label]) => <div key={label} className="stat"><div className="v">{v}</div><div className="k">{label}</div></div>)}</div>
      {k && <p className="small muted">Degree distribution: {k.verdict}{k.alpha ? ` (fitted tail exponent ${fmt(k.alpha, 3)} from degree ${fmt(k.xmin)})` : ""}.</p>}
      {fp.n_components > 1 && <div className="note warn">The network is in {fp.n_components} separate pieces; the largest has {fmt(fp.largest_component)} nodes.</div>}
    </div>
  );
}

/** Settings for D16 structure model selection: which generators compete, how hard to look, and the ABC second opinion. */
export function StructureSetup({ datasetId, version, name, directed, ready, running, onSubmit }: {
  datasetId: string; version: string; name: string; directed: boolean; ready: boolean; running: boolean;
  onSubmit: (configuration: Configuration, name: string) => void;
}) {
  const applies = GENERATORS.filter((g) => (directed ? g.id === "directed_random" : g.id !== "directed_random"));
  const [chosen, setChosen] = useState<string[]>(applies.map((g) => g.id));
  const [preset, setPreset] = useState("quick");
  const [abc, setAbc] = useState(true);
  const [seed, setSeed] = useState<number | null>(0);
  const p = PRESETS[preset]!;
  const all = chosen.length === applies.length;
  const run = () => onSubmit({
    engine_id: "D16", dataset: { dataset_id: datasetId, version },
    objective: { task: "structure-selection" }, backends: [], split: "random", seed: seed ?? 0, time_limit_s: 1800,
    options: { ...(all ? {} : { generators: chosen.map((id) => GEN[id]!.alias) }), n_members: p.n_members, n_boot: p.n_boot, abc, abc_reference: p.abc_reference },
  }, `${name}: structure`);
  return (
    <>
      {!ready && <div className="note warn">Structure model selection (D16) is not available on this server.</div>}
      <p className="muted">Each generator below is fitted to your network, then used to simulate look-alike networks. A generator is <b>accepted</b> when your network's patterns (degrees, clustering, paths, communities, motifs and more) fall inside the range its simulations produce. The simplest accepted generator is recommended.</p>
      <fieldset className="field">
        <legend>Generators to compare</legend>
        <div className="gen-grid">
          {applies.map((g) => (
            <Check key={g.id} checked={chosen.includes(g.id)} onChange={(on) => setChosen(on ? [...chosen, g.id] : chosen.filter((x) => x !== g.id))}>
              <span className="gen-label"><b>{g.name}</b><span className="small muted">{g.what}</span></span>
            </Check>
          ))}
        </div>
      </fieldset>
      <div className="row">
        <Segmented label="How hard to look" value={preset} onChange={setPreset} options={Object.entries(PRESETS).map(([id, x]) => ({ id, label: x.label }))} />
        <Num label="Seed" value={seed} onChange={setSeed} integer min={0} />
      </div>
      <p className="small muted">{p.help}</p>
      <Check checked={abc} onChange={setAbc}>Ask the ABC random forest for a second opinion (trained on simulated networks; never overrides the recommendation)</Check>
      <div className="row">
        <Button className="btn primary" isDisabled={!ready || running || chosen.length === 0} onPress={run}>Find the generator</Button>
      </div>
    </>
  );
}

function Params({ params }: { params: FittedParam[] }) {
  const show = (v: unknown) => (typeof v === "number" ? fmt(v) : Array.isArray(v) ? (v.length > 6 ? `${v.length} values` : JSON.stringify(v)) : String(v));
  return (
    <dl className="kv">
      {params.map((x) => (
        <div key={x.name} style={{ display: "contents" }}>
          <dt><code>{x.name}</code></dt>
          <dd className="num">{show(x.value)}{x.ci_low !== null && x.ci_high !== null && typeof x.value === "number" && x.ci_low !== x.ci_high ? <span className="muted"> (95 % interval {fmt(x.ci_low)} to {fmt(x.ci_high)})</span> : null}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Results of a D16 run: the recommendation and the ABC second opinion side by side, then how every generator did. */
export function StructureResults({ result, experimentId }: { result: DiscoveryResult; experimentId: string }) {
  const d = result.details as unknown as StructureDetails;
  const rec = d.selection.recommended;
  const abc = d.abc;
  const abcOk = abc.status === "ok" && !!abc.choice;
  const agree = abcOk && rec !== null && abc.choice === rec;
  const rows = new Map(d.acceptance.map((r) => [r.generator, r]));
  const ranked = d.selection.ranking.map((g) => rows.get(g)).filter((r): r is AcceptanceRow => !!r);
  const focus = rec ?? (abcOk ? abc.choice! : ranked[0]?.generator ?? null);
  const focusRow = focus ? rows.get(focus) : undefined;
  const focusFit = d.fits.find((f) => f.generator === focus);
  const notes = result.warnings.filter((w) => w.code !== "methods-disagree" && w.code !== "no-generator-accepted");
  const maxVote = Math.max(0, ...Object.values(abc.votes ?? {}));
  return (
    <section className="card" aria-labelledby="discover-structure">
      <h3 id="discover-structure">Which process could have built this network?</h3>

      <div className="verdict">
        <div className="verdict-main">
          <h4>{rec ? "Recommended" : "No generator reproduces this network"}</h4>
          {rec ? (
            <>
              <p className="verdict-name">{genName(rec)}</p>
              <p className="muted">{GEN[rec]?.what}</p>
            </>
          ) : (
            <p className="muted">None of the compared generators produces networks with all of its patterns. The closest by distance is <b>{genName(ranked[0]?.generator)}</b>, shown for information only.</p>
          )}
          <p><span className="badge warn">{CANDIDATE_LABEL}</span></p>
        </div>
        <div className="opinions">
          <div className="opinion">
            <h4>Pattern check</h4>
            <p className="opinion-pick">{rec ? genName(rec) : "none accepted"}</p>
            <p className="small muted">{focusRow ? `${focusRow.n_patterns - focusRow.n_failed} of ${focusRow.n_patterns} patterns inside the simulated range (at most ${focusRow.threshold} may miss)` : ""}</p>
            <p className="small muted">Decides the recommendation.</p>
          </div>
          <div className="opinion">
            <h4>ABC random forest</h4>
            {abcOk ? (
              <>
                <p className="opinion-pick">{genName(abc.choice)}</p>
                <p className="small muted">{fmt((abc.votes?.[abc.choice!] ?? 0) * 100, 3)} % of trees; posterior probability {fmt(abc.posterior_probability ?? null, 2)}; error rate on simulated networks {fmt((abc.prior_error_rate ?? 0) * 100, 2)} %</p>
                <p className="small muted">Second opinion only.</p>
              </>
            ) : <p className="small muted">{abc.status === "skipped" ? "Not run" : "Not available"}{abc.reason ? `: ${abc.reason}` : ""}.</p>}
          </div>
        </div>
      </div>

      {abcOk && rec && (agree
        ? <div className="note good-note">Both methods point to <b>{genName(rec)}</b>.</div>
        : <div className="note warn">The two methods disagree: the pattern check accepts <b>{genName(rec)}</b>, the random forest prefers <b>{genName(abc.choice)}</b>. Treat the answer as uncertain; the table below shows where each generator falls short.</div>)}

      <div className="table-wrap">
        <table className="plain structure">
          <caption className="sr-only">Every compared generator, best match first</caption>
          <thead><tr>
            <th scope="col">Generator</th><th scope="col">Pattern check</th><th scope="col" className="r">Patterns missed</th>
            <th scope="col" className="r">Distance</th><th scope="col" className="r">Parameters</th>{abcOk && <th scope="col">Forest votes</th>}
          </tr></thead>
          <tbody>
            {ranked.map((r) => {
              const v = abc.votes?.[r.generator] ?? 0;
              return (
                <tr key={r.generator} className={r.generator === rec ? "recommended" : undefined}>
                  <td><b>{genName(r.generator)}</b>{r.generator === rec && <span className="badge good">recommended</span>}<div className="small muted">{GEN[r.generator]?.what.split(":")[0]}</div></td>
                  <td>{r.accepted ? <span className="badge good">accepted</span> : <span className="badge bad">rejected</span>}</td>
                  <td className="r num">{r.n_failed} of {r.n_patterns} <span className="muted">(≤ {r.threshold})</span></td>
                  <td className="r num">{fmt(r.distance, 3)}</td>
                  <td className="r num">{r.n_params}</td>
                  {abcOk && <td><div className="vote"><div className="vote-bar"><div style={{ width: `${maxVote ? (100 * v) / maxVote : 0}%` }} data-top={r.generator === abc.choice || undefined} /></div><span className="num small">{fmt(v * 100, 3)} %</span></div></td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {Object.keys(d.not_contested).length > 0 && (
        <p className="small muted">Not compared: {Object.entries(d.not_contested).map(([g, why]) => `${genName(g)} (${why.replace(/^not applicable: /, "")})`).join("; ")}.</p>
      )}

      {focus && (
        <div className="cols two">
          <div className="stack tight">
            <h4>Fitted parameters: {genName(focus)}</h4>
            {focusFit && focusFit.params.length > 0 ? <Params params={focusFit.params} /> : <p className="small muted">No parameters.</p>}
          </div>
          <div className="stack tight">
            <h4>Patterns {genName(focus)} misses</h4>
            {focusRow && focusRow.failed_patterns.length > 0 ? (
              <table className="plain">
                <caption className="sr-only">Observed value and the simulated 2.5 to 97.5 % range for each missed pattern</caption>
                <thead><tr><th scope="col">Pattern</th><th scope="col" className="r">Your network</th><th scope="col" className="r">Simulated range</th></tr></thead>
                <tbody>{focusRow.failed_patterns.map((f) => (
                  <tr key={f.pattern}><td>{patternName(f.pattern)}</td><td className="r num">{fmt(f.observed, 3)}</td><td className="r num">{fmt(f.low, 3)} to {fmt(f.high, 3)}</td></tr>
                ))}</tbody>
              </table>
            ) : <p className="small muted">None: every pattern falls inside the simulated range.</p>}
          </div>
        </div>
      )}

      <details className="more">
        <summary>How this was decided</summary>
        <div className="stack tight small">
          <p><b>Recommendation.</b> {result.ranking_rule}</p>
          <p><b>Random forest.</b> Trained on networks simulated from each generator at your network's size, and compared on the shape of the network only (spread of degrees, clustering, paths, spectrum, cores, communities). The raw mean degree is deliberately left out: the reference priors fix it at a few exact values for some generators, and an earlier version learned those values instead of the mechanism.</p>
          <p><b>Settings.</b> {fmt(Number(d.options.n_members))} simulated networks per generator, {fmt(Number(d.options.n_boot))} bootstrap refits{d.options.abc ? `, ${fmt(Number(d.options.abc_reference))} forest reference networks per generator` : ""}; seed {result.configuration?.seed ?? 0}; {fmt(d.seconds, 3)} s.</p>
          {notes.length > 0 && <ul>{notes.map((w, i) => <li key={i}><code>{w.code}</code>: {w.message}</li>)}</ul>}
        </div>
      </details>
      <p><a href={`${U}/experiments/${experimentId}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${experimentId}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
    </section>
  );
}
