import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "react-aria-components";
import { fmt } from "../api";
import { baseOption, Chart } from "../components/Chart";
import { cssVar, SLOT_VARS } from "../state";
import { Check, Num, Pick, Segmented } from "../components/ui";
import {
  CANDIDATE_LABEL, U, cancelJob, previewOf, submitArena, saveCandidate, simulateCandidate, engines, experiment, jobStatus, listDatasets, profileOf, submitJob, upload,
  type Arena, type CandidateModel, type Configuration, type Dataset, type DiscoveryResult, type Simulation, type EngineSpec, type Experiment, type JobStatus, type Profile,
} from "../usde";
import { DocumentsToNetwork } from "./DiscoverDocuments";
import { ScalesResults } from "./DiscoverScales";
import { GrowthResults, NetworkGlance, StructureResults, StructureSetup } from "./DiscoverStructure";

const DONE = ["succeeded", "failed", "cancelled"];

/** Discover: upload a table or a network, read its assessment, and search for candidate equations (USDE D11),
 *  differential equations of a time series (D12, "Dynamics"), the best of several fitted models (D27, "Arena"),
 *  or the graph generator that could have produced a network (D16, structure model selection). */
export function Discover() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [specs, setSpecs] = useState<EngineSpec[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [inputs, setInputs] = useState<string[]>([]);
  const [backends, setBackends] = useState<string[]>([]);
  const [split, setSplit] = useState("random");
  const [mode, setMode] = useState<"equation" | "dynamics" | "arena">("equation");
  const [contestants, setContestants] = useState<string[]>(["d11", "d12", "reference:km-sir", "unde:PM-003"]);
  const [quantity, setQuantity] = useState("prevalence");
  const [population, setPopulation] = useState<number | null>(null);
  const [network, setNetwork] = useState<string>("mean-field");
  const [arenaSplit, setArenaSplit] = useState<number | null>(0.75);
  const [timeCol, setTimeCol] = useState<string | null>(null);
  const [states, setStates] = useState<string[]>([]);
  const [dynBackend, setDynBackend] = useState("default");
  const [derivative, setDerivative] = useState("savgol");
  const [dynSim, setDynSim] = useState<{ model: CandidateModel; run: Simulation; observed: { t: number[]; cols: Record<string, number[]> } } | null>(null);
  const [seed, setSeed] = useState<number | null>(0);
  const [timeLimit, setTimeLimit] = useState<number | null>(120);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [done, setDone] = useState<{ experiment: Experiment; result: DiscoveryResult | null } | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const [sim, setSim] = useState<{ model: CandidateModel; x: string; xs: number[]; run: Simulation } | null>(null);
  const [simBusy, setSimBusy] = useState<string | null>(null);

  const refresh = () => listDatasets().then(setDatasets).catch((e) => setError((e as Error).message));
  useEffect(() => {
    refresh();
    engines().then(setSpecs).catch(() => setSpecs([]));
  }, []);

  const ds = datasets.find((d) => d.id === datasetId) ?? null;
  const latest = ds ? ds.versions[ds.versions.length - 1]! : null;
  const numeric = useMemo(() => (latest?.data_schema.variables ?? []).filter((v) => v.dtype === "numeric" || v.dtype === "integer").map((v) => v.name), [latest]);
  const d11 = specs.find((s) => s.id === "D11");
  const d12 = specs.find((s) => s.id === "D12");
  const d12Ready = d12 !== undefined && d12.status !== "proposed";
  const d27Ready = specs.some((s) => s.id === "D27" && s.status !== "proposed");
  const isNetwork = latest?.data_schema.kind === "network";
  const d16Ready = specs.some((s) => s.id === "D16" && s.status !== "proposed");
  const graphs = datasets.filter((d) => ["graph", "network"].includes(d.versions[d.versions.length - 1]!.data_schema.kind));

  useEffect(() => {
    setProfile(null);
    setDone(null);
    setDynSim(null);
    setSim(null);
    setJob(null);
    if (!datasetId) return;
    profileOf(datasetId).then(setProfile).catch((e) => setError((e as Error).message));
  }, [datasetId]);
  useEffect(() => {
    if (!numeric.length) return;
    const t = numeric[numeric.length - 1]!;
    setTarget(t);
    setInputs(numeric.filter((n) => n !== t));
    const tc = latest?.data_schema.time_column ?? null;
    setTimeCol(tc && numeric.includes(tc) ? tc : null);
    setStates(numeric.filter((n) => n !== tc));
    if (tc) setMode("dynamics");
  }, [numeric]);
  useEffect(() => {
    // a backend entry is its id, optionally followed by a note in parentheses ("pysr (off: set USDE_ENABLE_PYSR=1; ...)")
    if (d11 && !backends.length) setBackends(d11.backends.filter((b) => !b.includes(" ")));
  }, [d11]);

  // poll a running job
  useEffect(() => {
    if (!job || DONE.includes(job.status)) return;
    const t = setTimeout(async () => {
      try {
        const s = await jobStatus(job.id);
        setJob(s);
        if (DONE.includes(s.status)) setDone(await experiment(s.id));
      } catch (e) {
        setError((e as Error).message);
      }
    }, 600);
    return () => clearTimeout(t);
  }, [job]);

  const onFile = async (f: File | undefined) => {
    if (!f) return;
    setError("");
    setBusy(true);
    try {
      const r = await upload(f);
      await refresh();
      setDatasetId(r.dataset.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const run = async () => {
    if (!ds) return;
    setError("");
    setDone(null);
    setDynSim(null);
    setSim(null);
    if (mode === "arena") {
      if (!timeCol || !target) return;
      try {
        const calibration: Record<string, unknown> = { observed: { [target]: quantity }, network, noise: "poisson" };
        if (network === "mean-field") calibration.population = population ?? 0;
        const r = await submitArena({
          engine_id: "D27", dataset: { dataset_id: ds.id, version: latest!.version },
          objective: { task: "model-selection", time_column: timeCol, target },
          backends: [], split: "blocked", seed: seed ?? 0, time_limit_s: timeLimit ?? 600,
          options: { contestants, split: arenaSplit ?? 0.75, calibration },
        }, `${ds.name}: arena on ${target}`);
        setJob({ id: r.id, status: r.status, progress: { fraction: 0, message: "queued" }, error: null });
      } catch (e) {
        setError((e as Error).message);
      }
      return;
    }
    if (mode === "dynamics") {
      if (!timeCol || !states.length) return;
      try {
        const options: Record<string, unknown> = { derivative };
        if (dynBackend !== "default") options.backend = dynBackend;
        const r = await submitJob({
          engine_id: "D12", dataset: { dataset_id: ds.id, version: latest!.version },
          objective: { task: "dynamics", time_column: timeCol, states },
          backends: [], split: "blocked", seed: seed ?? 0, time_limit_s: timeLimit ?? 120, options,
        }, `${ds.name}: dynamics of ${states.join(", ")}`);
        setJob({ id: r.id, status: r.status, progress: { fraction: 0, message: "queued" }, error: null });
      } catch (e) {
        setError((e as Error).message);
      }
      return;
    }
    if (!target) return;
    try {
      const r = await submitJob({
        engine_id: "D11", dataset: { dataset_id: ds.id, version: latest!.version },
        objective: { task: "symbolic-regression", target, inputs },
        backends, split, seed: seed ?? 0, time_limit_s: timeLimit ?? 120, options: {},
      }, `${ds.name}: ${target}`);
      setJob({ id: r.id, status: r.status, progress: { fraction: 0, message: "queued" }, error: null });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const submitStructure = async (configuration: Configuration, name: string) => {
    setError("");
    setDone(null);
    try {
      const r = await submitJob(configuration, name);
      setJob({ id: r.id, status: r.status, progress: { fraction: 0, message: "queued" }, error: null });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  /** Store a candidate from this experiment and evaluate it across the range of its first input. */
  const simulate = async (candidateId: string) => {
    if (!done || !profile) return;
    setError("");
    setSimBusy(candidateId);
    try {
      const model = await saveCandidate(done.experiment.id, candidateId);
      const cols = Object.fromEntries(profile.columns.map((c) => [c.name, c]));
      const x = model.inputs[0];
      if (!x) throw new Error("this equation has no input to vary");
      const lo = cols[x]?.min ?? 0, hi = cols[x]?.max ?? 1;
      const xs = Array.from({ length: 101 }, (_, i) => lo + (hi - lo) * i / 100);
      const inputs: Record<string, number[]> = { [x]: xs };
      for (const other of model.inputs.slice(1)) inputs[other] = xs.map(() => cols[other]?.median ?? 0);
      setSim({ model, x, xs, run: await simulateCandidate(model.id, { inputs }) });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSimBusy(null);
    }
  };

  /** Store the recommended system of a D12 experiment and simulate it from the first observed row. */
  const simulateSystem = async () => {
    if (!done || !ds || !timeCol) return;
    setError("");
    setSimBusy("system");
    try {
      const model = await saveCandidate(done.experiment.id, done.result?.recommended_id ?? "");
      const pv = await previewOf(ds.id, 200);
      const cols = pv.columns ?? [];
      const rows = (pv.rows ?? []) as (number | null)[][];
      const at = (name: string, i: number) => Number(rows[i]?.[cols.indexOf(name)] ?? NaN);
      const y0 = Object.fromEntries(model.states.map((s) => [s, at(s, 0)]));
      const tCol = profile?.columns.find((c) => c.name === timeCol);
      const t0 = tCol?.min ?? at(timeCol, 0), t1 = tCol?.max ?? t0 + 1;
      const run = await simulateCandidate(model.id, { t_end: t1 - t0, n_points: 401, y0 });
      const t = rows.map((_, i) => at(timeCol, i) - t0);
      const obs = Object.fromEntries(model.states.map((s) => [s, rows.map((_, i) => at(s, i))]));
      setDynSim({ model, run, observed: { t, cols: obs } });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSimBusy(null);
    }
  };

  const running = !!job && !DONE.includes(job.status);
  const result = done?.result ?? null;
  const jobLine = job && (
    <div className="job" role="status" aria-live="polite">
      {running ? (
        <>
          <div className="progress" aria-hidden="true"><div style={{ width: `${Math.max(2, Math.round(100 * (job.progress?.fraction ?? 0)))}%` }} /></div>
          <p className="small">Running: {Math.round(100 * (job.progress?.fraction ?? 0))} % · {job.progress?.message ?? ""}</p>
        </>
      ) : <p className="small">{`Finished: ${job.status}${job.error ? ` (${job.error})` : ""}`}</p>}
    </div>
  );
  return (
    <div className="page discover">
      <div className="page-head">
        <h2>Discover</h2>
        <p className="muted">Start from your own data: upload a table to search for equations, or a network to find the process that could have built it. Everything found here is a <strong>{CANDIDATE_LABEL}</strong>: a hypothesis to test further, not part of the verified catalogue.</p>
      </div>

      <section className="card" aria-labelledby="discover-data">
        <h3 id="discover-data">1. Data</h3>
        <div className="row">
          <label className="btn primary file-btn">
            {busy ? "Uploading…" : "Upload a file"}
            <input ref={fileRef} type="file" aria-label="Upload a data file" accept=".csv,.tsv,.json,.jsonl,.parquet,.xlsx,.npy,.npz,.edgelist,.edges,.el,.graphml,.gexf,.gml" onChange={(e) => onFile(e.target.files?.[0])} style={{ position: "absolute", opacity: 0, width: 1, height: 1 }} />
          </label>
          {datasets.length > 0 && (
            <Pick label="Dataset" value={datasetId} onChange={setDatasetId} placeholder="Choose a dataset"
              options={datasets.map((d) => ({ id: d.id, label: d.name, hint: `${d.versions[d.versions.length - 1]!.data_schema.kind} · ${d.id}` }))} />
          )}
        </div>
        <DocumentsToNetwork onBuilt={async (id) => { await refresh(); setDatasetId(id); }} />
        {latest ? (
          <p className="small muted">
            {latest.filename} · {isNetwork
              ? `network · ${fmt(latest.data_schema.n_nodes)} nodes · ${fmt(latest.data_schema.n_edges)} links`
              : `${latest.data_schema.kind} · ${fmt(latest.data_schema.n_rows)} rows`} · version <code>{latest.version.slice(0, 12)}</code>
          </p>
        ) : (
          <p className="small muted">Tables: CSV, TSV, JSON, Parquet or Excel. Networks: an edge list (<code>.edgelist</code>, one link per line), GraphML, GEXF or GML.</p>
        )}
      </section>

      {!ds && (
        <section className="card" aria-labelledby="discover-modes">
          <h3 id="discover-modes">What Discover can do</h3>
          <div className="mode-grid">
            {[["Equation", "A table of measurements", "A formula y = f(x), ranked on rows it was not fitted on."],
              ["Dynamics", "A time series", "Differential equations dx/dt = f(x), checked by simulating them forward."],
              ["Arena", "An epidemic curve", "Several fitted models ranked by their error on the later part of the series."],
              ["Network structure", "A network (list of links), or documents", "The generator or growth rule that could have built it: random links, hubs, small world, communities and more."]].map(([t, needs, gives]) => (
              <div key={t} className="mode"><b>{t}</b><span className="small muted">You bring: {needs}</span><span className="small">{gives}</span></div>
            ))}
          </div>
        </section>
      )}

      {profile && (
        <section className="card" aria-labelledby="discover-assess">
          <h3 id="discover-assess">2. Assessment</h3>
          {isNetwork && datasetId && <NetworkGlance datasetId={datasetId} />}
          {profile.findings.length === 0 ? <p className="muted">No data-quality findings.</p> : (
            <ul className="findings">
              {profile.findings.map((f, i) => (
                <li key={i}><span className={`badge ${f.severity === "error" ? "bad" : f.severity === "warning" ? "warn" : ""}`}>{f.severity}</span> {f.message}</li>
              ))}
            </ul>
          )}
          {profile.recommendations.length > 0 && (
            <>
              <h4>Suggested next steps</h4>
              <ul>{profile.recommendations.map((r, i) => <li key={i}>{r.text}{r.available ? "" : " (not built yet)"}</li>)}</ul>
            </>
          )}
        </section>
      )}

      {ds && latest && isNetwork && (
        <section className="card" aria-labelledby="discover-structure-setup">
          <h3 id="discover-structure-setup">3. Find the process behind the network</h3>
          <StructureSetup key={ds.id} datasetId={ds.id} version={latest.version} name={ds.name} directed={!!latest.data_schema.directed}
            ready={d16Ready} running={running} onSubmit={submitStructure} />
          {running && <div className="row"><Button className="btn" onPress={() => cancelJob(job!.id).catch(() => undefined)}>Cancel</Button></div>}
          {jobLine}
        </section>
      )}

      {ds && !isNetwork && numeric.length > 1 && (
        <section className="card" aria-labelledby="discover-setup">
          <h3 id="discover-setup">3. {mode === "arena" ? "Compare models" : mode === "dynamics" ? "Search for differential equations" : "Search for an equation"}</h3>
          <Segmented label="What to do" value={mode} onChange={(m) => setMode(m as "equation" | "dynamics" | "arena")} options={[
            { id: "equation", label: "Equation (y = f(x))" }, { id: "dynamics", label: "Dynamics (dx/dt = f(x))" }, { id: "arena", label: "Arena (compare models)" },
          ]} />
          {mode === "arena" ? (
            <>
              {!d27Ready && <div className="note warn">The model arena (D27) is not available on this server.</div>}
              <p className="small muted">Every model is fitted on the first part of the series and ranked by one metric: the RMSE of the target on the rest. There is no combined score.</p>
              <div className="row">
                <Pick label="Time column" value={timeCol} onChange={setTimeCol} placeholder="Choose the time column" options={numeric.map((n) => ({ id: n, label: n }))} />
                <Pick label="Target (the column to predict)" value={target} onChange={setTarget} options={numeric.filter((n) => n !== timeCol).map((n) => ({ id: n, label: n }))} />
                <Pick label="The target is" value={quantity} onChange={(q) => setQuantity(q ?? "prevalence")} options={[
                  { id: "prevalence", label: "prevalence (currently infected)" }, { id: "incidence", label: "incidence (new cases per step)" },
                  { id: "cumulative", label: "cumulative cases" }, { id: "removed", label: "removed" }]} />
              </div>
              <fieldset className="field">
                <legend>Contestants</legend>
                <div className="row">
                  {[["d11", "Symbolic regression of the target on time (D11)"], ["d12", "System identification (D12)"],
                    ["reference:km-sir", "SIR ODE, calibrated"], ["reference:km-seir", "SEIR ODE, calibrated"],
                    ["unde:PM-003", "UNDE stochastic SIR (PM-003), calibrated"], ["unde:PM-005", "UNDE stochastic SEIR (PM-005), calibrated"]].map(([id, label]) => (
                    <Check key={id} checked={contestants.includes(id!)} onChange={(on) => setContestants(on ? [...contestants, id!] : contestants.filter((x) => x !== id))}>{label}</Check>
                  ))}
                </div>
              </fieldset>
              <div className="row">
                <Pick label="Network for the UNDE models" value={network} onChange={(n) => setNetwork(n ?? "mean-field")} options={[
                  { id: "mean-field", label: "No network: mean-field (assumed well mixed)" },
                  ...graphs.map((g) => ({ id: `known:${g.id}`, label: `Known network: ${g.name}` }))]} />
                {network === "mean-field" && <Num label="Population size" value={population} onChange={setPopulation} integer min={1} />}
                <Num label="Fitting share of the series" value={arenaSplit} onChange={setArenaSplit} min={0.3} max={0.95} />
              </div>
            </>
          ) : mode === "dynamics" ? (
            <>
              {!d12Ready && <div className="note warn">The system-identification engine (D12) is not available on this server{d12 ? `: ${d12.status_reason}` : ""}.</div>}
              <Pick label="Time column" value={timeCol} onChange={(t) => { setTimeCol(t); setStates(numeric.filter((n) => n !== t)); }} placeholder="Choose the time column" options={numeric.map((n) => ({ id: n, label: n }))} />
              <fieldset className="field">
                <legend>States</legend>
                <div className="row">
                  {numeric.filter((n) => n !== timeCol).map((n) => (
                    <Check key={n} checked={states.includes(n)} onChange={(on) => setStates(on ? [...states, n] : states.filter((x) => x !== n))}>{n}</Check>
                  ))}
                </div>
              </fieldset>
              <Segmented label="Backend" value={dynBackend} onChange={setDynBackend} options={[
                { id: "default", label: "Default" }, { id: "sindy", label: "PySINDy" }, { id: "builtin-stlsq", label: "Built-in STLSQ" },
              ]} />
              <Segmented label="Derivative estimate" value={derivative} onChange={setDerivative} options={[
                { id: "savgol", label: "Savitzky–Golay" }, { id: "spline", label: "Smoothing spline" }, { id: "fd", label: "Finite differences" }, { id: "tv", label: "Total variation" },
              ]} />
              <p className="small muted">Hold-out: blocked in time (first 60 % fit, next 20 % validation, last 20 % test).</p>
            </>
          ) : (<>
          <Pick label="Target" value={target} onChange={(t) => { setTarget(t); setInputs(numeric.filter((n) => n !== t)); }} options={numeric.map((n) => ({ id: n, label: n }))} />
          <fieldset className="field">
            <legend>Inputs</legend>
            <div className="row">
              {numeric.filter((n) => n !== target).map((n) => (
                <Check key={n} checked={inputs.includes(n)} onChange={(on) => setInputs(on ? [...inputs, n] : inputs.filter((x) => x !== n))}>{n}</Check>
              ))}
            </div>
          </fieldset>
          {d11 && (
            <fieldset className="field">
              <legend>Search methods</legend>
              <div className="row">
                {d11.backends.map((label) => {
                  const b = label.split(" ")[0]!;
                  return <Check key={b} checked={backends.includes(b)} onChange={(on) => setBackends(on ? [...backends, b] : backends.filter((x) => x !== b))}>{label}</Check>;
                })}
              </div>
            </fieldset>
          )}
          <Segmented label="Hold-out split" value={split} onChange={setSplit} options={[
            { id: "random", label: "Random" }, { id: "blocked", label: "Blocked (in order)" }, { id: "extrapolate", label: "Extrapolate" },
          ]} />
          </>)}
          <div className="row">
            <Num label="Seed" value={seed} onChange={setSeed} integer min={0} />
            <Num label="Time limit (s)" value={timeLimit} onChange={setTimeLimit} min={5} max={3600} />
          </div>
          <div className="row">
            <Button className="btn primary" isDisabled={running || (mode === "arena" ? !d27Ready || !timeCol || !target || contestants.length === 0 || (network === "mean-field" && !population)
              : mode === "dynamics" ? !d12Ready || !timeCol || states.length === 0 : !target || inputs.length === 0 || backends.length === 0)} onPress={run}>{mode === "arena" ? "Run the arena" : "Run discovery"}</Button>
            {running && <Button className="btn" onPress={() => cancelJob(job!.id).catch(() => undefined)}>Cancel</Button>}
          </div>
          {jobLine}
        </section>
      )}

      {error && <div className="note bad" role="alert">{error}</div>}

      {result && done && result.engine_id === "D27" && result.details?.arena ? (
        <ArenaResults arena={result.details.arena as Arena} result={result} experimentId={done.experiment.id} />
      ) : null}
      {result && done && result.engine_id === "D12" && (
        <DynamicsResults result={result} experimentId={done.experiment.id} busy={simBusy !== null} onSimulate={simulateSystem} />
      )}
      {dynSim && (
        <section className="card" aria-labelledby="discover-dynsim">
          <h3 id="discover-dynsim">Simulated system</h3>
          <p><code>{Object.entries(dynSim.model.equations_text).map(([k, v]) => `${k} = ${v}`).join("; ")}</code> <span className="badge warn">{dynSim.model.label}</span></p>
          {!dynSim.run.success && <div className="note warn">The simulation stopped early: {dynSim.run.message}</div>}
          <Chart deps={[dynSim.model.id]} label={`Simulated states of the candidate system against the observed data`}
            build={() => ({ ...baseOption(), tooltip: { ...(baseOption().tooltip as object), trigger: "axis" },
              legend: { top: 0 },
              xAxis: { ...(baseOption().xAxis as object), type: "value", name: "time since start" },
              yAxis: { ...(baseOption().yAxis as object), type: "value" },
              series: dynSim.model.states.flatMap((s, k) => {
                const color = k < SLOT_VARS.length ? cssVar(SLOT_VARS[k]!) : cssVar("--series-neutral");
                return [
                  { name: `${s} (candidate)`, type: "line", showSymbol: false, lineStyle: { width: 2, color }, itemStyle: { color }, data: dynSim.run.t.map((t, i) => [t, dynSim.run.series[s]?.[i] ?? null]) },
                  { name: `${s} (data)`, type: "scatter", symbolSize: 4, itemStyle: { color, opacity: 0.45 }, data: dynSim.observed.t.map((t, i) => [t, dynSim.observed.cols[s]?.[i] ?? null]) },
                ];
              }) })}
            table={{ head: ["t", ...dynSim.model.states], rows: dynSim.run.t.filter((_, i) => i % 20 === 0).map((t, j) => [fmt(t), ...dynSim.model.states.map((s) => fmt(dynSim.run.series[s]?.[j * 20] ?? NaN))]) }} />
          <p className="small muted">Started from the first observed row; data points shown are the first 200 rows. Stored as <code>{dynSim.model.id}</code>. A simulated candidate is still a candidate, not a UNDE model.</p>
        </section>
      )}

      {result && done && result.engine_id === "D16" && (result.details?.task === "growth-rule-discovery"
        ? <GrowthResults result={result} experimentId={done.experiment.id} />
        : result.details?.task === "laplacian-rg"
          ? <ScalesResults result={result} experimentId={done.experiment.id} />
          : <StructureResults result={result} experimentId={done.experiment.id} />)}

      {result && done && !["D12", "D16", "D27"].includes(result.engine_id) && (
        <section className="card" aria-labelledby="discover-results">
          <h3 id="discover-results">Candidate equations</h3>
          <p className="small muted">Ranking: {result.ranking_rule}</p>
          {result.warnings.map((w, i) => <div key={i} className={`note ${w.severity === "error" ? "bad" : "warn"}`}>{w.message}</div>)}
          <div className="table-wrap">
            <table className="plain">
              <caption className="sr-only">Candidate equations, Pareto front first</caption>
              <thead><tr><th scope="col">Equation</th><th scope="col">Complexity</th><th scope="col">Validation RMSE</th><th scope="col">Test RMSE</th><th scope="col">Method</th><th scope="col">Status</th><th scope="col"><span className="sr-only">Actions</span></th></tr></thead>
              <tbody>
                {[...result.candidates].filter((c) => c.on_pareto_front).sort((a, b) => a.complexity - b.complexity).map((c) => (
                  <tr key={c.id} className={c.recommended ? "recommended" : undefined}>
                    <td><code>{c.lhs ?? target} = {c.infix}</code>{c.recommended && <span className="badge good">recommended</span>}</td>
                    <td>{c.complexity}</td>
                    <td>{fmt(c.metrics.rmse_validation)}</td>
                    <td>{fmt(c.metrics.rmse_test)}</td>
                    <td>{c.backend}</td>
                    <td><span className="badge warn">{CANDIDATE_LABEL}</span></td>
                    <td><Button className="btn small" isDisabled={simBusy !== null} onPress={() => simulate(c.id)} aria-label={`Simulate ${c.lhs ?? target} = ${c.infix}`}>{simBusy === c.id ? "Working…" : "Simulate"}</Button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p><a href={`${U}/experiments/${done.experiment.id}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${done.experiment.id}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
        </section>
      )}
      {sim && (
        <section className="card" aria-labelledby="discover-sim">
          <h3 id="discover-sim">Simulated candidate</h3>
          <p><code>{Object.entries(sim.model.equations_text).map(([k, v]) => `${k} = ${v}`).join("; ")}</code> <span className="badge warn">{sim.model.label}</span></p>
          {sim.model.inputs.length > 1 && <p className="small muted">Other inputs held at their medians: {sim.model.inputs.slice(1).join(", ")}.</p>}
          <Chart deps={[sim.model.id]} label={`${sim.model.states[0]} against ${sim.x} from the candidate equation`}
            build={() => ({ ...baseOption(), tooltip: { ...(baseOption().tooltip as object) },
              xAxis: { ...(baseOption().xAxis as object), type: "value", name: sim.x },
              yAxis: { ...(baseOption().yAxis as object), type: "value", name: sim.model.states[0] },
              series: [{ type: "line", showSymbol: false, lineStyle: { width: 2, color: cssVar("--accent") }, data: sim.xs.map((x, i) => [x, sim.run.series[sim.model.states[0]!]![i]]) }] })}
            table={{ head: [sim.x, sim.model.states[0]!], rows: sim.xs.map((x, i) => [fmt(x), fmt(sim.run.series[sim.model.states[0]!]![i] ?? NaN)]) }} />
          <p className="small muted">Stored as <code>{sim.model.id}</code>. Simulating a candidate does not make it a UNDE model; see the candidate-models document for the manual promotion process.</p>
        </section>
      )}
    </div>
  );
}

/** Results of a D12 run: the candidate equations per state, the ranking rule, warnings and term inclusion probabilities. */
function DynamicsResults({ result, experimentId, busy, onSimulate }: { result: DiscoveryResult; experimentId: string; busy: boolean; onSimulate: () => void }) {
  const incl = (result.details?.inclusion_probabilities ?? null) as Record<string, Record<string, number>> | null;
  const backend = (result.details?.backend ?? null) as { name?: string; version?: string; licence?: string } | null;
  const rec = result.candidates.filter((c) => c.recommended);
  const others = result.candidates.filter((c) => !c.recommended && c.on_pareto_front);
  return (
    <section className="card" aria-labelledby="discover-dyn-results">
      <h3 id="discover-dyn-results">Candidate differential equations</h3>
      <p className="small muted">Ranking: {result.ranking_rule}</p>
      {backend?.name && <p className="small muted">Backend: {backend.name}{backend.version ? ` ${backend.version}` : ""}{backend.licence ? ` (${backend.licence})` : ""}</p>}
      {result.warnings.map((w, i) => <div key={i} className={`note ${w.severity === "error" ? "bad" : "warn"}`}><strong>{w.code}</strong>: {w.message}</div>)}
      <div className="table-wrap">
        <table className="plain">
          <caption className="sr-only">Candidate equations, one row per state of each candidate system on the Pareto front; the recommended system first</caption>
          <thead><tr><th scope="col">System</th><th scope="col">Equation</th><th scope="col">Terms (system)</th><th scope="col">Validation error</th><th scope="col">Test error</th><th scope="col">Status</th></tr></thead>
          <tbody>
            {[...rec, ...others].map((c) => (
              <tr key={c.id} className={c.recommended ? "recommended" : undefined}>
                <td>{c.id.replace(/-[^-]+$/, "")}</td>
                <td><code>{c.lhs ?? ""} = {c.infix}</code>{c.recommended && <span className="badge good">recommended</span>}</td>
                <td>{c.complexity}</td>
                <td>{fmt(c.metrics.rmse_validation)}</td>
                <td>{fmt(c.metrics.rmse_test)}</td>
                <td><span className="badge warn">{CANDIDATE_LABEL}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {incl && Object.keys(incl).length > 0 && (
        <details>
          <summary>Term inclusion probabilities (ensemble)</summary>
          <div className="table-wrap">
            <table className="plain">
              <caption className="sr-only">Share of ensemble models that kept each term</caption>
              <thead><tr><th scope="col">Equation</th><th scope="col">Term</th><th scope="col">Inclusion</th></tr></thead>
              <tbody>
                {Object.entries(incl).flatMap(([eq, terms]) => Object.entries(terms).filter(([, p]) => p > 0).sort((a, b) => b[1] - a[1]).map(([term, p]) => (
                  <tr key={`${eq}-${term}`}><td>{eq}</td><td><code>{term}</code></td><td>{fmt(p)}</td></tr>
                )))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      <div className="row">
        <Button className="btn" isDisabled={busy || rec.length === 0} onPress={onSimulate}>{busy ? "Working…" : "Simulate the recommended system"}</Button>
      </div>
      <p><a href={`${U}/experiments/${experimentId}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${experimentId}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
    </section>
  );
}

/** Results of the model arena (D27): one table ranked by held-out RMSE, failures listed, and the forecasts against the held-out data. */
function ArenaResults({ arena, result, experimentId }: { arena: Arena; result: DiscoveryResult; experimentId: string }) {
  const ok = arena.rows.filter((r) => r.status === "ok").sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0));
  const failed = arena.rows.filter((r) => r.status !== "ok");
  return (
    <section className="card" aria-labelledby="discover-arena">
      <h3 id="discover-arena">Arena: which model predicts the held-out data best?</h3>
      <p className="small muted">Ranking: {result.ranking_rule}</p>
      {result.warnings.map((w, i) => <div key={i} className={`note ${w.severity === "serious" ? "bad" : w.severity === "info" ? "" : "warn"}`}><strong>{w.code}</strong>: {w.message}</div>)}
      <div className="table-wrap">
        <table className="plain arena">
          <caption className="sr-only">Contestants ranked by the RMSE of {arena.target} on the held-out block</caption>
          <thead><tr><th scope="col">Rank</th><th scope="col">Contestant</th><th scope="col">Fitted model</th><th scope="col">Held-out RMSE</th><th scope="col">Fitting-block RMSE</th><th scope="col">Parameters</th><th scope="col">Warnings</th></tr></thead>
          <tbody>
            {ok.map((r) => (
              <tr key={r.contestant} className={r.rank === 1 ? "recommended" : undefined}>
                <td>{r.rank}{r.tied_with_best && (r.rank ?? 1) > 1 ? " (tie)" : ""}</td>
                <td><code>{r.contestant}</code></td>
                <td><code className="wrap">{r.model}</code></td>
                <td>{fmt(r.rmse_held_out ?? NaN)}</td>
                <td>{fmt(r.rmse_fit ?? NaN)}</td>
                <td>{r.n_params ?? ""}</td>
                <td>{(r.warnings ?? []).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {failed.length > 0 && (
        <>
          <h4>Not ranked</h4>
          <ul>{failed.map((r) => <li key={r.contestant}><code>{r.contestant}</code>: {r.error}</li>)}</ul>
        </>
      )}
      <Chart deps={[experimentId]} label={`Held-out ${arena.target}: observed and each contestant's forecast`}
        build={() => ({ ...baseOption(), tooltip: { ...(baseOption().tooltip as object), trigger: "axis" }, legend: { top: 0 },
          xAxis: { ...(baseOption().xAxis as object), type: "value", name: arena.time_column, min: "dataMin" },
          yAxis: { ...(baseOption().yAxis as object), type: "value", name: arena.target },
          series: [
            { name: "observed", type: "scatter", symbolSize: 6, itemStyle: { color: cssVar("--series-neutral") }, data: arena.observed.t.map((t, i) => [t, arena.observed.y[i]]) },
            ...ok.map((r, k) => {
              const color = k < SLOT_VARS.length ? cssVar(SLOT_VARS[k]!) : cssVar("--series-neutral");
              return { name: r.contestant, type: "line", showSymbol: false, lineStyle: { width: 2, color }, itemStyle: { color }, data: (r.t ?? []).map((t, i) => [t, r.predicted?.[i] ?? null]) };
            }),
          ] })}
        table={{ head: [arena.time_column, "observed", ...ok.map((r) => r.contestant)], rows: arena.observed.t.map((t, i) => [fmt(t), fmt(arena.observed.y[i] ?? NaN), ...ok.map((r) => fmt(r.predicted?.[i] ?? NaN))]) }} />
      <p className="small muted">Fitted on observations up to {arena.time_column} = {fmt(arena.t_split)}; the chart shows the held-out block only.</p>
      <p><a href={`${U}/experiments/${experimentId}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${experimentId}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
    </section>
  );
}
