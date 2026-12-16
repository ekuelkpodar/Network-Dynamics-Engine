import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "react-aria-components";
import { fmt } from "../api";
import { Check, Num, Pick, Segmented } from "../components/ui";
import {
  CANDIDATE_LABEL, U, cancelJob, engines, experiment, jobStatus, listDatasets, profileOf, submitJob, upload,
  type Dataset, type DiscoveryResult, type EngineSpec, type Experiment, type JobStatus, type Profile,
} from "../usde";

const DONE = ["succeeded", "failed", "cancelled"];

/** Discover: upload a table, read its assessment, and search for candidate equations (USDE D11). */
export function Discover() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [specs, setSpecs] = useState<EngineSpec[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [inputs, setInputs] = useState<string[]>([]);
  const [backends, setBackends] = useState<string[]>([]);
  const [split, setSplit] = useState("random");
  const [seed, setSeed] = useState<number | null>(0);
  const [timeLimit, setTimeLimit] = useState<number | null>(120);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [done, setDone] = useState<{ experiment: Experiment; result: DiscoveryResult | null } | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const refresh = () => listDatasets().then(setDatasets).catch((e) => setError((e as Error).message));
  useEffect(() => {
    refresh();
    engines().then(setSpecs).catch(() => setSpecs([]));
  }, []);

  const ds = datasets.find((d) => d.id === datasetId) ?? null;
  const latest = ds ? ds.versions[ds.versions.length - 1]! : null;
  const numeric = useMemo(() => (latest?.data_schema.variables ?? []).filter((v) => v.dtype === "numeric" || v.dtype === "integer").map((v) => v.name), [latest]);
  const d11 = specs.find((s) => s.id === "D11");

  useEffect(() => {
    setProfile(null);
    setDone(null);
    setJob(null);
    if (!datasetId) return;
    profileOf(datasetId).then(setProfile).catch((e) => setError((e as Error).message));
  }, [datasetId]);
  useEffect(() => {
    if (!numeric.length) return;
    const t = numeric[numeric.length - 1]!;
    setTarget(t);
    setInputs(numeric.filter((n) => n !== t));
  }, [numeric]);
  useEffect(() => {
    // a backend entry is its id, optionally followed by a note in parentheses ("pysr (experimental, ...)")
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
    if (!ds || !target) return;
    setError("");
    setDone(null);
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

  const running = !!job && !DONE.includes(job.status);
  const result = done?.result ?? null;
  return (
    <div className="page discover">
      <div className="page-head">
        <h2>Discover</h2>
        <p className="muted">Upload a table and search for equations that describe it. Every equation found here is a <strong>{CANDIDATE_LABEL}</strong>: a hypothesis to test further, not part of the verified catalogue.</p>
      </div>

      <section className="card" aria-labelledby="discover-data">
        <h3 id="discover-data">1. Data</h3>
        <div className="row">
          <label className="btn primary file-btn">
            {busy ? "Uploading…" : "Upload a file"}
            <input ref={fileRef} type="file" aria-label="Upload a data file" accept=".csv,.tsv,.json,.jsonl,.parquet,.xlsx,.npy,.npz" onChange={(e) => onFile(e.target.files?.[0])} style={{ position: "absolute", opacity: 0, width: 1, height: 1 }} />
          </label>
          {datasets.length > 0 && (
            <Pick label="Dataset" value={datasetId} onChange={setDatasetId} placeholder="Choose a dataset"
              options={datasets.map((d) => ({ id: d.id, label: d.name, hint: `${d.versions[d.versions.length - 1]!.data_schema.kind} · ${d.id}` }))} />
          )}
        </div>
        {latest && (
          <p className="small muted">
            {latest.filename} · {latest.data_schema.kind} · {latest.data_schema.n_rows ?? latest.data_schema.n_nodes} {latest.data_schema.n_rows ? "rows" : "nodes"} · version <code>{latest.version.slice(0, 12)}</code>
          </p>
        )}
      </section>

      {profile && (
        <section className="card" aria-labelledby="discover-assess">
          <h3 id="discover-assess">2. Assessment</h3>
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

      {ds && numeric.length > 1 && (
        <section className="card" aria-labelledby="discover-setup">
          <h3 id="discover-setup">3. Search for an equation</h3>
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
          <div className="row">
            <Num label="Seed" value={seed} onChange={setSeed} integer min={0} />
            <Num label="Time limit (s)" value={timeLimit} onChange={setTimeLimit} min={5} max={3600} />
          </div>
          <div className="row">
            <Button className="btn primary" isDisabled={running || !target || inputs.length === 0 || backends.length === 0} onPress={run}>Run discovery</Button>
            {running && <Button className="btn" onPress={() => cancelJob(job!.id).catch(() => undefined)}>Cancel</Button>}
          </div>
          {job && (
            <p className="small" role="status" aria-live="polite">
              {job.status === "queued" || job.status === "running" || job.status === "created"
                ? `Running: ${Math.round(100 * (job.progress?.fraction ?? 0))} % · ${job.progress?.message ?? ""}`
                : `Finished: ${job.status}${job.error ? ` (${job.error})` : ""}`}
            </p>
          )}
        </section>
      )}

      {error && <div className="note bad" role="alert">{error}</div>}

      {result && done && (
        <section className="card" aria-labelledby="discover-results">
          <h3 id="discover-results">Candidate equations</h3>
          <p className="small muted">Ranking: {result.ranking_rule}</p>
          {result.warnings.map((w, i) => <div key={i} className={`note ${w.severity === "error" ? "bad" : "warn"}`}>{w.message}</div>)}
          <div className="table-wrap">
            <table className="plain">
              <caption className="sr-only">Candidate equations, Pareto front first</caption>
              <thead><tr><th scope="col">Equation</th><th scope="col">Complexity</th><th scope="col">Validation RMSE</th><th scope="col">Test RMSE</th><th scope="col">Method</th><th scope="col">Status</th></tr></thead>
              <tbody>
                {[...result.candidates].filter((c) => c.on_pareto_front).sort((a, b) => a.complexity - b.complexity).map((c) => (
                  <tr key={c.id} className={c.recommended ? "recommended" : undefined}>
                    <td><code>{c.lhs ?? target} = {c.infix}</code>{c.recommended && <span className="badge good">recommended</span>}</td>
                    <td>{c.complexity}</td>
                    <td>{fmt(c.metrics.rmse_validation)}</td>
                    <td>{fmt(c.metrics.rmse_test)}</td>
                    <td>{c.backend}</td>
                    <td><span className="badge warn">{CANDIDATE_LABEL}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p><a href={`${U}/experiments/${done.experiment.id}/report?format=html`} target="_blank" rel="noreferrer">Open the full report</a> · <a href={`${U}/experiments/${done.experiment.id}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a></p>
        </section>
      )}
    </div>
  );
}
