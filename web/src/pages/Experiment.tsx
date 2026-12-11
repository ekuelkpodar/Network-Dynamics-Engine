import { useEffect, useMemo, useState } from "react";
import { Button, Input, Label, TextField } from "react-aria-components";
import { fmt, get, post, type CheckResult, type ExperimentRequest, type Job, type ModelDetail, type ModelRow, type ParamSpec, type Spec } from "../api";
import { Num, Pick, Segmented } from "../components/ui";
import { useApp } from "../state";

function ParamField({ p, value, onChange }: { p: ParamSpec; value: number | string | null; onChange: (v: number | string | null) => void }) {
  const origin =
    p.default === null
      ? "No default: the source paper gives no value, so you choose."
      : p.default_origin === "source"
        ? `Default ${p.default} is from the source paper${p.default_reason ? ` (${p.default_reason})` : ""}.`
        : `Default ${p.default} was chosen by UNDE${p.default_reason ? `: ${p.default_reason}` : ""}.`;
  const range = p.lower !== null && p.upper !== null ? ` Between ${p.lower} and ${p.upper}.` : p.lower !== null ? ` At least ${p.lower}.` : "";
  const label = <>{p.meaning.charAt(0).toUpperCase() + p.meaning.slice(1)} <span className="muted mono">{p.symbol || p.name}</span></>;
  if (p.kind === "choice") {
    return <Pick label={p.meaning.charAt(0).toUpperCase() + p.meaning.slice(1)} value={value === null ? null : String(value)} onChange={onChange} options={p.choices.map((c) => ({ id: c, label: c }))} help={origin} />;
  }
  return <Num label={label} value={typeof value === "number" ? value : null} onChange={onChange} min={p.lower ?? undefined} max={p.upper ?? undefined} required help={`${origin}${range}${p.unit ? ` Unit: ${p.unit}.` : ""}`} />;
}

export function Experiment() {
  const app = useApp();
  const [runnable, setRunnable] = useState<ModelRow[]>([]);
  const [spec, setSpec] = useState<Spec | null>(null);
  const [variant, setVariant] = useState("__default");
  const [params, setParams] = useState<Record<string, number | string | null>>({});
  const [initMode, setInitMode] = useState("random");
  const [count, setCount] = useState<number | null>(1);
  const [nodesText, setNodesText] = useState("0");
  const [seed, setSeed] = useState<number | null>(1);
  const [maxTime, setMaxTime] = useState<number | null>(null);
  const [maxSteps, setMaxSteps] = useState<number | null>(null);
  const [kind, setKind] = useState("single");
  const [n, setN] = useState<number | null>(200);
  const [check, setCheck] = useState<CheckResult | null>(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    get<ModelRow[]>("/api/models").then((r) => setRunnable(r.filter((m) => m.state.startsWith("implemented")))).catch((e: Error) => setErr(e.message));
  }, []);

  useEffect(() => {
    setSpec(null);
    setCheck(null);
    if (!app.model) return;
    const c = new AbortController();
    get<ModelDetail>(`/api/models/${app.model}`, c.signal).then((d) => {
      if (!d.spec) return;
      setSpec(d.spec);
      setVariant("__default");
      setParams(Object.fromEntries(d.spec.params.map((p) => [p.name, p.default])));
      setInitMode("random");
      setMaxTime(null);
      setMaxSteps(null);
    }).catch((e: Error) => e.name !== "AbortError" && setErr(e.message));
    return () => c.abort();
  }, [app.model]);

  const rule = spec ? (variant === "__default" ? spec.rule : spec.variants[variant] ?? spec.rule) : null;
  const net = app.network;

  const nodes = useMemo(() => nodesText.split(/[\s,;]+/).filter(Boolean).map(Number), [nodesText]);
  const nodesValid = nodes.length > 0 && nodes.every((v) => Number.isInteger(v) && v >= 0 && (!net || v < net.n_nodes));
  const missing = spec ? spec.params.filter((p) => params[p.name] === null || params[p.name] === undefined).map((p) => p.name) : [];

  const request: ExperimentRequest | null = useMemo(() => {
    if (!spec || !net || !rule) return null;
    const clean: Record<string, number | string> = {};
    for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined) clean[k] = v;
    return {
      network_id: net.id, model: spec.id, variant: variant === "__default" ? null : variant, params: clean,
      initial: { mode: initMode, count: rule.single_start ? 1 : Math.max(1, count ?? 1), nodes: initMode === "nodes" && nodesValid ? nodes : [] },
      seed: seed ?? 0, max_time: maxTime, max_steps: maxSteps, kind: kind as "single" | "ensemble", n: Math.max(1, n ?? 1),
    };
  }, [spec, net, rule, params, variant, initMode, count, nodes, nodesValid, seed, maxTime, maxSteps, kind, n]);

  useEffect(() => {
    if (!request || missing.length) return setCheck(null);
    const c = new AbortController();
    const t = setTimeout(() => {
      post<CheckResult>("/api/experiments/check", request, c.signal).then(setCheck).catch(() => undefined);
    }, 350);
    return () => { clearTimeout(t); c.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [JSON.stringify(request), missing.length]);

  const problems: string[] = [];
  if (missing.length) problems.push(`Set a value for: ${missing.join(", ")}.`);
  if (initMode === "nodes" && !nodesValid) problems.push(`Starting nodes must be whole numbers from 0 to ${net ? net.n_nodes - 1 : "n − 1"}.`);
  if (rule?.needs_max_time && maxTime === null) problems.push("This model has no end state: set a time limit.");
  if (check && !check.ok) for (const e of check.errors) if (!problems.includes(e)) problems.push(e);

  const run = async () => {
    if (!request) return;
    setErr("");
    setBusy(true);
    try {
      const job = await post<Job>("/api/runs", request);
      app.startRun(request, job);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (!net) {
    return (
      <div className="page"><div className="card"><div className="empty">
        <h3>Build a network first</h3>
        <p>An experiment needs a network to run on.</p>
        <Button className="btn primary" onPress={() => app.go("network")}>Go to the network builder</Button>
      </div></div></div>
    );
  }

  const variantOptions = spec ? [{ id: "__default", label: spec.rule.mode === "walker" ? "One sampled walker" : spec.rule.mode === "iterate" ? "Exact probabilities" : "Standard" }, ...Object.entries(spec.variants).map(([k, v]) => ({ id: k, label: v.mode === "walker" ? "One sampled walker" : v.mode === "iterate" ? "Exact probabilities" : k }))] : [];
  const seedWord = rule?.kind === "compartmental" ? "initially infected nodes" : rule?.kind === "activation" ? "initially active nodes" : rule?.single_start ? "starting node" : "starting nodes";
  const timeUnit = rule?.kind === "compartmental" || rule?.mode === "flow" ? "model time" : "steps";
  const initOptions = (rule?.init_modes ?? ["random"]).map((m) => ({ id: m, label: m === "random" ? "Chosen at random" : m === "nodes" ? "Nodes I pick" : "Random value on every node" }));

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Experiment builder</h2>
          <p>Choose a model and its settings. The network is the one you built: {fmt(net.n_nodes)} nodes, mean degree {fmt(net.mean_degree)}.</p>
        </div>
      </div>
      <div className="cols wide-right">
        <div className="stack">
          <div className="card">
            <Pick label="Model" value={app.model} onChange={(v) => app.setModel(v)} placeholder="Choose a model"
              options={runnable.map((m) => ({ id: m.id, label: m.name, hint: m.mechanism }))}
              help={spec ? spec.summary : "Only models that are implemented and checked are listed. Browse all 323 in the model explorer."} />
            {spec && Object.keys(spec.variants).length > 0 && <Segmented label="What to compute" value={variant} onChange={setVariant} options={variantOptions} />}
          </div>

          {spec && rule && (
            <>
              <div className="card">
                <h3>Parameters</h3>
                {spec.params.length === 0 && <p className="muted">This model has no parameters.</p>}
                {spec.params.map((p) => <ParamField key={p.name} p={p} value={params[p.name] ?? null} onChange={(v) => setParams({ ...params, [p.name]: v })} />)}
              </div>

              <div className="card">
                <h3>Starting condition</h3>
                <Segmented label={`How to choose the ${seedWord}`} value={initMode} onChange={setInitMode} options={initOptions} />
                {initMode === "random" && !rule.single_start && (
                  <Num label={`Number of ${seedWord}`} value={count} onChange={setCount} min={1} max={net.n_nodes} integer required
                    help={rule.kind === "linear" ? "One unit is shared equally among these nodes." : "Drawn afresh in every realisation, from the run's seed."} />
                )}
                {initMode === "nodes" && (
                  <TextField className="field" value={nodesText} onChange={setNodesText} isInvalid={!nodesValid}>
                    <Label>{rule.single_start ? "Node number" : "Node numbers"}</Label>
                    <Input className="input mono" />
                    <span className="help">Nodes are numbered from 0 to {fmt(net.n_nodes - 1)}. Separate several with commas.</span>
                  </TextField>
                )}
                {initMode === "random-values" && <p className="small muted">Every node starts with an independent value between 0 and 1, drawn from the run's seed.</p>}
              </div>

              <details className="more card">
                <summary>Stopping and seed</summary>
                <div className="stack">
                  <Num label={`Time limit (${timeUnit})`} value={maxTime} onChange={setMaxTime} min={0} required={rule.needs_max_time} placeholder="none"
                    help={rule.needs_max_time ? "Required: this model never stops on its own." : "Optional. The run also stops when nothing more can change."} />
                  <Num label="Step limit" value={maxSteps} onChange={setMaxSteps} min={1} integer placeholder="engine default" help="Optional cap on the number of events, rounds or iterations. Every run has one, so no run is endless." />
                  <Num label="Random seed" value={seed} onChange={setSeed} min={0} integer help="The same seed and settings always give the same result." />
                </div>
              </details>
            </>
          )}
        </div>

        <div className="stack">
          <div className="card">
            <h3>Run</h3>
            <Segmented label="What to run" value={kind} onChange={setKind} options={[{ id: "single", label: "One realisation, live" }, { id: "ensemble", label: "Many realisations" }]} />
            {kind === "single"
              ? <p className="small muted">Watch one run unfold on the network. A single run of a random process is one possible outcome, not the typical one.</p>
              : <Num label="Number of realisations" value={n} onChange={setN} min={1} max={100000} integer required help="Independent runs with different random numbers. Shows the spread of outcomes, including rare large ones." />}
            {problems.map((p) => <div key={p} className="note bad" role="alert">{p}</div>)}
            {err && <div className="note bad" role="alert">{err}</div>}
            <div className="row end">
              <Button className="btn primary" onPress={run} isDisabled={!request || problems.length > 0 || busy}>{busy ? "Starting…" : "Run ▶"}</Button>
            </div>
          </div>
          {check && check.hints.length > 0 && (
            <div className="card">
              <h3>What to expect</h3>
              {check.hints.map((h, i) => <div key={i} className={`note ${h.level === "warn" ? "warn" : "info"}`}>{h.text}</div>)}
              <p className="small muted">These compare your settings with known results. They are guides and do not change the run.</p>
            </div>
          )}
          {!spec && <div className="card"><div className="empty"><h3>Choose a model</h3><p>Pick one from the list, or browse the <Button className="btn quiet" onPress={() => app.go("models")}>model explorer</Button>.</p></div></div>}
        </div>
      </div>
    </div>
  );
}
