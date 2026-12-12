import { useEffect, useMemo, useState } from "react";
import { Button, Input, Label, ListBox, ListBoxItem, SearchField } from "react-aria-components";
import { get, type Meta, type ModelDetail, type ModelRow } from "../api";
import { Pick, StateBadge } from "../components/ui";
import { useApp } from "../state";

const ALL = "__all";

function isLink(v: unknown): v is string {
  return typeof v === "string" && /^https?:\/\//.test(v);
}

function Value({ v }: { v: unknown }) {
  if (v === null || v === undefined || v === "") return <span className="muted">–</span>;
  if (Array.isArray(v)) return <>{v.length ? v.join(", ") : <span className="muted">–</span>}</>;
  if (isLink(v)) return <a href={v} target="_blank" rel="noreferrer">{v.replace(/^https?:\/\//, "")}</a>;
  return <>{String(v)}</>;
}

const ROW_FIELDS: [string, string][] = [
  ["key_parameters", "Key parameters (registry)"],
  ["state_type", "State"],
  ["time", "Time"],
  ["randomness", "Randomness"],
  ["claimed_substrates", "Substrates claimed"],
  ["substrate_confidence", "Substrate confidence"],
  ["domains", "Domains"],
  ["interaction_order", "Interaction order"],
  ["scale_coupling", "Scale coupling"],
  ["causal_measure", "Causal measure"],
  ["known_library", "Known libraries"],
  ["description_check", "Description check"],
  ["absorbs", "Absorbs draft entries"],
  ["build_wave", "Build wave"],
  ["status", "Registry status"],
];

function Detail({ id }: { id: string }) {
  const app = useApp();
  const [d, setD] = useState<ModelDetail | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    setD(null);
    setErr("");
    const c = new AbortController();
    get<ModelDetail>(`/api/models/${id}`, c.signal).then(setD).catch((e: Error) => e.name !== "AbortError" && setErr(e.message));
    return () => c.abort();
  }, [id]);
  if (err) return <div className="note bad">Could not load this model: {err}</div>;
  if (!d) return <p className="muted">Loading…</p>;
  const { row, spec } = d;
  return (
    <div className="stack">
      <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
        <div className="stack tight grow">
          <div className="row">
            <h2>{row.name}</h2>
            <StateBadge state={d.state} />
          </div>
          <div className="row small muted">
            <span className="mono">{row.id}</span>
            <span>{row.family}</span>
            <span className="tag">Engine {row.engine}</span>
          </div>
        </div>
        {spec && (
          <Button className="btn primary" onPress={() => { app.setModel(row.id); app.go(app.network || spec.substrates.includes("none") ? "experiment" : "network"); }}>
            Use this model →
          </Button>
        )}
      </div>

      <p>{spec ? spec.summary : row.mechanism}</p>

      {!spec && d.state === "blocked" && (
        <div className="note bad"><b>Blocked.</b> {d.blocked_reason} Nothing is implemented for this model until its source can be read.</div>
      )}
      {!spec && d.state === "not started" && (
        <div className="note">This model is in the registry but has not been implemented yet, so it cannot be run. The registry's description is shown below.</div>
      )}
      {spec && d.state === "implemented-unverified" && (
        <div className="note warn"><b>Not verified.</b> Not every check listed below passed in the last recorded test run. Treat results with care.</div>
      )}
      {spec?.source.substitute && (
        <div className="note warn">
          <b>Substitute source.</b> The registry's own source (<Value v={spec.source.registry_source} />) could not be read or does not define this process. It is implemented from the paper below instead.
        </div>
      )}

      {spec && (
        <>
          <section className="stack tight">
            <h4>Parameters</h4>
            {spec.params.length === 0 ? <p className="muted">This model has no parameters.</p> : (
              <table className="plain">
                <thead><tr><th>Name</th><th>Meaning</th><th>Default</th></tr></thead>
                <tbody>
                  {spec.params.map((p) => (
                    <tr key={p.name}>
                      <td><span className="mono">{p.name}</span>{p.symbol && p.symbol !== p.name && <span className="muted"> ({p.symbol})</span>}</td>
                      <td>{p.meaning}{p.kind === "choice" && <span className="muted"> One of: {p.choices.join(", ")}.</span>}</td>
                      <td>
                        {p.default === null ? <span className="muted">None: you choose. The source gives no value.</span> : (
                          <>
                            <span className="mono">{String(p.default)}</span>{" "}
                            <span className="muted">{p.default_origin === "source" ? "from the source" : "chosen by UNDE"}{p.default_reason && `: ${p.default_reason}`}</span>
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>

          <section className="stack tight">
            <h4>Implemented from</h4>
            <p>{spec.source.implemented_from}. <a href={spec.source.url} target="_blank" rel="noreferrer">Open source</a></p>
            <p className="small muted">Read: {spec.source.read === "full" ? "in full" : "the relevant sections"}. {spec.source.locations}</p>
          </section>

          <section className="stack tight">
            <h4>How it was checked</h4>
            <table className="plain">
              <tbody>
                {spec.verification.map((v) => (
                  <tr key={v.test}>
                    <td><span className="mono">{v.test}</span></td>
                    <td>
                      <span className={`badge ${v.outcome === "passed" ? "good" : v.outcome === "failed" ? "bad" : "warn"}`}>
                        <span aria-hidden="true">{v.outcome === "passed" ? "✓" : "!"}</span>{v.outcome}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          {spec.notes && <section className="stack tight"><h4>Notes</h4><p className="small">{spec.notes}</p></section>}
        </>
      )}

      <details className="more">
        <summary>All details from the registry</summary>
        <div className="stack">
          <dl className="kv">
            <dt>Mechanism</dt><dd>{row.mechanism}</dd>
            <dt>Registry source</dt><dd><Value v={row.source} /></dd>
            {ROW_FIELDS.map(([k, label]) => (
              <div key={k} style={{ display: "contents" }}><dt>{label}</dt><dd><Value v={row[k]} /></dd></div>
            ))}
          </dl>
          {d.relations.length > 0 && (
            <section className="stack tight">
              <h4>Related models</h4>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {d.relations.map((r, i) => (
                  <li key={i}>
                    {r.from === row.id ? "This model" : <Button className="btn quiet small" onPress={() => app.setViewModel(r.from)}>{r.other_name || r.from}</Button>}
                    {" "}{r.relation}{" "}
                    {r.to === row.id ? "this model" : <Button className="btn quiet small" onPress={() => app.setViewModel(r.to)}>{r.other_name || r.to}</Button>}
                    {r.note && <span className="muted">. {r.note}</span>}
                  </li>
                ))}
              </ul>
            </section>
          )}
          {d.aliases.length > 0 && (
            <section className="stack tight">
              <h4>Also known as</h4>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {d.aliases.map((a, i) => <li key={i}>{a["Named model"]}<span className="muted">. {a["Relation"]}</span></li>)}
              </ul>
            </section>
          )}
          {d.concepts.length > 0 && (
            <section className="stack tight">
              <h4>Concepts</h4>
              <dl className="kv">
                {d.concepts.map((c, i) => <div key={i} style={{ display: "contents" }}><dt>{c["Concept"]}</dt><dd>{c["Definition"]}</dd></div>)}
              </dl>
            </section>
          )}
        </div>
      </details>
    </div>
  );
}

export function Explorer() {
  const app = useApp();
  const [rows, setRows] = useState<ModelRow[] | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [err, setErr] = useState("");
  const [text, setText] = useState("");
  const [show, setShow] = useState("runnable");
  const [engine, setEngine] = useState(ALL);
  const [family, setFamily] = useState(ALL);
  const [domain, setDomain] = useState(ALL);
  const [substrate, setSubstrate] = useState(ALL);

  useEffect(() => {
    Promise.all([get<ModelRow[]>("/api/models"), get<Meta>("/api/meta")])
      .then(([r, m]) => { setRows(r); setMeta(m); })
      .catch((e: Error) => setErr(e.message));
  }, []);

  const filtered = useMemo(() => {
    if (!rows) return [];
    const t = text.trim().toLowerCase();
    return rows.filter((m) => {
      if (show === "runnable" && !m.state.startsWith("implemented")) return false;
      if (engine !== ALL && m.engine !== engine) return false;
      if (family !== ALL && m.family !== family) return false;
      if (domain !== ALL && !m.domains.includes(domain)) return false;
      if (substrate !== ALL && !m.substrates.includes(substrate)) return false;
      if (t && !(m.name.toLowerCase().includes(t) || m.mechanism.toLowerCase().includes(t) || m.id.toLowerCase() === t)) return false;
      return true;
    });
  }, [rows, text, show, engine, family, domain, substrate]);

  const runnable = rows?.filter((m) => m.state.startsWith("implemented")).length ?? 0;
  const selected = app.viewModel;
  const opt = (items: string[], all: string) => [{ id: ALL, label: all }, ...items.map((i) => ({ id: i, label: i }))];

  return (
    <div className="page" style={{ height: "100%" }}>
      <div className="page-head">
        <div>
          <h2>Model explorer</h2>
          <p>
            {rows ? `${rows.length} models in the registry. ${runnable} can be run today; each of those has been checked against a known result.` : "Loading the registry…"}
          </p>
        </div>
      </div>
      {err && <div className="note bad">Could not reach the UNDE service: {err}</div>}
      <div className="explorer">
        <div className="card flush">
          <div className="filters">
            <SearchField className="field" value={text} onChange={setText} aria-label="Search models">
              <Label className="sr-only">Search models</Label>
              <Input placeholder="Search by name or mechanism" />
            </SearchField>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <div className="segmented" role="radiogroup" aria-label="Which models to show">
                {[["runnable", `Can be run (${runnable})`], ["all", `All (${rows?.length ?? 0})`]].map(([id, label]) => (
                  <span key={id} role="radio" tabIndex={0} aria-checked={show === id} data-selected={show === id ? "" : undefined}
                    onClick={() => setShow(id!)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), setShow(id!))}>
                    {label}
                  </span>
                ))}
              </div>
              <span className="small muted" aria-live="polite">{filtered.length} shown</span>
            </div>
            <details className="more">
              <summary>More filters</summary>
              <div className="filter-grid">
                <Pick label="Engine" value={engine} onChange={setEngine} options={[{ id: ALL, label: "Any engine" }, ...(meta?.engines ?? []).map((e) => ({ id: e.code, label: `${e.code} ${e.name}`, hint: `${e.models} models` }))]} />
                <Pick label="Family" value={family} onChange={setFamily} options={opt(meta?.families ?? [], "Any family")} />
                <Pick label="Domain" value={domain} onChange={setDomain} options={opt(meta?.domains ?? [], "Any domain")} />
                <Pick label="Substrate" value={substrate} onChange={setSubstrate} options={opt(meta?.substrates ?? [], "Any substrate")} />
              </div>
            </details>
          </div>
          <ListBox
            className="model-list"
            aria-label="Models"
            selectionMode="single"
            selectedKeys={selected ? [selected] : []}
            onSelectionChange={(keys) => { const k = [...(keys as Set<string>)][0]; if (k) app.setViewModel(k); }}
            items={filtered}
            renderEmptyState={() => <div className="empty"><p>No models match these filters.</p></div>}
          >
            {(m) => (
              <ListBoxItem id={m.id} textValue={m.name}>
                <span className="mono small muted">{m.id}</span>
                <span className="name">{m.name}</span>
                <StateBadge state={m.state} />
              </ListBoxItem>
            )}
          </ListBox>
        </div>
        <div className="card detail">
          {selected ? <Detail id={selected} /> : (
            <div className="empty">
              <h3>Pick a model</h3>
              <p>Choose a model on the left to see what it does, where it comes from and how it was checked.<br />New here? Start with <Button className="btn quiet" onPress={() => app.setViewModel("PM-003")}>SIR</Button>, the standard epidemic model.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
