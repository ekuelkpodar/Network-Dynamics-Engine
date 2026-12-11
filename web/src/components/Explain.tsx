import { useEffect, useMemo, useState } from "react";
import { Button, Dialog, Heading, Modal, ModalOverlay } from "react-aria-components";
import { get, post, type Concept, type Explanation, type ModelDetail } from "../api";
import type { ExplainFor } from "../state";
import { Segmented } from "./ui";

function ModelText({ what }: { what: ExplainFor }) {
  const [data, setData] = useState<Explanation | null>(null);
  const [fallback, setFallback] = useState<ModelDetail | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    setData(null);
    setFallback(null);
    setError("");
    post<Explanation>("/api/explain", { model: what.model, params: what.params ?? {}, variant: what.variant ?? null, network_id: what.networkId ?? null })
      .then((d) => live && setData(d))
      .catch(() =>
        get<ModelDetail>(`/api/models/${what.model}`)
          .then((d) => live && setFallback(d))
          .catch((e: Error) => live && setError(e.message)),
      );
    return () => {
      live = false;
    };
  }, [what]);
  if (error) return <p className="note bad">{error}</p>;
  if (fallback) {
    return (
      <>
        <Heading slot="title" level={2}>{fallback.row.name}</Heading>
        <p>{fallback.row.mechanism}</p>
        <p className="note info">This model is in the registry but is not implemented yet, so there is no step-by-step explanation generated from a running rule. {fallback.blocked_reason ?? ""}</p>
      </>
    );
  }
  if (!data) return <p className="muted">Loading…</p>;
  return (
    <>
      <Heading slot="title" level={2}>{data.name}</Heading>
      <p>{data.summary}</p>
      <h3>How it works</h3>
      <ul>{data.steps.map((s) => <li key={s}>{s}</li>)}</ul>
      {data.parameters.length > 0 && (
        <>
          <h3>Parameters</h3>
          <table className="plain">
            <thead><tr><th>Symbol</th><th>Meaning</th><th>Default</th></tr></thead>
            <tbody>
              {data.parameters.map((p) => (
                <tr key={p.name}>
                  <td><b>{p.symbol || p.name}</b></td>
                  <td>{p.meaning}</td>
                  <td>{p.default === null ? "none: you choose" : <>{String(p.default)} <span className="small muted">({p.origin === "source" ? "from the source" : "chosen here"}: {p.reason})</span></>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {data.thresholds.length > 0 && (
        <>
          <h3>On this network</h3>
          <ul>{data.thresholds.map((s) => <li key={s}>{s}</li>)}</ul>
        </>
      )}
      <h3>What to look at</h3>
      <ul>{data.watch.map((s) => <li key={s}>{s}</li>)}</ul>
      <h3>Source</h3>
      <p>
        {data.source.url ? <a href={data.source.url} target="_blank" rel="noreferrer">{data.source.implemented_from}</a> : data.source.implemented_from}
        <br /><span className="small muted">Read: {data.source.locations}</span>
      </p>
      {data.source.substitute && <p className="note info">Implemented from a substitute source: the registry's own source could not be read or does not define this process.</p>}
      {data.notes && <p className="small muted">{data.notes}</p>}
    </>
  );
}

function Glossary() {
  const [all, setAll] = useState<Concept[]>([]);
  const [q, setQ] = useState("");
  const [type, setType] = useState("all");
  useEffect(() => {
    get<Concept[]>("/api/glossary").then(setAll).catch(() => setAll([]));
  }, []);
  const types = useMemo(() => ["all", ...Array.from(new Set(all.map((c) => c.Type))).sort()], [all]);
  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return all
      .filter((c) => (type === "all" || c.Type === type) && (!needle || c.Concept.toLowerCase().includes(needle) || c.Definition.toLowerCase().includes(needle)))
      .sort((a, b) => a.Concept.localeCompare(b.Concept));
  }, [all, q, type]);
  return (
    <>
      <Heading slot="title" level={2}>Glossary</Heading>
      <div className="field">
        <label htmlFor="gloss-q">Search {all.length} terms</label>
        <input id="gloss-q" type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. threshold, percolation" />
      </div>
      <div className="field">
        <label htmlFor="gloss-type">Kind</label>
        <select id="gloss-type" className="input" value={type} onChange={(e) => setType(e.target.value)}>
          {types.map((t) => <option key={t} value={t}>{t === "all" ? "All kinds" : t}</option>)}
        </select>
      </div>
      <p className="small muted" role="status">{shown.length} term{shown.length === 1 ? "" : "s"}. Definitions are from the model registry.</p>
      <div>
        {shown.map((c) => (
          <div key={c.Concept} className="glossary-item">
            <b>{c.Concept} <span className="tag">{c.Type}</span></b>
            {c.Definition}
            {c.Source && /^https?:/.test(c.Source) && <> <a href={c.Source} target="_blank" rel="noreferrer" className="small">source</a></>}
          </div>
        ))}
      </div>
    </>
  );
}

export function ExplainPanel({ what, open, onClose }: { what: ExplainFor | null; open: boolean; onClose: () => void }) {
  const [tab, setTab] = useState("model");
  useEffect(() => {
    if (open) setTab(what ? "model" : "glossary");
  }, [open, what]);
  return (
    <ModalOverlay className="sheet-overlay" isOpen={open} onOpenChange={(o) => !o && onClose()} isDismissable>
      <Modal className="sheet">
        <Dialog aria-label="Explain">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <Segmented label="Explain" value={tab} onChange={setTab} options={[{ id: "model", label: "This model" }, { id: "glossary", label: "Glossary" }]} />
            <Button className="btn small" onPress={onClose}>Close</Button>
          </div>
          {tab === "model" ? (what ? <ModelText what={what} /> : <><Heading slot="title" level={2}>No model chosen</Heading><p>Pick a model on the Models page, then open Explain again.</p></>) : <Glossary />}
        </Dialog>
      </Modal>
    </ModalOverlay>
  );
}
