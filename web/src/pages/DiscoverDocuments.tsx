import { useRef, useState } from "react";
import { Button } from "react-aria-components";
import { fmt } from "../api";
import { Num, Segmented } from "../components/ui";
import { fromDocuments, type ExtractionSummary } from "../usde";

const METHODS = [
  { id: "terms", label: "Names I list" },
  { id: "capitalised", label: "Capitalised words (rough)" },
];

/** Build a network from documents: names that appear together become linked (evidence status "extracted"). */
export function DocumentsToNetwork({ onBuilt }: { onBuilt: (datasetId: string) => void }) {
  const [files, setFiles] = useState<File[]>([]);
  const [method, setMethod] = useState("terms");
  const [terms, setTerms] = useState("");
  const [windowSize, setWindowSize] = useState<number | null>(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [out, setOut] = useState<ExtractionSummary | null>(null);
  const ref = useRef<HTMLInputElement>(null);
  const termList = terms.split(/\n|,/).map((t) => t.trim()).filter(Boolean);
  const build = async () => {
    setError("");
    setOut(null);
    setBusy(true);
    try {
      const name = files.length === 1 ? files[0]!.name.replace(/\.[^.]+$/, "") : "documents";
      const r = await fromDocuments(files, { method, terms: termList, window: windowSize ?? 1, name: `${name} (co-occurrence)` });
      setOut(r.extraction);
      onBuilt(r.dataset.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="stack tight docs-builder">
      <h4>Or build a network from documents</h4>
      <p className="small muted">Text, Markdown, PDF or Word files. Two names are linked when they appear within the same sentence (or within a few sentences); a link's weight counts how often. This shows which names appear together, not how the things they name interact: every link is <b>extracted</b>, not observed.</p>
      <div className="row">
        <label className="btn file-btn">
          {files.length ? `${files.length} document${files.length > 1 ? "s" : ""} chosen` : "Choose documents"}
          <input ref={ref} type="file" multiple aria-label="Choose documents" accept=".txt,.md,.markdown,.pdf,.docx"
            onChange={(e) => setFiles(Array.from(e.target.files ?? []))} style={{ position: "absolute", opacity: 0, width: 1, height: 1 }} />
        </label>
        <Segmented label="Names to look for" value={method} onChange={setMethod} options={METHODS} />
        <Num label="Sentences apart (window)" value={windowSize} onChange={setWindowSize} integer min={1} max={10} />
      </div>
      {method === "terms" && (
        <label className="field">
          <span className="label">Names, one per line or separated by commas</span>
          <textarea aria-label="Names, one per line" rows={3} value={terms} onChange={(e) => setTerms(e.target.value)} placeholder={"Alice\nBob\nAcme Corporation"} />
        </label>
      )}
      <div className="row">
        <Button className="btn primary" isDisabled={busy || files.length === 0 || (method === "terms" && termList.length === 0)} onPress={build}>
          {busy ? "Reading…" : "Build the network"}
        </Button>
      </div>
      {error && <div className="note bad" role="alert">{error}</div>}
      {out && (
        <div className="stack tight" role="status">
          <p className="small"><b>{fmt(out.n_entities)} names</b> and <b>{fmt(out.n_links)} links</b> from {out.files.map((f) => `${f.name} (${f.sentences} sentences)`).join(", ")}. <span className="badge warn">extracted</span></p>
          {out.warnings.length > 0 && <ul className="small">{out.warnings.map((w, i) => <li key={i}><code>{w.code}</code>: {w.message}</li>)}</ul>}
          <details className="more">
            <summary>Strongest links and where they were seen</summary>
            <table className="plain">
              <caption className="sr-only">Links with their weight and the first place each was seen</caption>
              <thead><tr><th scope="col">Link</th><th scope="col" className="r">Weight</th><th scope="col">First seen</th></tr></thead>
              <tbody>{out.top_links.slice(0, 10).map((l) => (
                <tr key={`${l.source}|${l.target}`}><td>{l.source} — {l.target}</td><td className="r num">{l.weight}</td>
                  <td className="small">{l.provenance[0] ? `${l.provenance[0].file}, ${l.provenance[0].where}: “${l.provenance[0].text}”` : ""}</td></tr>
              ))}</tbody>
            </table>
          </details>
        </div>
      )}
    </div>
  );
}
