import { useEffect, useRef, useState } from "react";
import { Button, Input, Label, TextField } from "react-aria-components";
import { fmt, get, post, type GeneratorInfo, type NetworkInfo } from "../api";
import { baseOption, Chart, type EOption } from "../components/Chart";
import { NetworkCanvas } from "../components/NetworkCanvas";
import { Check, Num, Pick, Segmented } from "../components/ui";
import { cssVar, useApp } from "../state";

type Values = Record<string, unknown>;

function DegreeChart({ net }: { net: NetworkInfo }) {
  const { k, p } = net.degree_distribution;
  const [log, setLog] = useState(false);
  const build = (): EOption => {
    const base = baseOption() as Record<string, any>;
    const color = cssVar("--series-blue");
    const pts = k.map((kk, i) => [kk, p[i]!]).filter(([kk]) => !log || kk! > 0);
    return {
      ...base,
      tooltip: { ...base.tooltip, formatter: (items: any[]) => `Degree ${items[0].value[0]}<br/>${(items[0].value[1] * 100).toPrecision(3)} % of nodes` },
      xAxis: { ...base.xAxis, type: log ? "log" : "value", name: "Degree (number of links)", min: log ? 1 : 0, minInterval: 1 },
      yAxis: { ...base.yAxis, type: log ? "log" : "value", name: "Share of nodes", axisLabel: { ...base.yAxis.axisLabel, formatter: (v: number) => (log ? v.toExponential(0) : `${+(v * 100).toPrecision(2)} %`) } },
      series: log
        ? [{ type: "line", data: pts, color, lineStyle: { width: 0 }, symbol: "circle", symbolSize: 8, showSymbol: true, itemStyle: { borderColor: cssVar("--surface"), borderWidth: 2 } }]
        : [{ type: "bar", data: pts, color, barMaxWidth: 24, itemStyle: { borderRadius: [4, 4, 0, 0] } }],
    };
  };
  return (
    <div className="stack tight">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3>Degree distribution</h3>
        <Check checked={log} onChange={setLog}>Log–log axes</Check>
      </div>
      <Chart build={build} deps={[net.id, log]} label={`Degree distribution of the network: mean degree ${fmt(net.mean_degree)}, maximum ${net.max_degree}`}
        table={{ head: ["Degree", "Share of nodes"], rows: k.map((kk, i) => [kk, `${(p[i]! * 100).toPrecision(3)} %`]) }} />
    </div>
  );
}

export function NetworkBuilder() {
  const app = useApp();
  const [gens, setGens] = useState<GeneratorInfo[]>([]);
  const [mode, setMode] = useState("generate");
  const [gen, setGen] = useState("erdos_renyi");
  const [values, setValues] = useState<Record<string, Values>>({});
  const [jsonText, setJsonText] = useState<Record<string, string>>({});
  const [seed, setSeed] = useState<number | null>(1);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [upText, setUpText] = useState("");
  const [upName, setUpName] = useState("uploaded network");
  const [directed, setDirected] = useState(false);
  const [weighted, setWeighted] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    get<GeneratorInfo[]>("/api/generators").then((g) => {
      setGens(g);
      const v: Record<string, Values> = {};
      const j: Record<string, string> = {};
      for (const info of g) {
        v[info.name] = Object.fromEntries(info.fields.map((f) => [f.name, f.default]));
        for (const f of info.fields) if (f.kind === "json") j[`${info.name}.${f.name}`] = JSON.stringify(f.default);
      }
      setValues(v);
      setJsonText(j);
    }).catch((e: Error) => setErr(e.message));
  }, []);

  const info = gens.find((g) => g.name === gen);
  const cur = values[gen] ?? {};
  const set = (name: string, v: unknown) => setValues({ ...values, [gen]: { ...cur, [name]: v } });

  const build = async () => {
    setErr("");
    setBusy(true);
    try {
      let net: NetworkInfo;
      if (mode === "generate") {
        if (!info) return;
        const args: Values = {};
        for (const f of info.fields) {
          if (f.kind === "json") {
            try {
              args[f.name] = JSON.parse(jsonText[`${gen}.${f.name}`] ?? "");
            } catch {
              throw new Error(`${f.label}: not valid JSON, for example ${JSON.stringify(f.default)}`);
            }
          } else {
            if (cur[f.name] === null || cur[f.name] === undefined) throw new Error(`${f.label}: enter a value`);
            args[f.name] = cur[f.name];
          }
        }
        net = await post<NetworkInfo>("/api/networks", { generator: gen, args, seed: info.seeded ? seed ?? 0 : null });
      } else {
        if (!upText.trim()) throw new Error("Paste an edge list or choose a file first.");
        net = await post<NetworkInfo>("/api/networks/upload", { text: upText, name: upName, directed, weighted });
      }
      app.setNetwork(net);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const net = app.network;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Network builder</h2>
          <p>Choose the network the dynamics will run on. Generate one from a standard recipe, or bring your own as a list of links.</p>
        </div>
        {net && <Button className="btn primary" onPress={() => app.go(app.model ? "experiment" : "models")}>{app.model ? "Continue to experiment →" : "Choose a model →"}</Button>}
      </div>
      <div className="cols two">
        <div className="card">
          <Segmented label="Source" value={mode} onChange={setMode} options={[{ id: "generate", label: "Generate" }, { id: "upload", label: "Your own data" }]} />
          {mode === "generate" && info && (
            <>
              <Pick label="Type of network" value={gen} onChange={setGen} options={gens.map((g) => ({ id: g.name, label: g.label, hint: g.summary }))} help={info.summary} />
              {info.fields.map((f) =>
                f.kind === "bool" ? (
                  <div key={f.name} className="field">
                    <Check checked={Boolean(cur[f.name])} onChange={(v) => set(f.name, v)}>{f.label}</Check>
                    <span className="help">{f.help}</span>
                  </div>
                ) : f.kind === "json" ? (
                  <TextField key={f.name} className="field" value={jsonText[`${gen}.${f.name}`] ?? ""} onChange={(v) => setJsonText({ ...jsonText, [`${gen}.${f.name}`]: v })}>
                    <Label>{f.label}</Label>
                    <Input className="input mono" />
                    <span className="help">{f.help}</span>
                  </TextField>
                ) : (
                  <Num key={f.name} label={f.label} value={(cur[f.name] as number | null) ?? null} onChange={(v) => set(f.name, v)} min={f.min} max={f.max} integer={f.kind === "int"} help={f.help} required />
                ),
              )}
              {info.seeded && <Num label="Random seed" value={seed} onChange={setSeed} min={0} integer help="The same seed always gives the same network." />}
            </>
          )}
          {mode === "upload" && (
            <>
              <div className="field">
                <span className="label">Edge list</span>
                <textarea rows={8} value={upText} onChange={(e) => setUpText(e.target.value)} aria-label="Edge list" placeholder={"alice bob\nbob carol\ncarol alice"} />
                <span className="help">One link per line: two node names separated by a space, tab or comma, with an optional weight. Lines starting with # are ignored.</span>
              </div>
              <div className="row">
                <input ref={fileRef} type="file" accept=".txt,.csv,.tsv,.edges,.edgelist,text/plain" style={{ display: "none" }}
                  onChange={async (e) => { const f = e.target.files?.[0]; if (f) { setUpText(await f.text()); setUpName(f.name); } }} />
                <Button className="btn" onPress={() => fileRef.current?.click()}>Choose a file…</Button>
                <Check checked={directed} onChange={setDirected}>Links have a direction</Check>
                <Check checked={weighted} onChange={setWeighted}>Third column is a weight</Check>
              </div>
            </>
          )}
          {err && <div className="note bad" role="alert">{err}</div>}
          <div className="row end">
            <Button className="btn primary" onPress={build} isDisabled={busy}>{busy ? "Building…" : net ? "Build again" : "Build network"}</Button>
          </div>
        </div>

        {net ? (
          <div className="stack">
            <div className="card">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <h3>{gens.find((g) => g.name === net.name)?.label ?? net.name}</h3>
                <span className="small muted mono" title="Fingerprint of the link list, stored with every run">{net.fingerprint}</span>
              </div>
              <div className="stats">
                <div className="stat"><div className="v">{fmt(net.n_nodes)}</div><div className="k">nodes</div></div>
                <div className="stat"><div className="v">{fmt(net.n_edges)}</div><div className="k">links{net.directed ? " (directed)" : ""}</div></div>
                <div className="stat"><div className="v">{fmt(net.mean_degree)}</div><div className="k">mean degree</div></div>
                <div className="stat"><div className="v">{fmt(net.max_degree)}</div><div className="k">largest degree</div></div>
                {net.largest_component !== undefined && (
                  <div className="stat"><div className="v">{net.largest_component === net.n_nodes ? "100" : (Math.floor((1000 * net.largest_component) / net.n_nodes) / 10).toFixed(1)} %</div><div className="k">in the largest connected part</div></div>
                )}
              </div>
              {net.layers && (
                <div className="note info">
                  Two networks on the same {fmt(net.n_nodes)} nodes: {net.layers.map((l) => `${l.name} with ${fmt(l.n_edges)} links (mean degree ${fmt(l.mean_degree)})`).join(" and ")}. Node i in one depends on node i in the other. The figures and the picture here describe the first.
                </div>
              )}
              {net.groups && (
                <div className="note info">
                  A network of groups: {fmt(net.groups.n_groups)} groups ({net.groups.sizes.map((s, i) => `${fmt(net.groups!.counts[i]!)} of size ${s}`).join(", ")}).
                  {net.groups.partition ? " Every node sits in exactly one group." : " A node can sit in several groups or in none."} The picture and the numbers above describe the links between nodes that share a group.
                </div>
              )}
              {net.activity && (
                <div className="note info">
                  This network has no permanent links. In every time step a node becomes active with its own probability (its activity, between {fmt(net.activity.min, 3)} and {fmt(net.activity.max, 3)}, {fmt(net.activity.mean, 3)} on average) and contacts {fmt(net.activity.contacts_per_activation)} others for that step. Only the nodes are drawn.
                </div>
              )}
              {net.n_components !== undefined && net.n_components > 1 && (
                <div className="note">
                  The network is in {fmt(net.n_components)} separate parts{net.isolated_nodes > 0 && `, including ${fmt(net.isolated_nodes)} ${net.isolated_nodes === 1 ? "node" : "nodes"} with no links`}. Spreading cannot cross between parts, and random-walk models need a connected network.
                </div>
              )}
              {!net.reproducible && <div className="note">Uploaded data is not stored with a run. To repeat a run later you will need this file again; its fingerprint is checked.</div>}
            </div>
            <div className="card"><DegreeChart net={net} /></div>
            <div className="card">
              <h3>Picture</h3>
              <NetworkCanvas key={net.id} networkId={net.id} drawable={net.drawable} label={`Drawing of the network: ${net.n_nodes} nodes and ${net.n_edges} links`} />
            </div>
          </div>
        ) : (
          <div className="card">
            <div className="empty">
              <h3>No network yet</h3>
              <p>Pick a type on the left and press <b>Build network</b>.<br />The defaults give a random network of 10,000 nodes, a good place to start.</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
