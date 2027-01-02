import { useCallback, useEffect, useMemo, useState } from "react";
import { Button, Dialog, Heading, Modal, ModalOverlay, Tab, TabList, TabPanel, Tabs } from "react-aria-components";
import { get, post, type ExperimentRequest, type Job, type ModelDetail, type NetworkInfo } from "./api";
import { GUIDES, type Guide, type GuideAction, type Preset } from "./guides";
import { Experiment } from "./pages/Experiment";
import { Explorer } from "./pages/Explorer";
import { LiveRun } from "./pages/LiveRun";
import { NetworkBuilder } from "./pages/NetworkBuilder";
import { ExplainPanel } from "./components/Explain";
import { Compare } from "./pages/Compare";
import { Results } from "./pages/Results";
import { Discover } from "./pages/Discover";
import { Lab } from "./pages/Lab";
import { Check, Compass, Logo, Moon, Sun } from "./components/icons";
import { Ctx, type AppState, type ExplainFor, type Page, type Theme } from "./state";

const PAGES: Page[] = ["models", "network", "experiment", "run", "results", "compare", "discover", "lab"];

/** The sections in workflow order (Discover, the USDE layer, last), with a one-line hint shown under each until it holds a choice. */
const STEPS: { id: Page; title: string; hint: string }[] = [
  { id: "models", title: "Models", hint: "What spreads, and how" },
  { id: "network", title: "Network", hint: "Who is linked to whom" },
  { id: "experiment", title: "Experiment", hint: "Rates, start and stop" },
  { id: "run", title: "Live run", hint: "Watch it unfold" },
  { id: "results", title: "Results", hint: "Saved runs, summarised" },
  { id: "compare", title: "Compare", hint: "Runs side by side" },
  { id: "discover", title: "Discover", hint: "Equations and models from your data" },
  { id: "lab", title: "Freight lab", hint: "Two hubs, transfers and transit" },
];

function readHash(): { page: Page; arg: string | null } {
  const [, p, arg] = location.hash.split("/");
  return { page: PAGES.includes(p as Page) ? (p as Page) : "models", arg: arg ?? null };
}

/** True when the window is wide enough for the side bar (matches the CSS breakpoint). */
function useWide(): boolean {
  const q = "(min-width: 1100px)";
  const [wide, setWide] = useState(() => window.matchMedia(q).matches);
  useEffect(() => {
    const m = window.matchMedia(q);
    const on = () => setWide(m.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return wide;
}

export function App() {
  const initial = useMemo(readHash, []);
  const [page, setPage] = useState<Page>(initial.page);
  const [theme, setTheme] = useState<Theme>((document.documentElement.dataset.theme as Theme) ?? "light");
  const [viewModel, setViewModelState] = useState<string | null>(initial.page === "models" ? initial.arg : null);
  const [model, setModel] = useState<string | null>(null);
  const [modelName, setModelName] = useState<string>("");
  const [network, setNetwork] = useState<NetworkInfo | null>(null);
  const [request, setRequest] = useState<ExperimentRequest | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [resultId, setResultId] = useState<string | null>(initial.page === "results" ? initial.arg : null);
  const [compare, setCompare] = useState<(string | null)[]>([null, null, null, null]);
  const [explainOpen, setExplainOpen] = useState(false);
  const [explainFor, setExplainFor] = useState<ExplainFor | null>(null);
  const [preset, setPreset] = useState<(Preset & { key: number }) | null>(null);
  const [guidesOpen, setGuidesOpen] = useState(false);
  const [guide, setGuide] = useState<{ guide: Guide; step: number } | null>(null);
  const [guideBusy, setGuideBusy] = useState(false);
  const [guideError, setGuideError] = useState("");
  const wide = useWide();

  useEffect(() => {
    const onHash = () => {
      const h = readHash();
      setPage(h.page);
      if (h.page === "models" && h.arg) setViewModelState(h.arg);
      if (h.page === "results" && h.arg) setResultId(h.arg);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = useCallback((p: Page) => {
    setPage(p);
    history.pushState(null, "", `#/${p}`);
  }, []);
  const setViewModel = useCallback((id: string | null) => {
    setViewModelState(id);
    history.replaceState(null, "", id ? `#/models/${id}` : "#/models");
  }, []);

  const toggleTheme = () => {
    const next: Theme = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("unde-theme", next);
    } catch {
      /* private mode */
    }
    setTheme(next);
  };

  useEffect(() => {
    if (!model) return setModelName("");
    let live = true;
    fetch(`/api/models/${model}`)
      .then((r) => r.json())
      .then((d) => live && setModelName(d.row.name));
    return () => {
      live = false;
    };
  }, [model]);

  const state: AppState = {
    theme, page, go, viewModel, setViewModel, model, setModel, network, setNetwork, request, job,
    startRun: (req, j) => {
      setRequest(req);
      setJob(j);
      go("run");
    },
    resultId,
    openResult: (id) => {
      setResultId(id);
      setPage("results");
      history.pushState(null, "", id ? `#/results/${id}` : "#/results");
    },
    compare,
    toggleCompare: (id) =>
      setCompare((c) => {
        const next = [...c];
        const at = next.indexOf(id);
        if (at >= 0) next[at] = null;
        else {
          const free = next.indexOf(null);
          if (free < 0) return c;
          next[free] = id;
        }
        return next;
      }),
    explain: (what) => {
      setExplainFor(what);
      setExplainOpen(true);
    },
    preset,
  };
  /** Carry out a guide step: build its network, fill in its settings, start its run. */
  const doGuideAction = async (a: GuideAction) => {
    setGuideError("");
    setGuideBusy(true);
    try {
      let net = network;
      if (a.network) {
        net = await post<NetworkInfo>("/api/networks", a.network);
        setNetwork(net);
      }
      if (a.preset) {
        const p = a.preset;
        setModel(p.model);
        setPreset({ ...p, key: Date.now() });
        if (a.run) {
          const detail = await get<ModelDetail>(`/api/models/${p.model}`);
          const needsNet = !(detail.spec?.substrates ?? []).includes("none");
          if (needsNet && !net) throw new Error("This step needs the network from an earlier step: go back and build it.");
          const req: ExperimentRequest = {
            network_id: needsNet ? net!.id : null, model: p.model, variant: null, params: p.params ?? {},
            initial: { mode: "random", count: p.count ?? 1, nodes: [] }, seed: p.seed ?? 1,
            max_time: p.maxTime ?? null, max_steps: null, kind: p.kind ?? "single", n: p.n ?? 200,
          };
          state.startRun(req, await post<Job>("/api/runs", req));
          return;
        }
      }
      go(a.page ?? "experiment");
    } catch (e) {
      setGuideError(e instanceof Error ? e.message : String(e));
    } finally {
      setGuideBusy(false);
    }
  };
  const explainDefault = (): ExplainFor | null => {
    if (page === "models" && viewModel) return { model: viewModel };
    if (page === "run" && job) return { model: job.model.id, params: (job.config["params"] as Record<string, unknown>) ?? {}, variant: (job.config["variant"] as string | null) ?? null, networkId: job.network_id };
    if (model) return { model, params: request?.model === model ? request.params : {}, networkId: network?.id ?? null };
    return viewModel ? { model: viewModel } : null;
  };
  const nCompare = compare.filter(Boolean).length;

  const netLabel = network ? `${network.n_nodes.toLocaleString("en-US")} nodes` : "";
  return (
    <Ctx.Provider value={state}>
      <a className="skip" href="#main">Skip to content</a>
      <Tabs className="app" orientation={wide ? "vertical" : "horizontal"} selectedKey={page} onSelectionChange={(k) => go(k as Page)} keyboardActivation="manual">
        <header className="topbar">
          <div className="brand">
            <Logo />
            <div className="brand-text">
              <h1>UNDE</h1>
              <span>Network Dynamics Engine</span>
            </div>
          </div>
          <span className="nav-label" aria-hidden="true">Your workflow</span>
          <TabList className="nav" aria-label="Sections">
            {STEPS.map((s, i) => {
              const ctx = s.id === "models" ? modelName : s.id === "network" ? netLabel : s.id === "compare" && nCompare > 0 ? `${nCompare} chosen` : "";
              const done = page !== s.id && ((s.id === "models" && !!model) || (s.id === "network" && !!network) || (s.id === "experiment" && !!request) || (s.id === "run" && !!job));
              return (
                <Tab key={s.id} id={s.id} data-done={done || undefined}>
                  <span className="step">{done ? <Check /> : i + 1}</span>
                  <span className="tab-text">
                    <span className="tab-title">{s.title}</span>
                    {ctx ? <span className="ctx">{ctx}</span> : <span className="hint" aria-hidden="true">{s.hint}</span>}
                  </span>
                </Tab>
              );
            })}
          </TabList>
          <div className="tools">
            <div className="help-card">
              <p className="help-text">New here? A guide sets up a real experiment with you, one step at a time.</p>
              <Button className="btn small" onPress={() => setGuidesOpen(true)}><Compass />Guides</Button>
            </div>
            <Button className="btn small" onPress={() => state.explain(explainDefault())}><span className="q">?</span> Explain</Button>
            <Button className="btn small icon-only" onPress={toggleTheme} aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}>
              {theme === "light" ? <Moon /> : <Sun />}<span className="theme-word">{theme === "light" ? "Dark" : "Light"}</span>
            </Button>
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          {guide && (
            <section className="guidebar" aria-label={`Guide: ${guide.guide.title}`}>
              <div className="guide-text">
                <span className="small muted">{guide.guide.title} · step {guide.step + 1} of {guide.guide.steps.length}</span>
                <h3>{guide.guide.steps[guide.step]!.title}</h3>
                <p aria-live="polite">{guide.guide.steps[guide.step]!.text}</p>
                {guideError && <div className="note bad" role="alert">{guideError}</div>}
              </div>
              <div className="row">
                {guide.guide.steps[guide.step]!.action && (
                  <Button className="btn primary" isDisabled={guideBusy} onPress={() => doGuideAction(guide.guide.steps[guide.step]!.action!)}>
                    {guideBusy ? "Working…" : guide.guide.steps[guide.step]!.action!.label}
                  </Button>
                )}
                <Button className="btn" isDisabled={guide.step === 0} onPress={() => { setGuideError(""); setGuide({ ...guide, step: guide.step - 1 }); }}>Back</Button>
                {guide.step < guide.guide.steps.length - 1
                  ? <Button className="btn" onPress={() => { setGuideError(""); setGuide({ ...guide, step: guide.step + 1 }); }}>Next step</Button>
                  : <Button className="btn" onPress={() => setGuide(null)}>Finish</Button>}
                <Button className="btn quiet small" onPress={() => setGuide(null)}>Leave guide</Button>
              </div>
            </section>
          )}
          <TabPanel id="models" shouldForceMount style={{ display: page === "models" ? undefined : "none" }}><Explorer /></TabPanel>
          <TabPanel id="network" shouldForceMount style={{ display: page === "network" ? undefined : "none" }}><NetworkBuilder /></TabPanel>
          <TabPanel id="experiment" shouldForceMount style={{ display: page === "experiment" ? undefined : "none" }}><Experiment /></TabPanel>
          <TabPanel id="run"><LiveRun /></TabPanel>
          <TabPanel id="results"><Results /></TabPanel>
          <TabPanel id="compare"><Compare /></TabPanel>
          <TabPanel id="discover"><Discover /></TabPanel>
          <TabPanel id="lab"><Lab /></TabPanel>
        </main>
      </Tabs>
      <ExplainPanel what={explainFor} open={explainOpen} onClose={() => setExplainOpen(false)} />
      <ModalOverlay className="sheet-overlay" isOpen={guidesOpen} onOpenChange={setGuidesOpen} isDismissable>
        <Modal className="sheet">
          <Dialog aria-label="Guides">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <Heading slot="title" level={2}>Guides</Heading>
              <Button className="btn small" onPress={() => setGuidesOpen(false)}>Close</Button>
            </div>
            <p className="muted">Short tours that set up real experiments for you, one step at a time. You can change any setting along the way or leave at any point.</p>
            {GUIDES.map((g) => (
              <div key={g.id} className="card">
                <h3>{g.title}</h3>
                <p>{g.summary}</p>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="small muted">{g.steps.length} steps · about {g.minutes} minutes</span>
                  <Button className="btn primary" onPress={() => { setGuide({ guide: g, step: 0 }); setGuideError(""); setGuidesOpen(false); }}>Start</Button>
                </div>
              </div>
            ))}
          </Dialog>
        </Modal>
      </ModalOverlay>
    </Ctx.Provider>
  );
}
