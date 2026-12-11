import { useCallback, useEffect, useMemo, useState } from "react";
import { Button, Tab, TabList, TabPanel, Tabs } from "react-aria-components";
import type { ExperimentRequest, Job, NetworkInfo } from "./api";
import { Experiment } from "./pages/Experiment";
import { Explorer } from "./pages/Explorer";
import { LiveRun } from "./pages/LiveRun";
import { NetworkBuilder } from "./pages/NetworkBuilder";
import { ExplainPanel } from "./components/Explain";
import { Compare } from "./pages/Compare";
import { Results } from "./pages/Results";
import { Ctx, type AppState, type ExplainFor, type Page, type Theme } from "./state";

const PAGES: Page[] = ["models", "network", "experiment", "run", "results", "compare"];

function readHash(): { page: Page; arg: string | null } {
  const [, p, arg] = location.hash.split("/");
  return { page: PAGES.includes(p as Page) ? (p as Page) : "models", arg: arg ?? null };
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
      <Tabs className="app" selectedKey={page} onSelectionChange={(k) => go(k as Page)} keyboardActivation="manual">
        <header className="topbar">
          <div className="brand">
            <h1>UNDE</h1>
            <span>Network Dynamics Engine</span>
          </div>
          <TabList className="nav" aria-label="Sections">
            <Tab id="models"><span className="step">1</span>Models{modelName && <span className="ctx">{modelName}</span>}</Tab>
            <Tab id="network"><span className="step">2</span>Network{netLabel && <span className="ctx">{netLabel}</span>}</Tab>
            <Tab id="experiment"><span className="step">3</span>Experiment</Tab>
            <Tab id="run"><span className="step">4</span>Live run</Tab>
            <Tab id="results"><span className="step">5</span>Results</Tab>
            <Tab id="compare"><span className="step">6</span>Compare{nCompare > 0 && <span className="ctx">{nCompare} chosen</span>}</Tab>
          </TabList>
          <Button className="btn small" onPress={() => state.explain(explainDefault())}>? Explain</Button>
          <Button className="btn small" onPress={toggleTheme} aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}>
            {theme === "light" ? "☾ Dark" : "☀ Light"}
          </Button>
        </header>
        <main id="main" tabIndex={-1}>
          <TabPanel id="models" shouldForceMount style={{ display: page === "models" ? undefined : "none" }}><Explorer /></TabPanel>
          <TabPanel id="network" shouldForceMount style={{ display: page === "network" ? undefined : "none" }}><NetworkBuilder /></TabPanel>
          <TabPanel id="experiment" shouldForceMount style={{ display: page === "experiment" ? undefined : "none" }}><Experiment /></TabPanel>
          <TabPanel id="run"><LiveRun /></TabPanel>
          <TabPanel id="results"><Results /></TabPanel>
          <TabPanel id="compare"><Compare /></TabPanel>
        </main>
      </Tabs>
      <ExplainPanel what={explainFor} open={explainOpen} onClose={() => setExplainOpen(false)} />
    </Ctx.Provider>
  );
}
