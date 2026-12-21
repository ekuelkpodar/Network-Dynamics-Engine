"""The ``usde`` command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="USDE: discovery tools on top of UNDE. Everything it finds is a candidate, "
                       "not a verified UNDE model.", no_args_is_help=True)
dataset_app = typer.Typer(help="Import, list and profile datasets.", no_args_is_help=True)
engines_app = typer.Typer(help="The discovery capability catalogue.", no_args_is_help=True)
discover_app = typer.Typer(help="Run a discovery engine on a dataset.", no_args_is_help=True)
experiments_app = typer.Typer(help="Stored experiments.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(engines_app, name="engines")
app.add_typer(discover_app, name="discover")
app.add_typer(experiments_app, name="experiments")
synthetic_app = typer.Typer(help="Synthetic datasets with known answers (ground truth kept apart).",
                            no_args_is_help=True)
app.add_typer(synthetic_app, name="synthetic")
candidates_app = typer.Typer(help="Candidate models (not verified UNDE models): list, show, add, simulate.",
                             no_args_is_help=True)
app.add_typer(candidates_app, name="candidates")
demo_app = typer.Typer(help="Demonstrations on real data.", no_args_is_help=True)
app.add_typer(demo_app, name="demo")

DataDir = Annotated[Path | None, typer.Option("--data-dir", help="USDE data root. Default: $USDE_DATA_DIR, "
                                                                   "else $UNDE_DATA_DIR/usde, else ~/.unde/usde")]


def _root(data_dir: Path | None) -> Path:
    from .storage import data_root

    return data_root(data_dir)


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


# ------------------------------------------------------------------ dataset
@dataset_app.command("import")
def dataset_import(path: Path, name: Annotated[str, typer.Option()] = "",
                   dataset_id: Annotated[str | None, typer.Option("--id")] = None,
                   time_column: Annotated[str | None, typer.Option()] = None,
                   no_time_column: Annotated[bool, typer.Option()] = False,
                   directed: Annotated[bool, typer.Option()] = False,
                   data_dir: DataDir = None) -> None:
    """Import a file as a new dataset or a new version of an existing one."""
    from .datasets import DatasetStore
    from .ingestion.readers import MAX_BYTES, IngestionError
    from .schemas import ReaderConfig

    if not path.is_file():
        _fail(f"{path} is not a file")
    if path.stat().st_size > MAX_BYTES:
        _fail(f"{path} is larger than {MAX_BYTES // 1024**2} MB")
    store = DatasetStore(_root(data_dir) / "datasets")
    try:
        ds, ver = store.import_bytes(path.read_bytes(), path.name, name=name or path.stem, dataset_id=dataset_id,
                                     reader=ReaderConfig(time_column=time_column, no_time_column=no_time_column,
                                                         directed=directed))
    except (IngestionError, ValueError) as e:
        _fail(str(e))
    s = ver.data_schema
    typer.echo(f"{ds.id} version {ver.version[:12]}: {s.kind}, {s.n_rows or s.n_nodes} "
               f"{'rows' if s.n_rows else 'nodes'}")


@dataset_app.command("from-documents")
def dataset_from_documents(
        paths: Annotated[list[Path], typer.Argument(help="Documents: .txt, .md, .pdf, .docx")],
        entities: Annotated[str, typer.Option(help="terms, capitalised or spacy (llm: not built)")] = "terms",
        term: Annotated[list[str] | None, typer.Option("--term", help="An entity to look for (repeatable)")] = None,
        terms_file: Annotated[Path | None, typer.Option(help="A text file with one entity per line")] = None,
        window: Annotated[int, typer.Option(help="Link entities within this many sentences (1-10)")] = 1,
        min_weight: Annotated[int, typer.Option(help="Drop links seen fewer times")] = 1,
        spacy_model: Annotated[str, typer.Option(help="An installed spaCy pipeline")] = "en_core_web_sm",
        name: Annotated[str, typer.Option()] = "", dataset_id: Annotated[str | None, typer.Option("--id")] = None,
        data_dir: DataDir = None) -> None:
    """Build a co-occurrence network from documents and store it as a network dataset (evidence: extracted)."""
    from .datasets import DatasetStore
    from .ingestion.documents import MAX_TOTAL_BYTES, extract, import_extraction
    from .ingestion.readers import IngestionError

    files = []
    total = 0
    for p in paths:
        if not p.is_file():
            _fail(f"{p} is not a file")
        total += p.stat().st_size
        if total > MAX_TOTAL_BYTES:
            _fail(f"the documents are larger than {MAX_TOTAL_BYTES // 1024**2} MB together")
        files.append((p.name, p.read_bytes()))
    terms = list(term or [])
    if terms_file is not None:
        if not terms_file.is_file():
            _fail(f"{terms_file} is not a file")
        terms += [ln.strip() for ln in terms_file.read_text(encoding="utf-8").splitlines()
                  if ln.strip() and not ln.lstrip().startswith("#")]
    root = _root(data_dir)
    try:
        ext = extract(files, method=entities, terms=terms, window=window,  # type: ignore[arg-type]
                      min_weight=min_weight, spacy_model=spacy_model)
        ds, ver = import_extraction(DatasetStore(root / "datasets"), root, ext,
                                    name=name or (paths[0].stem if len(paths) == 1 else "documents"),
                                    dataset_id=dataset_id)
    except (IngestionError, ValueError) as e:
        _fail(str(e))
    typer.echo(f"{ds.id} version {ver.version[:12]}: network of {ver.data_schema.n_nodes} entities and "
               f"{ver.data_schema.n_edges} links from {len(files)} document(s) (evidence: extracted)")
    for w in ext.warnings:
        typer.echo(f"warning {w.code}: {w.message}")


@dataset_app.command("extraction")
def dataset_extraction(dataset_id: str, version: Annotated[str | None, typer.Option()] = None,
                       as_json: Annotated[bool, typer.Option("--json")] = False, data_dir: DataDir = None) -> None:
    """Show how a dataset was extracted from documents: files, entities, links and where each link was seen."""
    import json

    from .datasets import DatasetStore
    from .ingestion.documents import load_extraction

    root = _root(data_dir)
    try:
        ver = DatasetStore(root / "datasets").resolve_version(dataset_id, version)
    except (KeyError, ValueError) as e:
        _fail(str(e))
    rec = load_extraction(root, ver.version)
    if rec is None:
        _fail(f"{dataset_id} version {ver.version[:12]} was not extracted from documents")
    assert rec is not None
    if as_json:
        typer.echo(json.dumps(rec, indent=1, ensure_ascii=False))
        return
    typer.echo(rec["method"])
    typer.echo("files: " + ", ".join(f"{f['name']} ({f['sentences']} sentences)" for f in rec["files"]))
    for edge in rec["edges"][:20]:
        where = "; ".join(f"{p['file']} {p['where']}" for p in edge["provenance"][:3])
        typer.echo(f"  {edge['source']} -- {edge['target']}  weight {edge['weight']}  ({where})")
    if len(rec["edges"]) > 20:
        typer.echo(f"  … {len(rec['edges']) - 20} more")
    for w in rec["warnings"]:
        typer.echo(f"warning {w['code']}: {w['message']}")


@dataset_app.command("list")
def dataset_list(data_dir: DataDir = None) -> None:
    """List datasets and their latest versions."""
    from .datasets import DatasetStore

    for ds in DatasetStore(_root(data_dir) / "datasets").list():
        v = ds.versions[-1]
        typer.echo(f"{ds.id:30s} {v.version[:12]}  {v.data_schema.kind:12s} {v.filename}  ({len(ds.versions)} "
                   f"version{'s' if len(ds.versions) != 1 else ''})")


@dataset_app.command("profile")
def dataset_profile(dataset_id: str, version: Annotated[str | None, typer.Option()] = None,
                    as_json: Annotated[bool, typer.Option("--json")] = False,
                    fingerprint: Annotated[bool, typer.Option("--fingerprint/--no-fingerprint",
                                                              help="Add the structure fingerprint of a "
                                                                   "network dataset.")] = True,
                    n_null: Annotated[int, typer.Option("--n-null", min=0, max=200,
                                                        help="Rewired nulls for the fingerprint.")] = 20,
                    data_dir: DataDir = None) -> None:
    """Profile a dataset: quality findings, relations, time and network structure."""
    from .datasets import DatasetStore
    from .profiling import profile

    root = _root(data_dir)
    store = DatasetStore(root / "datasets")
    try:
        data = store.load(dataset_id, version)
    except (KeyError, ValueError) as e:
        _fail(str(e))
    prof = profile(data, seed=0)
    fp = None
    if fingerprint and data.kind == "network":
        from .structure.store import dataset_fingerprint

        try:
            fp, _, _ = dataset_fingerprint(store, root, dataset_id, version, seed=0, n_null=n_null)
        except ValueError as e:
            typer.echo(f"fingerprint not computed: {e}", err=True)
    if as_json:
        out = prof.model_dump(mode="json")
        if fp is not None:
            out["structure_fingerprint"] = fp.model_dump(mode="json")
        typer.echo(json.dumps(out, indent=2))
        return
    typer.echo(prof.to_markdown())
    if fp is not None:
        from .structure.fingerprint import to_markdown

        typer.echo(to_markdown(fp))


@dataset_app.command("fingerprint")
def dataset_fingerprint_cmd(dataset_id: str, version: Annotated[str | None, typer.Option()] = None,
                            seed: Annotated[int, typer.Option(min=0)] = 0,
                            n_null: Annotated[int, typer.Option("--n-null", min=0, max=200)] = 20,
                            as_json: Annotated[bool, typer.Option("--json")] = False,
                            data_dir: DataDir = None) -> None:
    """The structure fingerprint of a network dataset (cached per version and settings)."""
    from .datasets import DatasetStore
    from .structure.fingerprint import to_markdown
    from .structure.store import dataset_fingerprint

    root = _root(data_dir)
    try:
        fp, _, _ = dataset_fingerprint(DatasetStore(root / "datasets"), root, dataset_id, version,
                                       seed=seed, n_null=n_null)
    except (KeyError, ValueError) as e:
        _fail(str(e))
    typer.echo(fp.model_dump_json(indent=2) if as_json else to_markdown(fp))


@dataset_app.command("fit-generators")
def dataset_fit_generators(dataset_id: str, version: Annotated[str | None, typer.Option()] = None,
                           generators: Annotated[str | None, typer.Option(help="Comma-separated: er, ba, ws, rr, "
                                                                               "pl, sbm, dr (default: all).")] = None,
                           n_boot: Annotated[int, typer.Option("--n-boot", min=0, max=500)] = 30,
                           ensemble: Annotated[int, typer.Option("--ensemble", min=0, max=500,
                                                                 help="Also simulate N graphs from each fit and "
                                                                      "compare the fingerprints.")] = 0,
                           seed: Annotated[int, typer.Option(min=0)] = 0,
                           as_json: Annotated[bool, typer.Option("--json")] = False,
                           data_dir: DataDir = None) -> None:
    """Fit graph generators to a network dataset (candidates, never UNDE models)."""
    from .datasets import DatasetStore
    from .structure.store import dataset_generator_fits

    root = _root(data_dir)
    store = DatasetStore(root / "datasets")
    names = [x for x in (generators or "").split(",") if x.strip()] or None
    try:
        fits, ver, _ = dataset_generator_fits(store, root, dataset_id, version, generators=names, n_boot=n_boot,
                                              seed=seed)
    except (KeyError, ValueError) as e:
        _fail(str(e))
    ensembles = []
    if ensemble >= 2:
        from .structure.ensemble import FINGERPRINT_SETTINGS, generator_ensemble
        from .structure.fingerprint import compute_fingerprint

        graph = store.load(dataset_id, ver).graph
        assert graph is not None
        obs = compute_fingerprint(graph, seed=seed, **FINGERPRINT_SETTINGS)
        for f in fits.fits:
            if f.status == "fitted":
                typer.echo(f"ensemble of {ensemble} graphs from {f.generator} ...", err=True)
                ensembles.append(generator_ensemble(obs, f, n_members=ensemble, seed=seed))
    if as_json:
        out = fits.model_dump(mode="json")
        if ensembles:
            out["ensembles"] = [e.model_dump(mode="json") for e in ensembles]
        typer.echo(json.dumps(out, indent=2))
        return
    lines = [f"## Generator fits of {dataset_id}@{ver[:12]} (candidates; bootstrap {fits.n_boot}, seed {fits.seed})",
             "", "| generator | status | parameters (estimate, bootstrap SE, 95 % interval) | warnings |",
             "|---|---|---|---|"]
    for f in fits.fits:
        if f.status != "fitted":
            lines.append(f"| {f.generator} | not applicable | {f.reason} | |")
            continue
        ps = "; ".join(f"{p.name} = {p.value:.4g}" if isinstance(p.value, float) else f"{p.name} = {p.value}"
                       for p in f.params if p.kind in ("integer", "real"))
        unc = "; ".join(f"{p.name}: SE {p.se:.2g}, [{p.ci_low:.4g}, {p.ci_high:.4g}]" for p in f.params
                        if p.kind == "real" and p.se is not None and p.ci_low is not None and p.ci_high is not None)
        lines.append(f"| {f.generator} | fitted | {ps}{' (' + unc + ')' if unc else ''} | "
                     f"{', '.join(w.code for w in f.warnings) or '—'} |")
    if ensembles:
        lines += ["", "| generator | ensemble members | distance to ensemble mean | patterns inside 2.5–97.5 % |",
                  "|---|---|---|---|"]
        for ens in ensembles:
            inside = sum(1 for k, p in ens.observed_percentile.items()
                         if p is not None and 0.025 <= p <= 0.975)
            dist = "—" if ens.distance is None else f"{ens.distance:.3g}"
            lines.append(f"| {ens.fit_spec['generator']} | {ens.n_members} | {dist} | {inside} of "
                         f"{len(ens.observed_percentile)} |")
    typer.echo("\n".join(lines))


# ------------------------------------------------------------------ engines
@engines_app.command("list")
def engines_list(as_json: Annotated[bool, typer.Option("--json")] = False,
                 markdown: Annotated[bool, typer.Option("--markdown", help="Markdown tables grouped by "
                                                                          "package")] = False) -> None:
    """List the discovery capabilities D01–D40 and their status."""
    from .discovery.catalogue import catalogue

    rows = catalogue()
    if as_json:
        typer.echo(json.dumps([r.model_dump(mode="json") for r in rows], indent=2))
        return
    if markdown:
        packages = list(dict.fromkeys(r.package for r in rows))
        out = []
        for pkg in packages:
            out.append(f"### `{pkg}`\n\n| id | capability | status | data kinds | note |\n|---|---|---|---|---|")
            for r in rows:
                if r.package == pkg:
                    note = (r.status_reason or r.summary).replace("|", "\\|")
                    out.append(f"| {r.id} | {r.name} | {r.status} | {', '.join(r.data_kinds)} | {note} |")
            out.append("")
        typer.echo("\n".join(out))
        return
    for r in rows:
        typer.echo(f"{r.id}  {r.status:12s} {r.package:28s} {r.name}")


# ----------------------------------------------------------------- discover
def _run_config(config: object, name: str, data_dir: Path | None, as_json: bool) -> str | None:
    from .discovery.base import RunContext
    from .discovery.catalogue import NotImplementedEngine
    from .experiments import ExperimentStore
    from .reports import render_markdown
    from .schemas import DiscoveryConfiguration

    assert isinstance(config, DiscoveryConfiguration)
    store = ExperimentStore(_root(data_dir))
    try:
        exp = store.create(config, name=name)
    except (NotImplementedEngine, KeyError, ValueError) as e:
        _fail(str(e))

    def progress(f: float, m: str) -> None:
        sys.stderr.write(f"\r{100 * f:5.1f}%  {m[:70]:70s}")
        sys.stderr.flush()

    exp = store.execute(exp.id, RunContext(progress=progress))
    sys.stderr.write("\n")
    result = store.result(exp.id) if exp.status == "succeeded" else None
    if as_json:
        from .reports import render_json

        typer.echo(json.dumps(render_json(exp, result), indent=2))
    else:
        typer.echo(render_markdown(exp, result))
    if exp.status != "succeeded":
        raise typer.Exit(1)
    return str(exp.id)


@discover_app.command("symbolic")
def discover_symbolic(dataset_id: str, target: Annotated[str, typer.Option()],
                      inputs: Annotated[list[str] | None, typer.Option("--input")] = None,
                      backends: Annotated[list[str] | None, typer.Option("--backend")] = None,
                      split: Annotated[str, typer.Option()] = "random",
                      split_variable: Annotated[str | None, typer.Option()] = None,
                      version: Annotated[str | None, typer.Option()] = None,
                      seed: Annotated[int, typer.Option()] = 0,
                      time_limit: Annotated[float, typer.Option()] = 300.0,
                      name: Annotated[str, typer.Option()] = "",
                      as_json: Annotated[bool, typer.Option("--json")] = False,
                      data_dir: DataDir = None) -> None:
    """Symbolic regression (D11): find candidate equations target = f(inputs)."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    if split not in ("random", "blocked", "extrapolate"):
        _fail("--split must be random, blocked or extrapolate")
    cfg = DiscoveryConfiguration(
        engine_id="D11", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="symbolic-regression", target=target, inputs=list(inputs or [])),
        backends=list(backends or []), split=split, split_variable=split_variable, seed=seed,
        time_limit_s=time_limit)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("structure")
def discover_structure(dataset_id: str,
                       generators: Annotated[list[str] | None, typer.Option("--generator", help="repeatable; "
                                             "default all that apply (er, ba, ws, rr, pl, sbm, dr)")] = None,
                       members: Annotated[int, typer.Option(help="ensemble graphs per generator")] = 30,
                       n_boot: Annotated[int, typer.Option(help="bootstrap graphs per fit")] = 10,
                       abc: Annotated[bool, typer.Option("--abc/--no-abc", help="ABC random-forest second "
                                                                                "opinion")] = True,
                       abc_reference: Annotated[int, typer.Option(help="ABC reference graphs per generator")] = 200,
                       version: Annotated[str | None, typer.Option()] = None,
                       seed: Annotated[int, typer.Option()] = 0,
                       time_limit: Annotated[float, typer.Option()] = 1800.0,
                       name: Annotated[str, typer.Option()] = "",
                       as_json: Annotated[bool, typer.Option("--json")] = False,
                       data_dir: DataDir = None) -> None:
    """Structure model selection (D16): which graph generator could have produced a network dataset."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    options: dict[str, object] = {"n_members": members, "n_boot": n_boot, "abc": abc, "abc_reference": abc_reference}
    if generators:
        options["generators"] = list(generators)
    cfg = DiscoveryConfiguration(
        engine_id="D16", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="structure-selection"), seed=seed, time_limit_s=time_limit,
        options=options)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("growth")
def discover_growth(dataset_id: str,
                    processes: Annotated[list[str] | None, typer.Option("--process", help="repeatable: growth "
                                                                                          "and/or edge; default both")] = None,
                    population: Annotated[int, typer.Option(help="GP population")] = 150,
                    generations: Annotated[int, typer.Option(help="maximum GP generations")] = 30,
                    members: Annotated[int, typer.Option(help="graphs per pattern check")] = 30,
                    jobs: Annotated[int, typer.Option(help="worker processes for the fitness")] = 1,
                    option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                                     "repeatable")] = None,
                    version: Annotated[str | None, typer.Option()] = None,
                    seed: Annotated[int, typer.Option()] = 0,
                    time_limit: Annotated[float, typer.Option()] = 3600.0,
                    name: Annotated[str, typer.Option()] = "",
                    as_json: Annotated[bool, typer.Option("--json")] = False,
                    data_dir: DataDir = None) -> None:
    """Growth-rule discovery (D16): which growth rule, found by genetic programming, could have produced a network."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    options: dict[str, object] = {"population": population, "generations": generations, "n_members": members,
                                  "jobs": jobs, **_parse_options(option)}
    if processes:
        options["processes"] = list(processes)
    cfg = DiscoveryConfiguration(
        engine_id="D16", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="growth-rule-discovery"), seed=seed, time_limit_s=time_limit,
        options=options)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("laplacian-rg")
def discover_laplacian_rg(dataset_id: str,
                          steps: Annotated[int, typer.Option(help="coarse-graining steps")] = 4,
                          rule: Annotated[str, typer.Option(help="halve (default) or peak (first peak of C)")] = "halve",
                          reduction: Annotated[float, typer.Option(help="node reduction per step (rule halve)")] = 2.0,
                          no_fingerprint: Annotated[bool, typer.Option("--no-fingerprint", help="skip the structure "
                                                                       "fingerprint of each scale")] = False,
                          save_scales: Annotated[bool, typer.Option("--save-scales", help="store every coarse-grained "
                                                                    "graph as a network dataset")] = False,
                          option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                                           "repeatable")] = None,
                          version: Annotated[str | None, typer.Option()] = None,
                          seed: Annotated[int, typer.Option()] = 0,
                          time_limit: Annotated[float, typer.Option()] = 1800.0,
                          name: Annotated[str, typer.Option()] = "",
                          as_json: Annotated[bool, typer.Option("--json")] = False,
                          data_dir: DataDir = None) -> None:
    """Laplacian renormalization group (D16): specific heat, Kadanoff coarse-graining and invariance across scales."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    options: dict[str, object] = {"steps": steps, "rule": rule, "reduction": reduction,
                                  "fingerprint": 0 if no_fingerprint else 1, **_parse_options(option)}
    cfg = DiscoveryConfiguration(
        engine_id="D16", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="laplacian-rg"), seed=seed, time_limit_s=time_limit, options=options)
    exp_id = _run_config(cfg, name, data_dir, as_json)
    if save_scales and exp_id is not None:
        _save_scales(exp_id, dataset_id, data_dir)


def _save_scales(exp_id: str, dataset_id: str, data_dir: Path | None) -> None:
    """Store each coarse-grained graph of a laplacian-rg result as a network dataset (evidence status inferred)."""
    from .datasets import DatasetStore
    from .experiments import ExperimentStore
    from .schemas import ReaderConfig

    root = _root(data_dir)
    result = ExperimentStore(root).result(exp_id)
    store = DatasetStore(root / "datasets")
    for sc in result.details["scales"][1:]:
        if "edges" not in sc:
            typer.echo(f"scale {sc['step']}: {sc['n_nodes']} nodes, too large to keep its edge list; not saved", err=True)
            continue
        data = "".join(f"{u}\t{v}\n" for u, v in sc["edges"]).encode()
        ds, _ = store.import_bytes(
            data, f"{dataset_id}-lrg-{sc['step']}.edgelist", name=f"{dataset_id} at LRG scale {sc['step']}",
            reader=ReaderConfig(delimiter="\t", has_header=False, format="edgelist"),
            provenance={"evidence_status": "inferred", "derived_from": dataset_id, "experiment": exp_id,
                        "step": str(sc["step"]), "method": "Laplacian renormalization group (Kadanoff supernodes)"})
        typer.echo(f"saved scale {sc['step']} ({sc['n_nodes']} nodes, {sc['n_edges']} links) as {ds.id}", err=True)


@discover_app.command("network-and-dynamics")
def discover_network_and_dynamics(
        dataset_id: str,
        trajectory_column: Annotated[str | None, typer.Option(help="a column naming each row's run")] = None,
        per_node: Annotated[bool, typer.Option("--per-node", help="per-node constants (e.g. natural "
                                                                  "frequencies)")] = False,
        initial_coupling: Annotated[str | None, typer.Option(help="coupling term of the first D15 step")] = None,
        max_iterations: Annotated[int, typer.Option(help="most D14/D15 rounds")] = 10,
        option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                         "repeatable")] = None,
        version: Annotated[str | None, typer.Option()] = None,
        seed: Annotated[int, typer.Option()] = 0,
        time_limit: Annotated[float, typer.Option()] = 1800.0,
        name: Annotated[str, typer.Option()] = "",
        as_json: Annotated[bool, typer.Option("--json")] = False,
        data_dir: DataDir = None) -> None:
    """Unknown network and unknown dynamics (D14 Task 4): alternate D15 (edges) and D14 (terms) on node series."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    options: dict[str, object] = {"max_iterations": max_iterations, **_parse_options(option)}
    if trajectory_column:
        options["trajectory_column"] = trajectory_column
    if per_node:
        options["node_intercepts"] = "per-node"
    if initial_coupling:
        options["initial_coupling"] = initial_coupling
    cfg = DiscoveryConfiguration(
        engine_id="D14", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="network-and-dynamics"), seed=seed, time_limit_s=time_limit,
        options=options)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("temporal-network")
def discover_temporal_network(
        dataset_id: str,
        coupling_term: Annotated[str, typer.Option(help="the coupling term g, e.g. 'x_j - x_i'")],
        node_term: Annotated[str | None, typer.Option(help="the node term f (default none)")] = None,
        params: Annotated[str | None, typer.Option(help="parameter values as JSON, e.g. '{\"D\": 1}'")] = None,
        trajectory_column: Annotated[str | None, typer.Option(help="a column naming each row's run")] = None,
        node_intercept: Annotated[bool, typer.Option("--node-intercept", help="a free constant per node (e.g. "
                                                                              "natural frequencies)")] = False,
        mode: Annotated[str, typer.Option(help="segments (switches) or windows (sliding-window D15)")] = "segments",
        max_changes: Annotated[int | None, typer.Option(help="most switches")] = None,
        blocks: Annotated[int | None, typer.Option(help="number of time blocks")] = None,
        option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                         "repeatable")] = None,
        version: Annotated[str | None, typer.Option()] = None,
        seed: Annotated[int, typer.Option()] = 0,
        time_limit: Annotated[float, typer.Option()] = 1800.0,
        name: Annotated[str, typer.Option()] = "",
        as_json: Annotated[bool, typer.Option("--json")] = False,
        data_dir: DataDir = None) -> None:
    """Temporal network inference (D17): a network that switches at unknown times, given the dynamics form."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts: dict[str, object] = {"coupling_term": coupling_term, "mode": mode}
    if node_term:
        opts["node_term"] = node_term
    if params:
        try:
            opts["params"] = json.loads(params)
        except json.JSONDecodeError as e:
            _fail(f"--params must be a JSON object: {e}")
    if trajectory_column:
        opts["trajectory_column"] = trajectory_column
    if node_intercept:
        opts["node_intercept"] = True
    if max_changes is not None:
        opts["max_changes"] = max_changes
    if blocks is not None:
        opts["blocks"] = blocks
    opts.update(_parse_options(option))
    cfg = DiscoveryConfiguration(
        engine_id="D17", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="temporal-network"), seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("higher-order")
def discover_higher_order(
        dataset_id: str,
        coupling_term: Annotated[str, typer.Option(help="the pairwise term g, e.g. 'sin(theta_j - theta_i)'")],
        triadic_term: Annotated[str, typer.Option(help="the three-body term h, symmetric in j and k, e.g. "
                                                       "'sin(theta_j + theta_k - 2*theta_i)'")],
        node_term: Annotated[str | None, typer.Option(help="the node term f (default none)")] = None,
        params: Annotated[str | None, typer.Option(help="parameter values as JSON, e.g. '{\"K1\": 1}'")] = None,
        trajectory_column: Annotated[str | None, typer.Option(help="a column naming each row's run")] = None,
        node_intercept: Annotated[bool, typer.Option("--node-intercept", help="a free constant per node (e.g. "
                                                                              "natural frequencies)")] = False,
        option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                         "repeatable")] = None,
        version: Annotated[str | None, typer.Option()] = None,
        seed: Annotated[int, typer.Option()] = 0,
        time_limit: Annotated[float, typer.Option()] = 1800.0,
        name: Annotated[str, typer.Option()] = "",
        as_json: Annotated[bool, typer.Option("--json")] = False,
        data_dir: DataDir = None) -> None:
    """Higher-order interaction inference (D18): pairwise edges and three-body triangles, given the dynamics form."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts: dict[str, object] = {"coupling_term": coupling_term, "triadic_term": triadic_term}
    if node_term:
        opts["node_term"] = node_term
    if params:
        try:
            opts["params"] = json.loads(params)
        except json.JSONDecodeError as e:
            _fail(f"--params must be a JSON object: {e}")
    if trajectory_column:
        opts["trajectory_column"] = trajectory_column
    if node_intercept:
        opts["node_intercept"] = True
    opts.update(_parse_options(option))
    cfg = DiscoveryConfiguration(
        engine_id="D18", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="higher-order-network"), seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("hidden")
def discover_hidden(
        dataset_id: str,
        coupling_term: Annotated[str, typer.Option(help="the coupling term g, e.g. 'x_j - x_i'; a hidden node's state "
                                                        "enters as <state>_j")],
        node_term: Annotated[str | None, typer.Option(help="the node term f (default none)")] = None,
        params: Annotated[str | None, typer.Option(help="parameter values as JSON, e.g. '{\"D\": 1}'")] = None,
        trajectory_column: Annotated[str | None, typer.Option(help="a column naming each row's run")] = None,
        node_intercept: Annotated[bool, typer.Option("--node-intercept", help="a free constant per node (e.g. "
                                                                              "natural frequencies)")] = False,
        option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                         "repeatable")] = None,
        version: Annotated[str | None, typer.Option()] = None,
        seed: Annotated[int, typer.Option()] = 0,
        time_limit: Annotated[float, typer.Option()] = 1800.0,
        name: Annotated[str, typer.Option()] = "",
        as_json: Annotated[bool, typer.Option("--json")] = False,
        data_dir: DataDir = None) -> None:
    """Hidden-node inference (D20): evidence for unobserved nodes acting on the observed ones, given the form."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts: dict[str, object] = {"coupling_term": coupling_term}
    if node_term:
        opts["node_term"] = node_term
    if params:
        try:
            opts["params"] = json.loads(params)
        except json.JSONDecodeError as e:
            _fail(f"--params must be a JSON object: {e}")
    if trajectory_column:
        opts["trajectory_column"] = trajectory_column
    if node_intercept:
        opts["node_intercept"] = True
    opts.update(_parse_options(option))
    cfg = DiscoveryConfiguration(
        engine_id="D20", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="hidden-node"), seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("dynamics")
def discover_dynamics(dataset_id: str,
                      time_column: Annotated[str | None, typer.Option(help="default: the dataset's time column")] = None,
                      states: Annotated[list[str] | None, typer.Option("--state", help="repeatable; default: all "
                                                                                       "numeric columns")] = None,
                      backend: Annotated[str | None, typer.Option(help="sindy or builtin-stlsq")] = None,
                      derivative: Annotated[str | None, typer.Option(help="savgol, spline, fd or tv")] = None,
                      library: Annotated[str | None, typer.Option(help="polynomial, fourier, polynomial+fourier")] = None,
                      degree: Annotated[int | None, typer.Option()] = None,
                      option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE (JSON value), "
                                                                                       "repeatable")] = None,
                      version: Annotated[str | None, typer.Option()] = None,
                      seed: Annotated[int, typer.Option()] = 0,
                      time_limit: Annotated[float, typer.Option()] = 600.0,
                      name: Annotated[str, typer.Option()] = "",
                      as_json: Annotated[bool, typer.Option("--json")] = False,
                      data_dir: DataDir = None) -> None:
    """System identification (D12): find candidate differential equations d(state)/dt = f(states)."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts = _parse_options(option)
    for k, val in (("backend", backend), ("derivative", derivative), ("library", library), ("degree", degree)):
        if val is not None:
            opts[k] = val
    cfg = DiscoveryConfiguration(
        engine_id="D12", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="dynamics", time_column=time_column, states=list(states or [])),
        split="blocked", seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


def _parse_options(items: list[str] | None) -> dict[str, object]:
    """``NAME=VALUE`` pairs; a VALUE that parses as JSON is used as JSON, else as text."""
    opts: dict[str, object] = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            _fail(f"expected NAME=VALUE, got {it!r}")
        try:
            opts[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            opts[k.strip()] = v
    return opts


@discover_app.command("compatibility")
def discover_compatibility(dataset_id: str,
                           time_column: Annotated[str | None, typer.Option()] = None,
                           option: Annotated[list[str] | None, typer.Option("--option", help="NAME=VALUE")] = None,
                           version: Annotated[str | None, typer.Option()] = None,
                           name: Annotated[str, typer.Option()] = "",
                           as_json: Annotated[bool, typer.Option("--json")] = False,
                           data_dir: DataDir = None) -> None:
    """AutoUNDE compatibility (D21): which verified UNDE models could describe the data, and why not."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    cfg = DiscoveryConfiguration(
        engine_id="D21", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="compatibility", time_column=time_column),
        options=_parse_options(option))
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("calibrate")
def discover_calibrate(dataset_id: str,
                       model: Annotated[str, typer.Option(help="reference:km-sir, reference:km-seir, unde:PM-003, "
                                                               "unde:PM-005 or candidate:<id>")],
                       time_column: Annotated[str | None, typer.Option()] = None,
                       network: Annotated[str | None, typer.Option(help="known:<graph dataset>, mean-field or "
                                                                        "graph-family:<generator>")] = None,
                       option: Annotated[list[str] | None, typer.Option(
                           "--option", help='NAME=VALUE, e.g. observed=\'{"cases": "incidence"}\' population=1000')] = None,
                       version: Annotated[str | None, typer.Option()] = None,
                       seed: Annotated[int, typer.Option()] = 0,
                       time_limit: Annotated[float, typer.Option()] = 900.0,
                       name: Annotated[str, typer.Option()] = "",
                       as_json: Annotated[bool, typer.Option("--json")] = False,
                       data_dir: DataDir = None) -> None:
    """Calibration (D22): fit a reference system, a candidate or a UNDE epidemic model to a time series."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts = {**_parse_options(option), "model": model}
    if network is not None:
        opts["network"] = network
    cfg = DiscoveryConfiguration(
        engine_id="D22", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="calibration", time_column=time_column),
        seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


@discover_app.command("sbi")
def discover_sbi(dataset_id: str,
                 model: Annotated[str, typer.Option(help="unde:PM-003, unde:PM-005, reference:km-sir, "
                                                         "reference:km-seir or candidate:<id>")] = "unde:PM-003",
                 network: Annotated[str | None, typer.Option(help="known:<graph dataset>, fitted:<D16 candidate>, "
                                                                  "graph-family:<generator> or mean-field")] = None,
                 method: Annotated[str, typer.Option(help="abc-rejection, abc-smc or npe (needs the sbi "
                                                          "extra)")] = "abc-rejection",
                 n_simulations: Annotated[int, typer.Option(help="reference-table size (abc-rejection, npe)")] = 20000,
                 time_column: Annotated[str | None, typer.Option()] = None,
                 option: Annotated[list[str] | None, typer.Option(
                     "--option", help='NAME=VALUE, e.g. prior=\'{"beta": {"low": 0.01, "high": 0.5}}\' initial=5')] = None,
                 version: Annotated[str | None, typer.Option()] = None,
                 seed: Annotated[int, typer.Option()] = 0,
                 time_limit: Annotated[float, typer.Option()] = 3600.0,
                 name: Annotated[str, typer.Option()] = "",
                 as_json: Annotated[bool, typer.Option("--json")] = False,
                 data_dir: DataDir = None) -> None:
    """Simulation-based inference (D24): a posterior for a model's parameters by ABC or NPE."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts: dict[str, object] = {**_parse_options(option), "model": model, "method": method}
    if method != "abc-smc":
        opts["n_simulations"] = n_simulations
    if network is not None:
        opts["network"] = network
    cfg = DiscoveryConfiguration(
        engine_id="D24", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="simulation-based-inference", time_column=time_column),
        seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


@app.command("arena")
def arena(dataset_id: str,
          target: Annotated[str, typer.Option(help="the observed column every contestant predicts")],
          time_column: Annotated[str | None, typer.Option()] = None,
          contestant: Annotated[list[str] | None, typer.Option(
              "--contestant", help="repeatable: d11, d12, reference:km-sir, reference:km-seir, unde:PM-003, "
                                   "unde:PM-005, candidate:<id>, sbi:<model> (default: d11, d12, reference:km-sir, "
                                   "unde:PM-003)")] = None,
          split: Annotated[float, typer.Option(help="fraction of observation times in the fitting block")] = 0.75,
          calibration: Annotated[str, typer.Option(help="JSON object of D22 options for the calibrated "
                                                        "contestants")] = "{}",
          network: Annotated[str | None, typer.Option(help="network for every D22/D24 contestant: known:<id>, "
                                                           "fitted:<D16 candidate>, graph-family:<g>, "
                                                           "mean-field")] = None,
          sbi: Annotated[str, typer.Option(help="JSON object of D24 options for the sbi: contestants")] = "{}",
          version: Annotated[str | None, typer.Option()] = None,
          seed: Annotated[int, typer.Option()] = 0,
          time_limit: Annotated[float, typer.Option()] = 1800.0,
          name: Annotated[str, typer.Option()] = "",
          as_json: Annotated[bool, typer.Option("--json")] = False,
          data_dir: DataDir = None) -> None:
    """Model arena (D27): fit several models on one blocked split and rank them by held-out RMSE."""
    from .schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    try:
        cal = json.loads(calibration)
    except json.JSONDecodeError as e:
        _fail(f"--calibration is not JSON: {e}")
    try:
        sbi_opts = json.loads(sbi)
    except json.JSONDecodeError as e:
        _fail(f"--sbi is not JSON: {e}")
    opts: dict[str, object] = {"split": split, "calibration": cal}
    if network is not None:
        opts["network"] = network
    if sbi_opts:
        opts["sbi"] = sbi_opts
    if contestant:
        opts["contestants"] = list(contestant)
    cfg = DiscoveryConfiguration(
        engine_id="D27", dataset=DatasetRef(dataset_id=dataset_id, version=version or ""),
        objective=DiscoveryObjective(task="model-selection", time_column=time_column, target=target),
        seed=seed, time_limit_s=time_limit, options=opts)
    _run_config(cfg, name, data_dir, as_json)


# -------------------------------------------------------------- experiments
@experiments_app.command("list")
def experiments_list(data_dir: DataDir = None) -> None:
    """List experiments, newest first."""
    from .experiments import ExperimentStore

    for e in ExperimentStore(_root(data_dir)).list():
        typer.echo(f"{e.id}  {e.status:10s} {e.configuration.engine_id}  {e.configuration.dataset.dataset_id}  "
                   f"{e.name}")


@experiments_app.command("show")
def experiments_show(exp_id: str, data_dir: DataDir = None) -> None:
    """Show an experiment record and its result as JSON."""
    from .experiments import ExperimentStore, TamperedError
    from .reports import render_json

    store = ExperimentStore(_root(data_dir))
    try:
        exp = store.get(exp_id)
        result = store.result(exp_id) if exp.status == "succeeded" else None
    except (KeyError, ValueError, TamperedError) as e:
        _fail(str(e))
    typer.echo(json.dumps(render_json(exp, result), indent=2))


@experiments_app.command("rerun")
def experiments_rerun(exp_id: str, data_dir: DataDir = None) -> None:
    """Run an experiment's configuration again and compare the two results."""
    from .experiments import ExperimentStore

    store = ExperimentStore(_root(data_dir))
    try:
        new, comparison = store.rerun(exp_id)
    except (KeyError, ValueError) as e:
        _fail(str(e))
    typer.echo(f"new experiment {new.id}: {new.status}")
    typer.echo(json.dumps(comparison, indent=2, default=str))


@experiments_app.command("export")
def experiments_export(exp_id: str, output: Annotated[Path, typer.Option("--output", "-o")],
                       data_dir: DataDir = None) -> None:
    """Write an experiment and its result to a JSON file."""
    from .experiments import ExperimentStore
    from .reports import render_json
    from .storage import atomic_write_json

    store = ExperimentStore(_root(data_dir))
    try:
        exp = store.get(exp_id)
        result = store.result(exp_id) if exp.status == "succeeded" else None
    except (KeyError, ValueError) as e:
        _fail(str(e))
    digest = atomic_write_json(output, render_json(exp, result))
    typer.echo(f"wrote {output} (sha256 {digest[:12]})")


# ------------------------------------------------------------------- report
@app.command("report")
def report(exp_id: str, format: Annotated[str, typer.Option()] = "md",
           output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
           data_dir: DataDir = None) -> None:
    """Render an experiment report as Markdown, HTML or JSON."""
    from .experiments import ExperimentStore, TamperedError
    from .reports import render_html, render_json, render_markdown
    from .storage import atomic_write_bytes

    store = ExperimentStore(_root(data_dir))
    try:
        exp = store.get(exp_id)
        result = store.result(exp_id) if exp.status == "succeeded" else None
    except (KeyError, ValueError, TamperedError) as e:
        _fail(str(e))
    if format == "md":
        text = render_markdown(exp, result)
    elif format == "html":
        text = render_html(exp, result)
    elif format == "json":
        text = json.dumps(render_json(exp, result), indent=2)
    else:
        _fail("--format must be md, html or json")
    if output is None:
        typer.echo(text)
    else:
        atomic_write_bytes(output, text.encode())
        typer.echo(f"wrote {output}")


# -------------------------------------------------------------------- bench
@app.command("bench")
def bench(quick: Annotated[bool, typer.Option(help="Fewer cases and smaller searches.")] = False,
          dynamics: Annotated[bool, typer.Option("--dynamics", help="Run the D12 system-identification "
                                                                    "benchmark.")] = False,
          network: Annotated[bool, typer.Option("--network", help="Run the D14/D15 network-discovery "
                                                                  "benchmark.")] = False,
          symbolic: Annotated[bool, typer.Option("--symbolic/--no-symbolic", help="Run the D11 symbolic-"
                                                                                  "regression benchmark.")] = True,
          fingerprint: Annotated[bool, typer.Option("--fingerprint", help="Run the structure-fingerprint "
                                                                          "benchmark (WP-S1).")] = False,
          generators: Annotated[bool, typer.Option("--generators", help="Run the generator-fitting recovery "
                                                                        "benchmark (WP-S2).")] = False,
          structure: Annotated[bool, typer.Option("--structure", help="Run the D16 structure model-selection "
                                                                      "benchmark (WP-S3).")] = False,
          sbi: Annotated[bool, typer.Option("--sbi", help="Run the D24 simulation-based inference coverage "
                                                          "gate (WP-S4).")] = False,
          growth: Annotated[bool, typer.Option("--growth", help="Run the D16 growth-rule discovery benchmark "
                                                                "(WP-S5).")] = False,
          task4: Annotated[bool, typer.Option("--task4", help="Run the D14 network-and-dynamics check "
                                                              "(WP-S6, Task 4).")] = False,
          lrg: Annotated[bool, typer.Option("--lrg", help="Run the D16 Laplacian renormalization group gate "
                                                          "(WP-S7).")] = False,
          temporal: Annotated[bool, typer.Option("--temporal", help="Run the D17 temporal network inference gate "
                                                                    "(WP-S8).")] = False,
          higher_order: Annotated[bool, typer.Option("--higher-order", help="Run the D18 higher-order interaction "
                                                                           "gate (WP-S9).")] = False,
          hidden: Annotated[bool, typer.Option("--hidden", help="Run the D20 hidden-node inference gate "
                                                                "(WP-S10).")] = False,
          jobs: Annotated[int, typer.Option(help="Worker processes for the --structure, --sbi, --growth and --hidden "
                                                 "benchmarks.")] = 1,
          output: Annotated[Path | None, typer.Option("--output", "-o",
                                                      help="Write the Markdown tables here.")] = None) -> None:
    """Benchmark the discovery engines on problems with known answers."""
    from .experiments import provenance

    def say(m: str) -> None:
        typer.echo(m, err=True)

    prov = provenance()
    flags = " ".join(f for f, on in (("--quick", quick), ("--dynamics", dynamics), ("--network", network),
                                     ("--fingerprint", fingerprint), ("--generators", generators),
                                     ("--structure", structure), ("--sbi", sbi), ("--growth", growth), ("--task4", task4),
                                     ("--lrg", lrg), ("--temporal", temporal), ("--higher-order", higher_order), ("--hidden", hidden),
                                     ("--no-symbolic", not symbolic)) if on)
    md = ("# Discovery benchmarks\n\n"
          f"Generated by `usde bench{' ' + flags if flags else ''}` on {prov.created[:10]} "
          f"(git commit `{(prov.git_commit or 'unknown')[:12]}`, Python {prov.python}, {prov.platform}). "
          "Every number below comes from that run; nothing is typed by hand. Cases that were not "
          "recovered are listed like the others.\n\n")
    if symbolic:
        from .benchmarks import symbolic_recovery

        md += "## Symbolic regression (D11)\n\n" + symbolic_recovery.to_markdown(symbolic_recovery.run(quick=quick))
    if dynamics:
        from .benchmarks import dynamics_recovery

        rows = dynamics_recovery.run(quick=quick, progress=say)
        md += ("\n## System identification (D12)\n\n"
               + (dynamics_recovery.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + dynamics_recovery.to_markdown(rows))
    if network:
        from .benchmarks import network_recovery

        nrows = network_recovery.run(quick=quick, progress=say)
        md += ("\n## Network discovery (D14, D15)\n\n"
               + (network_recovery.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + network_recovery.to_markdown(nrows))
    if fingerprint:
        from .benchmarks import fingerprint as fingerprint_bench

        frows = fingerprint_bench.run(quick=quick, progress=say)
        md += ("\n## Structure fingerprint (WP-S1)\n\n"
               + (fingerprint_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + fingerprint_bench.to_markdown(frows))
    if generators:
        from .benchmarks import generators as generators_bench

        grows = generators_bench.run(quick=quick, progress=say)
        md += ("\n## Generator fitting (WP-S2)\n\n"
               + (generators_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + generators_bench.to_markdown(grows))
    if structure:
        from .benchmarks import structure as structure_bench

        srows = structure_bench.run(quick=quick, jobs=jobs, progress=say)
        md += ("\n## Structure model selection (WP-S3, D16)\n\n"
               + (structure_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + structure_bench.to_markdown(srows))
    if sbi:
        from .benchmarks import sbi as sbi_bench

        sres = sbi_bench.run(quick=quick, jobs=jobs, progress=say)
        md += ("\n## Simulation-based inference coverage (WP-S4, D24)\n\n"
               + (sbi_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + sbi_bench.to_markdown(sres))
    if growth:
        from .benchmarks import growth as growth_bench

        gres = growth_bench.run(quick=quick, jobs=jobs, progress=say)
        md += ("\n## Growth-rule discovery (WP-S5, D16)\n\n"
               + (growth_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + growth_bench.to_markdown(gres))
    if task4:
        from .benchmarks import task4 as task4_bench

        trows = task4_bench.run(quick=quick, progress=say)
        md += ("\n## Unknown network and dynamics (WP-S6, D14 Task 4)\n\n"
               + (task4_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + task4_bench.to_markdown(trows))
    if lrg:
        from .benchmarks import lrg as lrg_bench

        lres = lrg_bench.run(quick=quick, progress=say)
        md += ("\n## Laplacian renormalization group (WP-S7, D16)\n\n"
               + (lrg_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + lrg_bench.to_markdown(lres))
    if temporal:
        from .benchmarks import temporal as temporal_bench

        tres = temporal_bench.run(quick=quick, progress=say)
        md += ("\n## Temporal network inference (WP-S8, D17)\n\n"
               + (temporal_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + temporal_bench.to_markdown(tres))
    if higher_order:
        from .benchmarks import higher_order as ho_bench

        hres = ho_bench.run(quick=quick, progress=say)
        md += ("\n## Higher-order interaction inference (WP-S9, D18)\n\n"
               + (ho_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + ho_bench.to_markdown(hres))
    if hidden:
        from .benchmarks import hidden as hidden_bench

        hdres = hidden_bench.run(quick=quick, progress=say, jobs=jobs)
        md += ("\n## Hidden-node inference (WP-S10, D20)\n\n"
               + (hidden_bench.__doc__ or "").split("\n\n", 1)[1].split("Run ``python")[0]
               + hidden_bench.to_markdown(hdres))
    if output is not None:
        from .storage import atomic_write_bytes

        atomic_write_bytes(output, md.encode())
        typer.echo(f"wrote {output}")
    else:
        typer.echo(md)


# ---------------------------------------------------------------- synthetic
@synthetic_app.command("systems")
def synthetic_systems() -> None:
    """List the systems the factory can simulate."""
    from .reference import SYSTEMS
    from .synthetic.generator import UNDE_SYSTEMS

    for s in SYSTEMS.values():
        typer.echo(f"{s.id:18s} USDE reference system ({s.kind}): {s.name}")
    for k in UNDE_SYSTEMS:
        typer.echo(f"{k:18s} simulated by UNDE")


@synthetic_app.command("generate")
def synthetic_generate(
        system: Annotated[str, typer.Option(help="see `usde synthetic systems`")],
        dataset_id: Annotated[str, typer.Option("--id", help="id of the new dataset")],
        param: Annotated[list[str] | None, typer.Option("--param", help="NAME=VALUE, repeatable")] = None,
        n_samples: Annotated[int, typer.Option()] = 201,
        t_end: Annotated[float | None, typer.Option()] = None,
        noise: Annotated[float, typer.Option(help="noise sd as a fraction of each column's sd")] = 0.0,
        noise_kind: Annotated[str, typer.Option(help="additive or multiplicative")] = "additive",
        irregular: Annotated[bool, typer.Option(help="sample at random times")] = False,
        missing: Annotated[float, typer.Option(help="fraction of values removed")] = 0.0,
        observe: Annotated[list[str] | None, typer.Option("--observe", help="keep only these states")] = None,
        graph: Annotated[str | None, typer.Option(help="UNDE generator: ring, complete, erdos_renyi, "
                                                       "barabasi_albert, watts_strogatz, random_regular")] = None,
        nodes: Annotated[int, typer.Option()] = 30,
        graph_arg: Annotated[list[str] | None, typer.Option("--graph-arg", help="NAME=VALUE, repeatable")] = None,
        seed: Annotated[int, typer.Option()] = 0,
        data_dir: DataDir = None) -> None:
    """Simulate a system, degrade it as asked, store it as a dataset; the ground truth goes to a manifest."""
    from .synthetic import GraphRecipe, SyntheticSpec, generate

    def pairs(items: list[str] | None) -> dict[str, float]:
        out: dict[str, float] = {}
        for it in items or []:
            k, sep, v = it.partition("=")
            if not sep:
                _fail(f"expected NAME=VALUE, got {it!r}")
            try:
                out[k.strip()] = float(v)
            except ValueError:
                _fail(f"{it!r}: value must be a number")
        return out

    try:
        spec = SyntheticSpec(system=system, params=pairs(param), n_samples=n_samples, t_end=t_end, noise=noise,
                             noise_kind=noise_kind, irregular=irregular, missing=missing,
                             observe=list(observe) if observe else None, seed=seed,
                             graph=GraphRecipe(generator=graph, n=nodes, args=pairs(graph_arg), seed=seed)
                             if graph else None)
        ds, man = generate(spec, dataset_id=dataset_id, root=_root(data_dir))
    except (ValueError, KeyError, RuntimeError) as e:
        _fail(str(e))
    typer.echo(f"{ds.id} version {man.dataset_version[:12]}: columns t, {', '.join(man.observed)}")
    if man.graph_dataset:
        typer.echo(f"graph stored as dataset {man.graph_dataset}")
    typer.echo("ground truth kept in a separate manifest (not read by discovery engines)")


# --------------------------------------------------------------- candidates
def _kv(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            _fail(f"expected NAME=VALUE, got {it!r}")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            _fail(f"{it!r}: value must be a number")
    return out


@candidates_app.command("list")
def candidates_list(data_dir: DataDir = None) -> None:
    """List stored candidates, newest first."""
    from .candidates import CANDIDATE_LABEL, CandidateStore

    for c in CandidateStore(_root(data_dir)).list():
        typer.echo(f"{c.id}  {c.kind:12s} {c.name}  [{CANDIDATE_LABEL}]")


@candidates_app.command("show")
def candidates_show(cand_id: str, data_dir: DataDir = None) -> None:
    """Show a candidate: its equations, parameters and source."""
    from .candidates import CandidateNotFound, CandidateStore

    try:
        c = CandidateStore(_root(data_dir)).get(cand_id)
    except (CandidateNotFound, ValueError) as e:
        _fail(f"no candidate {e}")
    typer.echo(f"{c.id}: {c.name}\nstatus: {c.label}\nkind: {c.kind}")
    for k, v in c.describe().items():
        typer.echo(f"  {k} = {v}")
    for p in c.parameters:
        typer.echo(f"  parameter {p.name} = {p.value}" + (f" [{p.low}, {p.high}]" if p.low is not None else ""))
    if c.source_experiment:
        typer.echo(f"source: experiment {c.source_experiment}")


@candidates_app.command("add")
def candidates_add(experiment_id: str, candidate: Annotated[str | None, typer.Option()] = None,
                   name: Annotated[str, typer.Option()] = "", data_dir: DataDir = None) -> None:
    """Store a candidate from an experiment (default: its recommended equation)."""
    from .candidates import CandidateNotFound, CandidateStore
    from .experiments import ExperimentNotFound, ExperimentStore

    root = _root(data_dir)
    try:
        c = CandidateStore(root).from_experiment(ExperimentStore(root), experiment_id, candidate, name)
    except (CandidateNotFound, ExperimentNotFound, ValueError) as e:
        _fail(str(e))
    typer.echo(f"{c.id}: {c.name} [{c.label}]")


@candidates_app.command("simulate")
def candidates_simulate(cand_id: str, t_end: Annotated[float, typer.Option()] = 10.0,
                        n_points: Annotated[int, typer.Option()] = 201,
                        y0: Annotated[list[str] | None, typer.Option("--y0", help="STATE=VALUE")] = None,
                        param: Annotated[list[str] | None, typer.Option("--param", help="NAME=VALUE")] = None,
                        graph_dataset: Annotated[str | None, typer.Option()] = None,
                        seed: Annotated[int, typer.Option(help="graph-generator and growth-rule candidates: seed of the graph")] = 0,
                        output: Annotated[Path | None, typer.Option("--output", "-o", help="CSV file")] = None,
                        data_dir: DataDir = None) -> None:
    """Simulate an ode or network-ode candidate (the right-hand side is evaluated as a tree, never as code),
    or build one graph from a graph-generator or growth-rule candidate and print its patterns as JSON."""
    import numpy as np

    from .candidates import CandidateNotFound, CandidateStore
    from .datasets import DatasetStore
    from .simulation.candidate import simulate_candidate
    from .synthetic.generator import to_csv

    root = _root(data_dir)
    try:
        c = CandidateStore(root).get(cand_id)
        graph = DatasetStore(root / "datasets").load(graph_dataset).graph if graph_dataset else None
        if c.kind == "algebraic":
            _fail("an algebraic candidate is evaluated, not simulated: use the API or the Discover page")
        if c.kind in ("graph-generator", "growth-rule"):
            from .simulation.candidate import simulate_generator

            typer.echo(json.dumps(simulate_generator(c, seed=seed), indent=2))
            return
        tr = simulate_candidate(c, np.linspace(0.0, t_end, n_points), y0=_kv(y0), params=_kv(param), graph=graph)
    except (CandidateNotFound, ValueError, KeyError) as e:
        _fail(str(e))
    cols: dict[str, np.ndarray] = {}
    for k, v in tr.series.items():
        if v.ndim == 1:
            cols[k] = v
        else:
            for j in range(v.shape[1]):
                cols[f"{k}_{j}"] = v[:, j]
    data = to_csv(tr.t, cols)
    if output is None:
        typer.echo(data.decode(), nl=False)
    else:
        from .storage import atomic_write_bytes

        atomic_write_bytes(output, data)
        typer.echo(f"wrote {output} ({'ok' if tr.success else 'integration failed: ' + tr.message})")


if __name__ == "__main__":  # pragma: no cover
    app()


@demo_app.command("empirical")
def demo_empirical(output: Annotated[Path, typer.Option("--output", "-o", help="Write the Markdown report here.")]
                   = Path("docs/EMPIRICAL_DEMO.md")) -> None:
    """D11, D12, D22 and the arena on one COVID-19 wave (CDC, Washington State, public domain)."""
    from .benchmarks.empirical import main

    main(output, progress=lambda m: typer.echo(m, err=True))
    typer.echo(f"wrote {output}", err=True)
