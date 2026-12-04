"""Versioned evidence behind the public Research Architecture explorer."""

from dataclasses import dataclass

SCHEMA = "alpha-factory.public-research-architecture.v2"
AUDITED_REF = "f88ae89f5c04e3c4d8a6c8df4ec65be4e53044b7"
REPOSITORY = "https://github.com/Imnotcooking/alpha-factory/blob/"
ACTIVE = "Used by the saved run"
READER = "Active reader"
AVAILABLE = "Available, unused by this run"
LEGACY = "Legacy / standalone CLI"

SECTIONS = {
    "overview": "Overview", "data": "Data & APIs", "features": "Features",
    "backtest": "Backtesting", "validation": "Validation & leakage",
    "metrics": "Results & metrics", "performance": "C++ & performance",
    "code": "Code & reproduction",
}


@dataclass(frozen=True)
class Component:
    section: str
    name: str
    path: str
    symbol: str
    status: str
    flow: str
    evidence: str


COMPONENTS = (
    Component("overview", "Register routes and dispatch pages", "showcase/native_research/navigation.py",
              "main", READER, "Builds the route table and preserves project and language context.",
              "showcase/tests/test_public_entry.py"),
    Component("overview", "Resolve and reopen runs", "showcase/native_research/pages.py", "available_runs",
              READER, "Resolves baseline and session configurations before rendering Results.",
              "showcase/tests/test_public_methods.py"),
    Component("data", "Public panel cache", "showcase/research/ui.py", "_release_panel", READER,
              "Calls the seeded generator, adapts its market panel and calculates its digest.",
              "showcase/tests/test_public_methods.py"),
    Component("backtest", "Evaluation cache", "showcase/research/ui.py", "_study", READER,
              "Delegates calculation to study.run without changing the evaluator.",
              "showcase/tests/test_public_methods.py"),
    Component("code", "Public dependency configuration", "showcase/requirements.txt", "", READER,
              "Pins the dependencies used to evaluate and render the public workspace.", ""),
    Component("overview", "Public entry", "showcase/app.py", "main", READER,
              "Streamlit enters native navigation with the configured Operations base URL.",
              "showcase/tests/test_public_entry.py"),
    Component("data", "Market fixture", "showcase/synthetic.py", "generate", ACTIVE,
              "Version and seed produce issuer, quote and filing frames. No provider requests.", "showcase/tests/test_synthetic.py"),
    Component("data", "Panel adapter", "showcase/research/panel.py", "from_release", ACTIVE,
              "Called by _release_panel. Converts filing timestamps, forms trailing totals and calls prepare.", "showcase/tests/test_research.py"),
    Component("data", "Validation and join", "showcase/research/study.py", "prepare", ACTIVE,
              "Valid keys and bounded quote values feed a per-issuer backward as-of join.", "showcase/tests/test_research.py"),
    Component("features", "Factor definitions", "showcase/research/factors.py", "FACTORS", ACTIVE,
              "scores calls the selected definition on each issuer's ordered history.", "showcase/tests/test_research.py"),
    Component("backtest", "Periodic evaluator", "showcase/research/study.py", "run", ACTIVE,
              "_study calls run with the aligned panel and bounded configuration. Returns rows, scores, Python and lineage.",
              "qa/admissions/reconcile.py"),
    Component("backtest", "Operations replay", "showcase/native_operations/lib/operations-replay.ts", "advance",
              AVAILABLE, "Separate static Operations ledger advances simulated closing-price fills. A curated baseline supplies a link, not orders.",
              "showcase/native_operations/lib/operations-replay.test.ts"),
    Component("backtest", "Event-driven teaching example",
              "notebooks/Phase_5_Backtesting_&_Validation_&_Research_Hygiene/05_02_event_driven_backtest_engine.ipynb",
              "", AVAILABLE, "Curriculum example. The public evaluator does not call the notebook.", ""),
    Component("validation", "Chronological windows", "showcase/research/study.py", "run", ACTIVE,
              "After shared warm-up, split by session position and keep the entry and exit inside each split.", "qa/admissions/reconcile.py"),
    Component("validation", "Date-block feature audit", "src/oqp/research/ml/evaluation/oos_mda.py", "build_purged_time_folds",
              AVAILABLE, "Repository feature-audit helper with a configurable date gap. It receives one date column, not explicit label ends.", ""),
    Component("metrics", "Holdout summary and path", "showcase/native_research/learner.py", "findings", READER,
              "Test rows supply mean rank IC, bootstrap interval, spread, portfolio and benchmark returns.", "showcase/tests/test_native_research_learner.py"),
    Component("performance", "Optional extension build", "setup.py", "", AVAILABLE,
              "Setuptools builds the optional C++17 pybind11 extension oqp.native._quant_core when supported.", ""),
    Component("performance", "Native bindings", "src/oqp/native/cpp/quant_core.cpp", "_quant_core", AVAILABLE,
              "Exposes Hurst estimation and tick pipelines. This run does not import the extension.", ""),
    Component("performance", "Native loader", "src/oqp/native/backend.py", "load_quant_core", AVAILABLE,
              "Feature checks for requesting callers, such as the repository tick bridge.", ""),
    Component("performance", "Tick bridge", "src/oqp/research/tick_pulse/native_bridge.py", "", AVAILABLE,
              "Calls the optional loader in the broader repository. Outside the public equity study.", ""),
    Component("code", "Saved result archive", "showcase/research/export.py", "run_archive", READER,
              "Exports the selected evaluation rows, exact factor Python and lineage.", "showcase/tests/test_research.py"),
    Component("code", "Session interpretation", "showcase/native_research/learner.py", "reopen_interpretation", READER,
              "Checks the dataset and run when reopening a downloaded draft.", "showcase/tests/test_native_research_learner.py"),
    Component("code", "Legacy application entry", "src/oqp/cli.py", "main", LEGACY,
              "The oqp init demo and dashboard commands use their own fixtures and launch path.", ""),
)

# File IDs are used only for diagram links and URL selection. The index displays real paths.
FILES = {
    "app": ("showcase/app.py", "overview", "Launch Streamlit", "Streamlit hosting", "Operations base URL", "Research page navigation"),
    "nav": ("showcase/native_research/navigation.py", "overview", "Register workflow routes", "showcase/app.py", "Project, language and route parameters", "Streamlit page dispatch and sidebar"),
    "pages": ("showcase/native_research/pages.py", "overview", "Bind controls to saved runs", "navigation.py:main", "Selected factor, configuration and run ID", "Lab, Results, reader and evidence links"),
    "ui": ("showcase/research/ui.py", "data", "Cache panel and evaluation", "pages.py:available_runs", "Seeded data and bounded Config", "Aligned panel or evaluated run bundle"),
    "synthetic": ("showcase/synthetic.py", "data", "Generate fictional records", "ui.py:_release_panel", "Version and seed", "Issuers, closes and quarterly filings"),
    "panel": ("showcase/research/panel.py", "data", "Align public research inputs", "ui.py:_release_panel", "Quotes and quarterly filings", "Per-issuer panel and publication timestamps"),
    "study": ("showcase/research/study.py", "backtest", "Evaluate dated signals", "ui.py:_study; panel.py:from_release calls prepare", "Aligned panel and Config", "Scores, period rows, factor Python and lineage"),
    "factors": ("showcase/research/factors.py", "features", "Define and calculate signals", "study.py:scores", "Ordered issuer history and lookback", "One series of factor scores"),
    "learner": ("showcase/native_research/learner.py", "metrics", "Summarize and interpret runs", "pages.py:results and review_editor", "Saved rows, dataset/run identity and draft", "Holdout summary, replay path and interpretation JSON"),
    "export": ("showcase/research/export.py", "code", "Package exact run evidence", "pages.py:results", "Period rows, Python and lineage", "Result ZIP with CSV, JSON and Python"),
    "requirements": ("showcase/requirements.txt", "code", "Pin public Python dependencies", "Streamlit deployment and local installation", "Pinned package requirements", "Python dependencies used by the public app"),
    "ops": ("showcase/native_operations/lib/operations-replay.ts", "backtest", "Advance the separate replay", "Operations components and replay session", "Synthetic market and replay cursor", "Fictional cash, fills, positions and values"),
    "mda": ("src/oqp/research/ml/evaluation/oos_mda.py", "validation", "Build feature-audit date gaps", "oos_mda.py:compute_oos_mda", "One date per observation and a gap setting", "Date-block train/test indices; no explicit label ends"),
    "setup": ("setup.py", "performance", "Configure optional native build", "Setuptools package build", "pybind11 and C++ source", "Optional oqp.native._quant_core extension"),
    "native": ("src/oqp/native/backend.py", "performance", "Load optional native module", "tick_pulse/native_bridge.py", "Required native feature names", "Matching native module or availability error"),
    "cli": ("src/oqp/cli.py", "code", "Dispatch standalone CLI commands", "pyproject.toml oqp console script", "Command and flags", "Command exit status or legacy dashboard launch"),
    "cpp": ("src/oqp/native/cpp/quant_core.cpp", "performance", "Bind Hurst and tick routines", "setup.py build; backend.py loads extension", "Native-call arrays and settings", "Feature/execution kernel outputs for separate callers"),
}

NODES = ("app", "pages", "panel", "study", "factors", "export", "requirements")
EDGES = (
    ("app", "pages", "dispatch via navigation.py"),
    ("pages", "panel", "call via ui.py"),
    ("panel", "study", "call prepare"),
    ("pages", "study", "call run via ui.py"),
    ("study", "factors", "call factor"),
    ("study", "export", "rows and lineage via UI"),
    ("export", "archive", "write"),
    ("requirements", "app", "install for"),
)


def file_label(key):
    path, _, role, *_ = FILES[key]
    return f"{path.rsplit('/', 1)[-1]}<br/>{role}"


def mermaid(*, interactive=False):
    lines = ["flowchart TD"]
    groups = {
        "UI · showcase/native_research and entry": ("app", "pages"),
        "Study · showcase/research": ("panel", "study", "factors"),
        "Evidence · showcase/research": ("export",),
    }
    for number, (group, members) in enumerate(groups.items()):
        lines.append(f'    subgraph layer{number}["{group}"]')
        lines.extend(f'        {key}["{file_label(key)}"]' for key in members)
        lines.append("    end")
    lines.extend([
        f'    requirements["{file_label("requirements")}"]:::config',
        '    archive[("SIMULATED-run.json · periods CSV · exact Python")]',
        "    classDef config fill:#fef4dc,stroke:#9d782d,stroke-dasharray:4 2",
    ])
    lines.extend(f'    {start} -->|"{label}"| {end}' for start, end, label in EDGES)
    if interactive:
        lines.extend(f'    click {key} href "#file-{key}"' for key in NODES)
    return "\n".join(lines) + "\n"


FILE_EXPLANATIONS = {
    "app": "Starts the public Research dashboard.",
    "nav": "Chooses the page to show and keeps track of the selected project and language.",
    "pages": "Connects the dashboard controls to the factor run you choose.",
    "ui": "Reuses prepared data and completed evaluations when the inputs match.",
    "synthetic": "Generates fictional companies, daily prices and quarterly filings from a fixed seed.",
    "panel": "Reshapes prices and filings into the fields the evaluator expects.",
    "study": "Checks dated inputs and measures how factor-ranked portfolios performed after costs.",
    "factors": "Calculates scores that let the evaluator compare companies on the same date.",
    "learner": "Summarizes test results and checks that a saved note belongs to the selected run.",
    "export": "Packs the results, run details and exact Python into a download.",
    "requirements": "Lists the Python packages and versions that run the public dashboard.",
    "ops": "Advances a separate simulation of cash, positions and fills.",
    "mda": "Builds training and test groups with a gap based on row dates alone.",
    "setup": "Tells the package builder how to compile the optional C++ extension.",
    "native": "Loads the optional compiled module if the requested functions are available.",
    "cli": "Runs standalone commands such as launching the legacy dashboards.",
    "cpp": "Provides compiled routines for Hurst estimation and tick-data calculations.",
}

# label, owning component, explanation
ARTIFACTS = {
    "archive": ("Run evidence ZIP", "export", "Records the run settings, period results and exact Python needed to inspect the evaluation."),
    "data": ("Aligned equity panel", "panel", "Pairs each fictional quote with the latest filing available for that issuer at the time."),
    "extension": ("oqp.native._quant_core", "cpp", "Makes selected compiled routines callable from Python in workflows that load it."),
    "labels": ("Saved signal, entry and exit dates", "study", "Records when the factor was scored and which closes define each measured return."),
    "inputs": ("Feature-audit row dates", "mda", "Supplies one date per row for the feature-audit gap check."),
    "interpretation": ("SIMULATED-interpretation.json", "learner", "Stores an exported note with the identity of the run and dataset it describes."),
    "purge": ("Proposed concept · purging", "mda", "Would exclude training labels that overlap the test labels in time."),
    "embargo": ("Proposed concept · embargo", "mda", "Would leave a gap after the test period before later observations can train the model."),
}


def node_summary(key):
    if key in ARTIFACTS:
        label, _, explanation = ARTIFACTS[key]
        return label, explanation
    return FILES[key][0], FILE_EXPLANATIONS[key]
