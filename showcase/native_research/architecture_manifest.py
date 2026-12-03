"""Versioned evidence behind the public Research Architecture explorer."""

from dataclasses import dataclass

SCHEMA = "alpha-factory.public-research-architecture.v1"
AUDITED_REF = "f88ae89f5c04e3c4d8a6c8df4ec65be4e53044b7"
REPOSITORY = "https://github.com/Imnotcooking/alpha-factory/blob/"
ACTIVE = "Used by the saved run"
READER = "Active reader"
AVAILABLE = "Available, unused by this run"
LEGACY = "Legacy demonstration"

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
    Component("code", "Legacy dashboard demo", "README.md", "", LEGACY,
              "The oqp init demo and dashboard commands use their own fixtures and launch path.", ""),
)

NODES = {
    "lab": ("Experiment Lab", "overview"),
    "data": ("Data and APIs", "data"),
    "features": ("Factor scores", "features"),
    "backtest": ("Evaluation", "backtest"),
    "validation": ("Time splits", "validation"),
    "metrics": ("Results", "metrics"),
    "code": ("Code and lineage", "code"),
    "operations": ("Simulated Operations", "backtest"),
}
EDGES = (
    ("lab", "backtest", "-->"), ("data", "features", "-->"), ("features", "backtest", "-->"),
    ("validation", "backtest", "-->"), ("backtest", "metrics", "-->"),
    ("metrics", "code", "-->"), ("metrics", "operations", "-. baseline link .->"),
)


def mermaid(*, interactive=False):
    lines = ["flowchart TD"]
    lines.extend(f'    {key}["{label}"]' for key, (label, _) in NODES.items())
    lines.extend(f"    {start} {arrow} {end}" for start, end, arrow in EDGES)
    if interactive:
        lines.extend(f'    click {key} href "#section-{section}"' for key, (_, section) in NODES.items())
    return "\n".join(lines) + "\n"
