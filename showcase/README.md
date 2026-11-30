# Alpha Factory public workspaces

Simulated research and portfolio workflows · Educational demonstration

Research follows one fictional equity study from the question and data assumptions
through ten factor evaluations, interpretation and replay. The saved momentum
evidence links to a curated simulated portfolio plan in Operations. Accounts,
holdings, plans and replay use synthetic data. The separately labelled NVIDIA
reference draws on dated public filings and sourced relationship
evidence. It is outside the portfolio simulation and supplies no live feed.

[Research](https://alpha-factory-showcase.streamlit.app/) ·
[Operations](https://imnotcooking.github.io/alpha-factory/) ·
[Local quickstart](native_integration/README.md) ·
[Architecture](../ARCHITECTURE.md) ·
[Reproduction notebook](../notebooks/README.md)

## Follow one evaluation

1. In Research Overview choose **Start here**. Open **Data & Assumptions** to
   inspect the synthetic sources, quality report and publication join.
2. Open **Experiment Lab** to discover the ten factors. In **Results & Validation**,
   choose **How this run is built** to see exact source, dates, coverage,
   benchmark and gross-to-net returns for the selected configuration.
3. Open the linked simulated plan from the saved 12–1 momentum baseline.
   Advance the historical Operations replay and follow the evidence back to
   Research. Reset restores the opening tab state.

Streamlit Community Cloud runs `showcase/app.py` on Python 3.12 using
`showcase/requirements.txt`; GitHub Pages hosts the Next.js static Operations
export. Neither application needs credentials. See the
[shared evidence contract](native_integration/CONTRACT.md) and
[input contract](CONTRACT.md).

## Reproduce inputs and check evaluation

```sh
python -m pip install -r showcase/requirements.txt pytest==8.3.5
python -m showcase.export_fixtures /tmp/alpha-factory-fixtures --include-baselines
diff -r showcase/fixtures /tmp/alpha-factory-fixtures
python -m pytest -q showcase
python -m qa.admissions.reconcile
```

The fixture manifest records the seed, version, synthetic identifiers and
SHA-256 digests. Saved evidence records the exact factor code and evaluator
identity. Synthetic performance applies to this generated market. Public source
access carries no project-wide license grant.
