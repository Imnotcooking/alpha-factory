# Alpha Factory admissions showcase

Simulated data · Educational demonstration

The showcase follows one fictional equity study from ten factor definitions and their measured results to a simulated portfolio plan and monitoring.

## Run locally

Use Python 3.12 and run these commands from the repository root in a fresh virtual environment.

```sh
python -m pip install -r showcase/requirements.txt
python -m streamlit run showcase/app.py --server.address 127.0.0.1
```

The showcase reads no account stores or credentials. It uses its own modules under `showcase/` and one local Streamlit process.

## Reproduce the market inputs

```sh
python -m showcase.export_fixtures /tmp/alpha-factory-fixtures
python -m showcase.export_baselines /tmp/alpha-factory-fixtures
diff -r showcase/fixtures /tmp/alpha-factory-fixtures
python -m pip install pytest==8.3.5
python -m pytest -q showcase/tests
```

The manifest records the seed, version, synthetic project and account IDs, and SHA-256 of each input export. The input schema and timing conventions are in [CONTRACT.md](CONTRACT.md). The generator models common market and sector moves, issuer-specific shocks and weak one-session reversal. These are simulation assumptions, and any measured performance describes this generated market.

The baseline lineage file identifies the inputs and exact factor and evaluator source for each run. Its matching CSV records every evaluation period and rounds floats to twelve decimal places. The factor library can export each complete run with its original factor Python.

```mermaid
flowchart LR
    Seed[Versioned synthetic generator] --> Inputs[Fictional prices and published statements]
    Inputs --> Research[Point-in-time factors and evaluation]
    Inputs --> Operations[Simulated account and price marks]
    Research --> Evidence[Versioned factor evidence]
    Evidence --> Operations
    Research --> UI[Streamlit showcase]
    Operations --> UI
```

## Public hosting

Use a Streamlit Community Cloud deployment of `showcase/app.py` from this repository, with Python 3.12 and an empty secrets configuration. The adjacent `requirements.txt` is the showcase dependency file. [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)

## Licensing

The inspected upstream tree has no top-level license. Public source access carries no project-wide license grant. A repository-wide license requires confirmation of rights to the inherited material and agreement from the rights holder. Dependencies retain their own licenses.
