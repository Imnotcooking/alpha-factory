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
python -m showcase.export_fixtures /tmp/alpha-factory-fixtures --include-baselines
diff -r showcase/fixtures /tmp/alpha-factory-fixtures
python -m pip install pytest==8.3.5
python -m pytest -q showcase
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

## Three-minute reviewer walkthrough

1. **30 seconds.** From the landing page, select **Explore Research**, then **Review data & assumptions**. Note the filing delays, next-close entry, and chronological evaluation splits.
2. **80 seconds.** Open **Factor library**. Start with **12–1 momentum** and its prespecified baseline, then switch to another factor. Compare the test Rank IC, quintile returns and exact factor Python. **Compare all ten factors** shows the breadth of the results. **Follow 12–1 momentum evidence into Operations** opens the matching issuer and evidence record.
3. **70 seconds.** In Operations, select **Plans**. The curated replay opens with 12 of 30 shares simulated-filled. Select **Advance one session** twice to see the trigger and then the fill of the remaining 18 shares. Open **Holdings & risk** to see the replay in the portfolio, or follow the plan’s evidence link back to the exact baseline. **Reset demo** restores the initial snapshot.

The plan is an accounting and monitoring demonstration. Its replay window was chosen to illustrate a stage changing state. [Operations assumptions and accounting](operations/README.md)

## Public hosting

[Open the live Alpha Factory showcase](https://alpha-factory-showcase.streamlit.app/).

Use a Streamlit Community Cloud deployment of `showcase/app.py` from this repository, with Python 3.12 and an empty secrets configuration. The adjacent `requirements.txt` is the showcase dependency file. [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)

## Licensing

The inspected upstream tree has no top-level license. Public source access carries no project-wide license grant. A repository-wide license requires confirmation of rights to the inherited material and agreement from the rights holder. Dependencies retain their own licenses.
