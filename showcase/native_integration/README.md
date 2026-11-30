# Research and Operations quickstart

Simulated research and portfolio workflows · Educational demonstration

The native previews run as separate apps. Install the pinned Python packages from `showcase/requirements.txt` and the pinned Operations packages with `npm ci` in `showcase/native_operations`. From the repository root, run:

```sh
showcase/native_integration/run.sh
```

The launcher rebuilds both checked-in synthetic Operations feeds and starts Research at `http://127.0.0.1:18811/` and Next.js Operations at `http://127.0.0.1:18812/`. Both servers listen only on loopback. Set `ALPHA_FACTORY_PYTHON` or `ALPHA_FACTORY_NODE` to select local runtimes. The parent process stops both previews on exit.

The public Research entry point is `showcase/app.py` on the existing Python 3.12
Streamlit Community Cloud deployment. It needs no app secrets. The
`/research` and `/operations` entry routes continue to resolve, including
previously shared synthetic evidence links.

Operations uses the Next.js static export on GitHub Pages for this public
repository. In repository Pages settings choose **GitHub Actions**, then run
**Publish native synthetic Operations** on `main`. The workflow publishes only
the generated `out` directory. Confirm the URL reported by the deployment, the
existing Streamlit URL, and the linked workflow in a signed-out browser.
See [Next.js static exports](https://nextjs.org/docs/app/guides/static-exports)
and [GitHub Pages publishing](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

Build a local Operations export from a checked-in candidate without writing to its application checkout:

```sh
ALPHA_FACTORY_OPERATIONS_BASE_PATH=/alpha-factory \
ALPHA_FACTORY_RESEARCH_URL=https://alpha-factory-showcase.streamlit.app \
showcase/native_integration/build_operations.sh /tmp/alpha-factory-operations-export
```

The exports and apps use the [synthetic evidence contract](CONTRACT.md). The
Research launcher can set `ALPHA_FACTORY_OPERATIONS_URL` to override the public
Operations base URL for a local staging check. The repository currently declares
no project-wide license.

Verify the generated replay independently of the browser:

```sh
python -m showcase.native_integration.verify_replay
```

## Research-to-portfolio walkthrough

1. In Research, open **Start here** from Overview, then **Data & Assumptions**. Review the study question, fictional universe and reporting lags.
2. In **Experiment Lab**, compare factor definitions and change a lookback or cost. Open the saved evaluation in **Results & Validation**. Open **How this run is built** for the same run's stage samples and methods. The source reader, test rows, report and downloadable evidence identify that evaluation.
3. Reopen the prespecified 12–1 momentum result and follow **Open the linked simulated Operations plan**. Review the issuer, saved evidence and proposed share levels before confirming a historical replay plan.
4. Advance the replay on **Home** and inspect the cash, holdings and fill dates. Follow the plan's Research link to the original baseline evidence. **Reset demo** restores the opening state on that tab.

The workspace runner needs neither account credentials nor provider keys. Research and
portfolio replay use the seeded `sim-equity-v1` dataset. Visitor
plans and replay changes stay in the simulation. The NVIDIA reference uses dated public sources separate from the synthetic replay feeds.

To reproduce the linked baseline in a clean notebook kernel, use the
[synthetic factor notebook setup](../../notebooks/README.md). The notebook
prints its run ID and computes its held-out summary from the same evaluator.

Run the application checks:

```sh
python -m pytest -q showcase
python -m qa.admissions.reconcile
(cd showcase/native_operations && npm test)
```
