# Native admissions integration

Simulated data · Educational demonstration

The native previews run as separate apps. Install the pinned Python packages from `showcase/requirements.txt` and the pinned Operations packages with `npm ci` in `showcase/native_operations`. From the repository root, run:

```sh
showcase/native_integration/run.sh
```

The launcher rebuilds both checked-in synthetic Operations feeds and starts Research at `http://127.0.0.1:18811/` and Next.js Operations at `http://127.0.0.1:18812/`. Both servers listen only on loopback. Set `ALPHA_FACTORY_PYTHON` or `ALPHA_FACTORY_NODE` to select local runtimes. The parent process stops both previews on exit.

For the prospective public build, the Research entry point can run on the existing Python 3.12 Streamlit Community Cloud deployment. Keep the release on the current entry point until the integrated candidate passes QA. A separate public Next.js Operations app can use a static export if its synthetic-only workflows remain self-contained in the browser. GitHub Pages on the existing public repository can serve that export but is currently disabled. Use GitHub Actions as the publishing source when approved. Upload only the generated Next.js `out` directory. See [Next.js static exports](https://nextjs.org/docs/app/guides/static-exports) and [GitHub Pages publishing](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

Build a local Operations export from a checked-in candidate without writing to its application checkout:

```sh
ADMISSIONS_OPERATIONS_BASE_PATH=/alpha-factory \
NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL=https://alpha-factory-showcase.streamlit.app \
showcase/native_integration/build_operations.sh /tmp/alpha-factory-operations-export
```

The exports and apps use the [synthetic evidence contract](CONTRACT.md). Verify the Operations hostname and path before linking the apps. The hosted Research build can use the verified public Operations URL as a checked-in default. Keep the existing Streamlit entry point path and Python 3.12 configuration when moving it to the native Research workflow. This requires no app secrets. Preserve previously shared `/research` and `/operations` links during cutover, including valid evidence query fields.

Verify the generated replay independently of the browser:

```sh
python -m showcase.native_integration.verify_replay
```

## Admissions walkthrough

1. In Research, open **Projects & Questions**, then **Data & Assumptions**. Review the study question, fictional universe and reporting lags.
2. In **Experiment Lab**, compare factor definitions and change a lookback or cost. Open the saved evaluation in **Results & Validation**. The source reader, test rows, report and downloadable evidence identify that evaluation.
3. Reopen the prespecified 12–1 momentum result and follow **Open the linked simulated Operations plan**. Review the issuer, saved evidence and proposed share levels before confirming a historical replay plan.
4. Advance the replay on **Home** and inspect the cash, holdings and fill dates. Follow the plan's Research link to the original baseline evidence. **Reset demo** restores the opening state on that tab.

The workspace runner needs neither account credentials nor provider keys. It runs
with the same dataset `sim-equity-v1` and seed as the synthetic showcase. Plans,
research notes and replay changes created during the visit are simulations.

Run the application checks:

```sh
python -m pytest -q showcase
python -m qa.admissions.reconcile
(cd showcase/native_operations && npm test)
```
