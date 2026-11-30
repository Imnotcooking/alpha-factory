# Synthetic workspace acceptance

Use the integrated synthetic showcase and the versions pinned in `showcase/requirements.txt`.
From the repository root, start a local-only preview:

```sh
python -m streamlit run showcase/app.py --server.address 127.0.0.1 --server.port 18658
```

In a separate terminal, run:

```sh
PYTHONPATH=. python qa/admissions/reconcile.py > reconciliation.json
QA_RECONCILIATION=reconciliation.json QA_JOURNEY=1 node qa/admissions/browser.mjs http://127.0.0.1:18658 ./synthetic-workspace-evidence
```

The browser check uses Node 22 or newer and Chrome. Set `CHROME_BIN` to the Chrome executable
when using an installation other than the default macOS path.

The browser saves desktop and 390 × 844 screenshots. It checks navigation, simulation labels,
keyboard focus, horizontal layout, factor and run selections, evidence links, Operations replay and
exports. It records chart tooltip and source scroll observations in `browser.json`.
Review the screenshots alongside that file. A phone-width desktop browser does not exercise
touch interaction, mobile browser chrome, or an actual phone.

The numerical check reconstructs factor period metrics, including the benchmark and trade cost,
from synthetic closes and each run's factor scores. It verifies source and run hashes, the labelled
export payload, and the Operations ledger's cash, positions, NAV and P&L identity. The verification
uses only the generated showcase dataset.
