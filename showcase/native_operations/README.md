# Native dashboard admissions previews

Simulated data · Educational demonstration

The Research preview uses the Research workflow stylesheet, global theme and logic-reader styles from the reviewed R15 Research candidate. It uses Streamlit's native sidebar pages and synthetic evaluation adapter. The Operations preview uses the recovered Operations web stylesheet, UI primitives and NAV history chart. Its replay feed comes from the same seeded fixture and accounting engine as the existing public showcase.

From the repository root, run the Research preview:

```sh
ADMISSIONS_OPERATIONS_URL=http://127.0.0.1:18802 python -m streamlit run showcase/native_research_app.py --server.address 127.0.0.1 --server.port 18801
```

Rebuild the Operations feed and start its isolated Next.js preview:

```sh
python -m showcase.native_operations.export
python -m showcase.native_operations.export_market
cd showcase/native_operations
npm ci
NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL=http://127.0.0.1:18801 npm run dev -- --hostname 127.0.0.1 --port 18802
```

The Research preview covers the seven main workflow destinations, the synthetic factor library, session evaluations and source, comparison, and study-note exports. The Operations preview provides native Home NAV and drawdown, sortable holdings, portfolio risk, equity detail, and two-level per-stock plans, with review, cash impact and shared Home monitoring.

The Operations preview has no API proxy or live service configuration. The two optional URLs are for links between the synthetic previews.


## Operations simulation

The market export `lib/synthetic-market.json` derives marks, starting balances, holdings
and the seeded plan from `showcase.operations`. The browser replay reconciles one
USD-cent ledger for both seeded and visitor plans. It starts on 13 November 2025 with
12 of 30 shares filled for `SIM-EQ-001`. The next two replay sessions trigger and
fill the remaining 18 shares. Confirming new plans reserves the total unfilled
maximum spend. A later qualifying close fills at that close with zero simulated fees
or slippage. Analysis compares EUR exposure at a fixed synthetic €0.92 per USD.

The editable per-issuer draft and portfolio replay persist in tab session storage.
Reset restores the fixture and removes visitor plans and edits. The Research link
uses `/Results?project=SIM-PROJECT-EQUITY-01&factor=<factor>&record=<factor>&instrument=<id>&evidence=<id>`.
A Research link may target `/plan?project=SIM-PROJECT-EQUITY-01&instrument=<id>&factor=<factor>&evidence=<id>`;
the bare `/plan` route defaults to the guided issuer and baseline momentum result.
If factor and evidence are both present they must match.

Run the ledger and validation checks with `npm test`. The tests compare each
native default replay session against the Python ledger, then check custom triggers,
fills, cash movements, reset and invalid inputs.
