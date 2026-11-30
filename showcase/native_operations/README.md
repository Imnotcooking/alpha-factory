# Operations workspace preview

Fictional portfolio and strategy data · Educational demonstration

The Research preview runs the Streamlit workflow with a synthetic evaluation adapter. The Next.js Operations preview uses a replay feed generated from the same seeded equity fixture. See the [quickstart](../native_integration/README.md) to run both workspaces.

After installing the Python and Node dependencies, run the shared preview from the repository root:

```sh
showcase/native_integration/run.sh
```

Research opens on port 18811 and Operations opens on port 18812 by default.

The Research workspace covers Start here, the factor library, saved evaluations,
verified source, and interpretation exports. Portfolio Operations includes Home
monitoring, Holdings & Performance, Portfolio Risk, Equity Research and 48
issuer pages, DCF scenarios, Plans & Goals, Portfolio Journal, and Calendar &
Activity. Plans, notes, watchlist changes and replay state are scoped to the
visitor's browser tab. The replay holds direct equities, USD cash and a synthetic
broad equity fund. Look-through allocates its marked value to the shared
synthetic constituents. The technology fund is available as a comparator.
Illustrative dividends occur after the replay window.

Equity Research also includes a separately labeled NVIDIA reference with five
reported fiscal years and public sources for each supply-chain link. NVIDIA is
outside the fictional portfolio and does not use synthetic prices or valuation data.

The Operations preview has no API proxy or live service configuration. The two optional URLs are for links between the synthetic previews.


## Operations simulation

The market export `lib/synthetic-market.json` derives marks, starting balances, holdings
and the seeded plan from `showcase.operations`. The browser replay reconciles one
USD-cent ledger for both seeded and visitor plans. It starts on 13 November 2025 with
12 of 30 shares filled for `SIM-EQ-001`. The next two replay sessions trigger and
fill the remaining 18 shares. Confirming new plans reserves the total unfilled
maximum spend. Open trim plans reserve shares and projected sale proceeds do not
increase purchasing power. A later qualifying close fills at that close with zero
simulated fees or slippage. The held fund is purchased for $1,500 in the starting
snapshot and stays fixed in frontier scenarios. This fixture revision starts a
fresh browser-tab replay. Holdings and both matched benchmarks use the replay date’s synthetic USD/EUR rate when displayed in EUR. The frontier uses 126 or 252 common EUR returns and fixes cash at its current replay weight.

The editable per-issuer draft and portfolio replay persist in tab session storage.
Reset restores the fixture and removes visitor plans and edits. The Research link
uses `/Results?project=SIM-PROJECT-EQUITY-01&factor=<factor>&record=<factor>&instrument=<id>&evidence=<id>`.
A Research link may target `/plan?project=SIM-PROJECT-EQUITY-01&instrument=<id>&factor=<factor>&evidence=<id>`;
the bare `/plan` route defaults to the guided issuer and baseline momentum result.
If factor and evidence are both present they must match.

Run the ledger and validation checks with `npm test`. The tests compare each
native default replay session against the Python ledger, then check custom triggers,
fills, cash movements, reset and invalid inputs.
