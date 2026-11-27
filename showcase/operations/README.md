# Operations replay

Simulated data · Educational demonstration

The release shell mounts `showcase.operations.render()` at `/operations`. It reads
`showcase.synthetic.generate()` and uses project evidence IDs from the shared contract.
For the guided draft, link to
`/operations?evidence=SIM-EVIDENCE-momentum_12_1-V1&instrument=SIM-EQ-001`.
`factor=momentum_12_1` is optional when an exact evidence ID is supplied. If both
are present, they must agree. Backlinks open
`/research?factor=momentum_12_1&instrument=SIM-EQ-001&evidence=SIM-EVIDENCE-momentum_12_1-V1`;
the Research route should display the canonical baseline evaluation for that factor.

The account starts with USD 100,000 on 1 July 2025. A fictional ledger records
four purchases and one trim. Cash reflects signed quantity, price and fees.
Daily NAV adds mark-to-market holdings to cash. Total P&L equals realized plus
unrealized P&L, with exact average-cost allocations and closing marks in USD
cents. The benchmark is a daily equal-weight index of all 48 synthetic closes.
Benchmark and portfolio chart series start at 100 on the first displayed NAV.

The custom plan contract is additional whole shares split between two descending
USD/share limits. A qualifying close triggers a level. On a later qualifying
session, the full level can fill at the closing mark if cash covers it. The
replay uses deterministic review order, zero fill fees and no slippage. The
curated starting window was chosen after observing this fictional price series
so reviewers can see a transition, and is not a strategy test.

The tour opens on 13 November 2025, showing one simulated-filled level
(12 of 30 shares). One advance triggers the second level on 14 November. A
second advance fills the remaining 18 shares on 17 November. Reset restores the
opening snapshot. The same session can draft, review, add or discard a plan and
maintain a watchlist. Each visitor session owns all of its mutable replay state.

The DCF uses the last four quarters published by the replay date. Starting
unlevered cash flow is trailing sales times an editable margin. Editable growth,
discount and terminal assumptions produce five year-end cash flows and a terminal
value. Net debt is a scenario assumption of zero and shares outstanding come from
the latest published quarter. The result is USD per share and never affects fills.

Run the accounting and replay regression checks from the integrated checkout
with `python -m unittest showcase.operations.test_model`.
