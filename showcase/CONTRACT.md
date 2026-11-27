# Synthetic equity showcase contract

Simulated data · Educational demonstration

- Dataset version `sim-equity-v1`, seed `20261127`, project `SIM-PROJECT-EQUITY-01`, account `SIM-ACCOUNT-01`.
- 48 fictional instruments `SIM-EQ-001` to `SIM-EQ-048`, stable across Research and Operations. USD. Weekday calendar from 2021-01-04 through 2025-12-31, including weekday exchange holidays for simplicity. Unadjusted synthetic close with no dividends or corporate actions.
- `showcase.synthetic.generate()` returns three pandas DataFrames as `instruments, prices, fundamentals`. Dates are timezone-naive normalized Timestamps; persisted dates are ISO 8601.
- Instruments key `instrument_id`; columns `instrument_id, issuer_name, sector, currency`.
- Prices key `date, instrument_id`; columns `date, instrument_id, close, volume`. Volume is whole shares; close is USD/share.
- Fundamentals key `period_end, instrument_id`; columns `period_end, published_at, instrument_id, sales, net_income, book_equity, total_assets, shares_outstanding`. Flows are quarterly USD; balance sheet items are quarter-end USD, shares are whole shares. Publications lag period end by 45–65 calendar days, rolled forward to a weekday. Join backward on `published_at <= signal_date` per issuer. Trailing earnings and sales require four available quarters. Year-over-year growth compares trailing sales with the preceding four available quarters.
- Factor IDs `momentum_12_1, reversal_5d, sma_trend, ker, low_volatility, liquidity, earnings_yield, book_to_price, profitability, sales_growth`. Evidence ID `SIM-EVIDENCE-<factor_id>-V1`, scoped to the dataset and project above. Default guided handoff `SIM-EVIDENCE-momentum_12_1-V1` and fictional issuer `SIM-EQ-001`.
- Release owns `showcase/synthetic.py`, this contract, fixtures, root dependency and deployment files, and integration. A02 owns calculations and Research UI in `showcase/research/`. A03 owns the ledger, plans and Operations UI in `showcase/operations/`. A04 owns shared style and landing/navigation components in `showcase/design/` and QA evidence. Each dashboard exposes `render()` from its package; release calls it from an isolated showcase entry point.
- Public pages and exports carry the simulation disclosure. Persistent artifacts are read-only. Visitor edits use session state. No live imports, server-side mutations, provider calls, broker capabilities or credentials.

The generated CSVs prepend a `disclosure` field. The 2025 Q4 statement rows are published after the final price date and must remain unavailable to any signal in the evaluated history. The seeded weekday calendar is a modelling assumption and includes no exchange-specific closures.
