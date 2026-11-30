# Synthetic data and cross-dashboard evidence

Simulated data · Educational demonstration

Both applications consume the canonical seeded synthetic market. Use dataset `sim-equity-v1`, project `SIM-PROJECT-EQUITY-01`, account `SIM-ACCOUNT-01`, and existing instrument identifiers from the shared fixture. Preserve the existing `showcase/CONTRACT.md` assumptions and publication lag.

The first integrated pathway is the saved 12–1 momentum baseline for issuer `SIM-EQ-001`. The plan contains `SIM-EVIDENCE-momentum_12_1-V1` and may be opened only through the synthetic application. Research opens the baseline in **Results & Validation → Logic & results**. Operations opens the matching plan in **Plans**. Each page displays the evidence and instrument identity. Operations may also link any other published baseline for a fictional issuer using the same fields. The Research workspace exposes the guided Operations plan from the saved momentum baseline. The linked evidence is the immutable baseline. A changed cost or lookback produces a distinct evaluation and cannot be substituted for that baseline.

Use the same query fields in both directions:

| Field | Guided value |
| --- | --- |
| `project` | `SIM-PROJECT-EQUITY-01` |
| `factor` | `momentum_12_1` |
| `instrument` | `SIM-EQ-001` |
| `evidence` | `SIM-EVIDENCE-momentum_12_1-V1` |

Research route `/Results`. Operations route `/plan/` for a static export, or `/plan` in its local dev server. Encode the whole route relative to the configured application base, which may include a path such as a GitHub Pages repository name. Do not use the shared query to locate a file or select an account, provider, or arbitrary destination. Treat absent context as normal navigation. For invalid, duplicated, or conflicting evidence, show a scoped invalid-link message and leave existing visitor state intact. The `record` key is retained for native Research navigation and may only resolve an approved local factor ID.

Set `ALPHA_FACTORY_OPERATIONS_URL` for Research and `ALPHA_FACTORY_RESEARCH_URL` for the static Operations build script. The legacy environment names still work for deployments that already use them. These are explicit base URLs for the two synthetic apps and contain no credentials. When unset, omit cross-app links. User drafts and replay cursors belong to the browser session. Baseline evidence is immutable and reproducible.
