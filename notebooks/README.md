# Research Notebooks

`notebooks/` contains reproducible research narratives, experiment records,
figures, and manuscript evidence. A notebook is evidence and exploration, not
the canonical implementation of a reusable engine.

## Start Here

Start with the [synthetic factor evidence walkthrough](showcase/synthetic_factor_evidence.ipynb)
to reproduce the public workspace's prespecified Research momentum baseline, inspect held-out evaluation
windows, and follow the official baseline into simulated Operations. The notebook
runs against the public seeded generator with Python 3.12. It needs no credentials
or external data and ships with cleared outputs. Its run ID reflects the pinned
evaluator dependencies and source. Compare identities before comparing metrics.

From the repository root, use a fresh virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r showcase/requirements.txt nbconvert==7.17.2 ipykernel==7.4.0
jupyter nbconvert --to notebook --execute notebooks/showcase/synthetic_factor_evidence.ipynb --stdout > /tmp/alpha-factory-synthetic-factor.ipynb
```

## Curriculum

The phase folders cover mathematical foundations, data, pricing, alpha research,
portfolio construction, validation, and execution. The [Phase 7 map](Phase_7_Research_Projects/README.md)
indexes integrated projects. Check each example's dependencies, data source and
reproduction instructions before running it. Saved outputs may reflect an earlier
environment and should be treated as historical. The synthetic walkthrough above
is the supported starting point for reproducing a hosted result.

Each committed project should provide its own README with the hypothesis,
dataset contract, protocol, and reproduction command.

Install notebook support separately from the dashboard runtime:

```bash
python -m pip install -e ".[research,notebooks,dev]"
```

## Rules

- Record the dataset identity, universe, date range, parameters, random seed,
  and code revision required to reproduce a result.
- Read local datasets through canonical runtime paths; do not copy vendor data
  into a notebook directory.
- Move reusable calculations into `src/oqp/` and cover them with tests.
- Write generated tables, models, and large figures to `runtime/artifacts/` or
  another ignored project output path.
- Keep private research projects private until their data, factors, and outputs
  have passed the public boundary review.
- A notebook should call a frozen experiment or package API once a protocol is
  promoted; it should not become an alternative production pipeline.

## Promotion Path

1. Explore and record the hypothesis.
2. Freeze dataset and evaluation assumptions.
3. Extract reusable logic into the owning package.
4. Add synthetic or sanitized tests.
5. Run the script or package-owned protocol.
6. Retain the notebook as explanatory evidence.

Research ownership and publication rules are in the
[Research Department guide](../departments/research/README.md).
