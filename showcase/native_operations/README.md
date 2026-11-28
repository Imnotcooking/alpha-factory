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
cd showcase/native_operations
npm ci
NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL=http://127.0.0.1:18801 npm run dev -- --hostname 127.0.0.1 --port 18802
```

The Research preview covers the seven main workflow destinations, the synthetic factor library, session evaluations and source, comparison, and study-note exports. The native chart, holdings and staged replay are wired in the Operations preview. The full private project workspace, paper reader and forward-study management, and the remaining Operations workflows including custom plan editing and the full equity-research and risk workspaces, require further adapter work before replacing the public showcase.

The Operations preview has no API proxy or live service configuration. The two optional URLs are for links between the synthetic previews.
