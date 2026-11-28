"""Shared tokens, compact page chrome and Altair defaults."""

from html import escape

import altair as alt
import streamlit as st

BACKGROUND = "#f7f9f8"
SURFACE = "#edf4f1"
WHITE = "#ffffff"
INK = "#192d28"
MUTED = "#405b53"
ACCENT = "#125c4b"
RULE = "#c2d4cd"
FOCUS = "#864521"
CHART_COLORS = (ACCENT, "#34578c", "#a14c2d", "#704985", "#6e591c", "#425966")
DISCLOSURE = "Simulated data · Educational demonstration"
# In-frame links must resolve under Streamlit's base path. Root-relative
# links load the Community Cloud wrapper again inside its application frame.
ROUTES = {"start": "./", "research": "./research", "operations": "./operations"}
SOURCE = "https://github.com/Imnotcooking/alpha-factory"

CSS = """
<style>
:root {
  --af-bg: @BACKGROUND@;
  --af-surface: @SURFACE@;
  --af-white: @WHITE@;
  --af-ink: @INK@;
  --af-muted: @MUTED@;
  --af-accent: @ACCENT@;
  --af-rule: @RULE@;
  --af-focus: @FOCUS@;
}
[data-testid="stAppViewContainer"] { color: var(--af-ink); background: var(--af-bg); }
[data-testid="stHeader"] { background: var(--af-bg); }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"] {
  max-width: 78rem;
  padding: 3.4rem clamp(1rem, 3.2vw, 2.5rem) 2rem;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: .85rem; }
[data-testid="stMainBlockContainer"] :is(h1,h2,h3) {
  color: var(--af-ink);
  line-height: 1.12;
  letter-spacing: -.025em;
}
[data-testid="stMainBlockContainer"] h1 { font-size: clamp(1.95rem, 4vw, 3rem); }
[data-testid="stMainBlockContainer"] h2 { font-size: clamp(1.45rem, 2.6vw, 1.85rem); }
[data-testid="stMainBlockContainer"] h3 { font-size: 1.18rem; }
[data-testid="stMainBlockContainer"] :is([data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, small) {
  color: var(--af-muted) !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stCaptionContainer"] { opacity: 1; }
[data-testid="stMainBlockContainer"] a { color: var(--af-accent); }
[data-testid="stMainBlockContainer"] :focus-visible {
  outline: 3px solid var(--af-focus);
  outline-offset: 2px;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 0; }
[data-testid="stVerticalBlockBorderWrapper"] > div[style*="border"],
[data-testid="stMainBlockContainer"] [class*="st-key-af-panel-"] {
  background: var(--af-surface);
  border-color: var(--af-rule);
  border-radius: .7rem;
}
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
[data-testid="stCode"] pre {
  max-height: 26rem;
  overflow: auto;
  line-height: 1.48;
}
.af-shell {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: .35rem 1rem;
  padding: .4rem 0 .65rem;
  border-bottom: 1px solid var(--af-rule);
}
.af-shell .af-brand { font-size: 1.08rem; font-weight: 750; color: var(--af-ink); }
.af-shell nav, .af-actions { display: flex; gap: .25rem; flex-wrap: wrap; }
.af-shell nav a, .af-actions a {
  display: inline-flex;
  align-items: center;
  min-height: 44px;
  padding: .3rem .65rem;
  border-radius: .38rem;
  font-weight: 600;
  text-decoration: underline;
  text-underline-offset: .18em;
}
.af-shell nav a[aria-current="page"] { background: var(--af-surface); text-decoration-thickness: .15em; }
.af-shell nav a:hover, .af-actions a:hover { background: var(--af-surface); }
.af-actions a.af-primary, .af-actions a.af-primary:hover { color: var(--af-white); background: var(--af-accent); }
.af-disclosure { margin: .4rem 0 0; color: var(--af-muted); font-size: .875rem; }
[data-testid="stMainBlockContainer"] .af-stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin: 0;
  padding: 0;
  gap: .5rem;
}
.af-stats div {
  padding: .65rem .75rem;
  border: 1px solid var(--af-rule);
  border-radius: .55rem;
  background: var(--af-surface);
}
.af-stats dt { color: var(--af-muted); font-size: .875rem; }
[data-testid="stMainBlockContainer"] .af-stats dd { margin: 0; color: var(--af-ink); font-size: clamp(1rem, 2.5vw, 1.35rem); font-weight: 700; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-top: 3rem; }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100%; width: 100%;
  }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stMetric"]) {
    flex-wrap: nowrap;
    gap: .5rem;
  }
  [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stMetric"]) > [data-testid="stColumn"] {
    flex: 1 1 0;
    width: 0;
  }
  [data-testid="stMetricValue"] { font-size: clamp(1rem, 4.6vw, 1.25rem); }
  .af-shell nav a, .af-actions a { padding-inline: .47rem; }
  .af-stats div { padding: .55rem; overflow-wrap: anywhere; }
}
</style>
"""
for token in ("BACKGROUND", "SURFACE", "WHITE", "INK", "MUTED", "ACCENT", "RULE", "FOCUS"):
    CSS = CSS.replace(f"@{token}@", globals()[token])


@alt.theme.register("alpha_factory", enable=False)
def _chart_theme():
    return alt.theme.ThemeConfig(
        config={
            "background": "transparent",
            "font": "system-ui",
            "axis": {
                "labelColor": MUTED, "titleColor": INK, "gridColor": RULE,
                "labelFontSize": 12, "titleFontSize": 12, "domainColor": MUTED,
                "labelBound": True, "labelOverlap": "greedy",
            },
            "legend": {"labelColor": MUTED, "titleColor": INK, "labelFontSize": 12},
            "title": {"color": INK},
            "range": {"category": list(CHART_COLORS)},
            "line": {"color": ACCENT, "strokeWidth": 2},
            "view": {"stroke": None},
        }
    )


def setup_theme():
    """Apply once in each showcase entrypoint before rendering the selected page."""
    alt.theme.enable("alpha_factory")
    st.html(CSS)


def panel(key):
    """Return a compact tinted container with a stable Streamlit key."""
    return st.container(key=f"af-panel-{key}", border=True)


def render_shell(active, routes=None):
    """Expose all showcase destinations with an accessible current-page marker."""
    routes = ROUTES if routes is None else routes
    links = []
    for page, label in (("start", "Start"), ("research", "Research"), ("operations", "Operations")):
        current = ' aria-current="page"' if page == active else ""
        links.append(f'<a href="{escape(routes[page], quote=True)}"{current}>{label}</a>')
    st.html(
        '<header class="af-shell"><span class="af-brand">Alpha Factory</span>'
        f'<nav aria-label="Showcase">{"".join(links)}</nav></header>'
        f'<p class="af-disclosure">{DISCLOSURE}</p>'
    )
