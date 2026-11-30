"""
Visual theme for Screw Vision.

Direction: an inspection station rather than a generic SaaS dashboard.
Surfaces are flat and separated by hairline rules. Colour is reserved for
status (pass, defect, attention) and one teal action colour. Each result gets
one solid verdict band. Labels are sentence case, and there are no shadows.

Usage in every page, after st.set_page_config():

    from theme import apply_theme, page_header, verdict_banner, stat_strip
    apply_theme()
    page_header("Overview", "Live statistics from your inspection database.")

Nothing here touches session state, widget keys, or inference logic.
"""

from __future__ import annotations

import re
from html import escape

import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
PALETTE = {
    "ink": "#17202A",            # main text
    "muted": "#5B6673",          # secondary text
    "bench": "#F2F4F6",          # page background
    "panel": "#FFFFFF",          # content panels
    "rule": "#D9DEE4",           # hairline borders and dividers
    "steel": "#1C2630",          # sidebar
    "steel-text": "#C5CED8",     # sidebar text
    "steel-muted": "#8593A3",    # sidebar secondary text
    "action": "#0E6E7A",         # buttons, focus, active navigation
    "action-hover": "#0A5661",
    "success": "#2F7A4D",        # pass
    "success-tint": "#E6F2EA",
    "danger": "#B9372A",         # defect
    "danger-tint": "#FBE9E6",
    "warning": "#9A5B0B",        # needs attention
    "warning-tint": "#FBF1DE",
    "info": "#2F5F8A",
    "info-tint": "#E7EFF7",
}

# tone name -> (foreground, background tint)
TONES = {
    "neutral": (PALETTE["muted"], "#EDF0F3"),
    "primary": (PALETTE["action"], "#E0F0F2"),
    "success": (PALETTE["success"], PALETTE["success-tint"]),
    "danger": (PALETTE["danger"], PALETTE["danger-tint"]),
    "warning": (PALETTE["warning"], PALETTE["warning-tint"]),
    "info": (PALETTE["info"], PALETTE["info-tint"]),
}

# Exposed as CSS variables, for example var(--sv-action)
_ROOT_VARS = ":root{" + "".join(
    f"--sv-{name}:{value};" for name, value in PALETTE.items()
) + "}"

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

.stApp {
    font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
    background: var(--sv-bench);
    color: var(--sv-ink);
}
.block-container { padding-top: 2.25rem; padding-bottom: 4rem; max-width: 1180px; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, h4 { color: var(--sv-ink); letter-spacing: -0.01em; }
:focus-visible { outline: 2px solid var(--sv-action); outline-offset: 2px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: var(--sv-steel); }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label { color: var(--sv-steel-text); }

[data-testid="stSidebar"] .stButton button {
    justify-content: flex-start;
    text-align: left;
    background: transparent;
    border: none;
    box-shadow: none;
    color: var(--sv-steel-text);
    font-weight: 500;
    padding: 0.45rem 0.75rem;
}
[data-testid="stSidebar"] .stButton button p,
[data-testid="stSidebar"] .stButton button span { color: inherit; }
[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255, 255, 255, 0.06);
    border: none;
    color: #FFFFFF;
}
[data-testid="stSidebar"] .stButton button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
    font-weight: 600;
    box-shadow: inset 3px 0 0 var(--sv-action);
}
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
    background: rgba(255, 255, 255, 0.12);
    border: none;
}

.sv-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 4px 4px 18px 4px; margin-bottom: 10px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.sv-brand-mark {
    width: 30px; height: 30px; border-radius: 6px;
    background: var(--sv-action); color: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.8rem; letter-spacing: 0.02em; flex-shrink: 0;
}
.sv-brand-name { font-size: 1rem; font-weight: 700; color: #FFFFFF; }
.sv-brand-tag { font-size: 0.78rem; color: var(--sv-steel-muted); margin-top: 1px; }

.sv-side-label {
    font-size: 0.8rem; font-weight: 600; color: var(--sv-steel-muted);
    margin: 18px 8px 6px 8px;
}
.sv-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #5FBF86; flex-shrink: 0; display: inline-block;
}
.sv-model-name {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.95rem; font-weight: 600; color: #FFFFFF;
}
.sv-model-arch {
    font-size: 0.85rem; color: var(--sv-steel-text); margin-top: 3px; padding-left: 15px;
}
.sv-model-role {
    font-size: 0.8rem; color: var(--sv-steel-muted); margin-top: 1px; padding-left: 15px;
}

/* Model cards: a bordered container holding the card text and one invisible
   button that covers the whole card, so the full card is clickable. The
   button keeps its label for screen readers and shows a focus ring. */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]:has(.sv-model-card) {
    position: relative;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]:has(.sv-model-card):hover {
    background: rgba(255, 255, 255, 0.07);
}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]:has(.sv-model-card.is-active) {
    background: rgba(255, 255, 255, 0.08);
    border-color: var(--sv-action);
    box-shadow: inset 3px 0 0 var(--sv-action);
}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]:has(.sv-model-card) button {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    min-height: 0;
    padding: 0;
    opacity: 0;
    border: none;
    background: transparent;
    cursor: pointer;
    z-index: 2;
}
.sv-side-foot {
    margin-top: 26px; padding: 0 8px;
    font-size: 0.78rem; color: var(--sv-steel-muted); line-height: 1.5;
}

/* ---------- Page header and sections ---------- */
.sv-header { margin-bottom: 1.75rem; }
.sv-title {
    font-size: 1.9rem; font-weight: 700; color: var(--sv-ink);
    letter-spacing: -0.02em; line-height: 1.15;
}
.sv-subtitle { font-size: 1rem; color: var(--sv-muted); margin-top: 0.35rem; }
.sv-section {
    font-size: 1.05rem; font-weight: 600; color: var(--sv-ink);
    margin: 0 0 0.6rem 0;
}

/* ---------- Stat strip: KPIs as one row split by hairlines ---------- */
.sv-strip {
    display: flex; flex-wrap: wrap;
    background: var(--sv-panel);
    border: 1px solid var(--sv-rule);
    border-radius: 8px;
}
.sv-strip-item {
    flex: 1 1 160px;
    padding: 16px 20px;
    border-left: 1px solid var(--sv-rule);
}
.sv-strip-item:first-child { border-left: none; }
.sv-strip-label { font-size: 0.88rem; color: var(--sv-muted); font-weight: 500; }
.sv-strip-value {
    font-size: 1.85rem; font-weight: 600; line-height: 1.2; margin-top: 2px;
    font-variant-numeric: tabular-nums;
}
.sv-strip-hint { font-size: 0.82rem; color: var(--sv-muted); margin-top: 2px; }

/* ---------- Verdict band: the one bold element on a result page ---------- */
.sv-verdict {
    display: flex; align-items: center; gap: 18px;
    padding: 20px 24px; border-radius: 10px; color: #FFFFFF;
}
.sv-verdict-mark {
    width: 44px; height: 44px; border-radius: 50%;
    background: rgba(255, 255, 255, 0.18);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.25rem; font-weight: 700; flex-shrink: 0;
}
.sv-verdict-word { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.1; }
.sv-verdict-detail { font-size: 0.95rem; opacity: 0.92; margin-top: 4px; }

/* ---------- Notices and badges ---------- */
.sv-notice {
    border-left: 4px solid; border-radius: 6px; padding: 12px 16px;
}
.sv-notice-title { font-weight: 600; }
.sv-notice-detail { font-size: 0.92rem; margin-top: 2px; }

.sv-badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 0.8rem; font-weight: 600;
}

/* ---------- Native widgets ---------- */
.stButton button, .stDownloadButton button {
    border-radius: 6px; font-weight: 600;
    border: 1px solid var(--sv-rule);
    background: var(--sv-panel); color: var(--sv-ink);
    padding: 0.45rem 1rem; box-shadow: none;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: var(--sv-action); color: var(--sv-action);
}
.stButton button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: var(--sv-action); border-color: var(--sv-action); color: #FFFFFF;
}
.stButton button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background: var(--sv-action-hover); border-color: var(--sv-action-hover); color: #FFFFFF;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--sv-panel);
    border-radius: 8px;
}

[data-testid="stMetric"] {
    background: var(--sv-panel);
    border: 1px solid var(--sv-rule);
    border-radius: 8px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: var(--sv-muted); font-weight: 500; }
[data-testid="stMetricValue"] { color: var(--sv-ink); font-weight: 600; font-variant-numeric: tabular-nums; }

[data-testid="stFileUploader"] section {
    background: var(--sv-panel);
    border: 1px dashed #B8C2CC;
    border-radius: 8px;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--sv-action); }

[data-testid="stDataFrame"] {
    border: 1px solid var(--sv-rule);
    border-radius: 8px;
    overflow: hidden;
}

[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"]:focus-within {
    border-color: var(--sv-action);
    box-shadow: 0 0 0 1px var(--sv-action);
}

@media (max-width: 768px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .sv-title { font-size: 1.5rem; }
    .sv-verdict-word { font-size: 1.3rem; }
}
"""


def apply_theme() -> None:
    """Inject the global stylesheet. Call once per page, after set_page_config."""
    st.markdown(f"<style>{_ROOT_VARS}{_CSS}</style>", unsafe_allow_html=True)


def sidebar_brand(name: str = "Screw Vision", tagline: str = "Industrial AI inspection") -> None:
    """Wordmark at the top of the sidebar."""
    words = re.findall(r"[A-Za-z]+", name)
    initials = "".join(word[0] for word in words[:2]).upper() or "SV"
    with st.sidebar:
        st.markdown(
            f'<div class="sv-brand"><div class="sv-brand-mark">{escape(initials)}</div>'
            f'<div><div class="sv-brand-name">{escape(name)}</div>'
            f'<div class="sv-brand-tag">{escape(tagline)}</div></div></div>',
            unsafe_allow_html=True,
        )


def page_header(title: str, subtitle: str | None = None) -> None:
    """Page title and one line of context. No decorative labels above it."""
    subtitle_html = f'<div class="sv-subtitle">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sv-header"><div class="sv-title">{escape(title)}</div>{subtitle_html}</div>',
        unsafe_allow_html=True,
    )


def section_title(text: str, caption: str | None = None) -> None:
    """Sub-heading for a group of widgets."""
    st.markdown(f'<div class="sv-section">{escape(text)}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def badge(text: str, tone: str = "neutral") -> str:
    """Inline HTML pill. Use inside st.markdown(..., unsafe_allow_html=True)."""
    fg, bg = TONES.get(tone, TONES["neutral"])
    return f'<span class="sv-badge" style="color:{fg};background:{bg};">{escape(text)}</span>'


def stat_strip(stats: list[dict]) -> None:
    """
    One row of key figures split by hairlines.

    Each item is a dict with keys: label, value, and optionally hint and tone
    (neutral, primary, success, danger, warning, info).
    """
    cells = []
    for stat in stats:
        tone = stat.get("tone", "neutral")
        value_color = PALETTE["ink"] if tone == "neutral" else TONES[tone][0]
        hint = stat.get("hint")
        hint_html = f'<div class="sv-strip-hint">{escape(str(hint))}</div>' if hint else ""
        cells.append(
            '<div class="sv-strip-item">'
            f'<div class="sv-strip-label">{escape(str(stat["label"]))}</div>'
            f'<div class="sv-strip-value" style="color:{value_color};">{escape(str(stat["value"]))}</div>'
            f"{hint_html}</div>"
        )
    st.markdown(f'<div class="sv-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def verdict_banner(is_defect: bool, title: str, detail: str | None = None) -> None:
    """Solid pass or defect band. Use once per result."""
    color = PALETTE["danger"] if is_defect else PALETTE["success"]
    mark = "✖" if is_defect else "✔"
    detail_html = f'<div class="sv-verdict-detail">{escape(detail)}</div>' if detail else ""
    st.markdown(
        f'<div class="sv-verdict" style="background:{color};">'
        f'<div class="sv-verdict-mark">{mark}</div>'
        f'<div><div class="sv-verdict-word">{escape(title)}</div>{detail_html}</div></div>',
        unsafe_allow_html=True,
    )


def notice(title: str, detail: str | None = None, tone: str = "info") -> None:
    """Tinted message for agreement, disagreement, or other non-verdict status."""
    fg, bg = TONES.get(tone, TONES["info"])
    detail_html = f'<div class="sv-notice-detail">{escape(detail)}</div>' if detail else ""
    st.markdown(
        f'<div class="sv-notice" style="color:{fg};background:{bg};border-left-color:{fg};">'
        f'<div class="sv-notice-title">{escape(title)}</div>{detail_html}</div>',
        unsafe_allow_html=True,
    )