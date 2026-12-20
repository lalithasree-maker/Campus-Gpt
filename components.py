"""Reusable HTML/CSS building blocks for the CampusGPT interface."""
from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).with_name("styles.css")

# Feather-style 24x24 stroke icons (single consistent icon set)
_ICONS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="14" y2="17"/>',
    "pages": '<rect x="4" y="3" width="13" height="17" rx="2"/><path d="M8 7h5M8 11h5M8 15h3"/><path d="M20 7v13a1 1 0 0 1-1 1H8"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "type": '<polyline points="4 7 4 4 20 4 20 7"/><line x1="9" y1="20" x2="15" y2="20"/><line x1="12" y1="4" x2="12" y2="20"/>',
}

LOGO_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M22 10 12 5 2 10l10 5 10-5z"/>'
    '<path d="M6 12v5c0 1.5 2.7 3 6 3s6-1.5 6-3v-5"/><path d="M22 10v6"/></svg>'
)


def icon(name: str, size: int = 20) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>'
    )


def compact(markup: str) -> str:
    """Strip indentation/blank lines: Markdown treats 4-space-indented HTML as a code block."""
    return "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())


def render(markup: str) -> None:
    st.markdown(compact(markup), unsafe_allow_html=True)


def load_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def brand_html() -> str:
    return f"""
    <div class="brand"><div class="brand-mark">{LOGO_SVG}</div>
    <div><div class="brand-name">Campus<span>GPT</span></div><div class="brand-tag">AI STUDY ASSISTANT</div></div></div>
    """


def page_header(title: str, subtitle: str) -> None:
    render(f'<div class="page-head"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>')


def section_title(text: str) -> None:
    render(f'<div class="section-title">{escape(text)}</div>')


def stat_cards(cards: list[tuple[str, str, str, str, str]]) -> None:
    """cards: (icon, label, value, sub, colour)"""
    items = "".join(
        f'<div class="stat-card"><div class="stat-icon {colour}">{icon(ic)}</div>'
        f'<div class="stat-value">{escape(str(value))}</div><div class="stat-label">{escape(label)}</div>'
        f'<div class="stat-sub">{escape(sub)}</div></div>'
        for ic, label, value, sub, colour in cards
    )
    render(f'<div class="stat-grid">{items}</div>')


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{escape(text)}</span>'


def empty_state(title: str, body: str) -> None:
    render(f'<div class="empty"><b>{escape(title)}</b>{escape(body)}</div>')


def score_level(score: float) -> tuple[str, str, str]:
    """(label, colour, chip kind) for a cosine similarity score."""
    if score >= 0.70:
        return "Strong", "#34D399", "green"
    if score >= 0.50:
        return "Good", "#60A5FA", "blue"
    return "Weak", "#FBBF24", "amber"


def score_bar(score: float) -> str:
    label, colour, _ = score_level(score)
    width = max(2, min(100, round(max(score, 0) * 100)))
    return (
        f'<div class="score"><div class="bar"><div class="fill" style="width:{width}%;background:{colour}"></div></div>'
        f'<span class="val" style="color:{colour}">{score:.3f}</span><span class="chip {score_level(score)[2]}">{label}</span></div>'
    )


def context_block(chunk: dict, rank: int) -> str:
    return (
        f'<div class="ctx"><div class="ctx-head"><span class="src">#{rank} · {escape(chunk["source"])} · page {chunk["page"]}</span>'
        f'{score_bar(chunk["score"])}</div><div class="ctx-text">{escape(chunk["text"])}</div></div>'
    )


def doc_row(info: dict) -> str:
    return (
        f'<div class="doc-row"><div class="doc-ico">{icon("file")}</div><div class="doc-main">'
        f'<div class="doc-name">{escape(info["name"])}</div>'
        f'<div class="doc-meta">{info["pages"]} pages · {info["chunks"]} chunks · {info["size_bytes"] / 1024:,.0f} KB · '
        f'{fmt_time(info["uploaded_at"])}</div></div>{chip("Indexed", "green")}</div>'
    )


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return str(iso)
