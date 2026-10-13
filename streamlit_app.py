"""Minimal Streamlit UI for Groq-backed LiteraryLens annotations."""

from __future__ import annotations

import copy
import html
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from ai.groq_client import AnnotationError, annotate_with_groq

THEME_PALETTE = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecdd3", "#ddd6fe", "#fed7aa", "#a5f3fc", "#fbcfe8"]
CATEGORY_COLORS = {"metaphor": "#e9d5ff", "emotion": "#fecaca"}


def highlight_html(text: str, annotations: list[dict]) -> tuple[str, list[tuple[str, str, str]]]:
    """Render escaped text with highlights; theme labels get distinct colors."""
    active = [
        (i, item) for i, item in enumerate(annotations)
        if item.get("status") != "rejected"
        and isinstance(item.get("start"), int)
        and isinstance(item.get("end"), int)
        and 0 <= item["start"] < item["end"] <= len(text)
    ]
    theme_labels = sorted({item["label"] for _, item in active if item["category"] == "theme"})
    theme_colors = {label: THEME_PALETTE[i % len(THEME_PALETTE)] for i, label in enumerate(theme_labels)}
    legend = [("theme", label, theme_colors[label]) for label in theme_labels]
    legend.extend(
        (category, label, CATEGORY_COLORS[category])
        for category in ("metaphor", "emotion")
        for label in sorted({item["label"] for _, item in active if item["category"] == category})
    )

    events: dict[int, list[tuple[str, int]]] = {}
    for i, item in active:
        events.setdefault(item["start"], []).append(("add", i))
        events.setdefault(item["end"], []).append(("remove", i))
    boundaries = sorted({0, len(text), *events.keys()})
    active_ids: set[int] = set()
    pieces: list[str] = []
    for position, next_position in zip(boundaries, boundaries[1:]):
        for action, i in events.get(position, []):
            if action == "remove":
                active_ids.discard(i)
        for action, i in events.get(position, []):
            if action == "add":
                active_ids.add(i)
        # Keep the whole poem, but avoid large visual gaps caused by repeated
        # empty lines in pasted text. A single blank line still separates stanzas.
        raw_segment = re.sub(r"\n[ \t]*(?:\n[ \t]*){2,}", "\n\n", text[position:next_position])
        segment = html.escape(raw_segment)
        if not segment:
            continue
        if active_ids:
            matches = [item for i, item in active if i in active_ids]
            # Prefer a theme's color when multiple annotations overlap.
            chosen = sorted(matches, key=lambda item: (item["category"] != "theme", item["category"], item["label"]))[0]
            color = theme_colors[chosen["label"]] if chosen["category"] == "theme" else CATEGORY_COLORS[chosen["category"]]
            labels = ", ".join(f"{item['category']}: {item['label']}" for item in matches)
            pieces.append(f'<mark title="{html.escape(labels, quote=True)}" style="background:{color};border-radius:3px;padding:1px 0">{segment}</mark>')
        else:
            pieces.append(segment)
    return "".join(pieces), legend


st.set_page_config(page_title="LiteraryLens", page_icon="📖", layout="wide")
st.title("📖 LiteraryLens")
st.caption("IA sugere interpretări. Tu decizi ce păstrezi.")


def initialize_state() -> None:
    defaults = {"annotations": [], "source_text": "", "model": "", "undo_stack": []}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_undo_point() -> None:
    st.session_state.undo_stack.append(copy.deepcopy(st.session_state.annotations))


initialize_state()

with st.form("analyze_form"):
    text = st.text_area(
        "Fragment literar",
        value=st.session_state.source_text,
        height=180,
        max_chars=12_000,
        placeholder="Lipește un fragment în limba română…",
    )
    submitted = st.form_submit_button("Generează sugestii", type="primary")

if submitted:
    try:
        result = annotate_with_groq(text)
        st.session_state.source_text = result["text"]
        st.session_state.annotations = result["annotations"]
        st.session_state.model = result["model"]
        st.session_state.undo_stack = []
        st.rerun()
    except AnnotationError as exc:
        st.error(str(exc))

if st.session_state.annotations:
    st.divider()
    st.subheader("Fragmentul complet")
    st.caption("Textul este păstrat integral; evidențierea marchează doar pasajele asociate sugestiilor.")
    rendered_text, legend = highlight_html(st.session_state.source_text, st.session_state.annotations)
    if legend:
        legend_html = " &nbsp; ".join(
            f'<span style="display:inline-block;width:12px;height:12px;background:{color};border:1px solid #94a3b8;border-radius:3px;vertical-align:middle"></span> '
            f'<span><strong>{html.escape(category.capitalize())}:</strong> {html.escape(label)}</span>'
            for category, label, color in legend
        )
        st.markdown(legend_html, unsafe_allow_html=True)
    st.markdown(
        f'<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.9;font-size:1.08rem;font-family:Georgia,serif;color:#f1f5f9;padding:28px;background:linear-gradient(145deg,#1e293b,#111827);border:1px solid #475569;border-radius:14px;box-shadow:0 12px 28px rgba(0,0,0,.20)">{rendered_text}</div>',
        unsafe_allow_html=True,
    )

    heading_col, undo_col = st.columns([5, 1])
    heading_col.subheader("Sugestii IA")
    heading_col.caption(f"Model: {st.session_state.model} · Încrederea este o estimare, nu o garanție.")
    if undo_col.button("↶ Undo", disabled=not st.session_state.undo_stack, use_container_width=True):
        st.session_state.annotations = st.session_state.undo_stack.pop()
        st.rerun()

    for index, item in enumerate(st.session_state.annotations):
        with st.container(border=True):
            title_col, status_col = st.columns([4, 1])
            title_col.markdown(f"**{item['category'].capitalize()} · {item['label']}**")
            status = {"pending": "În așteptare", "accepted": "Acceptată", "rejected": "Respinsă", "edited": "Editată"}.get(item["status"], item["status"])
            status_col.caption(status)
            st.markdown(f"> {item['evidence']}")
            st.write(item["explanation"])
            st.caption(f"Încredere estimată: {item['confidence']:.0%}")

            edit_col, accept_col, reject_col = st.columns([3, 1, 1])
            edited_label = edit_col.text_input(
                "Etichetă",
                value=item["label"],
                key=f"edit_label_{index}",
                label_visibility="collapsed",
            )
            if accept_col.button("Acceptă", key=f"accept_{index}", use_container_width=True):
                save_undo_point()
                st.session_state.annotations[index]["status"] = "accepted"
                st.rerun()
            if reject_col.button("Respinge", key=f"reject_{index}", use_container_width=True):
                save_undo_point()
                st.session_state.annotations[index]["status"] = "rejected"
                st.rerun()
            if edit_col.button("Salvează eticheta", key=f"save_{index}"):
                if edited_label.strip():
                    save_undo_point()
                    st.session_state.annotations[index]["label"] = edited_label.strip()
                    st.session_state.annotations[index]["status"] = "edited"
                    st.rerun()
                else:
                    st.warning("Eticheta nu poate fi goală.")
elif st.session_state.source_text:
    st.info("Nu au fost găsite sugestii cu dovezi suficient de clare.")

st.caption("Fragmentul este trimis către Groq pentru analiză. Evită datele personale și textele pe care nu ai dreptul să le folosești.")
