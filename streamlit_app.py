"""Minimal Streamlit UI for Groq-backed LiteraryLens annotations."""

from __future__ import annotations

import copy
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from ai.groq_client import AnnotationError, annotate_with_groq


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
