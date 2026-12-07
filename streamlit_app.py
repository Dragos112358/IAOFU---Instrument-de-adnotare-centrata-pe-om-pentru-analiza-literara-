"""Streamlit UI for local NLP and optional Groq-backed LiteraryLens annotations."""

from __future__ import annotations

import copy
import html
import random
import re
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from ai.groq_client import AnnotationError, annotate_with_groq
from storage import (
    add_favorite,
    adjust_annotations,
    authenticate,
    build_examples_block,
    create_account,
    delete_favorite,
    get_ab_stats,
    get_favorites,
    get_gold_overview,
    import_gold_xml,
    initialize_store,
    log_suggestions,
    record_feedback,
    save_rating,
    update_favorite,
)
from baseline import annotate as annotate_baseline
from fusion import merge

THEME_PALETTE = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecdd3", "#ddd6fe", "#fed7aa", "#a5f3fc", "#fbcfe8"]
CATEGORY_COLORS = {"metaphor": "#e9d5ff", "emotion": "#fecaca"}

XML_EXAMPLE = """<corpus>
  <document id="d1" source="manual">
    Time is a <metaphor label="time is a thief">thief that steals our youth</metaphor>,
    and the poem is full of <theme label="mortality">quiet dread</theme>.
  </document>
</corpus>"""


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
st.caption("Stem-based local NLP suggests themes, emotions, and metaphors. You decide what to keep; Groq is optional.")


def initialize_state() -> None:
    defaults = {
        "annotations": [], "candidate_passages": [], "source_text": "", "model": "", "undo_stack": [],
        "title": "", "author": "", "analysis_id": "", "reject_target": None,
        "saved_favorite_id": None, "user_id": None, "user_email": None,
        "work_title": "", "work_author": "", "literary_passage": "",
        "auth_email": "", "auth_password": "", "rated_analysis_id": None,
        "annotation_warnings": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_undo_point() -> None:
    st.session_state.undo_stack.append(copy.deepcopy(st.session_state.annotations))


@st.dialog("Reject suggestion")
def reject_dialog(index: int) -> None:
    item = st.session_state.annotations[index]
    st.write(f"Why are you rejecting **{item['label']}**? (Optional)")
    reason = st.text_area("Reason", key=f"reject_reason_{st.session_state.analysis_id}_{index}", placeholder="Add an optional reason…")
    confirm_col, cancel_col = st.columns(2)
    if confirm_col.button("Confirm rejection", type="primary", use_container_width=True):
        save_undo_point()
        st.session_state.annotations[index]["status"] = "rejected"
        record_feedback(st.session_state.analysis_id, index, "reject", item["label"], reason.strip())
        st.session_state.reject_target = None
        st.rerun()
    if cancel_col.button("Cancel", use_container_width=True):
        st.session_state.reject_target = None
        st.rerun()


initialize_state()
initialize_store()

if not st.session_state.user_id:
    st.title("Welcome to LiteraryLens")
    st.caption("Sign in to keep your own favorites, or create a new account.")
    auth_mode = st.radio("Account", ["Sign in", "Create account"], horizontal=True)
    with st.form("auth_form"):
        email = st.text_input("Email", key="auth_email", autocomplete="email")
        password = st.text_input("Password", type="password", key="auth_password", autocomplete="current-password" if auth_mode == "Sign in" else "new-password")
        if auth_mode == "Create account":
            st.caption("Use at least 10 characters. Passwords are stored as salted hashes.")
        auth_submitted = st.form_submit_button(auth_mode, type="primary")
    if auth_submitted:
        if auth_mode == "Create account":
            try:
                user = create_account(email, password)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.user_id = user["id"]
                st.session_state.user_email = user["email"]
                st.rerun()
        else:
            user = authenticate(email, password)
            if user is None:
                st.error("Incorrect email or password.")
            else:
                st.session_state.user_id = user["id"]
                st.session_state.user_email = user["email"]
                st.rerun()
    st.stop()

st.sidebar.caption(f"Signed in as {st.session_state.user_email}")
if st.sidebar.button("Sign out", use_container_width=True):
    for key, value in {
        "user_id": None, "user_email": None, "annotations": [], "source_text": "",
        "candidate_passages": [],
        "title": "", "author": "", "analysis_id": "", "undo_stack": [],
        "saved_favorite_id": None, "reject_target": None, "work_title": "",
        "work_author": "", "literary_passage": "", "auth_email": "", "auth_password": "",
        "rated_analysis_id": None,
        "annotation_warnings": [],
    }.items():
        st.session_state[key] = value
    st.rerun()

page = st.sidebar.radio("Page", ["Annotate", "Favorites", "Dataset", "Stats"])

if page == "Favorites":
    st.title("⭐ Favorites")
    st.caption("Saved passages and the themes and metaphors you accepted.")
    favorites = get_favorites(st.session_state.user_id)
    if not favorites:
        st.info("You have no saved favorites yet.")
    for favorite in favorites:
        with st.container(border=True):
            st.subheader(favorite["title"])
            st.caption(f"By {favorite['author']}")
            themes_col, metaphors_col = st.columns(2)
            themes_col.markdown("**Accepted themes**")
            themes_col.write(", ".join(favorite["themes"]) if favorite["themes"] else "None")
            metaphors_col.markdown("**Accepted metaphors**")
            metaphors_col.write(", ".join(favorite["metaphors"]) if favorite["metaphors"] else "None")
            if st.button("Remove from favorites", key=f"delete_favorite_{favorite['id']}"):
                delete_favorite(st.session_state.user_id, favorite["id"])
                if st.session_state.saved_favorite_id == favorite["id"]:
                    st.session_state.saved_favorite_id = None
                st.rerun()
    st.stop()

if page == "Dataset":
    st.title("🗂️ Annotated dataset")
    st.caption("Gold annotations used as examples for the AI. Upload an XML file with inline tags.")
    st.code(XML_EXAMPLE, language="xml")
    uploaded = st.file_uploader("XML file", type=["xml"])
    if uploaded and st.button("Import", type="primary"):
        try:
            n = import_gold_xml(uploaded.getvalue(), default_source=uploaded.name)
            st.success(f"Imported {n} annotations.")
        except ValueError as exc:
            st.error(str(exc))
    counts, recent = get_gold_overview()
    if counts:
        st.subheader("Overview")
        st.dataframe(counts, use_container_width=True, hide_index=True)
        st.subheader("Latest 50")
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("No gold annotations yet.")
    st.stop()

if page == "Stats":
    st.title("📊 Evaluation")
    st.caption("Groq analyses are randomly run with or without learned examples (A/B). Local-baseline reviews are not included in this comparison.")
    sugg, rates = get_ab_stats()
    if sugg:
        st.subheader("Reviewed suggestions")
        st.dataframe(sugg, use_container_width=True, hide_index=True)
    else:
        st.info("No reviewed suggestions yet.")
    if rates:
        st.subheader("Satisfaction ratings")
        st.dataframe(rates, use_container_width=True, hide_index=True)
    st.stop()

with st.form("analyze_form"):
    engine = st.selectbox(
        "Suggestion engine",
        ["Local stem-based NLP", "Groq LLM"],
        help="The local pipeline suggests themes and emotions from a stemmed lexicon and metaphors from curated concept pairs, WordNet, and grammar rules. It needs no API key.",
    )
    title_input = st.text_input("Work title", placeholder="Title", key="work_title")
    author_input = st.text_input("Author", placeholder="Author", key="work_author")
    text = st.text_area(
        "Literary passage",
        height=180,
        max_chars=12_000,
        placeholder="Paste an English literary passage…",
        key="literary_passage",
    )
    submitted = st.form_submit_button("Generate suggestions", type="primary")

if submitted:
    try:
        if not text.strip():
            raise AnnotationError("Enter a text passage.")
        if engine == "Local stem-based NLP":
            result = annotate_baseline(text)
            result["model"] = "spaCy en_core_web_sm + Porter stemmer + metaphor lexicon + optional WordNet"
            annotations = result["annotations"]
            used_examples = False
        else:
            examples = build_examples_block() if random.random() < 0.5 else ""  # 50/50 A/B
            result = annotate_with_groq(text, examples=examples)
            result["candidate_passages"] = []
            try:
                local_result = annotate_baseline(text)
                result["annotations"] = merge(result["annotations"], local_result["annotations"])
                result["warnings"] = local_result.get("warnings", [])
                result["candidate_passages"] = local_result.get("candidate_passages", [])
            except RuntimeError as baseline_error:
                result["warnings"] = [str(baseline_error)]
            annotations = adjust_annotations(result["annotations"]) if examples else result["annotations"]
            used_examples = bool(examples)
        analysis_id = str(uuid.uuid4())
        st.session_state.title = title_input.strip()
        st.session_state.author = author_input.strip()
        st.session_state.source_text = result["text"]
        st.session_state.candidate_passages = result.get("candidate_passages", [])
        st.session_state.annotations = annotations
        st.session_state.model = result["model"]
        st.session_state.annotation_warnings = result.get("warnings", [])
        st.session_state.undo_stack = []
        st.session_state.analysis_id = analysis_id
        st.session_state.saved_favorite_id = None
        st.session_state.reject_target = None
        log_suggestions(st.session_state.user_id, analysis_id, annotations, result["model"], used_examples)
        st.rerun()
    except (AnnotationError, RuntimeError) as exc:
        st.error(str(exc))

if st.session_state.annotations:
    st.divider()
    st.subheader("Full passage")
    st.caption("The full text is preserved; highlights mark only passages linked to suggestions.")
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

    if st.session_state.candidate_passages:
        st.subheader("Extracted passages")
        st.caption("The local pipeline selects lines or sentences by stem matches, then assigns supported themes and emotions from the lexicon.")
        for passage in st.session_state.candidate_passages:
            with st.container(border=True):
                st.markdown(f"> {html.escape(passage['text'])}")
                if passage["themes"]:
                    labels = "; ".join(
                        f"{item['label']} — evidence: {', '.join(item['evidence'])}"
                        for item in passage["themes"]
                    )
                    st.markdown(f"**Themes:** {html.escape(labels)}")
                if passage["emotions"]:
                    labels = "; ".join(
                        f"{item['label']} — evidence: {', '.join(item['evidence'])}"
                        for item in passage["emotions"]
                    )
                    st.markdown(f"**Emotions:** {html.escape(labels)}")

    heading_col, undo_col = st.columns([5, 1])
    heading_col.subheader("Suggestions")
    heading_col.caption(f"Engine: {st.session_state.model} · Scores are review aids, not calibrated probabilities.")
    if (
        st.session_state.model.startswith("spaCy")
        and not any(item["category"] == "metaphor" for item in st.session_state.annotations)
    ):
        st.info(
            "No metaphor candidate matched the local rules in this passage. This does not mean the passage has no metaphors; "
            "the rule-based detector cannot recognize every literary expression. Try a different excerpt or select Groq LLM."
        )
    if undo_col.button("↶ Undo", disabled=not st.session_state.undo_stack, use_container_width=True):
        st.session_state.annotations = st.session_state.undo_stack.pop()
        st.rerun()

    accepted_themes = list(dict.fromkeys(
        item["label"] for item in st.session_state.annotations
        if item["category"] == "theme" and item["status"] == "accepted"
    ))
    accepted_metaphors = list(dict.fromkeys(
        item["label"] for item in st.session_state.annotations
        if item["category"] == "metaphor" and item["status"] == "accepted"
    ))
    favorite_button = "⭐ Update Favorite" if st.session_state.saved_favorite_id else "⭐ Save to Favorites"
    if st.button(favorite_button, disabled=not (st.session_state.title and st.session_state.author)):
        if not accepted_themes and not accepted_metaphors:
            st.warning("Accept at least one theme or metaphor before saving this favorite.")
        elif st.session_state.saved_favorite_id:
            update_favorite(
                st.session_state.user_id,
                st.session_state.saved_favorite_id,
                st.session_state.title,
                st.session_state.author,
                accepted_themes,
                accepted_metaphors,
            )
            st.success("Favorite updated.")
            st.rerun()
        else:
            st.session_state.saved_favorite_id = add_favorite(
                st.session_state.user_id,
                st.session_state.title,
                st.session_state.author,
                accepted_themes,
                accepted_metaphors,
            )
            st.success("Saved to Favorites.")
            st.rerun()
    if not st.session_state.title or not st.session_state.author:
        st.caption("Add a work title and author above to enable Favorites.")

    for index, item in enumerate(st.session_state.annotations):
        with st.container(border=True):
            title_col, status_col = st.columns([4, 1])
            title_col.markdown(f"**{item['category'].capitalize()} · {item['label']}**")
            status = {"pending": "Pending", "accepted": "Accepted", "rejected": "Rejected", "edited": "Edited"}.get(item["status"], item["status"])
            status_col.caption(status)
            st.markdown(f"> {item['evidence']}")
            st.write(item["explanation"])
            if "context_score" in item:
                st.caption(
                    f"Context relevance: {item['context_score']:.0%} (minimum 30%). "
                    f"Baseline confidence is fixed at {item['confidence']:.0%}."
                )
            elif item.get("source") == "wordnet_rule_baseline":
                st.caption(f"Metaphor candidate score: fixed at {item['confidence']:.0%}; human review is required.")
            else:
                st.caption(f"Estimated confidence: {item['confidence']:.0%}")

            edit_col, accept_col, reject_col = st.columns([3, 1, 1])
            edited_label = edit_col.text_input(
                "Label",
                value=item["label"],
                key=f"edit_label_{index}",
                label_visibility="collapsed",
            )
            if accept_col.button("Accept", key=f"accept_{index}", use_container_width=True):
                save_undo_point()
                st.session_state.annotations[index]["status"] = "accepted"
                record_feedback(st.session_state.analysis_id, index, "accept", item["label"])
                st.rerun()
            if reject_col.button("Reject", key=f"reject_{index}", use_container_width=True):
                st.session_state.reject_target = index
            if edit_col.button("Save label", key=f"save_{index}"):
                if edited_label.strip():
                    save_undo_point()
                    st.session_state.annotations[index]["label"] = edited_label.strip()
                    st.session_state.annotations[index]["status"] = "edited"
                    record_feedback(st.session_state.analysis_id, index, "edit", edited_label.strip())
                    st.rerun()
                else:
                    st.warning("The label cannot be empty.")
    if st.session_state.reject_target is not None:
        reject_dialog(st.session_state.reject_target)

    if st.session_state.rated_analysis_id != st.session_state.analysis_id:
        st.divider()
        with st.form("rating_form"):
            st.subheader("How useful were these suggestions?")
            stars = st.radio("Rating", [1, 2, 3, 4, 5], index=3, horizontal=True)
            comment = st.text_area("Comment (optional)")
            if st.form_submit_button("Submit rating"):
                save_rating(st.session_state.user_id, st.session_state.analysis_id, stars, comment)
                st.session_state.rated_analysis_id = st.session_state.analysis_id
                st.rerun()
    else:
        st.success("Thanks for your feedback!")
for warning in st.session_state.annotation_warnings:
    st.warning(warning)

if not st.session_state.annotations and st.session_state.source_text:
    st.info("No suggestions with sufficiently clear evidence were found.")

if st.session_state.model == "spaCy en_core_web_sm + Porter stemmer + WordNet":
    st.caption("The local stem-based spaCy + WordNet pipeline processed this passage on this computer.")
elif st.session_state.model:
    st.caption("This passage was sent to Groq for analysis. Avoid personal data and submit only text you have the right to use.")
