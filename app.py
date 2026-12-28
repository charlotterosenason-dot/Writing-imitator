from __future__ import annotations

import streamlit as st
from datetime import datetime, timezone

from brain import (DEFAULT_MODEL, OllamaError, generate, generate_assignment_response, generate_chat, list_models,
                   clean_document_output, parse_revision_response, preserve_scoped_paragraphs, revision_prompt,
                   revision_requires_approval, scoped_paragraph_target, scoped_revision_messages,
                   splice_scoped_paragraph)
from document_engine import extract_text
from evaluation import evaluate
from memory import (append_samples, delete_sample, load_profile, load_samples, load_workspace,
                    rebuild_library, reset_writing_profile, save_profile, save_samples,
                    reset_workspace, save_workspace, update_sample)
from style_engine import WORD_RE, canonical_sample_title, split_labeled_samples


def _display_value(value):
    if isinstance(value, list):
        if value and isinstance(value[0], dict):
            return "; ".join(
                ", ".join(f"{key}: {item}" for key, item in entry.items())
                for entry in value[:12]
            )
        return "–".join(str(x) for x in value)
    if isinstance(value, dict):
        return "; ".join(f"{key}: {item}" for key, item in value.items()) or "None detected"
    return str(value)


def _measurements(title, values):
    st.markdown(f"**{title}**")
    rows = [{"Measure": key.replace("_", " ").capitalize(), "Observed": _display_value(value)} for key, value in values.items()]
    st.table(rows)


def _rebuild_master(samples):
    samples, analyzed = rebuild_library(samples)
    save_samples(samples)
    save_profile(analyzed)
    st.session_state["profile"] = analyzed
    return analyzed


def _initialize_library(samples):
    changed = False
    for sample in samples:
        if "sample_id" not in sample:
            import uuid
            sample["sample_id"] = uuid.uuid4().hex
            changed = True
        if "included_in_profile" not in sample:
            sample["included_in_profile"] = True
            changed = True
        if "subject" not in sample:
            sample["subject"] = ""
            changed = True
        if "analysis" not in sample:
            changed = True
    existing_profile = load_profile()
    profile_needs_refresh = bool(samples) and (
        not existing_profile
        or existing_profile.get("schema_version", 0) < 6
        or not existing_profile.get("master_profile", {}).get("cross_sample_patterns")
        or not existing_profile.get("master_profile", {}).get("sample_balanced_statistics")
    )
    if (changed or profile_needs_refresh) and samples:
        _rebuild_master(samples)
    return samples


if "workspace" not in st.session_state:
    st.session_state["workspace"] = load_workspace()
if "workspace_document" not in st.session_state:
    st.session_state["workspace_document"] = st.session_state["workspace"].get("document", "")

st.set_page_config(page_title="PersonalWritingAgent", page_icon="✍️", layout="wide")
st.markdown("""
<style>
:root, .stApp { color-scheme: light; }
.stApp { background: linear-gradient(145deg, #fff5f8 0%, #fffafd 48%, #fff0f5 100%); color: #33242b; }
.stApp p, .stApp label, .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stMarkdownContainer"] { color: #3c2a32; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #624653 !important; }
.stTextInput input, .stTextArea textarea, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea { background: #fffafd !important; color: #34232b !important; border: 1px solid #dcbac7 !important; }
input::placeholder, textarea::placeholder, [data-baseweb="input"] input::placeholder, [data-baseweb="textarea"] textarea::placeholder { color: #705865 !important; opacity: 1 !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: #3c2a32 !important; font-weight: 600; }
[data-testid="stTextInput"]:focus-within input, [data-testid="stTextArea"]:focus-within textarea { border-color: #bd557a !important; box-shadow: 0 0 0 2px rgba(217,95,139,.18) !important; }
[data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background: #fffafd !important; color: #34232b !important; border: 1px solid #dcbac7 !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] *, [data-testid="stSelectbox"] [role="combobox"] * { color: #34232b !important; }
[data-testid="stSelectbox"] [data-baseweb="select"], [data-testid="stSelectbox"] [data-baseweb="select"] div { background-color: #fffafd !important; color: #34232b !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] svg { fill: #6b4053 !important; }
[data-testid="stSelectbox"] [role="button"], [data-testid="stSelectbox"] button { background: #fffafd !important; color: #34232b !important; border-color: #dcbac7 !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [role="option"] { background: #fffafd !important; color: #34232b !important; }
[data-baseweb="tab"] { color: #583948 !important; }
[data-baseweb="tab"][aria-selected="true"] { color: #a72c5a !important; }
[data-testid="stHeader"] { background: rgba(255, 248, 251, .88); }
[data-testid="stSidebar"] { background: #fceaf1; border-right: 1px solid #edcbd8; }
[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.83); border: 1px solid #efd5de; border-radius: 16px; box-shadow: 0 5px 18px rgba(112,55,78,.06); }
[data-testid="stMetric"] { background: #fffafd; border: 1px solid #efd5de; border-radius: 14px; padding: 12px 16px; }
[data-testid="stAlert"] { background: #fffafd !important; color: #3c2a32 !important; border: 1px solid #dfc4ce !important; border-radius: 12px; box-shadow: 0 2px 8px rgba(112,55,78,.04); }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: #3c2a32 !important; }
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] { color: #3c2a32 !important; }
[role="alert"], [data-baseweb="notification"], div[data-testid="stAlert"] > div { background: #fffafd !important; color: #3c2a32 !important; border-radius: 12px !important; }
[role="alert"] p, [data-baseweb="notification"] p, div[data-testid="stAlert"] p { color: #3c2a32 !important; }
[data-testid="stAlert"]:has(svg[fill="#d32f2f"]), [data-testid="stAlert"]:has([data-testid="stIconMaterial"][aria-label="error"]) { background: #fff1f4 !important; border-color: #d98ba2 !important; }
[data-testid="stAlert"]:has(svg[fill="#d32f2f"]) p, [data-testid="stAlert"]:has([data-testid="stIconMaterial"][aria-label="error"]) p { color: #57283a !important; }
[role="alert"]:has([data-testid="stIconMaterial"][aria-label="error"]), [data-baseweb="notification"]:has([data-testid="stIconMaterial"][aria-label="error"]) { background: #fff1f4 !important; border: 1px solid #d98ba2 !important; }
.stButton > button, .stDownloadButton > button { background: #d95f8b; color: white; border: 1px solid #c84e7b; border-radius: 11px; font-weight: 600; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #bd426f; color: white; border-color: #bd426f; }
.stButton > button:focus { box-shadow: 0 0 0 .2rem #f4bfd0; }
[data-testid="stTable"] table { background: #fffafd; color: #3c2a32; border-color: #efd5de; }
[data-testid="stTable"] th { background: #fceaf1; color: #512d3d; }
[data-testid="stTable"] td { color: #3c2a32; }
[data-baseweb="tab-list"] { gap: .4rem; background: #fceaf1; border-radius: 13px; padding: .32rem; }
[data-baseweb="tab"] { border-radius: 10px; color: #573544; }
[aria-selected="true"][data-baseweb="tab"] { background: #fffafd; color: #a72c5a; }
button[kind="secondary"] { background: #fffafd !important; color: #8e3156 !important; border-color: #d99ab0 !important; }
button[kind="secondary"]:hover { background: #fbe5ed !important; color: #6f2443 !important; }
div[data-testid="stFileUploader"] section { background: #fffafd; color: #34232b; border: 1px dashed #d98ca7; border-radius: 14px; }
div[data-testid="stFileUploader"] section * { color: #4c3340; }
textarea, input, [data-baseweb="select"] > div { border-radius: 10px !important; }
h1, h2, h3 { color: #512d3d; letter-spacing: -.02em; }
[data-testid="stChatMessage"] { background: rgba(255,250,253,.88); border: 1px solid #efd5de; border-radius: 14px; padding: .8rem 1rem; }
[data-testid="stChatInput"] textarea { color: #34232b !important; background: #fffafd !important; }
</style>
""", unsafe_allow_html=True)
st.title("✍️ PersonalWritingAgent")
st.caption("A local writing workspace. Your samples and drafts stay on this device; suggestions need your review.")

with st.sidebar:
    st.subheader("Local model")
    model = st.text_input("Ollama model", value=DEFAULT_MODEL, help="For example: llama3.2:3b")
    if st.button("Check Ollama"):
        try:
            available = list_models()
            st.success("Connected. Models: " + (", ".join(available) if available else "none pulled yet"))
        except OllamaError as exc:
            st.error(str(exc))
    st.caption("No API keys or cloud model endpoints are used.")

saved_samples = _initialize_library(load_samples())
profile = load_profile()
st.session_state["profile"] = profile
if profile:
    st.sidebar.markdown(f"<div style='background:#f9dbe5;color:#593849;padding:.75rem;border:1px solid #e6b9c9;border-radius:12px;font-weight:600'>Style profile loaded · {profile.get('sample_count', '?')} sample(s)</div>", unsafe_allow_html=True)
else:
    st.sidebar.info("No saved style profile yet. Create one in Style Lab.")

style_tab, assignment_tab, evaluation_tab = st.tabs(["Style Lab", "Assignment Workspace", "Evaluation"])

with style_tab:
    st.header("Style Lab")
    st.write("Your expandable local Writing Library keeps each original sample and its analysis separately. Adding or changing a sample rebuilds the master profile from included samples.")
    saved_samples = _initialize_library(load_samples())
    if saved_samples:
        st.caption(f"{len(saved_samples)} saved sample(s) · {sum(bool(x.get('included_in_profile', True)) for x in saved_samples)} included in the master profile · originals stay in data/writing_samples.json.")

    st.subheader("Add writing samples")
    form_version = st.session_state.get("sample_form_version", 0)
    default_title = f"Sample {len(saved_samples) + 1}"
    title = st.text_input("Title for an unheaded pasted sample", value=default_title, key=f"sample_title_{form_version}")
    subject_choice = st.selectbox("Subject or assignment type (optional)", ["Infer from title", "AP Language", "AP World History", "Aerospace / Engineering", "Other"], key=f"sample_subject_{form_version}")
    custom_subject = st.text_input("Custom subject (optional)", key=f"sample_custom_subject_{form_version}") if subject_choice == "Other" else ""
    uploads = st.file_uploader("Upload one or more TXT, DOCX, or PDF files", type=["txt", "docx", "pdf"], accept_multiple_files=True, key=f"library_uploads_{form_version}")
    pasted = st.text_area("Paste one sample or several clearly headed samples", height=170, key=f"library_paste_{form_version}")
    if st.button("Add samples and update profile", type="primary", key=f"add_samples_{form_version}"):
        additions = []
        for file in uploads or []:
            try:
                body = extract_text(file.name, file.getvalue())
                if body.strip():
                    additions.append({"name": file.name, "text": body})
                else:
                    st.warning(f"No extractable text in {file.name}.")
            except Exception as exc:
                st.error(f"Could not read {file.name}: {exc}")
        if pasted.strip():
            additions.extend({"name": name, "text": body} for name, body in split_labeled_samples(pasted, title.strip() or default_title))
        if not additions:
            st.warning("Paste a sample or choose at least one readable file first.")
        else:
            selected_subject = custom_subject.strip() if subject_choice == "Other" else ("" if subject_choice == "Infer from title" else subject_choice)
            for item in additions:
                item["subject"] = selected_subject
                item["included_in_profile"] = True
            append_samples(additions)
            _rebuild_master(load_samples())
            st.session_state["sample_form_version"] = form_version + 1
            st.success(f"Added and analyzed {len(additions)} independent sample(s).")
            st.rerun()

    st.subheader("Writing Library")
    saved_samples = load_samples()
    if not saved_samples:
        st.info("Your library is empty. Add a sample above to create a writing profile.")
    for saved in saved_samples:
        sample_id = saved.get("sample_id", saved.get("name", "sample"))
        included = saved.get("included_in_profile", True)
        status = "Included" if included else "Excluded from master"
        word_count = len(WORD_RE.findall(saved.get("text", "")))
        with st.expander(f"{canonical_sample_title(saved.get('name', 'Untitled sample'))} · {word_count} words · {status}"):
            created = saved.get("created_at")
            analyzed_at = saved.get("analyzed_at")
            st.caption(f"Added: {created or 'Legacy sample · date not recorded'} · Last analyzed: {analyzed_at or 'not yet analyzed'}")
            st.text_input("Sample title", value=saved.get("name", "Untitled sample"), key=f"rename_{sample_id}")
            existing_subject = saved.get("subject", "")
            options = ["Infer from title", "AP Language", "AP World History", "Aerospace / Engineering", "Other"]
            subject_index = options.index(existing_subject) if existing_subject in options else (0 if not existing_subject else 4)
            selected = st.selectbox("Subject", options, index=subject_index, key=f"subject_{sample_id}")
            custom = st.text_input("Custom subject", value=existing_subject if subject_index == 4 else "", key=f"custom_subject_{sample_id}") if selected == "Other" else ""
            checked = st.checkbox("Include in master profile", value=included, key=f"include_{sample_id}")
            if checked != included:
                update_sample(sample_id, {"included_in_profile": checked})
                _rebuild_master(load_samples())
                st.rerun()
            col_save, col_delete = st.columns(2)
            if col_save.button("Save sample details", key=f"save_sample_{sample_id}"):
                new_subject = custom.strip() if selected == "Other" else ("" if selected == "Infer from title" else selected)
                update_sample(sample_id, {"name": st.session_state[f"rename_{sample_id}"].strip() or "Untitled sample", "subject": new_subject})
                _rebuild_master(load_samples())
                st.rerun()
            if col_delete.button("Delete this sample", key=f"delete_sample_{sample_id}"):
                st.session_state[f"confirm_delete_{sample_id}"] = True
            if st.session_state.get(f"confirm_delete_{sample_id}"):
                st.warning("Delete only this sample and its individual analysis?")
                if st.button("Confirm sample deletion", type="primary", key=f"confirm_delete_sample_{sample_id}"):
                    delete_sample(sample_id)
                    _rebuild_master(load_samples())
                    st.session_state.pop(f"confirm_delete_{sample_id}", None)
                    st.rerun()
                if st.button("Keep sample", key=f"cancel_delete_sample_{sample_id}"):
                    st.session_state[f"confirm_delete_{sample_id}"] = False
            st.markdown("**Original text**")
            st.text(saved.get("text", ""))
            if saved.get("analysis"):
                st.markdown("**Individual analysis**")
                analysis = saved["analysis"]
                st.caption(f"{analysis.get('subject_context', 'Unclassified')} · {analysis.get('sentence_count', 0)} sentences · mean sentence {analysis.get('sentence_construction', {}).get('average_words', 0)} words · paragraph mean {analysis.get('paragraph_organization', {}).get('average_words', 0)} words")
                st.write("Sentence construction", analysis.get("sentence_construction", {}))
                st.write("Vocabulary and transitions", analysis.get("vocabulary_diction", {}))
                st.write("Tone, reasoning, and evidence signals", {"tone": analysis.get("tone_voice", {}), "reasoning": analysis.get("argumentation_reasoning", {})})
                st.write("Paragraph organization and punctuation", {"paragraphs": analysis.get("paragraph_organization", {}), "punctuation": analysis.get("punctuation_mechanics", {})})

    profile = load_profile()
    st.session_state["profile"] = profile
    if profile:
        st.subheader("Current profile")
        st.caption(profile.get("interpretation_note", ""))
        cols = st.columns(4)
        cols[0].metric("Included samples", profile.get("sample_count", 0))
        cols[1].metric("Words", profile.get("word_count", 0))
        cols[2].metric("Avg sentence", f"{profile.get('average_sentence_length', 0)} words")
        cols[3].metric("Paragraphs", profile.get("paragraph_count", 0))
        master = profile.get("master_profile", {})
        st.subheader("Master writing profile")
        st.write(master.get("core_voice", ""))
        st.markdown("**Subject-specific differences**")
        comparison_rows = [{"Sample": sample["name"], "Subject": sample.get("subject_context", ""),
                            "Words": sample["word_count"], "Mean sentence words": sample["sentence_construction"]["average_words"],
                            "Sentence range": _display_value(sample["sentence_construction"]["range_words"]),
                            "Mean paragraph words": sample["paragraph_organization"]["average_words"]}
                           for sample in profile.get("individual_profiles", [])]
        st.table(comparison_rows)
        for key, heading in (("strengths_supported_by_signals", "Measured strengths"), ("possible_revision_checks", "Revision checks")):
            if master.get(key):
                st.markdown(f"**{heading}**")
                for item in master[key]:
                    st.write("• " + item)
        if master.get("cross_sample_patterns"):
            _measurements("Patterns supported across samples", master["cross_sample_patterns"])
        if master.get("sample_balanced_statistics"):
            _measurements("Sample-balanced profile (one vote per sample)", master["sample_balanced_statistics"])
        if master.get("subject_statistics"):
            _measurements("Subject-specific sample averages", master["subject_statistics"])
        st.subheader("Combined analysis")
        combined = profile.get("combined_profile", {})
        for title, key in (("Sentence construction", "sentence_construction"), ("Vocabulary and diction", "vocabulary_diction"),
                           ("Tone and voice signals", "tone_voice"), ("Paragraph organization", "paragraph_organization"),
                           ("Paragraph development signals", "paragraph_development"),
                           ("Argumentation and evidence signals", "argumentation_reasoning"), ("Punctuation and mechanics", "punctuation_mechanics")):
            group = combined.get(key, {})
            if key == "argumentation_reasoning" and isinstance(group.get("evidence"), dict):
                group = {**group, **{f"evidence · {k}": v for k, v in group.pop("evidence").items()}}
                group.pop("caution", None)
            if key == "vocabulary_diction":
                terms = group.pop("topic_terms_and_proper_nouns", [])
                topic_phrases = group.pop("repeated_topic_phrases", [])
                group.pop("topic_term_note", None)
                _measurements(title, group)
                _measurements("Repeated style vocabulary and phrases", {"terms": group.get("repeated_style_terms", []), "phrases": group.get("repeated_three_word_phrases", [])})
                _measurements("Topic terms and proper nouns", {"terms": terms, "topic phrases": topic_phrases})
                continue
            if key == "tone_voice":
                group.pop("interpretation", None)
            if key == "sentence_construction":
                group.pop("method_note", None)
            if key == "argumentation_reasoning":
                group.pop("caution", None)
            _measurements(title, group)
        st.subheader("Individual sample analysis")
        for sample in profile.get("individual_profiles", []):
            with st.expander(f"{sample['name']} · {sample['word_count']} words"):
                st.markdown(f"**Subject and context:** {sample.get('subject_context', 'Inferred from sample title')}")
                for title, key in (("Sentence construction", "sentence_construction"), ("Vocabulary and diction", "vocabulary_diction"),
                                   ("Tone and voice signals", "tone_voice"), ("Paragraph organization", "paragraph_organization"),
                                   ("Paragraph development signals", "paragraph_development"),
                                   ("Argumentation and evidence", "argumentation_reasoning"), ("Punctuation and mechanics", "punctuation_mechanics")):
                    group = sample.get(key, {}).copy()
                    group.pop("method_note", None)
                    group.pop("interpretation", None)
                    group.pop("topic_term_note", None)
                    group.pop("caution", None)
                    if key == "argumentation_reasoning" and isinstance(group.get("evidence"), dict):
                        group.update({f"evidence · {k}": v for k, v in group.pop("evidence").items()})
                    _measurements(title, group)
                st.markdown("**Comparison with the other samples**")
                st.caption(sample.get("difference_from_other_samples", {}).get("note", ""))
                st.caption(sample.get("distinguishing_note", ""))
                with st.expander("Original sample text"):
                    source = next((x.get("text", "") for x in saved_samples if x.get("name") in (sample["name"], sample["name"].rstrip(":")) or sample["name"].startswith(x.get("name", "@@"))), "")
                    st.text(source if source else "The saved profile contains analysis but no matching archived text.")
        st.subheader("Saved samples")
    elif st.session_state.get("style_reset_done"):
        st.metric("Samples", 0)
        st.success("Writing profile reset. The saved sample count is now zero.")

    st.divider()
    st.subheader("Reset Writing Profile")
    st.caption("This clears only data/style_profile.json and data/writing_samples.json. Assignment drafts, settings, and application files are not affected.")
    if st.button("Reset Writing Profile", key="reset_writing_profile"):
        st.session_state["confirm_style_reset"] = True
    if st.session_state.get("confirm_style_reset"):
        st.warning("Confirm reset? This permanently removes the saved Style Lab profile and writing sample archive.")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button("Confirm reset and delete Style Lab data", type="primary", key="confirm_reset_writing_profile"):
            reset_writing_profile()
            st.session_state.pop("profile", None)
            st.session_state["confirm_style_reset"] = False
            st.session_state["style_reset_done"] = True
            st.rerun()
        if cancel_col.button("Cancel", key="cancel_reset_writing_profile"):
            st.session_state["confirm_style_reset"] = False

    if profile and profile.get("writing_style_summary"):
        st.divider()
        st.header("HOW I WRITE — MY WRITING STYLE SUMMARY")
        st.markdown(profile["writing_style_summary"])
        with st.expander("Copy the complete summary"):
            st.caption("Use the copy icon on the block below.")
            st.code(profile["writing_style_summary"], language=None, wrap_lines=True)

with assignment_tab:
    st.header("Assignment Workspace")
    st.info("Paste the complete assignment once, then keep editing and revising in the same local workspace. Suggestions remain yours to review.")
    if st.session_state.pop("apply_workspace_reset", False):
        reset_workspace()
        st.session_state["workspace"] = load_workspace()
        st.session_state["workspace_document"] = ""
        st.session_state["assignment_input"] = ""
        st.session_state["assignment_notes"] = ""
        st.session_state.pop("pending_workspace_document", None)
        st.session_state.pop("pending_document_view", None)
        st.session_state["chat_form_version"] = st.session_state.get("chat_form_version", 0) + 1
        st.session_state["workspace_reset_notice"] = True
    workspace = st.session_state["workspace"]
    if "pending_workspace_document" in st.session_state:
        st.session_state["workspace_document"] = st.session_state.pop("pending_workspace_document")
    assignment = st.text_area("Assignment prompt and instructions (required)", value=workspace.get("assignment", ""), height=190, key="assignment_input")
    notes = st.text_area("Your notes, ideas, preferences, or extra instructions (optional)", value=workspace.get("notes", ""), height=100, key="assignment_notes")
    if st.button("Generate", type="primary", key="generate_assignment"):
        assignment = st.session_state.get("assignment_input", "")
        notes = st.session_state.get("assignment_notes", "")
        if not assignment.strip():
            st.warning("Paste the assignment prompt and instructions first.")
        else:
            workspace.update({"assignment": assignment, "notes": notes, "messages": [], "history": [], "pending": None})
            save_workspace(workspace)
            try:
                with st.spinner("Generating with local Ollama…"):
                    current_profile = load_profile()
                    st.session_state["profile"] = current_profile
                    generated = generate_assignment_response(assignment, notes, current_profile,
                                                            load_samples(), model=model)
                answer = generated["document"]
                workspace["document"] = answer
                st.session_state["workspace_document"] = answer
                save_workspace(workspace)
                st.success("Draft created. Edit it below or continue in the revision chat.")
                if not generated["structure_satisfied"]:
                    st.warning(f"The local model returned {generated['actual_paragraph_count']} paragraphs after a repair attempt; the assignment requested exactly {generated['expected_paragraph_count']}. Review the structure before using the draft.")
                if generated.get("paragraph_length_diagnostics", {}).get("short_positions"):
                    st.warning("Some paragraphs remain shorter or less developed than the measured sample patterns. Review whether the supplied evidence supports more development before using the draft.")
                if generated.get("essay_plan_attempted") and not generated.get("essay_plan_included"):
                    st.warning("The local model did not return a source-grounded essay map that passed validation. Review the thesis and body-point alignment carefully.")
            except OllamaError as exc:
                st.error(str(exc))

    workspace["assignment"] = st.session_state.get("assignment_input", workspace.get("assignment", ""))
    workspace["notes"] = st.session_state.get("assignment_notes", workspace.get("notes", ""))
    document = st.text_area("Working document · edit directly", height=420, key="workspace_document",
                            help="Your edits are saved locally as you work.")
    workspace["document"] = document
    save_workspace(workspace)
    if document:
        st.caption("This editable document and its revision history are stored locally in data/assignment_workspace.json.")

        st.subheader("Revision chat")
        st.caption("Ask for a focused edit or explanation. The assignment, current document, and conversation stay in this workspace.")
        for message in workspace.get("messages", []):
            with st.chat_message(message.get("role", "assistant")):
                st.markdown(message.get("content", ""))
        chat_version = st.session_state.get("chat_form_version", 0)
        with st.form(f"revision_chat_{chat_version}", clear_on_submit=True):
            request = st.text_input("Tell the writing agent what to change", placeholder="Develop the second paragraph more…", key=f"revision_request_{chat_version}")
            send_revision = st.form_submit_button("Send revision request")
        if send_revision and request.strip():
            previous_messages = list(workspace.get("messages", []))
            workspace["messages"] = previous_messages + [{"role": "user", "content": request.strip()}]
            try:
                with st.spinner("Reviewing the requested change…"):
                    target_paragraph = scoped_paragraph_target(request.strip())
                    if target_paragraph is not None:
                        system, user = scoped_revision_messages(
                            document, target_paragraph, workspace.get("assignment", ""),
                            workspace.get("notes", ""), request.strip(), load_profile(), load_samples())
                        replacement = clean_document_output(generate_chat(system, user, model=model))
                        scoped_document = splice_scoped_paragraph(document, replacement, target_paragraph)
                        revision = {"decision": "PROPOSE_MAJOR" if revision_requires_approval(request.strip()) else "APPLY_SMALL",
                                    "rationale": f"Revised paragraph {target_paragraph} only; the other paragraphs were retained from the current document.",
                                    "document": scoped_document}
                    else:
                        answer = generate(revision_prompt(workspace.get("assignment", ""), workspace.get("notes", ""),
                                                          document, previous_messages, request.strip(),
                                                          load_profile(), load_samples()), model=model)
                        revision = parse_revision_response(answer, force_approval=revision_requires_approval(request.strip()))
                        scoped_document = preserve_scoped_paragraphs(document, revision["document"], request.strip())
                        if scoped_document is None:
                            workspace["messages"].append({"role": "assistant", "content": "I could not verify that only the requested paragraph changed, so the existing document was preserved. Try a narrower request."})
                            save_workspace(workspace)
                            st.session_state["chat_form_version"] = chat_version + 1
                            st.rerun()
                        revision["document"] = scoped_document
                if revision["document"] is None:
                    workspace["messages"].append({"role": "assistant", "content": "I could not produce a single replacement paragraph, so the existing document was preserved. Try a more specific request."})
                    save_workspace(workspace)
                    st.session_state["chat_form_version"] = chat_version + 1
                    st.rerun()
                if not revision["document"] or revision["document"].strip() == document.strip():
                    workspace["messages"].append({"role": "assistant", "content": "The model returned no document change, so the current text was preserved. Try a more specific request or provide the wording you want changed."})
                elif revision["decision"] == "APPLY_SMALL":
                    workspace.setdefault("history", []).append({"document": document, "saved_at": datetime.now(timezone.utc).isoformat(), "reason": request.strip()})
                    workspace["history"] = workspace["history"][-30:]
                    workspace["document"] = revision["document"]
                    st.session_state["pending_workspace_document"] = revision["document"]
                    workspace["messages"].append({"role": "assistant", "content": f"Applied a focused edit. {revision['rationale']}"})
                else:
                    workspace["pending"] = {"document": revision["document"], "rationale": revision["rationale"], "request": request.strip(), "created_at": datetime.now(timezone.utc).isoformat()}
                    workspace["messages"].append({"role": "assistant", "content": f"I prepared a larger change for your approval. {revision['rationale']}"})
                save_workspace(workspace)
                st.session_state["chat_form_version"] = chat_version + 1
                st.rerun()
            except OllamaError as exc:
                workspace["messages"] = previous_messages
                save_workspace(workspace)
                st.error(str(exc))

        pending = workspace.get("pending")
        if pending:
            st.subheader("Proposed larger revision")
            st.write(pending.get("rationale", "Review this change before applying it."))
            st.text_area("Proposed document", value=pending.get("document", ""), height=320, key="pending_document_view")
            approve_col, reject_col = st.columns(2)
            if approve_col.button("Approve and apply revision", type="primary", key="approve_revision"):
                workspace.setdefault("history", []).append({"document": document, "saved_at": datetime.now(timezone.utc).isoformat(), "reason": pending.get("request", "Approved revision")})
                workspace["history"] = workspace["history"][-30:]
                workspace["document"] = pending.get("document", "")
                workspace["pending"] = None
                st.session_state["pending_workspace_document"] = workspace["document"]
                save_workspace(workspace)
                st.rerun()
            if reject_col.button("Reject proposal", key="reject_revision"):
                workspace["pending"] = None
                save_workspace(workspace)
                st.rerun()
        if workspace.get("history"):
            if st.button("Undo last applied change", key="undo_revision"):
                previous = workspace["history"].pop()
                workspace["document"] = previous.get("document", "")
                st.session_state["pending_workspace_document"] = workspace["document"]
                save_workspace(workspace)
                st.rerun()

    st.divider()
    st.subheader("Reset Assignment Workspace")
    st.caption("This clears the assignment prompt, notes, working document, revision conversation, pending proposal, and undo history. Writing samples, style profile, settings, and other files are kept.")
    if st.session_state.pop("workspace_reset_notice", False):
        st.success("Assignment Workspace cleared. Your writing samples and style profile are still saved.")
    if st.button("Reset Assignment Workspace", key="request_workspace_reset"):
        st.session_state["confirm_workspace_reset"] = True
    if st.session_state.get("confirm_workspace_reset"):
        st.warning("Confirm clearing only the Assignment Workspace contents listed above?")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button("Confirm and clear Assignment Workspace", type="primary", key="confirm_workspace_reset_button"):
            st.session_state["confirm_workspace_reset"] = False
            st.session_state["apply_workspace_reset"] = True
            st.rerun()
        if cancel_col.button("Cancel", key="cancel_workspace_reset_button"):
            st.session_state["confirm_workspace_reset"] = False
            st.rerun()

with evaluation_tab:
    st.header("Evaluation")
    eval_text = st.text_area("Paste the response to review", height=260)
    eval_instructions = st.text_area("Assignment requirements (optional)", height=100, key="eval_instructions")
    if st.button("Evaluate response"):
        if not eval_text.strip(): st.warning("Paste a response to evaluate.")
        else:
            report = evaluate(eval_text, eval_instructions, st.session_state.get("profile") or load_profile())
            st.metric("Word count", report["word_count"])
            st.metric("Paragraphs", report["paragraph_count"])
            st.write("**Requirement coverage:** " + report["coverage_summary"])
            if report["requirement_coverage"]: st.dataframe(report["requirement_coverage"], hide_index=True, use_container_width=True)
            st.write("**Clarity and organization**")
            for item in report["clarity_and_organization_suggestions"]: st.write("• " + item)
            st.write("**Style consistency**: " + report["style_consistency"])
            st.caption(report["limitations"])

st.divider()
st.caption("Document input currently supports pasted text and TXT, DOCX, and PDF extraction. Google Docs is a future official API + OAuth integration; edits will require explicit review.")
