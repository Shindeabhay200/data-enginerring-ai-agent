"""Streamlit UI for the Data Engineering AI Assistant.

Connects directly to ``agent.py`` (``run_agent``). Uploaded files are read strictly
as text and are NEVER executed.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from agent import (
    AgentError,
    AgentResponse,
    MAX_INPUT_CHARS,
    TaskType,
    UnsupportedModeError,
    ValidationError,
    configure_logging,
    format_agent_response_as_markdown,
    run_agent,
)
from analyzers.sql_analyzer import SUPPORTED_DIALECTS
from llm import ConfigurationError, LLMAPIError, get_configured_model, is_api_key_configured

configure_logging()
logger = logging.getLogger(__name__)

SIDEBAR_OPTIONS: dict[str, TaskType | None] = {
    "General AI Assistant": None,
    "PySpark Analyzer": "PYSPARK_ANALYSIS",
    "SQL Analyzer": "SQL_ANALYSIS",
    "Log Analyzer": "LOG_ANALYSIS",
    "Code Generator": "CODE_GENERATION",
}

OPTION_DESCRIPTIONS: dict[str, str] = {
    "General AI Assistant": "Ask any Data Engineering question or upload a file for automatic routing.",
    "PySpark Analyzer": "Inspect PySpark transformations, shuffles, joins, caching, and small-file risks.",
    "SQL Analyzer": "Analyze Hive or BigQuery SQL using sqlparse heuristics and Gemini optimization.",
    "Log Analyzer": "Diagnose Apache Spark, Airflow, and BigQuery job logs with evidence-backed findings.",
    "Code Generator": "Generate clean, modular PySpark, SQL, Python, or Airflow code.",
}

PROMPT_PLACEHOLDERS: dict[str, str] = {
    "General AI Assistant": "Ask a Data Engineering question (or describe what to analyze in the uploaded file)...",
    "PySpark Analyzer": "Describe your concern or paste PySpark code to analyze...",
    "SQL Analyzer": "Describe your goal or paste a Hive/BigQuery SQL query to review...",
    "Log Analyzer": "Describe the failure or paste Spark/Airflow/BigQuery logs...",
    "Code Generator": "Describe the PySpark job, SQL query, or Airflow DAG you want generated...",
}

SEVERITY_COLORS: dict[str, str] = {
    "CRITICAL": "red",
    "HIGH": "orange",
    "MEDIUM": "blue",
    "LOW": "gray",
}

SUPPORTED_UPLOAD_TYPES: list[str] = ["txt", "py", "sql"]


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def _clear_chat() -> None:
    """Clear conversation history and reset the uploaded file widget."""
    st.session_state.messages = []
    st.session_state.uploader_key += 1


def _render_findings_section(response_data: dict[str, Any]) -> None:
    """Render static findings in readable sections with color-coded severity badges."""
    metadata = response_data.get("metadata", {})
    structured = metadata.get("structured_findings")
    findings = response_data.get("static_findings", [])

    if isinstance(structured, list) and structured:
        st.markdown("#### Findings & Severity Levels")
        for item in structured:
            severity = str(item.get("severity", "Low"))
            color = SEVERITY_COLORS.get(severity.upper(), "gray")
            line = item.get("line")
            location = f" · line {line}" if line is not None else ""
            evidence_label = (
                "Code-evidenced"
                if item.get("evidence_sufficient")
                else "Needs runtime evidence"
            )
            with st.expander(
                f":{color}[**{severity}**] {item.get('issue', item.get('rule', 'Finding'))}{location}"
            ):
                category = item.get("category", "")
                if category:
                    st.caption(
                        f"Category: **{category}** · Rule: `{item.get('rule', '')}` · *{evidence_label}*"
                    )
                st.markdown(f"**Explanation:** {item.get('explanation', '')}")
                st.markdown(f"**Recommended solution:** {item.get('recommended_solution', '')}")
                code_example = item.get("optimized_code", "")
                if code_example:
                    st.markdown("**Optimized code example:**")
                    st.code(code_example, language="python")
        return

    if not findings:
        return

    st.markdown("#### Findings & Severity Levels")
    for item in findings:
        severity = str(item.get("severity", "Low"))
        color = SEVERITY_COLORS.get(severity.upper(), "gray")
        line = item.get("line")
        location = f" · line {line}" if line is not None else ""
        st.markdown(
            f":{color}[**{severity}**] **`{item.get('rule', 'check')}`**{location} — "
            f"{item.get('message', '')}"
        )


def _render_assistant_message(msg: dict[str, Any], message_index: int) -> None:
    """Render a structured assistant turn in conversation history."""
    response_data: dict[str, Any] = msg["response"]
    metadata: dict[str, Any] = response_data.get("metadata", {})
    findings_count = len(response_data.get("static_findings", []))

    with st.chat_message("assistant"):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Task Type", response_data.get("task_type", "N/A"))
        col2.metric("Handler", response_data.get("analyzer_used", "N/A"))
        col3.metric("Findings", findings_count)
        col4.metric("Duration", f"{response_data.get('duration_seconds', 0.0):.2f}s")

        st.markdown("#### Analysis Results")
        st.markdown(response_data.get("answer", ""))

        _render_findings_section(response_data)

        with st.expander("Run Details & Safety Metadata"):
            st.write(f"**Model:** `{response_data.get('model', '')}`")
            st.json(metadata)

        if "markdown_report" in msg:
            st.download_button(
                label="Download Markdown Report",
                data=msg["markdown_report"],
                file_name=f"{response_data.get('task_type', 'analysis').lower()}_report.md",
                mime="text/markdown",
                key=f"download_report_{message_index}",
            )


def _read_uploaded_file(uploaded_file: Any) -> tuple[str | None, str | None]:
    """Read an uploaded TXT/PY/SQL file strictly as text (never executes it)."""
    if uploaded_file is None:
        return None, None

    filename = getattr(uploaded_file, "name", "") or ""
    if "." not in filename:
        return None, "Invalid file format. Please upload a `.txt`, `.py`, or `.sql` file."
    ext = filename.rsplit(".", maxsplit=1)[-1].lower()
    if ext not in SUPPORTED_UPLOAD_TYPES:
        allowed = ", ".join(f".{t}" for t in SUPPORTED_UPLOAD_TYPES)
        return None, f"Unsupported file format `.{ext}`. Allowed formats: {allowed}."

    try:
        raw_bytes = uploaded_file.getvalue()
        if b"\x00" in raw_bytes:
            return None, f"Uploaded file `{filename}` appears to be binary and cannot be analyzed as text."
        text = raw_bytes.decode("utf-8", errors="replace")
        if len(text) > MAX_INPUT_CHARS:
            return (
                None,
                f"Uploaded file `{filename}` exceeds the {MAX_INPUT_CHARS:,}-character limit.",
            )
        return text, None
    except Exception as exc:
        logger.exception("Failed to read uploaded file safely.")
        return None, f"Could not read uploaded file: {exc}"


def main() -> None:
    """Render the Data Engineering AI Assistant Streamlit application."""
    st.set_page_config(
        page_title="Data Engineering AI Assistant",
        page_icon="🛠️",
        layout="wide",
    )
    _init_session_state()

    st.title("Data Engineering AI Assistant")
    st.caption(
        "Static analysis for PySpark, Hive/BigQuery SQL, and Spark/Airflow logs powered by "
        "Google Gemini (`google-genai`). Uploaded files are never executed."
    )

    with st.sidebar:
        st.header("Navigation")
        selected_option = st.radio(
            "Select Assistant Mode",
            list(SIDEBAR_OPTIONS.keys()),
            index=0,
        )
        st.caption(OPTION_DESCRIPTIONS[selected_option])

        dialect: str | None = None
        if selected_option == "SQL Analyzer":
            dialect = st.selectbox("SQL Dialect", list(SUPPORTED_DIALECTS), index=0)

        st.divider()
        st.subheader("Configuration")
        if is_api_key_configured():
            st.success("GEMINI_API_KEY: Configured")
        else:
            st.warning(
                "GEMINI_API_KEY: Missing. Copy `.env.example` to `.env` and add your API key."
            )

        model_override = st.text_input(
            "Gemini Model",
            value=get_configured_model(),
            help="Overrides GEMINI_MODEL from .env for this session.",
        ).strip()

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            _clear_chat()
            st.rerun()

    # Conversation History
    st.subheader("Conversation History")
    if not st.session_state.messages:
        st.info("No messages yet. Upload an optional `.txt`, `.py`, or `.sql` file and submit a question below.")
    else:
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.caption(f"Mode: **{msg['mode']}**" + (f" · File: `{msg['filename']}`" if msg.get("filename") else ""))
                    st.markdown(msg["content"])
            else:
                _render_assistant_message(msg, idx)

    st.divider()

    # File Upload (strictly read as text; never executed)
    uploaded_file = st.file_uploader(
        "Upload a file (optional — TXT, PY, or SQL)",
        type=SUPPORTED_UPLOAD_TYPES,
        key=f"file_uploader_{st.session_state.uploader_key}",
        help="Uploaded files are inspected strictly as plain text and are never executed.",
    )
    uploaded_content, upload_error = _read_uploaded_file(uploaded_file)
    if upload_error:
        st.error(upload_error)
    elif uploaded_file is not None and uploaded_content is not None:
        with st.expander(f"Preview uploaded file: `{uploaded_file.name}` ({len(uploaded_content):,} chars)"):
            ext = uploaded_file.name.rsplit(".", maxsplit=1)[-1].lower()
            lang = "python" if ext == "py" else "sql" if ext == "sql" else "text"
            st.code(uploaded_content[:5000], language=lang)

    # Chat Input & Submit Button
    with st.form(key="assistant_submit_form", clear_on_submit=True):
        question = st.text_area(
            "Chat Input",
            height=130,
            placeholder=PROMPT_PLACEHOLDERS[selected_option],
        )
        submitted = st.form_submit_button("Submit", type="primary")

    if submitted:
        if upload_error:
            st.error(upload_error)
            return

        cleaned_question = question.strip()
        cleaned_upload = uploaded_content.strip() if uploaded_content else ""
        if not cleaned_question and not cleaned_upload:
            st.error("Please enter a question or upload a non-empty `.txt`, `.py`, or `.sql` file before submitting.")
            return

        effective_question = cleaned_question or f"Analyze the uploaded file `{uploaded_file.name}`."
        forced_task = SIDEBAR_OPTIONS[selected_option]

        with st.spinner(f"Running {selected_option}..."):
            try:
                response: AgentResponse = run_agent(
                    question=effective_question,
                    uploaded_content=cleaned_upload or None,
                    dialect=dialect,
                    model=model_override or None,
                    task_type=forced_task,
                )
            except (ConfigurationError, ValidationError, UnsupportedModeError) as exc:
                st.error(str(exc))
                return
            except LLMAPIError as exc:
                st.error(f"Gemini API error: {exc}")
                return
            except AgentError as exc:
                st.error(f"Agent error: {exc}")
                return
            except Exception as exc:
                logger.exception("Unexpected Streamlit UI error.")
                st.error(f"Unexpected error: {exc}")
                return

        st.session_state.messages.append(
            {
                "role": "user",
                "mode": selected_option,
                "filename": uploaded_file.name if uploaded_file is not None else None,
                "content": effective_question,
            }
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "response": response.to_dict(),
                "markdown_report": format_agent_response_as_markdown(response),
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
