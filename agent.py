"""Central orchestrator for the Data Engineering AI Agent.

Routes user questions and optional uploaded content to the appropriate analyzer
(PySpark, SQL, or Spark/Airflow/BigQuery logs) or to Gemini for general Data
Engineering questions, code generation, and documentation.

Safety guarantees:
- Never executes uploaded code or SQL.
- Never connects to production systems or databases.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from analyzers import AnalysisResult, StaticFinding
from analyzers.log_analyzer import LogAnalyzer
from analyzers.pyspark_analyzer import PySparkAnalyzer
from analyzers.sql_analyzer import SQLAnalyzer
from llm import ConfigurationError, GeminiClient, LLMAPIError, load_env_config
from prompts import (
    build_code_generation_prompt,
    build_documentation_prompt,
    build_general_prompt,
    get_system_instruction,
)

logger = logging.getLogger(__name__)

SUPPORTED_MODES: tuple[str, ...] = ("pyspark", "sql", "log")
AnalyzerMode = Literal["pyspark", "sql", "log"]

TASK_TYPES: tuple[str, ...] = (
    "PYSPARK_ANALYSIS",
    "SQL_ANALYSIS",
    "LOG_ANALYSIS",
    "GENERAL_DATA_ENGINEERING",
    "CODE_GENERATION",
    "DOCUMENTATION",
)
TaskType = Literal[
    "PYSPARK_ANALYSIS",
    "SQL_ANALYSIS",
    "LOG_ANALYSIS",
    "GENERAL_DATA_ENGINEERING",
    "CODE_GENERATION",
    "DOCUMENTATION",
]

MAX_INPUT_CHARS = 250_000

_DOC_INTENT_RE = re.compile(
    r"\b(document|documentation|write\s+docs|readme|runbook|data\s+dictionary|"
    r"docstring|docstrings|technical\s+spec|architecture\s+doc)\b",
    re.IGNORECASE,
)
_CODEGEN_INTENT_RE = re.compile(
    r"\b(write\s+(?:a|an|me|the)?\s*\w*\s*(?:code|script|query|sql|dag|pipeline|job|function|udf)|"
    r"generate\s+(?:a|an|the)?\s*\w*\s*(?:code|script|query|sql|dag|pipeline|job|function)|"
    r"create\s+(?:a|an|the)?\s*\w*\s*(?:script|dag|pipeline|pyspark|sql|table|ddl)|"
    r"build\s+(?:a|an|the)?\s*\w*\s*(?:dag|pipeline|script|job|etl)|"
    r"implement\s+(?:a|an|the)?\s*\w*\s*(?:function|job|pipeline|dag|transformation))\b",
    re.IGNORECASE,
)
_ANALYSIS_INTENT_RE = re.compile(
    r"\b(analy[sz]e|review|optimi[sz]e|debug|troubleshoot|diagnose|audit|inspect|check|find\s+issues|root\s+cause)\b",
    re.IGNORECASE,
)
_LOG_QUESTION_RE = re.compile(
    r"\b(log|logs|error|errors|exception|exceptions|traceback|stack\s*trace|"
    r"outofmemory|oom|executorlostfailure|fetchfailedexception|task\s+failed|"
    r"job\s+failed|why\s+did\s+.+\s+fail|failure|crash)\b",
    re.IGNORECASE,
)
_LOG_CONTENT_RE = re.compile(
    r"(\b(?:ERROR|FATAL|CRITICAL|WARN(?:ING)?)\b|"
    r"\b(?:ExecutorLostFailure|FetchFailedException|OutOfMemoryError|SparkException|"
    r"FileNotFoundException|AccessDenied|AirflowException|Traceback|Caused by:)\b|"
    r"bigquery\.googleapis\.com|\bMarking task as FAILED\b)",
    re.IGNORECASE,
)
_PYSPARK_QUESTION_RE = re.compile(
    r"\b(pyspark|spark|dataframe|rdd|repartition|coalesce|broadcast\s+join|"
    r"topandas|\.collect\b|catalyst|spark\.sql|sparksession|shuffle)\b",
    re.IGNORECASE,
)
_PYSPARK_CONTENT_RE = re.compile(
    r"(from\s+pyspark|\bSparkSession\b|\bspark\.read\b|\bspark\.sql\b|"
    r"\.(?:withColumn|groupBy|repartition|coalesce|crossJoin|collect|toPandas|cache|persist|write\.)\s*[\(\.]|"
    r"@\s*(?:F\.)?udf\b)",
    re.IGNORECASE,
)
_SQL_QUESTION_RE = re.compile(
    r"\b(sql|bigquery|bq|hive|query|cte|window\s+function|partition\s+pruning|"
    r"select\s+\*|subquery|group\s+by|cross\s+join)\b",
    re.IGNORECASE,
)
_SQL_CONTENT_RE = re.compile(
    r"(\bSELECT\b.+\bFROM\b|\bWITH\s+\w+\s+AS\s*\(|\b(?:INNER|LEFT|RIGHT|FULL|CROSS)\s+JOIN\b|"
    r"\bGROUP\s+BY\b|\bOVER\s*\(|\bDELETE\s+FROM\b|\bUPDATE\s+\w+\s+SET\b)",
    re.IGNORECASE | re.DOTALL,
)


class AgentError(Exception):
    """Base exception raised by DataEngineeringAgent."""


class ValidationError(AgentError):
    """Raised when user input fails validation."""


class UnsupportedModeError(AgentError):
    """Raised when an unknown analyzer mode is requested."""


@dataclass(frozen=True)
class AgentResponse:
    """Structured result returned by :func:`run_agent` and :meth:`DataEngineeringAgent.run`."""

    task_type: TaskType
    question: str
    analyzer_used: str
    summary: str
    answer: str
    static_findings: list[StaticFinding]
    model: str
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the agent response into a JSON-friendly dictionary."""
        return {
            "task_type": self.task_type,
            "question": self.question,
            "analyzer_used": self.analyzer_used,
            "summary": self.summary,
            "answer": self.answer,
            "static_findings": [
                {
                    "severity": f.severity,
                    "rule": f.rule,
                    "message": f.message,
                    "line": f.line,
                }
                for f in self.static_findings
            ],
            "model": self.model,
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata,
        }


def configure_logging(level: str | None = None) -> None:
    """Configure application logging idempotently (safe for Streamlit reruns)."""
    load_env_config()
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=resolved_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(resolved_level)


def format_result_as_markdown(result: AnalysisResult) -> str:
    """Render an AnalysisResult into a downloadable Markdown report."""
    lines = [
        f"# Data Engineering AI Agent Report ({result.analyzer_type.upper()})",
        "",
        f"- **Model:** `{result.model}`",
        f"- **Duration:** {result.duration_seconds:.2f}s",
        f"- **Static Findings:** {len(result.static_findings)}",
        "",
        "## Static Checks",
    ]
    structured = result.metadata.get("structured_findings")
    if isinstance(structured, list) and structured:
        for item in structured:
            line = item.get("line")
            location = f" (line {line})" if line is not None else ""
            lines.extend(
                [
                    f"### {item.get('issue', item.get('rule', 'Finding'))}{location}",
                    f"- **Severity:** {item.get('severity', 'Low')}",
                    f"- **Category:** {item.get('category', 'General')}",
                    f"- **Explanation:** {item.get('explanation', '')}",
                    f"- **Recommended solution:** {item.get('recommended_solution', '')}",
                    "- **Optimized code example:**",
                    "```python",
                    str(item.get("optimized_code", "")),
                    "```",
                    "",
                ]
            )
    elif result.static_findings:
        for finding in result.static_findings:
            lines.append(f"- {finding.format_text()}")
    else:
        lines.append("- No deterministic heuristic issues flagged.")

    lines.extend(["", "## AI Analysis", "", result.llm_response, ""])
    return "\n".join(lines)


def _detect_sql_dialect(question: str, content: str) -> str:
    """Infer Hive or BigQuery dialect from question/content cues (defaults to BigQuery)."""
    combined = f"{question}\n{content}".lower()
    if "hive" in combined:
        return "Hive"
    if "bigquery" in combined or re.search(r"\bbq\b", combined) or "_partitiondate" in combined or "_partitiontime" in combined:
        return "BigQuery"
    return "BigQuery"


def classify_task_type(question: str, uploaded_content: str | None = None) -> TaskType:
    """Identify the most appropriate task type from question intent and content.

    Uses fast, deterministic pattern scoring (no network calls, no code execution).
    """
    q = (question or "").strip()
    content = (uploaded_content or "").strip()

    # Explicit documentation request takes precedence when clearly requested.
    if _DOC_INTENT_RE.search(q):
        return "DOCUMENTATION"

    # Explicit code generation request (when not asking to review/analyze existing code).
    if _CODEGEN_INTENT_RE.search(q) and not _ANALYSIS_INTENT_RE.search(q):
        return "CODE_GENERATION"

    # Score the three specialized analyzer types using both content and question signals.
    scores: dict[TaskType, int] = {
        "LOG_ANALYSIS": 0,
        "PYSPARK_ANALYSIS": 0,
        "SQL_ANALYSIS": 0,
    }

    if content:
        if _LOG_CONTENT_RE.search(content):
            scores["LOG_ANALYSIS"] += 4
        if _PYSPARK_CONTENT_RE.search(content):
            scores["PYSPARK_ANALYSIS"] += 4
        if _SQL_CONTENT_RE.search(content):
            scores["SQL_ANALYSIS"] += 4

    # Also allow inline code/SQL/logs directly inside the question.
    if _LOG_CONTENT_RE.search(q):
        scores["LOG_ANALYSIS"] += 3
    if _PYSPARK_CONTENT_RE.search(q):
        scores["PYSPARK_ANALYSIS"] += 3
    if _SQL_CONTENT_RE.search(q):
        scores["SQL_ANALYSIS"] += 3

    if _LOG_QUESTION_RE.search(q):
        scores["LOG_ANALYSIS"] += 2
    if _PYSPARK_QUESTION_RE.search(q):
        scores["PYSPARK_ANALYSIS"] += 2
    if _SQL_QUESTION_RE.search(q):
        scores["SQL_ANALYSIS"] += 2

    best_task, best_score = max(scores.items(), key=lambda item: item[1])

    # Require strong signal for routing to an analyzer when no uploaded content is present.
    if content and best_score >= 2:
        return best_task
    if not content and best_score >= 3:
        return best_task
    if not content and _ANALYSIS_INTENT_RE.search(q) and best_score >= 2:
        return best_task

    return "GENERAL_DATA_ENGINEERING"


class DataEngineeringAgent:
    """Central orchestrator routing requests to specialized analyzers or Gemini."""

    def __init__(self, llm_client: GeminiClient | None = None) -> None:
        self._llm_client = llm_client
        self._pyspark_analyzer: PySparkAnalyzer | None = None
        self._sql_analyzer: SQLAnalyzer | None = None
        self._log_analyzer: LogAnalyzer | None = None

    def _get_llm_client(self) -> GeminiClient:
        """Lazily initialize the GeminiClient so the UI can load before a key is set."""
        if self._llm_client is None:
            self._llm_client = GeminiClient()
        return self._llm_client

    def _get_analyzers(self) -> tuple[PySparkAnalyzer, SQLAnalyzer, LogAnalyzer]:
        client = self._get_llm_client()
        if self._pyspark_analyzer is None:
            self._pyspark_analyzer = PySparkAnalyzer(client)
        if self._sql_analyzer is None:
            self._sql_analyzer = SQLAnalyzer(client)
        if self._log_analyzer is None:
            self._log_analyzer = LogAnalyzer(client)
        return self._pyspark_analyzer, self._sql_analyzer, self._log_analyzer

    def analyze(
        self,
        mode: str,
        content: str,
        dialect: str = "BigQuery",
        extra_context: str = "",
        model: str | None = None,
    ) -> AnalysisResult:
        """Validate input and execute the explicitly requested analyzer.

        Args:
            mode: One of ``"pyspark"``, ``"sql"``, or ``"log"``.
            content: Source code, SQL query, or log text to analyze.
            dialect: SQL dialect used when ``mode == "sql"``.
            extra_context: Optional runtime or environment context for the LLM.
            model: Optional Gemini model override.

        Returns:
            Structured :class:`AnalysisResult`.
        """
        normalized_mode = (mode or "").strip().lower()
        if normalized_mode not in SUPPORTED_MODES:
            supported = ", ".join(SUPPORTED_MODES)
            raise UnsupportedModeError(
                f"Unsupported analysis mode '{mode}'. Choose one of: {supported}."
            )

        if not isinstance(content, str) or not content.strip():
            raise ValidationError("Input content must not be empty.")

        if len(content) > MAX_INPUT_CHARS:
            raise ValidationError(
                f"Input exceeds the maximum allowed size of {MAX_INPUT_CHARS:,} characters."
            )

        logger.info(
            "Starting analysis mode=%s chars=%d model_override=%s",
            normalized_mode,
            len(content),
            model or "<default>",
        )

        try:
            pyspark_analyzer, sql_analyzer, log_analyzer = self._get_analyzers()
            if normalized_mode == "pyspark":
                result = pyspark_analyzer.analyze(
                    code=content,
                    extra_context=extra_context,
                    model=model,
                )
            elif normalized_mode == "sql":
                result = sql_analyzer.analyze(
                    query=content,
                    dialect=dialect,
                    extra_context=extra_context,
                    model=model,
                )
            else:
                result = log_analyzer.analyze(
                    log_text=content,
                    extra_context=extra_context,
                    model=model,
                )

            logger.info(
                "Completed analysis mode=%s static_findings=%d duration=%.2fs",
                normalized_mode,
                len(result.static_findings),
                result.duration_seconds,
            )
            return result
        except (ConfigurationError, LLMAPIError, ValidationError, UnsupportedModeError):
            raise
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during %s analysis", normalized_mode)
            raise AgentError(f"Unexpected error during {normalized_mode} analysis: {exc}") from exc

    def run(
        self,
        question: str,
        uploaded_content: str | None = None,
        dialect: str | None = None,
        model: str | None = None,
        task_type: TaskType | None = None,
    ) -> AgentResponse:
        """Understand the question, classify the task, route, and return structured results.

        Never executes uploaded code/SQL and never connects to production systems.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("Question must not be empty.")

        cleaned_question = question.strip()
        cleaned_content = uploaded_content.strip() if isinstance(uploaded_content, str) else ""

        if uploaded_content is not None and not isinstance(uploaded_content, str):
            raise ValidationError("uploaded_content must be a string or None.")

        if len(cleaned_question) > MAX_INPUT_CHARS or len(cleaned_content) > MAX_INPUT_CHARS:
            raise ValidationError(
                f"Input exceeds the maximum allowed size of {MAX_INPUT_CHARS:,} characters."
            )

        if task_type is not None:
            if task_type not in TASK_TYPES:
                supported = ", ".join(TASK_TYPES)
                raise UnsupportedModeError(
                    f"Unsupported task type '{task_type}'. Choose one of: {supported}."
                )
            resolved_task: TaskType = task_type
        else:
            resolved_task = classify_task_type(cleaned_question, cleaned_content or None)

        task_type = resolved_task
        start = time.perf_counter()
        logger.info(
            "Agent routing task_type=%s question_chars=%d uploaded_chars=%d",
            task_type,
            len(cleaned_question),
            len(cleaned_content),
        )

        safety_flags: dict[str, Any] = {
            "executed_code": False,
            "executed_sql": False,
            "connected_to_production": False,
            "used_uploaded_content": bool(cleaned_content),
        }

        try:
            if task_type in {"PYSPARK_ANALYSIS", "SQL_ANALYSIS", "LOG_ANALYSIS"}:
                mode_map: dict[str, str] = {
                    "PYSPARK_ANALYSIS": "pyspark",
                    "SQL_ANALYSIS": "sql",
                    "LOG_ANALYSIS": "log",
                }
                analyzer_name_map: dict[str, str] = {
                    "PYSPARK_ANALYSIS": "pyspark_analyzer",
                    "SQL_ANALYSIS": "sql_analyzer",
                    "LOG_ANALYSIS": "log_analyzer",
                }
                target_content = cleaned_content or cleaned_question
                extra_ctx = f"User question: {cleaned_question}" if cleaned_content else ""
                selected_dialect = dialect or _detect_sql_dialect(cleaned_question, target_content)

                analysis = self.analyze(
                    mode=mode_map[task_type],
                    content=target_content,
                    dialect=selected_dialect,
                    extra_context=extra_ctx,
                    model=model,
                )
                merged_meta = {**safety_flags, **analysis.metadata}
                duration = time.perf_counter() - start
                logger.info(
                    "Agent completed task_type=%s analyzer=%s duration=%.2fs",
                    task_type,
                    analyzer_name_map[task_type],
                    duration,
                )
                return AgentResponse(
                    task_type=task_type,
                    question=cleaned_question,
                    analyzer_used=analyzer_name_map[task_type],
                    summary=analysis.summary,
                    answer=analysis.llm_response,
                    static_findings=analysis.static_findings,
                    model=analysis.model,
                    duration_seconds=duration,
                    metadata=merged_meta,
                )

            client = self._get_llm_client()
            used_model = (model or client.model).strip()
            if task_type == "CODE_GENERATION":
                prompt = build_code_generation_prompt(cleaned_question, cleaned_content)
                system_instruction = get_system_instruction("code_generation")
                analyzer_used = "gemini_code_generation"
            elif task_type == "DOCUMENTATION":
                prompt = build_documentation_prompt(cleaned_question, cleaned_content)
                system_instruction = get_system_instruction("documentation")
                analyzer_used = "gemini_documentation"
            else:
                prompt = build_general_prompt(cleaned_question, cleaned_content)
                system_instruction = get_system_instruction("general")
                analyzer_used = "gemini_general"

            answer = client.generate(
                prompt=prompt,
                system_instruction=system_instruction,
                model=model,
            )
            duration = time.perf_counter() - start
            logger.info(
                "Agent completed task_type=%s analyzer=%s duration=%.2fs",
                task_type,
                analyzer_used,
                duration,
            )
            return AgentResponse(
                task_type=task_type,
                question=cleaned_question,
                analyzer_used=analyzer_used,
                summary=f"Completed {task_type} using `{used_model}`.",
                answer=answer,
                static_findings=[],
                model=used_model,
                duration_seconds=duration,
                metadata=safety_flags,
            )
        except (ConfigurationError, LLMAPIError, ValidationError, UnsupportedModeError):
            raise
        except Exception as exc:
            logger.exception("Unexpected error during run_agent task_type=%s", task_type)
            raise AgentError(f"Unexpected error during {task_type}: {exc}") from exc


def format_agent_response_as_markdown(response: AgentResponse) -> str:
    """Render an AgentResponse into a downloadable Markdown report."""
    lines = [
        f"# Data Engineering AI Assistant Report ({response.task_type})",
        "",
        f"- **Question:** {response.question}",
        f"- **Handler:** `{response.analyzer_used}`",
        f"- **Model:** `{response.model}`",
        f"- **Duration:** {response.duration_seconds:.2f}s",
        f"- **Static Findings:** {len(response.static_findings)}",
        "",
        "## Analysis Results",
        "",
        response.answer,
        "",
    ]

    structured = response.metadata.get("structured_findings")
    if isinstance(structured, list) and structured:
        lines.extend(["## Static Findings", ""])
        for item in structured:
            line = item.get("line")
            location = f" (line {line})" if line is not None else ""
            lines.extend(
                [
                    f"### [{item.get('severity', 'Low')}] {item.get('issue', item.get('rule', 'Finding'))}{location}",
                    f"- **Category:** {item.get('category', 'General')}",
                    f"- **Explanation:** {item.get('explanation', '')}",
                    f"- **Recommended solution:** {item.get('recommended_solution', '')}",
                    "- **Optimized code example:**",
                    "```python",
                    str(item.get("optimized_code", "")),
                    "```",
                    "",
                ]
            )
    elif response.static_findings:
        lines.extend(["## Static Findings", ""])
        for finding in response.static_findings:
            lines.append(f"- {finding.format_text()}")
        lines.append("")

    return "\n".join(lines)


def run_agent(
    question: str,
    uploaded_content: str | None = None,
    *,
    llm_client: GeminiClient | None = None,
    dialect: str | None = None,
    model: str | None = None,
    task_type: TaskType | None = None,
) -> AgentResponse:
    """Central entry point for the Data Engineering AI Agent.

    Understands the question, identifies the task type (one of ``TASK_TYPES``),
    selects the appropriate analyzer (or Gemini directly for general questions,
    code generation, and documentation), and returns a structured
    :class:`AgentResponse`.

    Never executes uploaded code or SQL and never connects to production systems.
    """
    agent = DataEngineeringAgent(llm_client=llm_client)
    return agent.run(
        question=question,
        uploaded_content=uploaded_content,
        dialect=dialect,
        model=model,
        task_type=task_type,
    )
