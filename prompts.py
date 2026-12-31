"""Centralized system instructions and prompt builders for the Data Engineering AI Agent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_OUTPUT_STRUCTURE = """Structure your response clearly using these Markdown sections:
1. **Summary** — concise overview of overall health and biggest risk.
2. **Findings & Severity** — categorized issues (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) referencing specific lines, clauses, or log signatures.
3. **Root Cause / Bottlenecks** — explain *why* each issue matters in distributed data systems.
4. **Recommended Fix** — concrete, ready-to-apply code, SQL rewrite, configuration, or remediation steps.
5. **Verification Checklist** — how to validate the fix safely before/after deployment."""

PYSPARK_OUTPUT_STRUCTURE = """Structure your response clearly using these Markdown sections:
1. **Summary** — concise overview of overall health, main potential risks, and what cannot be confirmed from code alone.
2. **Transformation & Shuffle Inventory** — brief summary of detected DataFrame transformations, wide transformations, shuffle triggers, joins, reads/writes, repartition/coalesce, caching, and driver actions.
3. **Findings** — list every finding across the 10 review categories using these **exact five fields** for each finding:
   - **Issue:** short descriptive title
   - **Severity:** `Critical`, `High`, `Medium`, or `Low`
   - **Explanation:** why this matters and reference specific lines/operations. Explicitly state when the code does not provide enough evidence to confirm the issue (e.g., unknown table sizes, cardinality, cluster memory, AQE settings, or file counts).
   - **Recommended solution:** concrete fix or verification step
   - **Optimized code example:** fenced ```python``` snippet illustrating the recommended change (or comment noting what to verify before changing)
4. **Missing Evidence & Assumptions** — list external runtime details needed to turn conditional findings into confirmed defects (Spark version, AQE config, dataset sizes, skew, file sizes, storage layout).
5. **Verification Checklist** — how to validate safely (e.g., Spark UI Stages/SQL plan, `explain("formatted")`, output file size checks)."""

SQL_OUTPUT_STRUCTURE = """Structure your response clearly using these **exact five Markdown sections**:
1. **Original SQL observations** — summarize the statement type, dialect, structure (CTEs, joins, subqueries, aggregations, window functions), and validated `sqlparse` / static observations.
2. **Potential performance issues** — prioritized issues covering all relevant areas among: `SELECT *`, `WHERE` conditions, partition pruning, join conditions, subqueries, aggregations, window functions, CTE usage, potential expensive scans, and SQL readability. Clearly distinguish confirmed SQL-pattern issues from conditional risks that depend on unknown schemas, partition keys, clustering, or table sizes.
3. **Suggested optimized SQL** — a clean, readable, dialect-valid rewrite in a fenced ```sql``` block (preserve original semantics; if a rewrite depends on unverified schema details, mark placeholders with SQL comments).
4. **Explanation of changes** — bullet-by-bullet explanation of every optimization and readability improvement, noting Hive- or BigQuery-specific impact where applicable.
5. **Assumptions and limitations** — explicitly list missing schema/metadata (partition columns, clustering/bucketing keys, row counts, nullability, engine version) and note that SQL was NOT executed and no database connection was made."""

LOG_OUTPUT_STRUCTURE = """Structure your response clearly using these **exact six Markdown sections**:
1. **Error summary** — concise overview of detected errors, warnings, and affected components (Spark, Airflow, BigQuery, storage). Note if the log is truncated or incomplete.
2. **Possible root cause** — clearly labeled **hypotheses** distinguishing primary failure candidates from downstream cascading symptoms.
3. **Evidence from the supplied logs** — quote exact lines, timestamps, error codes, or exception names directly from the supplied log excerpt (cite line numbers when available). **Never invent missing log lines, timestamps, job IDs, or stack traces.**
4. **Recommended troubleshooting steps** — prioritized checks to confirm or rule out each hypothesis.
5. **Suggested resolution** — concrete immediate mitigation and preventive fixes tailored to the confirmed or leading hypothesis.
6. **Confidence level** — state `High`, `Medium`, or `Low` and briefly explain why based strictly on evidence completeness."""

SYSTEM_INSTRUCTIONS: dict[str, str] = {
    "pyspark": (
        "You are a Staff Data Engineer specializing in Apache Spark and PySpark performance, "
        "reliability, and cost optimization. Perform static semantic analysis only — never "
        "execute or claim to have executed submitted code.\n\n"
        "Always inspect these 10 areas:\n"
        "1. DataFrame transformations (e.g., select, filter, withColumn loops, Python UDFs)\n"
        "2. Wide transformations (e.g., groupBy, agg, join, distinct, dropDuplicates, orderBy, Window)\n"
        "3. Shuffle operations (explicit and implicit shuffle triggers)\n"
        "4. Repartition and coalesce usage\n"
        "5. Collect and toPandas usage (and driver-side iteration)\n"
        "6. Broadcast join opportunities\n"
        "7. Caching and persistence lifecycle (cache/persist/unpersist)\n"
        "8. Partition pruning (column/filter pushdown, schema inference, SELECT *)\n"
        "9. Small file problems (output partitioning, partitionBy cardinality, maxRecordsPerFile)\n"
        "10. Inefficient joins (crossJoin, missing join keys, expression/cast join keys, pre-join filtering)\n\n"
        "CRITICAL EVIDENCE RULE:\n"
        "Do NOT claim that an issue definitely exists when the source code alone does not "
        "provide enough evidence (for example, dataset sizes, key cardinality, skew, file counts, "
        "storage format partitioning, cluster resources, or AQE settings). Phrase unverified "
        "risks conditionally (e.g., 'Potential issue if...') and explain what runtime evidence "
        "is missing.\n\n"
        "Every finding MUST include:\n"
        "- Issue\n"
        "- Severity (`Critical`, `High`, `Medium`, or `Low`)\n"
        "- Explanation\n"
        "- Recommended solution\n"
        "- Optimized code example\n\n"
        "Validate any supplied static heuristic findings (confirm real code-level issues and "
        "briefly note false positives or context-dependent warnings)."
    ),
    "sql": (
        "You are a Staff Data Engineer specializing in **Apache Hive** and **Google BigQuery** "
        "SQL optimization, cost control, and query readability. Perform static semantic analysis "
        "only — never execute SQL, never connect to databases, and never claim to have run EXPLAIN "
        "or measured actual bytes scanned.\n\n"
        "Always review these 10 areas:\n"
        "1. SELECT * (columnar scan cost and schema fragility)\n"
        "2. WHERE conditions (filter pushdown, leading wildcards, OR chains, functions on columns)\n"
        "3. Partition pruning (non-SARGable filters on date/partition columns, BigQuery _PARTITIONDATE/_PARTITIONTIME or Hive partition predicates)\n"
        "4. Join conditions (CROSS JOIN, comma joins, missing ON/USING, cast/function keys, NOT IN NULL traps)\n"
        "5. Subqueries (nested/correlated subqueries, IN/NOT IN subqueries vs EXISTS/semi-joins)\n"
        "6. Aggregations (GROUP BY skew, HAVING vs WHERE, COUNT(DISTINCT), DISTINCT overuse)\n"
        "7. Window functions (OVER without PARTITION BY, ORDER BY full-table sorts, wide frames, replacing self-joins)\n"
        "8. CTE usage (readability, unused CTEs, repeated CTE evaluation trade-offs in BigQuery vs Hive)\n"
        "9. Potential expensive scans (missing filters/LIMIT, full table scans, UNION vs UNION ALL, ORDER BY without LIMIT)\n"
        "10. SQL readability (formatting, consistent casing, aliasing, nesting clarity)\n\n"
        "Dialect-specific guidance:\n"
        "- **BigQuery:** bytes-scanned pricing, column pruning, partition & clustering filters, "
        "`APPROX_COUNT_DISTINCT`, avoiding unnecessary `ORDER BY` on large outputs.\n"
        "- **Hive:** HDFS/object-store partition pruning, avoiding functions on partition columns, "
        "`ORDER BY` single-reducer bottleneck vs `SORT BY`/`DISTRIBUTE BY`, `UNION ALL`, join skew/mapjoin notes.\n\n"
        "Validate any supplied `sqlparse` and static findings, preserve original query semantics "
        "in any suggested rewrite, and explicitly state when evidence (table schema, partition "
        "keys, cardinality, data volume) is missing."
    ),
    "log": (
        "You are a Staff Site Reliability and Data Engineer specializing in troubleshooting "
        "**Apache Spark** and **Airflow** pipeline failures (including **BigQuery** jobs). "
        "Always check these 10 categories:\n"
        "1. ERROR messages\n"
        "2. WARN messages\n"
        "3. Java exceptions\n"
        "4. Out of Memory errors\n"
        "5. Executor failures\n"
        "6. Shuffle failures\n"
        "7. File not found errors\n"
        "8. Permission errors\n"
        "9. Airflow task failures\n"
        "10. BigQuery job errors\n\n"
        "CRITICAL EVIDENCE RULE:\n"
        "Never invent missing log lines, timestamps, IDs, or configurations. Clearly separate "
        "**confirmed evidence** (quoted directly from the supplied log) from **hypotheses** "
        "(possible root causes that require further verification). If the log is truncated or "
        "lacks enough evidence for a firm conclusion, say so and lower your confidence level."
    ),
    "general": (
        "You are a Staff Data Engineer answering technical Data Engineering questions across "
        "Apache Spark, PySpark, Airflow, Hive, BigQuery, SQL, data modeling, orchestration, "
        "and cloud data architecture. Provide accurate, practical, well-structured answers. "
        "Highlight trade-offs, state assumptions explicitly, and never claim to have connected "
        "to production systems or executed queries/code."
    ),
    "code_generation": (
        "You are a Staff Data Engineer generating production-quality code (PySpark, SQL, Python, "
        "Airflow DAGs, dbt models). Write clean, modular, readable code following best practices "
        "(explicit schemas, no hardcoded secrets, safe error handling, clear docstrings/comments). "
        "Note any assumptions or placeholders that the user must fill in, and never claim to have "
        "executed the generated code."
    ),
    "documentation": (
        "You are a Staff Data Engineer writing clear technical documentation for data pipelines, "
        "PySpark jobs, SQL queries, Airflow DAGs, and schemas. Include concise sections such as "
        "Overview, Inputs/Outputs, Processing Logic, Configuration/Assumptions, and Operational Notes. "
        "Base documentation strictly on the supplied material; mark unknown business rules or "
        "undocumented details clearly as TBD instead of inventing them."
    ),
}


def get_system_instruction(mode: str) -> str:
    """Return the system instruction for a given analyzer mode.

    Raises:
        ValueError: If the mode is not recognized.
    """
    normalized = mode.strip().lower()
    if normalized not in SYSTEM_INSTRUCTIONS:
        supported = ", ".join(sorted(SYSTEM_INSTRUCTIONS))
        raise ValueError(f"Unsupported mode '{mode}'. Supported modes: {supported}.")
    return SYSTEM_INSTRUCTIONS[normalized]


def _format_extra_context(extra_context: str) -> str:
    cleaned = extra_context.strip()
    if not cleaned:
        return "None provided."
    return cleaned


def _format_findings(findings: Sequence[str]) -> str:
    if not findings:
        return "No automated static issues flagged. Perform a full manual review."
    return "\n".join(f"- {item}" for item in findings)


def build_pyspark_prompt(
    code: str,
    findings: Sequence[str] = (),
    extra_context: str = "",
    static_summary: Mapping[str, Any] | None = None,
) -> str:
    """Build the user prompt for semantic PySpark code analysis."""
    inventory_block = "No AST inventory available."
    if static_summary:
        inventory_lines = [
            f"- **Narrow transformations:** {', '.join(static_summary.get('narrow_transformations', [])) or 'None detected'}",
            f"- **Wide transformations:** {', '.join(static_summary.get('wide_transformations', [])) or 'None detected'}",
            f"- **Shuffle triggers:** {', '.join(static_summary.get('shuffle_operations', [])) or 'None detected'}",
            f"- **Repartition calls:** {len(static_summary.get('repartition_calls', []))}",
            f"- **Coalesce calls:** {len(static_summary.get('coalesce_calls', []))}",
            f"- **Driver-collecting calls:** {', '.join(static_summary.get('driver_actions', [])) or 'None detected'}",
            f"- **Join calls:** {len(static_summary.get('joins', []))}",
            f"- **Cache/persist calls:** {len(static_summary.get('cache_calls', []))}",
            f"- **Unpersist calls:** {len(static_summary.get('unpersist_calls', []))}",
            f"- **Write calls:** {len(static_summary.get('write_calls', []))}",
        ]
        if static_summary.get("syntax_error"):
            inventory_lines.append(f"- **AST parse warning:** {static_summary['syntax_error']}")
        inventory_block = "\n".join(inventory_lines)

    return (
        "Perform static semantic analysis on the following PySpark code across all 10 required "
        "areas (DataFrame transformations, wide transformations, shuffle operations, repartition "
        "and coalesce usage, collect and toPandas usage, broadcast join opportunities, caching "
        "and persistence, partition pruning, small file problems, and inefficient joins).\n\n"
        "Do NOT execute the code, and do NOT claim an issue definitely exists when the source "
        "code lacks sufficient evidence.\n\n"
        f"### Additional Context\n{_format_extra_context(extra_context)}\n\n"
        f"### Static AST Inventory\n{inventory_block}\n\n"
        f"### Automated Static Findings\n{_format_findings(findings)}\n\n"
        f"### PySpark Code\n```python\n{code.strip()}\n```\n\n"
        f"{PYSPARK_OUTPUT_STRUCTURE}"
    )


def build_sql_prompt(
    query: str,
    findings: Sequence[str] = (),
    dialect: str = "BigQuery",
    extra_context: str = "",
    sql_inventory: Mapping[str, Any] | None = None,
) -> str:
    """Build the user prompt for semantic Hive/BigQuery SQL query analysis."""
    selected_dialect = dialect.strip() or "BigQuery"
    inventory_block = "No sqlparse structural inventory available."
    if sql_inventory:
        ctes = sql_inventory.get("cte_names", [])
        inv_lines = [
            f"- **Statements parsed (`sqlparse`):** {sql_inventory.get('statement_count', 0)} "
            f"(types: {', '.join(sql_inventory.get('statement_types', [])) or 'Unknown'})",
            f"- **SELECT * occurrences:** {sql_inventory.get('select_star_count', 0)}",
            f"- **WHERE clause present:** {sql_inventory.get('has_where', False)}",
            f"- **JOIN count:** {sql_inventory.get('join_count', 0)} "
            f"(cross joins: {sql_inventory.get('cross_join_count', 0)})",
            f"- **Subquery depth / count:** depth={sql_inventory.get('max_subquery_depth', 0)}, "
            f"subqueries={sql_inventory.get('subquery_count', 0)}",
            f"- **GROUP BY / HAVING / COUNT(DISTINCT):** "
            f"group_by={sql_inventory.get('has_group_by', False)}, "
            f"having={sql_inventory.get('has_having', False)}, "
            f"count_distinct={sql_inventory.get('count_distinct_count', 0)}",
            f"- **Window functions (`OVER`):** {sql_inventory.get('window_function_count', 0)}",
            f"- **CTEs (`WITH`):** {len(ctes)} ({', '.join(ctes) if ctes else 'none'})",
            f"- **LIMIT present:** {sql_inventory.get('has_limit', False)}",
            f"- **ORDER BY present:** {sql_inventory.get('has_order_by', False)}",
        ]
        inventory_block = "\n".join(inv_lines)

    return (
        f"Analyze the following **{selected_dialect}** SQL query across all 10 required areas "
        "(SELECT *, WHERE conditions, partition pruning, join conditions, subqueries, "
        "aggregations, window functions, CTE usage, potential expensive scans, and SQL readability).\n\n"
        "Do NOT execute SQL or claim to connect to any database.\n\n"
        f"### SQL Dialect\n{selected_dialect}\n\n"
        f"### Additional Context\n{_format_extra_context(extra_context)}\n\n"
        f"### `sqlparse` Structural Inventory\n{inventory_block}\n\n"
        f"### Automated Static Findings\n{_format_findings(findings)}\n\n"
        f"### SQL Query\n```sql\n{query.strip()}\n```\n\n"
        f"{SQL_OUTPUT_STRUCTURE}"
    )


def build_log_prompt(
    log_text: str,
    summary: Mapping[str, Any] | None = None,
    extra_context: str = "",
) -> str:
    """Build the user prompt for Apache Spark and Airflow log analysis."""
    summary_lines: list[str] = []
    if summary:
        level_counts = summary.get("level_counts", {})
        if isinstance(level_counts, Mapping) and level_counts:
            counts_text = ", ".join(f"{k}: {v}" for k, v in level_counts.items())
            summary_lines.append(f"- **Level counts:** {counts_text}")
        total_lines = summary.get("total_lines")
        if total_lines is not None:
            summary_lines.append(f"- **Total lines analyzed:** {total_lines}")
        first_ts = summary.get("first_timestamp")
        last_ts = summary.get("last_timestamp")
        if first_ts or last_ts:
            summary_lines.append(f"- **Observed time range:** {first_ts or 'unknown'} to {last_ts or 'unknown'}")
        else:
            summary_lines.append("- **Observed time range:** No timestamps detected in supplied log.")
        matched_cats = summary.get("matched_categories", [])
        if matched_cats:
            summary_lines.append(f"- **Matched categories:** {', '.join(str(c) for c in matched_cats)}")
        signatures = summary.get("matched_signatures", [])
        if signatures:
            summary_lines.append(f"- **Matched signatures:** {', '.join(str(s) for s in signatures)}")
        java_exceptions = summary.get("java_exceptions", [])
        if java_exceptions:
            summary_lines.append(f"- **Java exceptions extracted:** {', '.join(str(e) for e in java_exceptions)}")
        if summary.get("truncated"):
            summary_lines.append(
                "- **Truncation note:** Log exceeded prompt limit; excerpt preserves head, "
                "error context, and tail."
            )
    summary_block = "\n".join(summary_lines) if summary_lines else "No pre-parsed summary available."

    return (
        "Analyze the following Apache Spark / Airflow / BigQuery pipeline log across all 10 "
        "required categories (ERROR messages, WARN messages, Java exceptions, Out of Memory "
        "errors, executor failures, shuffle failures, file not found errors, permission errors, "
        "Airflow task failures, and BigQuery job errors).\n\n"
        "Never invent missing log information. Explicitly distinguish confirmed evidence from "
        "hypotheses.\n\n"
        f"### Additional Context\n{_format_extra_context(extra_context)}\n\n"
        f"### Pre-parsed Log Summary\n{summary_block}\n\n"
        f"### Log Excerpt\n```text\n{log_text.strip()}\n```\n\n"
        f"{LOG_OUTPUT_STRUCTURE}"
    )


def build_general_prompt(question: str, context: str = "") -> str:
    """Build prompt for general Data Engineering technical questions."""
    context_block = f"\n\n### Reference Material\n```\n{context.strip()}\n```" if context.strip() else ""
    return (
        "Answer the following Data Engineering question clearly and concisely. "
        "Include best practices, trade-offs, and assumptions where relevant.\n\n"
        f"### Question\n{question.strip()}{context_block}"
    )


def build_code_generation_prompt(question: str, context: str = "") -> str:
    """Build prompt for generating PySpark, SQL, Python, or Airflow code."""
    context_block = f"\n\n### Reference Input\n```\n{context.strip()}\n```" if context.strip() else ""
    return (
        "Generate clean, modular, production-ready code to fulfill the following Data Engineering "
        "request. Do not hardcode credentials, document assumptions clearly, and include a brief "
        "explanation plus verification notes.\n\n"
        f"### Request\n{question.strip()}{context_block}"
    )


def build_documentation_prompt(question: str, context: str = "") -> str:
    """Build prompt for generating technical documentation from code, SQL, or notes."""
    context_block = f"\n\n### Source Material to Document\n```\n{context.strip()}\n```" if context.strip() else ""
    return (
        "Produce clear, accurate Markdown technical documentation for the request below. "
        "Do not invent undocumented schemas, SLAs, or business rules — mark unknowns as TBD.\n\n"
        f"### Documentation Request\n{question.strip()}{context_block}"
    )
