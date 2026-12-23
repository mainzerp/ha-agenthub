"""Trace span and trace summary CRUD."""

from __future__ import annotations

import contextlib
import json
import re
import sys
from datetime import date, timedelta
from typing import Any

from app.db.schema import get_db_read, get_db_write

# Device ids per ``activity_by_device`` statement (well below SQLite's bound-parameter limit).
_ACTIVITY_DEVICE_CHUNK = 500


class TraceDateValidationError(ValueError):
    """An exact date-only trace bound is invalid or cannot be advanced."""


def parse_trace_date_bounds(date_from: str | None, date_to: str | None) -> tuple[str, str | None]:
    """Validate UTC calendar dates; retain legacy text comparison otherwise."""
    upper_operator = "<="
    upper_operand = date_to
    for name, value in (("from", date_from), ("to", date_to)):
        if value and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            try:
                parsed = date.fromisoformat(value)
                if name == "to":
                    upper_operand = (parsed + timedelta(days=1)).isoformat()
                    upper_operator = "<"
            except (ValueError, OverflowError) as exc:
                raise TraceDateValidationError(f"Invalid date-only {name} bound: {value}") from exc
    return upper_operator, upper_operand


def _build_trace_predicates(
    search: str | None = None,
    agent: str | None = None,
    label: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> tuple[str, list[Any]]:
    """Build identical bound predicates for list, count, and export."""
    upper_operator, upper_operand = parse_trace_date_bounds(date_from, date_to)
    conditions: list[str] = []
    params: list[Any] = []
    if search:
        conditions.append("(user_input LIKE ? OR conversation_id LIKE ? OR user_name LIKE ?)")
        params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])
    if agent:
        conditions.append("routing_agent = ?")
        params.append(agent)
    if label:
        conditions.append("label = ?")
        params.append(label)
    if date_from:
        conditions.append("created_at >= ?")
        params.append(date_from)
    if date_to:
        conditions.append(f"created_at {upper_operator} ?")
        params.append(upper_operand)
    return (f"WHERE {' AND '.join(conditions)}" if conditions else ""), params


class TraceSpanRepository:
    """CRUD for trace span data."""

    @staticmethod
    async def insert(
        trace_id: str,
        span_name: str,
        start_time: str,
        duration_ms: float,
        agent_id: str | None = None,
        parent_span: str | None = None,
        status: str = "ok",
        metadata: dict | None = None,
        end_time: str | None = None,
    ) -> int:
        async with get_db_write() as db:
            cursor = await db.execute(
                "INSERT INTO trace_spans "
                "(trace_id, span_name, agent_id, parent_span, start_time, "
                "end_time, duration_ms, status, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace_id,
                    span_name,
                    agent_id,
                    parent_span,
                    start_time,
                    end_time,
                    duration_ms,
                    status,
                    json.dumps(metadata) if metadata else None,
                ),
            )
            return cursor.lastrowid or 0

    @staticmethod
    async def insert_batch(spans: list[dict[str, Any]]) -> None:
        async with get_db_write() as db:
            for span in spans:
                meta = dict(span.get("metadata") or {})
                if span.get("span_id"):
                    meta["span_id"] = span["span_id"]
                await db.execute(
                    "INSERT INTO trace_spans "
                    "(trace_id, span_name, agent_id, parent_span, start_time, "
                    "end_time, duration_ms, status, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        span["trace_id"],
                        span["span_name"],
                        span.get("agent_id"),
                        span.get("parent_span"),
                        span["start_time"],
                        span.get("end_time"),
                        span["duration_ms"],
                        span.get("status", "ok"),
                        json.dumps(meta) if meta else None,
                    ),
                )

    @staticmethod
    async def list_traces(page: int = 1, per_page: int = 50) -> list[dict[str, Any]]:
        offset = (page - 1) * per_page
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT trace_id, MIN(start_time) as start_time, "
                "COUNT(*) as span_count, "
                "SUM(duration_ms) as total_duration_ms, "
                "GROUP_CONCAT(DISTINCT agent_id) as agents "
                "FROM trace_spans GROUP BY trace_id "
                "ORDER BY start_time DESC LIMIT ? OFFSET ?",
                (per_page, offset),
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def get_trace_spans(trace_id: str) -> list[dict[str, Any]]:
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT * FROM trace_spans WHERE trace_id = ? ORDER BY start_time",
                (trace_id,),
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            for row in rows:
                if row.get("metadata"):
                    row["metadata"] = json.loads(row["metadata"])
            return rows

    @staticmethod
    async def count_traces() -> int:
        async with get_db_read() as db:
            cursor = await db.execute("SELECT COUNT(DISTINCT trace_id) FROM trace_spans")
            row = await cursor.fetchone()
            assert row is not None
            return row[0]

    @staticmethod
    async def recent_dispatch_agents(
        span_names: list[str],
        excluded_ids: list[str],
        days: int = 30,
        limit: int = 64,
    ) -> list[dict[str, Any]]:
        """Return distinct agent ids of recent dispatch spans, most recent first.

        Read-only and bounded: restricted to the last ``days`` days through the
        ``created_at`` index and capped by ``limit``. Each row carries
        ``agent_id`` and ``last_used`` (the latest span ``start_time``).
        """
        if not span_names:
            return []
        name_marks = ",".join("?" for _ in span_names)
        params: list[Any] = [f"-{int(days)} days", *span_names]
        excluded_sql = ""
        if excluded_ids:
            excluded_sql = f" AND agent_id NOT IN ({','.join('?' for _ in excluded_ids)})"
            params.extend(excluded_ids)
        params.append(int(limit))
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT agent_id, MAX(start_time) AS last_used FROM trace_spans "
                f"WHERE created_at >= datetime('now', ?) AND span_name IN ({name_marks}) "
                f"AND agent_id IS NOT NULL AND agent_id != ''{excluded_sql} "
                "GROUP BY agent_id ORDER BY last_used DESC LIMIT ?",
                params,
            )
            return [dict(row) for row in await cursor.fetchall()]

    @staticmethod
    async def cleanup_old(days: int = 30) -> int:
        async with get_db_write() as db:
            cursor = await db.execute(
                "DELETE FROM trace_spans WHERE created_at < datetime('now', ?)",
                (f"-{days} days",),
            )
            return cursor.rowcount


class TraceSummaryRepository:
    """CRUD for trace summary records."""

    @staticmethod
    async def create(data: dict[str, Any]) -> None:
        agents = data.get("agents")
        if isinstance(agents, (list, dict)):
            agents = json.dumps(agents)
        agent_instructions = data.get("agent_instructions")
        if isinstance(agent_instructions, (list, dict)):
            agent_instructions = json.dumps(agent_instructions)
        conversation_turns = data.get("conversation_turns")
        if isinstance(conversation_turns, list):
            conversation_turns = json.dumps(conversation_turns)
        async with get_db_write() as db:
            await db.execute(
                "INSERT INTO trace_summary "
                "(trace_id, conversation_id, user_input, final_response, "
                "agents, total_duration_ms, label, source, routing_agent, "
                "routing_confidence, routing_duration_ms, routing_reasoning, "
                "agent_instructions, conversation_turns, "
                "device_id, area_id, device_name, area_name, voice_followup, cache_hit_type, "
                "user_name, identity_source, user_name_source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    data.get("trace_id"),
                    data.get("conversation_id"),
                    data.get("user_input"),
                    data.get("final_response"),
                    agents,
                    data.get("total_duration_ms"),
                    data.get("label"),
                    data.get("source"),
                    data.get("routing_agent"),
                    data.get("routing_confidence"),
                    data.get("routing_duration_ms"),
                    data.get("routing_reasoning"),
                    agent_instructions,
                    conversation_turns,
                    data.get("device_id"),
                    data.get("area_id"),
                    data.get("device_name"),
                    data.get("area_name"),
                    data.get("voice_followup"),
                    data.get("cache_hit_type"),
                    data.get("user_name"),
                    data.get("identity_source"),
                    data.get("user_name_source"),
                ),
            )

    @staticmethod
    async def list_filtered(
        search: str | None = None,
        agent: str | None = None,
        label: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        page: int = 1,
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        where, params = _build_trace_predicates(search, agent, label, date_from, date_to)
        offset = (page - 1) * per_page
        params.extend([per_page, offset])

        async with get_db_read() as db:
            cursor = await db.execute(
                f"SELECT * FROM trace_summary {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params,
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            for row in rows:
                if row.get("agents"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["agents"] = json.loads(row["agents"])
                if row.get("agent_instructions"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["agent_instructions"] = json.loads(row["agent_instructions"])
                if row.get("conversation_turns"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["conversation_turns"] = json.loads(row["conversation_turns"])
                if row.get("verbatim_terms"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["verbatim_terms"] = json.loads(row["verbatim_terms"])
            return rows

    @staticmethod
    async def count_filtered(
        search: str | None = None,
        agent: str | None = None,
        label: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> int:
        where, params = _build_trace_predicates(search, agent, label, date_from, date_to)
        async with get_db_read() as db:
            cursor = await db.execute(
                f"SELECT COUNT(*) FROM trace_summary {where}",
                params,
            )
            row = await cursor.fetchone()
            assert row is not None
            return row[0]

    @staticmethod
    async def get(trace_id: str) -> dict[str, Any] | None:
        async with get_db_read() as db:
            cursor = await db.execute("SELECT * FROM trace_summary WHERE trace_id = ?", (trace_id,))
            row = await cursor.fetchone()
            if row is None:
                return None
            result = dict(row)
            if result.get("agents"):
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    result["agents"] = json.loads(result["agents"])
            if result.get("agent_instructions"):
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    result["agent_instructions"] = json.loads(result["agent_instructions"])
            if result.get("conversation_turns"):
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    result["conversation_turns"] = json.loads(result["conversation_turns"])
            if result.get("verbatim_terms"):
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    result["verbatim_terms"] = json.loads(result["verbatim_terms"])
            return result

    @staticmethod
    async def update_label(trace_id: str, label: str | None) -> None:
        async with get_db_write() as db:
            await db.execute(
                "UPDATE trace_summary SET label = ? WHERE trace_id = ?",
                (label, trace_id),
            )

    @staticmethod
    async def list_labels() -> list[str]:
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT DISTINCT label FROM trace_summary WHERE label IS NOT NULL AND label != '' ORDER BY label"
            )
            return [row[0] for row in await cursor.fetchall()]

    @staticmethod
    async def list_agents() -> list[str]:
        async with get_db_read() as db:
            cursor = await db.execute(
                "SELECT DISTINCT routing_agent FROM trace_summary "
                "WHERE routing_agent IS NOT NULL AND routing_agent != '' "
                "ORDER BY routing_agent"
            )
            agents = [row[0] for row in await cursor.fetchall()]
            if "orchestrator" not in agents and agents:
                agents.insert(0, "orchestrator")
            return agents

    @staticmethod
    async def export_filtered(
        search: str | None = None,
        agent: str | None = None,
        label: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        where, params = _build_trace_predicates(search, agent, label, date_from, date_to)
        params.append(10000)

        async with get_db_read() as db:
            cursor = await db.execute(
                f"SELECT * FROM trace_summary {where} ORDER BY created_at DESC LIMIT ?",
                params,
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            for row in rows:
                if row.get("agents"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["agents"] = json.loads(row["agents"])
                if row.get("agent_instructions"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["agent_instructions"] = json.loads(row["agent_instructions"])
                if row.get("verbatim_terms"):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        row["verbatim_terms"] = json.loads(row["verbatim_terms"])
            return rows

    @staticmethod
    async def cleanup_old(days: int = 30) -> int:
        async with get_db_write() as db:
            cursor = await db.execute(
                "DELETE FROM trace_summary WHERE created_at < datetime('now', ?)",
                (f"-{days} days",),
            )
            return cursor.rowcount

    @staticmethod
    async def update_duration(trace_id: str, duration_ms: float) -> None:
        async with get_db_write() as db:
            await db.execute(
                "UPDATE trace_summary SET total_duration_ms = ? WHERE trace_id = ?",
                (duration_ms, trace_id),
            )

    @staticmethod
    async def speaker_results_by_device(device_ids: list[str], days: int = 7) -> dict[str, dict[str, int]]:
        """Count the last valid speaker result per HA trace, including only devices with results.

        Only a shared trace ID establishes the origin. Enrollment, missing data and
        malformed metadata provide no evidence of an identification attempt.
        """
        wanted = sorted({d for d in device_ids if isinstance(d, str) and d})
        results: dict[str, dict[str, int]] = {}
        window = f"-{int(days)} days"
        async with get_db_read() as db:
            for start in range(0, len(wanted), _ACTIVITY_DEVICE_CHUNK):
                chunk = wanted[start : start + _ACTIVITY_DEVICE_CHUNK]
                marks = ",".join("?" * len(chunk))
                cursor = await db.execute(
                    f"""
                    WITH outcomes AS (
                        SELECT t.device_id, t.trace_id, s.id,
                               CASE WHEN json_valid(s.metadata) THEN json_extract(s.metadata, '$.status') END AS result
                        FROM trace_summary t JOIN trace_spans s ON s.trace_id = t.trace_id
                        WHERE t.source = 'ha' AND t.created_at >= datetime('now', ?)
                          AND t.device_id IN ({marks}) AND t.trace_id != ''
                          AND s.span_name = 'speaker_id' AND s.agent_id = 'orchestrator'
                    ), ranked AS (
                        SELECT device_id, result, ROW_NUMBER() OVER (PARTITION BY trace_id ORDER BY id DESC) AS recency
                        FROM outcomes
                        WHERE result IN ('identified', 'unknown', 'too_short', 'timeout', 'no_profiles',
                                         'disabled', 'unavailable', 'unsupported_audio', 'error', 'discarded')
                    )
                    SELECT device_id, result, COUNT(*) FROM ranked WHERE recency = 1 GROUP BY device_id, result
                    """,
                    (window, *chunk),
                )
                for device_id, status, count in await cursor.fetchall():
                    counts = results.setdefault(
                        device_id, dict.fromkeys(("identified", "unknown", "too_short", "timeout", "other"), 0)
                    )
                    counts[status if status in counts else "other"] += count
        return results

    @staticmethod
    async def activity_by_device(device_ids: list[str], days: int = 7) -> dict[str, dict[str, Any]]:
        """Return recent turn activity per originating device.

        The time window on the indexed ``created_at`` column is applied first;
        only devices with at least one turn in the window appear in the result.
        Each value holds ``last_at`` (raw stored ``created_at``, UTC),
        ``last_duration_ms`` (``total_duration_ms`` of that newest turn, or
        None), ``turns`` (turn count in the window) and ``agenthub``
        (sample count and nearest-rank percentiles of valid trace durations).
        Missing durations still count as turns, including the newest one.
        """
        wanted = sorted({d for d in device_ids if isinstance(d, str) and d})
        result: dict[str, dict[str, Any]] = {}
        window = f"-{int(days)} days"
        async with get_db_read() as db:
            for start in range(0, len(wanted), _ACTIVITY_DEVICE_CHUNK):
                chunk = wanted[start : start + _ACTIVITY_DEVICE_CHUNK]
                marks = ",".join("?" * len(chunk))
                cursor = await db.execute(
                    f"""
                    WITH recent AS (
                        SELECT device_id, created_at, id,
                               CASE WHEN total_duration_ms BETWEEN 0 AND ? THEN total_duration_ms END AS ms
                        FROM trace_summary
                        WHERE created_at >= datetime('now', ?) AND device_id IN ({marks})
                    ), ranked AS (
                        SELECT device_id, created_at, ms,
                               ROW_NUMBER() OVER (PARTITION BY device_id ORDER BY created_at DESC, id DESC) AS recency,
                               ROW_NUMBER() OVER (PARTITION BY device_id ORDER BY ms NULLS LAST) AS position,
                               COUNT(ms) OVER (PARTITION BY device_id) AS samples
                        FROM recent
                    )
                    SELECT device_id, MAX(created_at), MAX(CASE WHEN recency = 1 THEN ms END), COUNT(*), samples,
                           MAX(CASE WHEN position = (50 * samples + 99) / 100 THEN ms END),
                           MAX(CASE WHEN position = (95 * samples + 99) / 100 THEN ms END)
                    FROM ranked
                    GROUP BY device_id, samples
                    """,
                    (sys.float_info.max, window, *chunk),
                )
                for row in await cursor.fetchall():
                    duration = row[2]
                    result[row[0]] = {
                        "last_at": row[1],
                        "last_duration_ms": float(duration) if isinstance(duration, (int, float)) else None,
                        "turns": int(row[3]),
                        "agenthub": {"samples": row[4], "p50_ms": row[5], "p95_ms": row[6]},
                    }
        return result
