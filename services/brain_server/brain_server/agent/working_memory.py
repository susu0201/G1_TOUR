"""Thread-safe task and session working memory store for the ReAct agent."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import uuid

from .autonomy_policy import DEFAULT_AUTONOMY_LEVEL

VALID_TASK_STATUSES: Tuple[str, ...] = (
    "running",
    "completed",
    "cancelled",
    "failed",
    "blocked",
)


@dataclass
class TaskState:
    """Execution state and trace log for a single ReAct agent task."""

    task_id: str
    session_id: str
    goal: str
    status: str = "running"
    autonomy_level: str = DEFAULT_AUTONOMY_LEVEL
    subgoals: List[Dict[str, Any]] = field(default_factory=list)
    trace_events: List[Dict[str, Any]] = field(default_factory=list)
    started_ts: float = field(default_factory=time.time)
    ended_ts: Optional[float] = None
    final_reply: str = ""
    generation: int = 0
    trace_id: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        """Return a thread-safe serializable snapshot without cancel_event."""
        with self._lock:
            return {
                "task_id": self.task_id,
                "session_id": self.session_id,
                "goal": self.goal,
                "status": self.status,
                "autonomy_level": self.autonomy_level,
                "generation": int(self.generation),
                "trace_id": str(self.trace_id),
                "subgoals": [dict(sg) for sg in self.subgoals],
                "trace_events": [dict(ev) for ev in self.trace_events],
                "started_ts": self.started_ts,
                "ended_ts": self.ended_ts,
                "final_reply": self.final_reply,
            }


@dataclass
class SessionMemory:
    """Short-term conversational and spatial exploration memory for a session."""

    session_id: str
    turns: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=10))
    explored_angles: List[float] = field(default_factory=list)
    explored_rooms: List[str] = field(default_factory=list)
    failed_targets: List[str] = field(default_factory=list)
    last_active_ts: float = field(default_factory=time.time)


class WorkingMemoryStore:
    """Bounded, TTL-pruned working memory managing sessions and agent tasks."""

    def __init__(self, max_sessions: int = 64, ttl_s: float = 1800.0) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.ttl_s = max(0.0, float(ttl_s))
        self._lock = threading.RLock()
        self._sessions: Dict[str, SessionMemory] = {}
        self._tasks: Dict[str, TaskState] = {}
        self._session_generations: Dict[str, int] = {}
        self._max_tasks = max(64, self.max_sessions * 2)

    @staticmethod
    def _normalize_session_id(session_id: str) -> str:
        return str(session_id or "default").strip() or "default"

    def _prune_sessions_locked(self, now: float) -> None:
        if self.ttl_s > 0.0:
            expired = [
                sid for sid, sess in self._sessions.items()
                if (now - sess.last_active_ts) > self.ttl_s
            ]
            for sid in expired:
                self._sessions.pop(sid, None)

        while len(self._sessions) > self.max_sessions:
            oldest_sid = min(
                self._sessions.keys(),
                key=lambda sid: self._sessions[sid].last_active_ts,
            )
            self._sessions.pop(oldest_sid, None)

    def _get_or_create_session_locked(self, session_id: str, now: float) -> SessionMemory:
        sid = self._normalize_session_id(session_id)
        self._prune_sessions_locked(now)
        sess = self._sessions.get(sid)
        if sess is None:
            if len(self._sessions) >= self.max_sessions:
                oldest_sid = min(
                    self._sessions.keys(),
                    key=lambda k: self._sessions[k].last_active_ts,
                )
                self._sessions.pop(oldest_sid, None)
            sess = SessionMemory(session_id=sid, last_active_ts=now)
            self._sessions[sid] = sess
        else:
            sess.last_active_ts = now
        return sess

    def _prune_tasks_locked(self) -> None:
        if len(self._tasks) <= self._max_tasks:
            return
        for tid in list(self._tasks.keys()):
            if len(self._tasks) <= self._max_tasks:
                break
            if self._tasks[tid].status != "running":
                self._tasks.pop(tid, None)

    def record_turn(self, session_id: str, role: str, text: str) -> None:
        """Append a user or assistant turn to session memory."""
        clean_role = str(role or "user").strip()
        if clean_role not in ("user", "assistant"):
            raise ValueError(f"Invalid turn role {role!r}; expected 'user' or 'assistant'")
        now = time.time()
        with self._lock:
            sess = self._get_or_create_session_locked(session_id, now)
            sess.turns.append({"role": clean_role, "text": str(text or ""), "ts": now})

    def get_recent_turns(self, session_id: str, limit: int = 6) -> List[Dict[str, str]]:
        """Return up to `limit` most recent conversation turns for the session."""
        if limit <= 0:
            return []
        sid = self._normalize_session_id(session_id)
        now = time.time()
        with self._lock:
            self._prune_sessions_locked(now)
            sess = self._sessions.get(sid)
            if sess is None:
                return []
            recent = list(sess.turns)[-limit:]
            return [{"role": str(t["role"]), "text": str(t["text"])} for t in recent]

    def get_session(self, session_id: str) -> Optional[SessionMemory]:
        """Return the active SessionMemory if present and unexpired."""
        sid = self._normalize_session_id(session_id)
        now = time.time()
        with self._lock:
            self._prune_sessions_locked(now)
            return self._sessions.get(sid)

    def is_current_generation(self, session_id: str, generation: int) -> bool:
        sid = self._normalize_session_id(session_id)
        with self._lock:
            return int(self._session_generations.get(sid, 0)) == int(generation)

    def create_task(
        self,
        session_id: str,
        goal: str,
        autonomy_level: str,
        subgoals: Optional[List[Dict[str, Any]]] = None,
        *,
        trace_id: str = "",
    ) -> TaskState:
        """Create and register a new TaskState in working memory, superseding older running tasks."""
        now = time.time()
        sid = self._normalize_session_id(session_id)
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        with self._lock:
            gen = int(self._session_generations.get(sid, 0)) + 1
            self._session_generations[sid] = gen
            for prev in self._tasks.values():
                if prev.session_id == sid and prev.status == "running":
                    prev.cancel_event.set()
            task = TaskState(
                task_id=task_id,
                session_id=sid,
                goal=str(goal or ""),
                status="running",
                autonomy_level=str(autonomy_level or DEFAULT_AUTONOMY_LEVEL),
                subgoals=[dict(sg) for sg in (subgoals or [])],
                started_ts=now,
                generation=gen,
                trace_id=str(trace_id or ""),
            )
            self._get_or_create_session_locked(sid, now)
            self._tasks[task_id] = task
            self._prune_tasks_locked()
        return task

    def append_event(self, task_id: str, event: Dict[str, Any]) -> None:
        """Append a trace event to a tracked task."""
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return
        ev = dict(event)
        ev.setdefault("ts", time.time())
        with task._lock:
            task.trace_events.append(ev)

    def update_subgoals(self, task_id: str, subgoals: List[Dict[str, Any]]) -> None:
        """Replace the subgoals list on a tracked task thread-safely."""
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return
        copied = [dict(sg) for sg in subgoals]
        with task._lock:
            task.subgoals = copied

    def finish_task(self, task_id: str, status: str, final_reply: str = "") -> Optional[TaskState]:
        """Mark a task terminal with status and final reply."""
        if status not in VALID_TASK_STATUSES or status == "running":
            raise ValueError(f"Invalid terminal task status {status!r}")
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return None
        now = time.time()
        with task._lock:
            task.status = status
            task.final_reply = str(final_reply or "")
            task.ended_ts = now
            if status == "cancelled":
                task.cancel_event.set()
        return task

    def cancel_task(self, task_id: str = "") -> Optional[TaskState]:
        """Cancel a specific task, or all running tasks when task_id is empty."""
        now = time.time()
        with self._lock:
            if task_id:
                task = self._tasks.get(task_id)
                if task is None:
                    return None
                targets = [task]
            else:
                targets = [
                    t for t in self._tasks.values()
                    if t.status == "running" and not t.cancel_event.is_set()
                ]
        last_cancelled: Optional[TaskState] = None
        for task in targets:
            with task._lock:
                task.cancel_event.set()
                if task.status == "running":
                    task.status = "cancelled"
                    task.ended_ts = now
            last_cancelled = task
        return last_cancelled

    def get_task(self, task_id: str) -> Optional[TaskState]:
        """Return a task by ID if still retained."""
        with self._lock:
            return self._tasks.get(task_id)

    def get_active_task(self, session_id: Optional[str] = None) -> Optional[TaskState]:
        """Return the most recently created running task, optionally filtered by session."""
        sid = self._normalize_session_id(session_id) if session_id is not None else None
        with self._lock:
            candidates = list(self._tasks.values())
        for task in reversed(candidates):
            with task._lock:
                if task.status == "running" and not task.cancel_event.is_set():
                    if sid is None or task.session_id == sid:
                        return task
        return None

    def list_recent_tasks(self, limit: int = 15) -> List[Dict[str, Any]]:
        """Return snapshots of recent tasks ordered newest-first."""
        if limit <= 0:
            return []
        with self._lock:
            tasks = list(self._tasks.values())
        recent = list(reversed(tasks))[:limit]
        return [t.to_dict() for t in recent]
