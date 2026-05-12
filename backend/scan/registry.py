"""In-memory scan job registry types and lifecycle data structures.

This module defines the authoritative data model for the Root Folder Scan &
Import feature. Every scan invocation is represented in memory as a
:class:`ScanJob` record held by the (soon-to-be-introduced)
``ScanJobRegistry``. The registry itself is implemented in a later task; this
module intentionally contains only:

* State enumerations (:class:`ScanState`, :class:`ScanEventKind`).
* The terminal-state constant :data:`TERMINAL_STATES`.
* Value types used by the registry snapshot API (:class:`ScanEvent`,
  :class:`ScanCounts`, :class:`ScanJob`).
* The control-flow exception :class:`ScanAlreadyActiveError` that the
  registry will raise to enforce the "one active scan at a time" invariant.

Design reference:
    ``.kiro/specs/root-folder-scan-import/design.md`` §"Core Type Definitions"
    and §"ScanJobRegistry".

Requirements reference:
    2.3 (``ScanAlreadyActiveError`` raised when the single-active-job
    invariant would be violated) and 8.7 (monotonic per-job event sequence
    numbers stored on ``ScanJob._next_seq``).

Threading model:
    Instances of :class:`ScanJob`, :class:`ScanCounts`, and :class:`ScanEvent`
    are plain dataclasses with no internal synchronization. Mutation happens
    exclusively through the ``ScanJobRegistry`` under its own lock; callers
    outside the registry MUST treat snapshots returned by the registry as
    read-only copies.
"""

from __future__ import annotations

import copy
import enum
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional


logger: logging.Logger = logging.getLogger(__name__)


class ScanState(str, enum.Enum):
    """Lifecycle state of a :class:`ScanJob`.

    The state machine is linear and one-way. A job is created in
    ``PENDING``, transitions to ``RUNNING`` when the worker thread picks it
    up, and then transitions exactly once to one of the three terminal
    states (``COMPLETED``, ``CANCELLED``, ``FAILED``). The registry
    implementation MUST refuse any transition attempt on a job already in a
    terminal state (see :data:`TERMINAL_STATES` and Requirement 10.4).

    The enum inherits from ``str`` so that ``ScanState.RUNNING == "RUNNING"``
    holds and the values serialize cleanly to JSON without custom encoders.

    Members:
        PENDING: Job has been created but the worker has not yet started.
        RUNNING: Worker thread is actively walking the filesystem.
        COMPLETED: Walk finished without cancellation or fatal error.
        CANCELLED: Worker observed ``cancel_flag`` at a loop boundary.
        FAILED: An exception escaped the worker's top-level ``try``/``except``
            block, or the worker thread failed to start at all.
    """

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


TERMINAL_STATES: frozenset[ScanState] = frozenset(
    {ScanState.COMPLETED, ScanState.CANCELLED, ScanState.FAILED}
)
"""States from which no further transition is permitted.

A job in any of these states is retained by the registry for at least
``SCAN_JOB_TTL_SECONDS`` before becoming eligible for pruning (Requirement
11.1). The registry implementation MUST consult this set when enforcing
Requirement 10.4 (terminal-state immutability).
"""


class ScanEventKind(str, enum.Enum):
    """Category of a single :class:`ScanEvent` appended to a job's event log.

    Members:
        IMPORTED: A new ``models`` row was inserted and the source file was
            renamed to ``{uuid}{ext}``. The event's ``detail`` field carries
            the new model's UUID hex.
        SKIPPED_DUPLICATE: The file's SHA-256 matched an existing
            ``models.hash``. The event's ``detail`` field identifies the
            existing model.
        SKIPPED_INVALID: The file was rejected by a pre-check (disallowed
            extension, zero bytes, oversize, post-walk path escape, or
            already-managed ``{uuid}{ext}`` filename). The event's
            ``detail`` field carries the exact rejection reason string.
        ERROR: A per-file exception was caught. The event's ``detail``
            field carries the truncated exception message (max 500 chars,
            Requirement 10.1).
        PATH: Informational trace emitted when the worker enters a new
            directory or begins processing a new file. Carries no counts
            impact.
    """

    IMPORTED = "IMPORTED"
    SKIPPED_DUPLICATE = "SKIPPED_DUPLICATE"
    SKIPPED_INVALID = "SKIPPED_INVALID"
    ERROR = "ERROR"
    PATH = "PATH"


@dataclass
class ScanEvent:
    """One discrete occurrence recorded during the lifetime of a scan job.

    Events form a strictly monotonic, 1-indexed sequence within their owning
    job (Requirement 8.7). The registry's ``append_event`` is the only
    sanctioned producer of ``ScanEvent`` instances; callers MUST NOT
    construct events directly and insert them into a job's event list.

    Attributes:
        seq: 1-indexed monotonic sequence number unique within the owning
            job. Used by the status endpoint's ``sinceSeq`` pagination
            (Requirement 8.2).
        ts_ms: Wall-clock timestamp in milliseconds since the Unix epoch at
            the moment the event was appended.
        kind: Category of event; see :class:`ScanEventKind`.
        path: Path of the file (or directory, for ``PATH`` events) expressed
            relative to ``UPLOAD_DIR``.
        detail: Short, human-readable explanation. For ``IMPORTED`` this is
            the new model's UUID hex; for ``SKIPPED_DUPLICATE`` it references
            the existing model's id; for ``SKIPPED_INVALID``/``ERROR`` it
            carries the rejection or exception message. May be ``None`` for
            ``PATH`` events.
    """

    seq: int
    ts_ms: int
    kind: ScanEventKind
    path: str
    detail: Optional[str] = None


@dataclass
class ScanCounts:
    """Running tallies of files encountered and acted upon during a scan.

    All fields default to zero so a freshly-created :class:`ScanJob` starts
    with a well-defined counts block. The worker mutates these counters in
    lock-step with appending the corresponding event (Requirement 8.10).

    Attributes:
        seen: Candidate files enumerated by ``os.walk``, regardless of
            extension, size, or validity.
        considered: Candidate files that passed extension-and-size
            filtering and were hashed.
        imported: Files that were successfully renamed into
            ``{uuid}{ext}`` and persisted as new ``models`` rows.
        skipped_duplicate: Files whose SHA-256 matched an existing
            ``models.hash``.
        skipped_invalid: Files rejected by any pre-check
            (extension, size, zero bytes, post-walk path escape, or
            already-managed filename).
        errors: Count of per-file exceptions caught and logged as
            ``ERROR`` events without aborting the scan.
    """

    seen: int = 0
    considered: int = 0
    imported: int = 0
    skipped_duplicate: int = 0
    skipped_invalid: int = 0
    errors: int = 0


@dataclass
class ScanJob:
    """Authoritative in-memory record of a single scan invocation.

    A ``ScanJob`` is created in state ``PENDING`` by
    ``ScanJobRegistry.create`` and lives inside the registry's ``_jobs``
    map until its TTL expires after reaching a terminal state. The job
    carries everything the status endpoint needs to render a snapshot:
    lifecycle state, timestamps, current-path indicator, counts, and the
    bounded event log.

    Mutation of any field MUST happen under the registry lock. External
    readers receive deep-enough copies via ``ScanJobRegistry.snapshot``
    (Requirement 8.9).

    Attributes:
        id: Freshly-generated UUID hex identifying the job.
        state: Current lifecycle state; see :class:`ScanState`.
        target_parent_folder_id: Folder id under which the on-disk subtree
            is mirrored, or ``None`` when the scan mirrors into the library
            root. Validated against the ``folders`` table by the endpoint
            before the job is created.
        sub_path: Path relative to ``UPLOAD_DIR`` restricting the scan to a
            subtree. Empty string means "scan the whole root". Already
            validated against path traversal by the caller.
        created_ms: Wall-clock timestamp (ms since epoch) when the job was
            created.
        started_ms: Wall-clock timestamp when the worker transitioned the
            job from ``PENDING`` to ``RUNNING``. ``None`` until then.
        finished_ms: Wall-clock timestamp when the worker transitioned the
            job to a terminal state. ``None`` until then.
        current_path: Path, relative to ``UPLOAD_DIR``, of the directory or
            file the worker is currently processing. Surfaced to the UI.
            ``None`` before the walk starts and after it ends.
        counts: Running tallies; see :class:`ScanCounts`.
        events: Bounded per-job event log. The registry trims the oldest
            entries once the configured cap is exceeded (Requirement 8.8).
            The list is always sorted strictly increasing by
            :attr:`ScanEvent.seq`.
        cancel_flag: Cooperative cancellation signal. Set to ``True`` by
            the cancel endpoint; read by the worker at loop boundaries
            (Requirement 9.4).
        error: Short human-readable error message when ``state`` is
            ``FAILED``. ``None`` for any other state. Truncated to 500
            characters by the producer (Requirement 10.2).
        _next_seq: Internal counter feeding :attr:`ScanEvent.seq`. Starts
            at 1 and is incremented by exactly 1 per appended event
            (Requirement 8.7). The leading underscore signals that this
            field is registry-private; external code MUST NOT read or
            mutate it.
    """

    id: str
    state: ScanState
    target_parent_folder_id: Optional[str]
    sub_path: str
    created_ms: int
    started_ms: Optional[int] = None
    finished_ms: Optional[int] = None
    current_path: Optional[str] = None
    counts: ScanCounts = field(default_factory=ScanCounts)
    events: List[ScanEvent] = field(default_factory=list)
    cancel_flag: bool = False
    error: Optional[str] = None
    _next_seq: int = 1


@dataclass
class ScanStatusSnapshot:
    """Immutable transport payload returned by :meth:`ScanJobRegistry.snapshot`.

    A ``ScanStatusSnapshot`` is a deep-enough copy of the observable surface
    of a :class:`ScanJob`, filtered and paginated for a single
    ``GET /api/scan/{job_id}/status`` response. It exists as a distinct type
    so that the HTTP endpoint handler can serialize it into the camelCase
    response body mandated by Requirement 8.1 without holding the registry
    lock and without risking that a concurrent worker mutation edits the
    list or counts out from under the handler (Requirement 8.9).

    The contained ``counts`` and ``events`` fields are *copies*; the caller
    may mutate them freely (e.g. for test assertions) without affecting the
    registry's live :class:`ScanJob`.

    Attributes:
        job_id: The owning job's id, mirrored here so the endpoint can
            round-trip it into the ``jobId`` JSON field without re-looking
            it up.
        state: Lifecycle state of the job at the moment the snapshot was
            taken. Serializes to the string value of the enum via
            :class:`ScanState`'s ``str`` mixin.
        current_path: The worker's ``current_path`` progress indicator at
            snapshot time. ``None`` before the walk starts, after it ends,
            or when the job is terminal (Requirement 10.4 freezes this
            value at terminal transition).
        counts: Deep copy of :class:`ScanCounts` at snapshot time.
        events: List of :class:`ScanEvent` copies, filtered to those with
            ``seq > since_seq``, sorted strictly increasing by ``seq`` and
            capped at the caller-supplied ``limit`` (Requirement 8.2).
        next_seq: The ``nextSeq`` cursor the frontend should pass back on
            its next poll: the maximum ``seq`` in :attr:`events` when
            non-empty, otherwise the ``since_seq`` that was passed in
            (Requirement 8.5).
        started_ms: Wall-clock ms when the job transitioned ``PENDING`` →
            ``RUNNING``, or ``None`` if the transition has not happened
            yet. Included so the UI can render "elapsed time".
        finished_ms: Wall-clock ms when the job entered a terminal state,
            or ``None`` for non-terminal jobs (Requirement 11.1).
        error: Truncated failure message when ``state == FAILED``, else
            ``None`` (Requirement 10.2).
    """

    job_id: str
    state: ScanState
    current_path: Optional[str]
    counts: ScanCounts
    events: List[ScanEvent]
    next_seq: int
    started_ms: Optional[int]
    finished_ms: Optional[int]
    error: Optional[str]


class ScanAlreadyActiveError(Exception):
    """Raised by ``ScanJobRegistry.create`` when a scan is already active.

    The registry enforces the single-active-job invariant (Requirement 2.1
    and 2.3): at most one :class:`ScanJob` may be in state
    :attr:`ScanState.PENDING` or :attr:`ScanState.RUNNING` at any moment.
    An attempt to create a second concurrent job MUST raise this exception
    *without* mutating the registry's internal job map, so that the calling
    HTTP endpoint can translate it into an ``HTTP 409 Conflict`` response
    that references the existing active job's id.

    This class intentionally adds no attributes beyond the base
    :class:`Exception` so that it can be constructed with either no
    arguments or a plain message string. The active job's id is carried
    separately by the registry's return contract (not embedded in the
    exception) to keep this module free of registry implementation
    details.
    """


class ScanJobRegistry:
    """Process-wide, thread-safe registry of :class:`ScanJob` records.

    The registry is the sole authority over :class:`ScanJob` lifecycle
    transitions. All reads and writes to ``self._jobs`` happen under a
    single :class:`threading.RLock` so that the worker thread, the three
    HTTP endpoint handlers, and the TTL pruner can interleave safely
    without corrupting job state or the single-active-job invariant
    (Requirements 2.1, 2.3).

    This task (6.2) implements the mutation API used by the start and
    cancel endpoints and by the worker's lifecycle transitions:

    * :meth:`create` — admits a new :class:`ScanJob` only when no job is
      currently ``PENDING`` or ``RUNNING`` (Requirements 2.1, 2.2, 2.3,
      2.5).
    * :meth:`get` / :meth:`active_job` — read-only lookups used by both
      endpoints and the worker.
    * :meth:`mark_running` — worker-driven ``PENDING`` → ``RUNNING``
      transition (Requirement 9 context; fully specified with events in
      task 7.2).
    * :meth:`set_current_path` — worker-driven progress indicator update
      for the status endpoint (Requirement 8 context).
    * :meth:`cancel` — idempotent flag flip for cooperative cancellation
      (Requirements 9.1, 9.2).
    * :meth:`mark_terminal` — guarded transition into one of the three
      states in :data:`TERMINAL_STATES`, refusing any second transition
      (Requirement 10.4).

    Event-append, snapshot, and TTL pruning land in task 6.3 and are
    intentionally absent from this file.

    Attributes:
        _jobs: Mapping of ``job.id`` → :class:`ScanJob` for every job the
            registry currently tracks, regardless of state.
        _lock: Re-entrant lock guarding every access to ``_jobs`` and to
            any :class:`ScanJob` field the registry mutates. Re-entrant
            so helper methods can safely call one another while holding
            the lock.
        _max_events: Upper bound on the per-job event log length; used by
            :meth:`append_event` in task 6.3.
        _ttl_seconds: Retention window in seconds for terminal jobs; used
            by :meth:`prune_expired` in task 6.3.
    """

    def __init__(self, max_events: int, ttl_seconds: int) -> None:
        """Initialize an empty registry with the given bounds.

        Args:
            max_events: Maximum number of :class:`ScanEvent` records
                retained per job. Consumed by task 6.3's
                ``append_event``; stored here so the single constructor
                call from ``app.py`` wires both tasks.
            ttl_seconds: Retention window, in seconds, for terminal jobs
                before they become eligible for pruning (Requirement
                11.1). Consumed by task 6.3's ``prune_expired``.
        """
        self._jobs: Dict[str, ScanJob] = {}
        self._lock: threading.RLock = threading.RLock()
        self._max_events: int = max_events
        self._ttl_seconds: int = ttl_seconds

    def create(
        self,
        target_parent_folder_id: Optional[str],
        sub_path: str,
    ) -> ScanJob:
        """Create a fresh ``PENDING`` job, enforcing the single-active invariant.

        Scans the current job map for any record whose state is
        :attr:`ScanState.PENDING` or :attr:`ScanState.RUNNING`. If one is
        found, raises :class:`ScanAlreadyActiveError` carrying the
        existing active job's id as its first argument so the calling
        HTTP endpoint can surface it in the ``HTTP 409 Conflict`` body
        (Requirement 2.2). The registry is unchanged on this error path
        (Requirement 2.3).

        Otherwise, constructs a :class:`ScanJob` with:

        * ``id`` = a fresh ``uuid.uuid4().hex``,
        * ``state`` = :attr:`ScanState.PENDING`,
        * ``created_ms`` = current wall-clock time in milliseconds,
        * zeroed :class:`ScanCounts`, empty ``events`` list,
        * ``cancel_flag = False``, ``_next_seq = 1``,

        stores it in ``self._jobs``, and returns the new job.

        Args:
            target_parent_folder_id: Folder id under which the on-disk
                subtree is to be mirrored, or ``None`` for the library
                root. The caller (``POST /api/scan/start``) has already
                verified that a non-``None`` id exists in the ``folders``
                table (Requirement 1.3, 1.4).
            sub_path: Path relative to ``UPLOAD_DIR`` restricting the
                scan to a subtree. Empty string means "whole root". The
                caller has already validated against path traversal via
                :func:`resolve_safe_path` (Requirement 1.5, 1.6).

        Returns:
            The newly-created :class:`ScanJob` in state
            :attr:`ScanState.PENDING`.

        Raises:
            ScanAlreadyActiveError: Another job is currently in
                :attr:`ScanState.PENDING` or :attr:`ScanState.RUNNING`.
                The exception's first argument is that job's id.
        """
        with self._lock:
            for existing in self._jobs.values():
                if existing.state in (ScanState.PENDING, ScanState.RUNNING):
                    logger.info(
                        "scan: create rejected; active job %s in state %s",
                        existing.id,
                        existing.state.value,
                    )
                    raise ScanAlreadyActiveError(existing.id)

            job: ScanJob = ScanJob(
                id=uuid.uuid4().hex,
                state=ScanState.PENDING,
                target_parent_folder_id=target_parent_folder_id,
                sub_path=sub_path,
                created_ms=int(time.time() * 1000),
            )
            self._jobs[job.id] = job
            logger.info(
                "scan: created job %s (target_parent_folder_id=%s, sub_path=%s)",
                job.id,
                target_parent_folder_id,
                sub_path,
            )
            return job

    def get(self, job_id: str) -> Optional[ScanJob]:
        """Return the job with the given id, or ``None`` if unknown.

        The returned reference is the live registry record, not a copy;
        callers outside this module MUST treat it as read-only. The
        status endpoint uses :meth:`snapshot` (task 6.3) for the
        observer path; :meth:`get` exists for internal callers (the
        worker and the other registry methods) that need to inspect or
        mutate the live record under the registry lock.

        Args:
            job_id: The ``uuid.uuid4().hex`` id returned by
                :meth:`create`.

        Returns:
            The live :class:`ScanJob` record if present, else ``None``.
        """
        with self._lock:
            return self._jobs.get(job_id)

    def active_job(self) -> Optional[ScanJob]:
        """Return the single non-terminal job, or ``None`` if idle.

        By the single-active-job invariant (Requirement 2.1) at most one
        :class:`ScanJob` in ``self._jobs`` may be in
        :attr:`ScanState.PENDING` or :attr:`ScanState.RUNNING` at any
        instant. This method returns that job when it exists, or
        ``None`` when every tracked job is already in a terminal state.
        The scan defensively returns the first match if (contrary to the
        invariant) more than one non-terminal job is present, and logs
        the anomaly so it is discoverable in operations.

        Returns:
            The single active :class:`ScanJob`, or ``None`` when no job
            is currently ``PENDING`` or ``RUNNING``.
        """
        with self._lock:
            active: Optional[ScanJob] = None
            for job in self._jobs.values():
                if job.state in (ScanState.PENDING, ScanState.RUNNING):
                    if active is not None:
                        logger.warning(
                            "scan: invariant violation; multiple active jobs "
                            "(returning %s, also saw %s)",
                            active.id,
                            job.id,
                        )
                        break
                    active = job
            return active

    def mark_running(self, job_id: str) -> None:
        """Transition a ``PENDING`` job to ``RUNNING`` at worker start.

        Called by :func:`scan_worker` as its first registry mutation
        after the worker thread starts. Sets ``job.started_ms`` to the
        current wall-clock time in milliseconds.

        The method is a safe no-op when:

        * The job id is unknown (e.g. the worker raced TTL pruning —
          should not happen in practice but is logged for diagnostics).
        * The job is already in a terminal state (Requirement 10.4 — a
          concurrent ``cancel`` followed by a worker start-up is handled
          by the worker's own ``cancel_flag`` check, not here).
        * The job is already in ``RUNNING`` (idempotent; ``started_ms``
          is preserved).

        Args:
            job_id: Id of the job to transition.
        """
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.warning(
                    "scan: mark_running called for unknown job %s", job_id
                )
                return
            if job.state in TERMINAL_STATES:
                logger.warning(
                    "scan: mark_running refused; job %s is terminal (%s)",
                    job_id,
                    job.state.value,
                )
                return
            if job.state == ScanState.RUNNING:
                logger.debug(
                    "scan: mark_running is idempotent for already-RUNNING job %s",
                    job_id,
                )
                return
            job.state = ScanState.RUNNING
            job.started_ms = int(time.time() * 1000)
            logger.info("scan: job %s transitioned PENDING -> RUNNING", job_id)

    def set_current_path(self, job_id: str, rel_path: Optional[str]) -> None:
        """Update the job's ``current_path`` progress indicator.

        The worker calls this as it enters each directory and as it
        begins processing each file so the status endpoint can surface
        "what is it doing right now" to the admin (Requirement 8).

        The method is a safe no-op when:

        * The job id is unknown.
        * The job is already in a terminal state — ``current_path`` is
          frozen at the value it held when the terminal transition fired
          (Requirement 10.4).

        Args:
            job_id: Id of the job to update.
            rel_path: Path relative to ``UPLOAD_DIR`` of the directory
                or file currently being processed, or ``None`` to clear
                the indicator.
        """
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.warning(
                    "scan: set_current_path called for unknown job %s", job_id
                )
                return
            if job.state in TERMINAL_STATES:
                logger.debug(
                    "scan: set_current_path ignored; job %s is terminal (%s)",
                    job_id,
                    job.state.value,
                )
                return
            job.current_path = rel_path

    def cancel(self, job_id: str) -> bool:
        """Idempotently request cancellation of the named job.

        Sets ``job.cancel_flag = True`` unconditionally when the job is
        present. The worker observes this flag at every loop boundary
        and transitions the job to :attr:`ScanState.CANCELLED` the next
        time it checks (Requirement 9.4, 9.5). Setting the flag on an
        already-terminal job is harmless — the worker has already
        stopped reading it — and still returns ``True`` so the endpoint
        stays idempotent as mandated by Requirement 9.2.

        Args:
            job_id: Id of the job to cancel.

        Returns:
            ``True`` if a job with ``job_id`` exists (and the flag was
            set or was already set), ``False`` if no such job is
            tracked. The endpoint translates ``False`` into ``HTTP 404``
            per Requirement 9.3.
        """
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.info("scan: cancel requested for unknown job %s", job_id)
                return False
            if not job.cancel_flag:
                logger.info("scan: cancel flag set on job %s", job_id)
            else:
                logger.debug(
                    "scan: cancel is idempotent for already-cancelled job %s",
                    job_id,
                )
            job.cancel_flag = True
            return True

    def mark_terminal(
        self,
        job_id: str,
        state: ScanState,
        error: Optional[str] = None,
    ) -> bool:
        """Transition a non-terminal job into one of the terminal states.

        The target ``state`` MUST belong to :data:`TERMINAL_STATES`
        (``COMPLETED``, ``CANCELLED``, or ``FAILED``); non-terminal
        targets are rejected via :class:`AssertionError` since they
        indicate a worker bug rather than a user-visible condition.

        Requirement 10.4 is enforced here: if the target job is already
        in a terminal state, the method returns ``False`` and leaves the
        job's existing ``state``, ``error``, ``counts``, and ``events``
        untouched. This is the "error indication to the caller" called
        out in that clause — the worker's top-level ``try/except`` can
        observe the ``False`` and refrain from double-logging.

        On a successful transition the method:

        * sets ``job.state = state``,
        * sets ``job.finished_ms`` to the current wall-clock time in
          milliseconds,
        * if ``error`` is non-``None``, stores it truncated to 500
          characters on ``job.error`` (Requirement 10.2 already
          truncates at the caller, but we defend here as well).

        Args:
            job_id: Id of the job to transition.
            state: The terminal :class:`ScanState` to transition into.
                MUST be in :data:`TERMINAL_STATES`.
            error: Optional human-readable failure message. Stored on
                the job's ``error`` field, truncated to 500 characters.
                Ignored for ``COMPLETED`` and ``CANCELLED`` transitions
                when ``None`` is passed.

        Returns:
            ``True`` if the transition was performed, ``False`` if the
            job was unknown or already in a terminal state.
        """
        assert state in TERMINAL_STATES, (
            f"mark_terminal requires a terminal state, got {state!r}"
        )
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.warning(
                    "scan: mark_terminal called for unknown job %s", job_id
                )
                return False
            if job.state in TERMINAL_STATES:
                logger.warning(
                    "scan: mark_terminal refused; job %s already terminal "
                    "(current=%s, attempted=%s)",
                    job_id,
                    job.state.value,
                    state.value,
                )
                return False
            job.state = state
            job.finished_ms = int(time.time() * 1000)
            if error is not None:
                job.error = error[:500]
            logger.info(
                "scan: job %s transitioned %s -> %s (error=%s)",
                job_id,
                "RUNNING" if job.started_ms is not None else "PENDING",
                state.value,
                job.error,
            )
            return True

    def append_event(
        self,
        job_id: str,
        kind: ScanEventKind,
        path: str,
        detail: Optional[str] = None,
    ) -> Optional[ScanEvent]:
        """Append a :class:`ScanEvent` to the job and update its counts.

        This is the only sanctioned producer of :class:`ScanEvent`
        instances (Requirement 8.7). Each call:

        1. Assigns ``seq = job._next_seq`` and increments ``_next_seq``
           by exactly 1, preserving strict monotonicity within the job.
        2. Records the wall-clock timestamp in milliseconds as
           ``ts_ms``.
        3. Appends the new event to ``job.events``.
        4. Updates ``job.counts`` for the event kinds that are 1-to-1
           with a single event: ``IMPORTED`` → ``counts.imported``,
           ``SKIPPED_DUPLICATE`` → ``counts.skipped_duplicate``,
           ``SKIPPED_INVALID`` → ``counts.skipped_invalid``, ``ERROR``
           → ``counts.errors``. ``PATH`` events carry no counts impact.
        5. Trims the oldest entries while
           ``len(job.events) > self._max_events``, honouring
           Requirement 8.8 ("drop oldest entries first while leaving
           ``seq`` values unchanged on the retained entries").

        ``counts.seen`` and ``counts.considered`` are *not* derived from
        an event kind (``seen`` counts every candidate file and
        ``considered`` every file that passes extension-and-size
        filtering — see Requirement 8.10); the worker increments those
        directly on ``job.counts`` under the registry lock around the
        corresponding ``append_event(PATH, …)`` call.

        Loop invariants for the trimming loop (per design §``append_event``):

        * ``len(job.events) <= self._max_events`` at the start and end
          of each iteration (after the first pop inside the loop body).
        * ``job.events`` remains sorted strictly increasing by ``seq``
          because ``_next_seq`` is monotone and we only ever pop from
          the front.

        Args:
            job_id: Id of the owning :class:`ScanJob`.
            kind: Category of event; see :class:`ScanEventKind`.
            path: Path of the file (or directory, for ``PATH`` events)
                expressed relative to ``UPLOAD_DIR``.
            detail: Short human-readable explanation. For ``IMPORTED``
                this is the new model's UUID hex; for
                ``SKIPPED_DUPLICATE`` it references the existing model's
                id; for ``SKIPPED_INVALID`` and ``ERROR`` it carries the
                rejection or exception message (truncated to 500 chars
                by the producer, Requirement 10.1). ``None`` is
                permitted for ``PATH`` events.

        Returns:
            The newly-created :class:`ScanEvent`, or ``None`` if the job
            is unknown (logged at WARNING). ``None`` is never returned
            for a known job; callers that hold a valid ``job_id``
            obtained from :meth:`create` MAY safely assume a non-``None``
            return.
        """
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.warning(
                    "scan: append_event called for unknown job %s (kind=%s)",
                    job_id,
                    kind.value,
                )
                return None

            event: ScanEvent = ScanEvent(
                seq=job._next_seq,
                ts_ms=int(time.time() * 1000),
                kind=kind,
                path=path,
                detail=detail,
            )
            job._next_seq += 1
            job.events.append(event)

            if kind is ScanEventKind.IMPORTED:
                job.counts.imported += 1
            elif kind is ScanEventKind.SKIPPED_DUPLICATE:
                job.counts.skipped_duplicate += 1
            elif kind is ScanEventKind.SKIPPED_INVALID:
                job.counts.skipped_invalid += 1
            elif kind is ScanEventKind.ERROR:
                job.counts.errors += 1
            # PATH: no counts update here; worker owns seen/considered.

            while len(job.events) > self._max_events:
                dropped: ScanEvent = job.events.pop(0)
                logger.debug(
                    "scan: job %s event log at cap %d; dropped oldest seq=%d",
                    job_id,
                    self._max_events,
                    dropped.seq,
                )

            return event

    def snapshot(
        self,
        job_id: str,
        since_seq: int,
        limit: int,
    ) -> Optional[ScanStatusSnapshot]:
        """Return a paginated, deep-enough copy of the job's observable state.

        Implements the read side of Requirement 8: filters the job's
        retained event log to entries with ``seq > since_seq``, sorts
        strictly increasing by ``seq`` (already the case by construction
        in :meth:`append_event`), caps the result at ``limit`` entries
        (Requirement 8.2), and computes ``next_seq`` as either the
        maximum returned ``seq`` or ``since_seq`` when no events match
        (Requirement 8.5).

        The returned :class:`ScanStatusSnapshot` is a *copy*: its
        ``counts`` and ``events`` are produced via :func:`copy.deepcopy`
        so that later mutations to the live :class:`ScanJob` under the
        registry lock cannot alter a snapshot that has already been
        returned to an HTTP handler (Requirement 8.9).

        Args:
            job_id: Id of the owning :class:`ScanJob`.
            since_seq: Cursor from the previous poll. Only events with
                ``seq`` strictly greater than this value are returned.
                The endpoint handler treats an omitted query parameter
                as ``0`` (Requirement 8.3), so passing ``0`` yields the
                complete retained log (up to ``limit``).
            limit: Maximum number of events to return. The endpoint
                handler treats an omitted query parameter as ``500``
                (Requirement 8.4). Callers MUST pass a positive value;
                a non-positive ``limit`` is tolerated and yields an
                empty ``events`` list with ``next_seq == since_seq``.

        Returns:
            A :class:`ScanStatusSnapshot` on a known job, or ``None``
            when the job is not tracked (e.g. an unknown id or one that
            has been pruned after TTL expiry — Requirements 8.6 and
            11.3 — which the endpoint translates into ``HTTP 404``).
        """
        with self._lock:
            job: Optional[ScanJob] = self._jobs.get(job_id)
            if job is None:
                logger.debug(
                    "scan: snapshot requested for unknown job %s", job_id
                )
                return None

            if limit <= 0:
                filtered_events: List[ScanEvent] = []
            else:
                filtered_events = [
                    copy.deepcopy(ev)
                    for ev in job.events
                    if ev.seq > since_seq
                ][:limit]

            if filtered_events:
                next_seq: int = filtered_events[-1].seq
            else:
                next_seq = since_seq

            snap: ScanStatusSnapshot = ScanStatusSnapshot(
                job_id=job.id,
                state=job.state,
                current_path=job.current_path,
                counts=copy.deepcopy(job.counts),
                events=filtered_events,
                next_seq=next_seq,
                started_ms=job.started_ms,
                finished_ms=job.finished_ms,
                error=job.error,
            )
            logger.debug(
                "scan: snapshot job=%s state=%s since_seq=%d returned=%d next_seq=%d",
                job.id,
                job.state.value,
                since_seq,
                len(filtered_events),
                next_seq,
            )
            return snap

    def prune_expired(self, now_ms: int) -> int:
        """Remove terminal jobs whose TTL has elapsed.

        Implements Requirement 11.1: a terminal job (``COMPLETED``,
        ``CANCELLED``, or ``FAILED``) is retained for *at least*
        ``self._ttl_seconds`` measured from ``job.finished_ms``. Once
        that window has elapsed the record becomes eligible for pruning
        and is deleted from ``self._jobs``. Non-terminal jobs are never
        pruned regardless of age because their ``finished_ms`` is
        ``None``.

        The TTL edge is inclusive (``>= ttl_seconds``) so that a caller
        passing ``now_ms = finished_ms + ttl_seconds * 1000`` exactly
        prunes the record; the "at least" in the requirement permits
        this boundary behaviour and callers that want strict ">"
        semantics can pass ``now_ms - 1`` instead.

        Args:
            now_ms: Caller-supplied wall-clock timestamp in milliseconds
                used as the reference point for the TTL comparison.
                Accepted as a parameter (rather than read from
                ``time.time()``) so tests can drive the pruner
                deterministically without monkey-patching the clock.

        Returns:
            Number of jobs pruned by this call. Zero when no terminal
            jobs have aged past the TTL.
        """
        with self._lock:
            to_prune: List[str] = []
            for job_id, job in self._jobs.items():
                if job.state not in TERMINAL_STATES:
                    continue
                if job.finished_ms is None:
                    # Defensive: a terminal job always has finished_ms
                    # set via mark_terminal, but guard the arithmetic.
                    logger.warning(
                        "scan: prune_expired saw terminal job %s "
                        "with no finished_ms; skipping",
                        job_id,
                    )
                    continue
                age_seconds: float = (now_ms - job.finished_ms) / 1000.0
                if age_seconds >= self._ttl_seconds:
                    to_prune.append(job_id)

            for job_id in to_prune:
                removed: ScanJob = self._jobs.pop(job_id)
                logger.info(
                    "scan: pruned terminal job %s (state=%s, finished_ms=%s, "
                    "ttl_seconds=%d)",
                    job_id,
                    removed.state.value,
                    removed.finished_ms,
                    self._ttl_seconds,
                )

            return len(to_prune)
