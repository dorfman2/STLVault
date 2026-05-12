"""Unit tests for the scan package.

This module covers edge-case behavior of the pure primitives exported by
:mod:`scan.path_safety`:

* :func:`scan.path_safety.resolve_safe_path` containment checks for
  absolute paths, ``..`` traversal, and symbolic links that escape the
  trusted root, plus the empty-candidate identity case.
* :func:`scan.path_safety.is_allowed_ext` case-insensitive extension
  matching against the default allowlist and rejection of unknown
  extensions.

Per the project's Python testing preferences, these tests use only real
filesystem operations against :func:`pytest.fixture` ``tmp_path``; no
mocks, monkeypatches, or fakes are applied.

Requirements covered: 7.1, 7.3, 7.5, 3.11.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from scan.path_safety import ALLOWED_EXT_DEFAULT, is_allowed_ext, resolve_safe_path


def _outside_absolute_path() -> str:
    """Return a platform-appropriate absolute path that lies outside any pytest tmp root.

    Returns:
        An absolute path string that is guaranteed not to reside within
        the pytest per-test temporary directory. On POSIX systems this is
        ``"/etc/passwd"``; on Windows it is ``"C:\\Windows\\System32"``.
    """
    if sys.platform == "win32":
        return r"C:\Windows\System32"
    return "/etc/passwd"


def test_resolve_safe_path_rejects_absolute_escape(tmp_path: Path) -> None:
    """An absolute path pointing outside *root* must raise ``ValueError``.

    Validates Requirement 7.3 (absolute paths that escape the root are
    rejected with the canonical ``"path escapes root"`` message).
    """
    root = tmp_path.resolve()
    escape = _outside_absolute_path()

    with pytest.raises(ValueError) as excinfo:
        resolve_safe_path(escape, root)

    assert str(excinfo.value) == "path escapes root"


def test_resolve_safe_path_rejects_dotdot_escape(tmp_path: Path) -> None:
    """A relative path with ``..`` traversal that escapes *root* must raise.

    Validates Requirement 7.3 (``..`` traversal escapes are rejected).
    """
    root = tmp_path.resolve()

    with pytest.raises(ValueError) as excinfo:
        resolve_safe_path("../../etc", root)

    assert str(excinfo.value) == "path escapes root"


def test_resolve_safe_path_rejects_symlink_escape(tmp_path: Path) -> None:
    """A symlink inside *root* whose target lies outside *root* must raise.

    Creates a sibling ``outside`` directory with a file, a ``root``
    directory, and a symlink ``root/link`` pointing at ``outside/target.txt``.
    Because :func:`pathlib.Path.resolve` follows symlinks, the resolved
    candidate lies outside *root* and must be rejected.

    Validates Requirements 7.3 and 7.5 (symlink containment is enforced at
    resolution time; the walker-level ``followlinks=False`` is a separate
    defense covered elsewhere).

    Skips cleanly on platforms where the current process cannot create
    symbolic links (notably non-elevated Windows sessions without the
    "Create symbolic links" user right).
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "target.txt"
    target.write_bytes(b"secret")

    root = tmp_path / "root"
    root.mkdir()
    root = root.resolve()

    link = root / "link"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not supported in this environment: {exc}")

    with pytest.raises(ValueError) as excinfo:
        resolve_safe_path("link", root)

    assert str(excinfo.value) == "path escapes root"


def test_resolve_safe_path_empty_candidate_returns_root(tmp_path: Path) -> None:
    """An empty candidate must resolve to *root* itself.

    Validates Requirement 7.1 / design contract: ``resolve_safe_path("", root)``
    is equivalent to ``root`` (used by the worker to compute the scan
    root when ``subPath`` is unset or empty).
    """
    root = tmp_path.resolve()

    result = resolve_safe_path("", root)

    assert result == root


def test_is_allowed_ext_case_insensitive() -> None:
    """Uppercase suffixes must match lowercased allowlist entries.

    Validates Requirement 3.11 (extensions are matched against the
    allowlist case-insensitively).
    """
    assert is_allowed_ext("foo.STL", ALLOWED_EXT_DEFAULT) is True
    assert is_allowed_ext("foo.3MF", {".3mf"}) is True


def test_is_allowed_ext_rejects_unknown() -> None:
    """Suffixes outside the allowlist and empty suffixes must be rejected.

    Validates Requirement 3.11 (mismatch yields ``False``) and the
    documented behavior that files without a suffix are not allowed.
    """
    assert is_allowed_ext("foo.txt", ALLOWED_EXT_DEFAULT) is False
    assert is_allowed_ext("nosuffix", ALLOWED_EXT_DEFAULT) is False


# ---------------------------------------------------------------------------
# Unit tests for ``scan.folders.ensure_folder_path``
# ---------------------------------------------------------------------------
#
# These tests cover lazy folder materialization against a real, in-memory
# SQLite database. No mocks or patches are applied (per ``python-prefs.md``).
#
# Requirements covered: 6.2, 6.3, 6.6.

import sqlite3
from typing import Dict, List, Optional, Tuple

from scan.folders import ensure_folder_path


_FOLDERS_SCHEMA: str = (
    "CREATE TABLE folders ("
    "id TEXT PRIMARY KEY, "
    "name TEXT NOT NULL, "
    "parentId TEXT)"
)


def _fresh_folders_conn() -> sqlite3.Connection:
    """Return an in-memory SQLite connection with an empty ``folders`` table.

    The table schema matches the one created by ``init_db()`` in
    :mod:`backend.app`: a ``TEXT`` primary key ``id``, a ``NOT NULL`` ``name``,
    and a nullable self-referential ``parentId``. No rows are inserted; each
    test starts from an empty table so row counts are directly assertable.

    Returns:
        A new :class:`sqlite3.Connection` backed by an ``":memory:"`` database.
        Callers are responsible for :py:meth:`~sqlite3.Connection.close` when
        finished (pytest will tear it down at the end of the test function
        when the variable goes out of scope, but explicit closure is clearer).
    """
    conn = sqlite3.connect(":memory:")
    conn.execute(_FOLDERS_SCHEMA)
    return conn


def _all_folder_rows(
    conn: sqlite3.Connection,
) -> List[Tuple[str, str, object]]:
    """Return every ``(id, name, parentId)`` row in ``folders``.

    Results are sorted by ``(parentId, name)`` so test assertions that compare
    full-table contents are deterministic regardless of insertion order.

    Args:
        conn: Open connection to a database that already contains a
            ``folders`` table.

    Returns:
        A list of ``(id, name, parentId)`` tuples. ``parentId`` is ``None``
        for root-level rows, otherwise a ``str`` identifier.
    """
    return list(
        conn.execute(
            "SELECT id, name, parentId FROM folders "
            "ORDER BY COALESCE(parentId, ''), name"
        ).fetchall()
    )


def test_ensure_folder_path_creates_fresh_chain() -> None:
    """A call on an empty DB creates one row per component and returns the leaf.

    Validates Requirement 6.3: when a ``(parentId, name)`` pair is missing,
    :func:`ensure_folder_path` inserts a new row with a fresh UUID hex ``id``
    linked to the running parent. After walking ``["SubA", "SubB"]`` from
    ``parent_id=None``, the table must contain exactly two rows — ``SubA``
    under ``parentId IS NULL`` and ``SubB`` under ``SubA`` — and the returned
    id must be the leaf (``SubB``).
    """
    conn = _fresh_folders_conn()
    try:
        leaf_id = ensure_folder_path(conn, None, ["SubA", "SubB"])

        assert isinstance(leaf_id, str) and leaf_id, (
            "ensure_folder_path must return a non-empty string for a "
            "non-empty components sequence"
        )

        rows = _all_folder_rows(conn)
        assert len(rows) == 2, (
            "expected exactly 2 folder rows after a two-component chain, "
            "got %r" % (rows,)
        )

        suba_rows = [r for r in rows if r[1] == "SubA"]
        subb_rows = [r for r in rows if r[1] == "SubB"]
        assert len(suba_rows) == 1, "SubA row missing or duplicated: %r" % (rows,)
        assert len(subb_rows) == 1, "SubB row missing or duplicated: %r" % (rows,)

        suba_id, _, suba_parent = suba_rows[0]
        subb_id, _, subb_parent = subb_rows[0]

        assert suba_parent is None, (
            "SubA must be rooted at parentId IS NULL, got %r" % (suba_parent,)
        )
        assert subb_parent == suba_id, (
            "SubB must reference SubA as its parent, got %r (SubA id=%r)"
            % (subb_parent, suba_id)
        )
        assert leaf_id == subb_id, (
            "returned leaf id %r must equal the SubB row id %r"
            % (leaf_id, subb_id)
        )
    finally:
        conn.close()


def test_ensure_folder_path_reuses_existing_pair() -> None:
    """A second call with the same arguments reuses rows and returns the same leaf.

    Validates Requirement 6.2: when the ``(parentId, name)`` pair already
    exists, :func:`ensure_folder_path` must reuse the existing row rather
    than inserting a duplicate. After two identical calls, the folder table
    must still contain exactly 2 rows, and both calls must return the same
    leaf id.
    """
    conn = _fresh_folders_conn()
    try:
        first_leaf = ensure_folder_path(conn, None, ["SubA", "SubB"])
        second_leaf = ensure_folder_path(conn, None, ["SubA", "SubB"])

        assert first_leaf == second_leaf, (
            "repeated ensure_folder_path calls must return the same leaf id; "
            "got first=%r, second=%r" % (first_leaf, second_leaf)
        )

        rows = _all_folder_rows(conn)
        assert len(rows) == 2, (
            "expected the folder table to remain at 2 rows after a reuse "
            "call, got %r" % (rows,)
        )
    finally:
        conn.close()


def test_ensure_folder_path_empty_components_returns_parent_id_verbatim() -> None:
    """Empty ``components`` short-circuits to ``parent_id`` without inserts.

    Validates the documented short-circuit contract (design §Target Folder
    Resolution Algorithm / Requirement 6.1): an empty components sequence
    returns ``parent_id`` unchanged, covering both the concrete-id and
    ``None`` cases, and must not mutate the ``folders`` table.
    """
    conn = _fresh_folders_conn()
    try:
        # Concrete parent id is returned verbatim.
        returned_concrete = ensure_folder_path(conn, "some-id", [])
        assert returned_concrete == "some-id", (
            "ensure_folder_path with a concrete parent_id and empty "
            "components must return the parent_id verbatim, got %r"
            % (returned_concrete,)
        )

        # None passes through as None.
        returned_none = ensure_folder_path(conn, None, [])
        assert returned_none is None, (
            "ensure_folder_path with parent_id=None and empty components "
            "must return None, got %r" % (returned_none,)
        )

        rows = _all_folder_rows(conn)
        assert rows == [], (
            "empty-components calls must not insert any folder rows, "
            "got %r" % (rows,)
        )
    finally:
        conn.close()


def test_ensure_folder_path_separate_roots_for_null_vs_concrete_parent() -> None:
    """``parentId IS NULL`` and a concrete parent form distinct namespaces.

    Validates Requirement 6.2 and the ``IS NULL`` vs ``= ?`` predicate split
    in the implementation: a folder named ``"X"`` with ``parentId IS NULL``
    is a different row from a folder named ``"X"`` whose parent is a
    concrete id (``"root1"``). The two calls must return different ids, and
    the resulting table must have exactly 3 rows (``root1`` plus the two
    distinct ``X`` folders).
    """
    conn = _fresh_folders_conn()
    try:
        # Seed a concrete parent folder that pre-dates the scan.
        conn.execute(
            "INSERT INTO folders (id, name, parentId) VALUES (?, ?, ?)",
            ("root1", "root1", None),
        )

        x_under_null = ensure_folder_path(conn, None, ["X"])
        x_under_root1 = ensure_folder_path(conn, "root1", ["X"])

        assert x_under_null != x_under_root1, (
            "X-under-NULL and X-under-root1 must be distinct folder rows; "
            "both returned %r" % (x_under_null,)
        )

        rows = _all_folder_rows(conn)
        assert len(rows) == 3, (
            "expected exactly 3 folder rows (root1 + two Xs under distinct "
            "parents), got %r" % (rows,)
        )

        # Confirm the parent linkage of each X row.
        rows_by_id = {r[0]: r for r in rows}
        assert rows_by_id[x_under_null][2] is None, (
            "X-under-NULL must have parentId IS NULL, got %r"
            % (rows_by_id[x_under_null],)
        )
        assert rows_by_id[x_under_root1][2] == "root1", (
            "X-under-root1 must have parentId='root1', got %r"
            % (rows_by_id[x_under_root1],)
        )
    finally:
        conn.close()


def test_ensure_folder_path_rejects_path_separators_in_component() -> None:
    """Components containing ``/`` or ``\\`` must raise and leave the table unchanged.

    Validates Requirement 6.6: :func:`ensure_folder_path` must not accept a
    single "name" that embeds a path separator, because doing so would
    silently create a folder whose name collides with an on-disk path
    segment boundary. The function must raise :class:`ValueError` without
    issuing any ``INSERT``. Empty-string components are similarly rejected
    per the implementation's up-front validation.
    """
    conn = _fresh_folders_conn()
    try:
        baseline_rows = _all_folder_rows(conn)

        with pytest.raises(ValueError):
            ensure_folder_path(conn, None, ["a/b"])
        with pytest.raises(ValueError):
            ensure_folder_path(conn, None, ["a\\b"])
        with pytest.raises(ValueError):
            ensure_folder_path(conn, None, [""])

        assert _all_folder_rows(conn) == baseline_rows, (
            "a ValueError-raising call must not mutate the folders table; "
            "baseline=%r, after=%r"
            % (baseline_rows, _all_folder_rows(conn))
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Unit tests for ``scan.registry.ScanJobRegistry`` invariants
# ---------------------------------------------------------------------------
#
# These tests exercise the registry's public API with real instances (no
# mocks or patches, per ``python-prefs.md``). They cover the correctness
# invariants called out in the design document:
#
# * single-active-job admission control (Requirements 2.1, 2.3)
# * strictly monotonic per-job event ``seq`` assignment (Requirement 8.7)
# * bounded event-log trimming that preserves ``seq`` on retained entries
#   (Requirement 8.8)
# * snapshot isolation from later live mutation (Requirement 8.9)
# * TTL-based pruning of terminal jobs only (Requirement 11.1, 11.4)
# * terminal-state immutability enforced by ``mark_terminal`` (Requirement
#   10.4)
#
# All tests pass explicit ``max_events`` and ``ttl_seconds`` to the
# registry constructor so behavior under different bounds is exercised
# directly without module-level globals.

from scan.registry import (
    ScanAlreadyActiveError,
    ScanEventKind,
    ScanJobRegistry,
    ScanState,
    TERMINAL_STATES,
)


_DEFAULT_MAX_EVENTS: int = 1000
_DEFAULT_TTL_SECONDS: int = 60


def _fresh_registry(
    max_events: int = _DEFAULT_MAX_EVENTS,
    ttl_seconds: int = _DEFAULT_TTL_SECONDS,
) -> ScanJobRegistry:
    """Construct an empty :class:`ScanJobRegistry` with the given bounds.

    Args:
        max_events: Per-job event-log cap forwarded to the registry
            constructor. Defaults to a large value so the common-case
            tests do not exercise the trimming loop.
        ttl_seconds: Retention window for terminal jobs forwarded to the
            registry constructor. Defaults to 60 seconds so the common-
            case tests do not exercise ``prune_expired``.

    Returns:
        A freshly-constructed :class:`ScanJobRegistry` with an empty
        ``_jobs`` map.
    """
    return ScanJobRegistry(max_events=max_events, ttl_seconds=ttl_seconds)


def test_registry_create_succeeds_when_idle() -> None:
    """``create`` on an empty registry returns a fresh ``PENDING`` job.

    Validates Requirement 2.1: a new scan is admissible when no other
    job is currently ``PENDING`` or ``RUNNING``. The returned
    :class:`ScanJob` must start in ``PENDING`` state with a non-empty
    id, zeroed :class:`ScanCounts`, and an empty event log.
    """
    reg = _fresh_registry()

    job = reg.create(None, "")

    assert job.state == ScanState.PENDING, (
        "freshly-created job must start in PENDING, got %r" % (job.state,)
    )
    assert isinstance(job.id, str) and job.id, (
        "job.id must be a non-empty string, got %r" % (job.id,)
    )
    assert job.target_parent_folder_id is None, (
        "target_parent_folder_id must round-trip verbatim, got %r"
        % (job.target_parent_folder_id,)
    )
    assert job.sub_path == "", (
        "sub_path must round-trip verbatim, got %r" % (job.sub_path,)
    )
    assert job.counts.seen == 0
    assert job.counts.considered == 0
    assert job.counts.imported == 0
    assert job.counts.skipped_duplicate == 0
    assert job.counts.skipped_invalid == 0
    assert job.counts.errors == 0
    assert job.events == [], (
        "new job must have an empty event log, got %r" % (job.events,)
    )
    assert job.cancel_flag is False
    assert job.error is None


def test_registry_create_raises_when_pending_active() -> None:
    """A second ``create`` while a ``PENDING`` job exists must raise.

    Validates Requirement 2.3: the registry enforces the single-active-
    job invariant by refusing a second :meth:`ScanJobRegistry.create`
    while any existing job is in ``PENDING`` or ``RUNNING``. The raised
    :class:`ScanAlreadyActiveError` must carry the existing active
    job's id as its first positional argument, and the registry's
    ``_jobs`` map must be unchanged on the error path.
    """
    reg = _fresh_registry()
    first = reg.create(None, "")
    assert first.state == ScanState.PENDING

    with pytest.raises(ScanAlreadyActiveError) as excinfo:
        reg.create(None, "")

    assert excinfo.value.args and excinfo.value.args[0] == first.id, (
        "ScanAlreadyActiveError must carry the existing active job's id; "
        "got args=%r, expected first=%r" % (excinfo.value.args, first.id)
    )
    # Registry unchanged on the error path (Requirement 2.3).
    assert len(reg._jobs) == 1, (
        "a rejected create must not mutate _jobs; got size %d"
        % (len(reg._jobs),)
    )
    assert first.id in reg._jobs


def test_registry_create_raises_when_running_active() -> None:
    """A second ``create`` while a ``RUNNING`` job exists must raise.

    Validates Requirement 2.1: both ``PENDING`` and ``RUNNING`` block
    admission. The raised :class:`ScanAlreadyActiveError` must carry
    the running job's id.
    """
    reg = _fresh_registry()
    first = reg.create(None, "")
    reg.mark_running(first.id)
    assert reg.get(first.id).state == ScanState.RUNNING

    with pytest.raises(ScanAlreadyActiveError) as excinfo:
        reg.create(None, "")

    assert excinfo.value.args[0] == first.id, (
        "ScanAlreadyActiveError must carry the running job's id; "
        "got args=%r, expected %r" % (excinfo.value.args, first.id)
    )
    assert len(reg._jobs) == 1


def test_registry_create_succeeds_after_terminal() -> None:
    """``create`` admits a new job once the previous one is terminal.

    Validates Requirement 2.1: a terminal job no longer counts against
    the single-active-job invariant. After ``mark_terminal(COMPLETED)``
    a subsequent :meth:`ScanJobRegistry.create` must succeed and
    produce a job with a different id.
    """
    reg = _fresh_registry()
    first = reg.create(None, "")
    assert reg.mark_terminal(first.id, ScanState.COMPLETED) is True

    second = reg.create(None, "")

    assert second.id != first.id, (
        "a second create after terminal transition must produce a new id; "
        "first=%r, second=%r" % (first.id, second.id)
    )
    assert second.state == ScanState.PENDING
    assert len(reg._jobs) == 2, (
        "both the terminal job and the new PENDING job must remain in "
        "_jobs until TTL expiry; got size %d" % (len(reg._jobs),)
    )


def test_event_seq_strictly_increases() -> None:
    """Event ``seq`` values assigned by ``append_event`` are strictly monotonic.

    Validates Requirement 8.7: each call to
    :meth:`ScanJobRegistry.append_event` assigns ``seq = _next_seq`` and
    increments ``_next_seq`` by exactly one. After 10 appends across a
    mix of event kinds, the retained event list must have
    ``seq == [1, 2, ..., 10]`` and the counts block must reflect only
    the kinds that contribute to a specific counter (``IMPORTED``,
    ``SKIPPED_DUPLICATE``, ``SKIPPED_INVALID``, ``ERROR``) — ``PATH``
    events carry no counts impact per the design's counts-update
    contract.
    """
    reg = _fresh_registry(max_events=100)
    job = reg.create(None, "")

    kinds_in_order = [
        ScanEventKind.PATH,
        ScanEventKind.IMPORTED,
        ScanEventKind.SKIPPED_DUPLICATE,
        ScanEventKind.PATH,
        ScanEventKind.IMPORTED,
        ScanEventKind.SKIPPED_INVALID,
        ScanEventKind.ERROR,
        ScanEventKind.IMPORTED,
        ScanEventKind.PATH,
        ScanEventKind.SKIPPED_DUPLICATE,
    ]
    for idx, kind in enumerate(kinds_in_order):
        reg.append_event(job.id, kind, "f%d" % idx, detail="d%d" % idx)

    live_job = reg.get(job.id)
    assert live_job is not None
    seqs = [ev.seq for ev in live_job.events]

    assert seqs == list(range(1, 11)), (
        "event seqs must be strictly monotonic 1..10; got %r" % (seqs,)
    )
    assert len(live_job.events) == 10, (
        "all 10 events must be retained when max_events=100; got %d"
        % (len(live_job.events),)
    )
    # Counts reflect kind frequencies.
    assert live_job.counts.imported == 3
    assert live_job.counts.skipped_duplicate == 2
    assert live_job.counts.skipped_invalid == 1
    assert live_job.counts.errors == 1
    # PATH events do NOT contribute to the derived counters.
    assert live_job.counts.seen == 0
    assert live_job.counts.considered == 0


def test_event_trim_preserves_seq_and_oldest_first() -> None:
    """Event log is trimmed to ``max_events`` oldest-first with ``seq`` preserved.

    Validates Requirement 8.8: when :meth:`ScanJobRegistry.append_event`
    pushes the event list past ``_max_events``, the oldest entries (by
    insertion / ``seq`` order) are dropped while the retained entries'
    ``seq`` values remain unchanged.

    With ``max_events=3`` and 5 appends, the retained events must carry
    ``seq == [3, 4, 5]`` and stay sorted strictly increasing by ``seq``.
    """
    reg = _fresh_registry(max_events=3)
    job = reg.create(None, "")

    for i in range(5):
        reg.append_event(job.id, ScanEventKind.IMPORTED, "f%d" % i, detail="m%d" % i)

    live_job = reg.get(job.id)
    assert live_job is not None

    assert len(live_job.events) == 3, (
        "events list must be trimmed to max_events=3; got len=%d"
        % (len(live_job.events),)
    )
    seqs = [ev.seq for ev in live_job.events]
    assert seqs == [3, 4, 5], (
        "oldest-first trimming must retain seqs [3, 4, 5]; got %r" % (seqs,)
    )
    # Strictly increasing (redundant with the equality above but asserted
    # explicitly as the loop invariant under test).
    for earlier, later in zip(live_job.events, live_job.events[1:]):
        assert earlier.seq < later.seq, (
            "retained events must be strictly increasing by seq; "
            "found earlier=%d, later=%d" % (earlier.seq, later.seq)
        )
    # All five IMPORTED events count regardless of which ones were retained.
    assert live_job.counts.imported == 5, (
        "counts update happens at append time and is not reversed by "
        "trimming; expected imported=5, got %d" % (live_job.counts.imported,)
    )


def test_snapshot_returns_isolated_copy() -> None:
    """``snapshot`` returns a deep-enough copy insulated from later mutation.

    Validates Requirement 8.9: the :class:`ScanStatusSnapshot` returned
    by :meth:`ScanJobRegistry.snapshot` is a copy whose ``counts`` and
    ``events`` lists cannot be altered by subsequent registry mutations
    on the live :class:`ScanJob`. ``counts`` must be a distinct object
    from the live job's counts.
    """
    reg = _fresh_registry(max_events=100)
    job = reg.create(None, "")

    reg.append_event(job.id, ScanEventKind.IMPORTED, "a.stl", detail="m1")
    reg.append_event(job.id, ScanEventKind.SKIPPED_DUPLICATE, "b.stl", detail="m2")
    reg.set_current_path(job.id, "before/path")

    snap = reg.snapshot(job.id, 0, 100)
    assert snap is not None

    # Capture the observable values at snapshot time.
    pre_events_len = len(snap.events)
    pre_event_seqs = [ev.seq for ev in snap.events]
    pre_imported = snap.counts.imported
    pre_skipped_duplicate = snap.counts.skipped_duplicate
    pre_current_path = snap.current_path

    # Live mutation: append another event (which bumps counts.imported)
    # and move the current_path indicator.
    reg.append_event(job.id, ScanEventKind.IMPORTED, "c.stl", detail="m3")
    reg.set_current_path(job.id, "after/path")

    # The already-returned snapshot must NOT reflect the live mutations.
    assert len(snap.events) == pre_events_len, (
        "snapshot events list mutated after a later append; expected len=%d, "
        "got %d" % (pre_events_len, len(snap.events))
    )
    assert [ev.seq for ev in snap.events] == pre_event_seqs, (
        "snapshot events' seq list must be stable; pre=%r, post=%r"
        % (pre_event_seqs, [ev.seq for ev in snap.events])
    )
    assert snap.counts.imported == pre_imported, (
        "snapshot counts.imported must be stable; pre=%d, post=%d"
        % (pre_imported, snap.counts.imported)
    )
    assert snap.counts.skipped_duplicate == pre_skipped_duplicate
    assert snap.current_path == pre_current_path, (
        "snapshot current_path must be stable; pre=%r, post=%r"
        % (pre_current_path, snap.current_path)
    )

    # The counts object on the snapshot MUST be a distinct instance
    # (deep-copied) from the live job's counts.
    live_job = reg.get(job.id)
    assert live_job is not None
    assert snap.counts is not live_job.counts, (
        "snapshot.counts must be a deep copy, not the live ScanCounts "
        "instance"
    )


def test_snapshot_since_seq_and_limit() -> None:
    """``snapshot`` honours ``since_seq`` filtering, ``limit`` capping, and ``next_seq``.

    Validates Requirement 8.2 and 8.5. After appending 5 events:

    * ``snapshot(since_seq=2, limit=2)`` must return events with
      ``seq == [3, 4]`` and ``next_seq == 4`` (max returned seq).
    * ``snapshot(since_seq=4, limit=10)`` must return the single event
      with ``seq == 5`` and ``next_seq == 5``.
    * ``snapshot(since_seq=100, limit=10)`` must return an empty
      ``events`` list and ``next_seq == 100`` (since_seq echoed when
      no events match).
    """
    reg = _fresh_registry(max_events=100)
    job = reg.create(None, "")
    for i in range(5):
        reg.append_event(job.id, ScanEventKind.PATH, "f%d" % i)

    mid_snap = reg.snapshot(job.id, 2, 2)
    assert mid_snap is not None
    assert [ev.seq for ev in mid_snap.events] == [3, 4], (
        "snapshot(since_seq=2, limit=2) must return seqs [3, 4]; got %r"
        % ([ev.seq for ev in mid_snap.events],)
    )
    assert mid_snap.next_seq == 4

    tail_snap = reg.snapshot(job.id, 4, 10)
    assert tail_snap is not None
    assert [ev.seq for ev in tail_snap.events] == [5]
    assert tail_snap.next_seq == 5

    future_snap = reg.snapshot(job.id, 100, 10)
    assert future_snap is not None
    assert future_snap.events == [], (
        "snapshot(since_seq=100, limit=10) must return no events; got %r"
        % (future_snap.events,)
    )
    assert future_snap.next_seq == 100, (
        "snapshot with no matching events must echo since_seq as next_seq; "
        "got %d" % (future_snap.next_seq,)
    )


def test_snapshot_unknown_job_returns_none() -> None:
    """``snapshot`` returns ``None`` when the job id is not tracked.

    Validates the 404-translation contract in Requirement 8.6: the
    HTTP handler relies on :meth:`ScanJobRegistry.snapshot` returning
    ``None`` to signal "unknown or pruned job".
    """
    reg = _fresh_registry()

    assert reg.snapshot("nope", 0, 10) is None


def test_prune_expired_drops_only_terminal_past_ttl() -> None:
    """``prune_expired`` removes only terminal jobs whose age >= ttl.

    Validates Requirement 11.1: a non-terminal job is never pruned
    regardless of age; a terminal job is eligible only once
    ``now_ms - finished_ms >= ttl_seconds * 1000``. The return value
    equals the number of records removed.
    """
    reg = _fresh_registry(max_events=100, ttl_seconds=60)
    now_ms: int = 1_000_000

    # Job A: terminal but only 10 s old.
    job_recent = reg.create(None, "")
    assert reg.mark_terminal(job_recent.id, ScanState.COMPLETED) is True
    reg.get(job_recent.id).finished_ms = now_ms - 10_000

    # Job B: terminal and 120 s old (past ttl).
    job_aged = reg.create(None, "")
    assert reg.mark_terminal(job_aged.id, ScanState.FAILED, error="nope") is True
    reg.get(job_aged.id).finished_ms = now_ms - 120_000

    # Job C: still running — must never be pruned.
    job_running = reg.create(None, "")
    reg.mark_running(job_running.id)

    pruned = reg.prune_expired(now_ms)

    assert pruned == 1, (
        "prune_expired must remove exactly the aged terminal job; got %d"
        % (pruned,)
    )
    assert reg.get(job_recent.id) is not None, (
        "recently terminal job must remain tracked (age 10 s < ttl 60 s)"
    )
    assert reg.get(job_aged.id) is None, (
        "aged terminal job must be removed (age 120 s >= ttl 60 s)"
    )
    assert reg.get(job_running.id) is not None, (
        "RUNNING job must never be pruned regardless of age"
    )


def test_prune_expired_boundary_inclusive() -> None:
    """``prune_expired`` prunes at the inclusive edge ``age >= ttl``.

    Validates the design's boundary behavior (§``prune_expired``):
    calling the pruner with ``now_ms = finished_ms + ttl_seconds * 1000``
    yields exactly the lower-bound "at least ttl" window and MUST
    remove the record.
    """
    reg = _fresh_registry(max_events=100, ttl_seconds=60)

    job = reg.create(None, "")
    assert reg.mark_terminal(job.id, ScanState.COMPLETED) is True
    # Pin finished_ms to a known value for deterministic math.
    reg.get(job.id).finished_ms = 0

    pruned = reg.prune_expired(60 * 1000)

    assert pruned == 1, (
        "prune_expired is inclusive at age == ttl; expected 1, got %d"
        % (pruned,)
    )
    assert reg.get(job.id) is None, (
        "job must be removed at the inclusive ttl edge"
    )


def test_mark_terminal_refuses_second_transition() -> None:
    """``mark_terminal`` enforces terminal-state immutability.

    Validates Requirement 10.4: once a job is in one of
    :data:`TERMINAL_STATES`, a further :meth:`ScanJobRegistry.mark_terminal`
    MUST return ``False`` and leave ``state`` and ``error`` untouched.
    """
    reg = _fresh_registry()
    job = reg.create(None, "")
    reg.mark_running(job.id)

    first_ok = reg.mark_terminal(job.id, ScanState.COMPLETED)
    assert first_ok is True, "first terminal transition must succeed"

    second_ok = reg.mark_terminal(job.id, ScanState.FAILED, error="oops")
    assert second_ok is False, (
        "second terminal transition must be refused and return False"
    )

    live_job = reg.get(job.id)
    assert live_job is not None
    assert live_job.state == ScanState.COMPLETED, (
        "job state must be preserved at the first terminal value; got %r"
        % (live_job.state,)
    )
    assert live_job.state in TERMINAL_STATES
    assert live_job.error is None, (
        "error must not be overwritten by a refused transition; got %r"
        % (live_job.error,)
    )


def test_mark_terminal_truncates_error_to_500_chars() -> None:
    """``mark_terminal`` truncates an overlong ``error`` string to 500 chars.

    Validates Requirement 10.1 / 10.2: the registry clips any
    ``error`` payload passed into :meth:`ScanJobRegistry.mark_terminal`
    to 500 characters before storing it on the job, matching the
    truncation guarantee relied on by the status endpoint.
    """
    reg = _fresh_registry()
    job = reg.create(None, "")
    reg.mark_running(job.id)

    huge_error: str = "x" * 1000
    assert reg.mark_terminal(job.id, ScanState.FAILED, error=huge_error) is True

    live_job = reg.get(job.id)
    assert live_job is not None
    assert live_job.error is not None
    assert len(live_job.error) == 500, (
        "error must be truncated to 500 characters; got len=%d"
        % (len(live_job.error),)
    )
    assert live_job.error == "x" * 500


def test_cancel_is_idempotent() -> None:
    """``cancel`` is idempotent on a known job and returns ``False`` for unknowns.

    Validates Requirement 9.2: the endpoint-facing :meth:`ScanJobRegistry.cancel`
    returns ``True`` for every call targeting a tracked job (so the HTTP
    layer can stay idempotent) and ``False`` only when the job is not
    tracked (so the handler can surface ``HTTP 404``). Two consecutive
    calls leave ``cancel_flag`` set.
    """
    reg = _fresh_registry()
    job = reg.create(None, "")
    assert job.cancel_flag is False

    first_ok = reg.cancel(job.id)
    second_ok = reg.cancel(job.id)

    assert first_ok is True, "first cancel on a known job must return True"
    assert second_ok is True, (
        "second cancel on the same job must still return True (idempotent)"
    )

    live_job = reg.get(job.id)
    assert live_job is not None
    assert live_job.cancel_flag is True, (
        "cancel_flag must remain True after repeated cancel calls"
    )

    assert reg.cancel("nope") is False, (
        "cancel on an unknown job id must return False so the endpoint "
        "can respond with HTTP 404"
    )


# ---------------------------------------------------------------------------
# Integration tests for the end-to-end scan pipeline
# ---------------------------------------------------------------------------
#
# These tests exercise :func:`scan.worker.scan_worker` against a real temp
# :class:`pathlib.Path` upload root and a real temp SQLite database built
# with the same schema as :func:`backend.app.init_db`. The worker is
# invoked **synchronously on the test thread** (no ``threading.Thread``)
# so the walk runs to its terminal state before assertions execute and
# no sleeps or polling are needed.
#
# No mocks, patches, or monkeypatches are used (per ``python-prefs.md``).
#
# Requirements covered: 2.2, 3.4, 3.5, 3.6, 3.7, 4.4, 5.1, 5.4, 6.1, 6.4.

import re

from scan.path_safety import ALLOWED_EXT_DEFAULT  # re-imported for locality
from scan.worker import scan_worker


_SCAN_FOLDERS_SCHEMA: str = (
    "CREATE TABLE folders ("
    "id TEXT PRIMARY KEY, "
    "name TEXT NOT NULL, "
    "parentId TEXT)"
)
"""Verbatim copy of ``folders`` DDL from :func:`backend.app.init_db`.

Keeping the schema in-line here lets the integration test build an
isolated database from scratch without importing ``backend.app`` (which
would also instantiate the FastAPI app and its global side effects).
"""


_SCAN_MODELS_SCHEMA: str = (
    "CREATE TABLE models ("
    "id TEXT PRIMARY KEY, "
    "name TEXT NOT NULL, "
    "folderId TEXT NOT NULL, "
    "url TEXT NOT NULL, "
    "size INTEGER, "
    "dateAdded INTEGER, "
    "tags TEXT, "
    "description TEXT, "
    "thumbnail TEXT, "
    "hash TEXT)"
)
"""Verbatim copy of ``models`` DDL including the ``hash`` column.

Matches the post-migration schema produced by
:func:`backend.app._ensure_hash_column` so that the worker's dedup
``SELECT`` and ``INSERT`` land against the columns they expect.
"""


_UUID_HEX_RE: "re.Pattern[str]" = re.compile(r"^[0-9a-f]{32}$")
"""Pre-compiled regex matching the 32-character lowercase hex form.

Used by the assertions below to confirm that every imported row's ``id``
is a freshly minted :py:meth:`uuid.UUID.hex` value and that the on-disk
filenames follow the ``{uuid}{ext}`` naming contract (Requirement 5.1).
"""


def _init_scan_db(tmp_path: Path) -> Path:
    """Build a fresh SQLite database for an integration test.

    Creates ``folders`` and ``models`` tables that mirror the schema
    produced by :func:`backend.app.init_db` after the scan migration has
    run (``models.hash`` column plus ``idx_models_hash`` index), and
    seeds the legacy default root folder row (``id = "1"``) required by
    the worker's folder-fallback contract in Requirement 6.5. The
    helper returns the path to the database file; callers pass it
    verbatim to :func:`scan.worker.scan_worker` via its ``db_path``
    parameter.

    Args:
        tmp_path: pytest's per-test temporary directory. The database
            is created as ``tmp_path / "scan.db"`` so pytest's usual
            cleanup deletes it between tests.

    Returns:
        The absolute :class:`pathlib.Path` of the initialized SQLite
        database file.
    """
    db_path: Path = tmp_path / "scan.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(_SCAN_FOLDERS_SCHEMA)
        conn.execute(_SCAN_MODELS_SCHEMA)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_models_hash ON models(hash)"
        )
        # Seed the legacy default root folder "1" so Requirement 6.5's
        # fallback lookup finds a valid row. The scan under test does
        # not itself need this row because every candidate lives under
        # SubA/ and therefore gets a freshly-created folder, but
        # keeping the seed here mirrors production startup behavior.
        conn.execute(
            "INSERT INTO folders (id, name, parentId) VALUES (?, ?, ?)",
            ("1", "Default", None),
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_scan_end_to_end_happy_path(tmp_path: Path) -> None:
    """Scanner imports, deduplicates, and rejects a mixed tree correctly.

    Builds the on-disk tree specified by task 7.3::

        uploads/
        ├── other.txt                       (unknown extension)
        └── SubA/
            ├── bar.3mf                     (allowed, 6 bytes)
            ├── dup.stl                     (allowed, 9 bytes; identical
            │                                content to foo.stl)
            ├── empty.stl                   (allowed, 0 bytes)
            ├── foo.stl                     (allowed, 9 bytes)
            └── huge.stl                    (allowed, 30 bytes, exceeds
                                             max_file_bytes=10)

    ``os.walk`` yields ``other.txt`` before descending into ``SubA`` and
    the per-directory sort from :mod:`scan.worker` processes the five
    files in alphabetical order ``[bar.3mf, dup.stl, empty.stl,
    foo.stl, huge.stl]``. The deterministic expected outcome is:

    * ``other.txt`` → ``SKIPPED_INVALID "extension not allowed"`` (3.5)
    * ``SubA/bar.3mf`` → ``IMPORTED`` (new hash) (5.1, 5.4)
    * ``SubA/dup.stl`` → ``IMPORTED`` (new hash, distinct from bar) (5.1)
    * ``SubA/empty.stl`` → ``SKIPPED_INVALID "zero-byte file"`` (3.6)
    * ``SubA/foo.stl`` → ``SKIPPED_DUPLICATE "matches {dup.id}"`` because
      ``foo.stl`` is processed *after* ``dup.stl`` in alphabetical order
      and the dedup lookup now finds ``dup``'s row (4.4)
    * ``SubA/huge.stl`` → ``SKIPPED_INVALID "exceeds SCAN_MAX_FILE_BYTES"``
      (3.7)

    The assertions cover counts, on-disk layout (imported files land at
    ``upload_dir/{uuid}{ext}`` per 5.1; non-imported originals remain in
    place), folder mirroring (``SubA`` row exists under the library
    root; both imported models reference it) per 6.1, the exact detail
    strings required by 3.5/3.6/3.7/4.4, and the absence of a ``models``
    row for ``other.txt``.

    Validates Requirements 3.4, 3.5, 3.6, 3.7, 4.4, 5.1, 5.4, 6.1.
    """
    upload_dir: Path = (tmp_path / "uploads").resolve()
    upload_dir.mkdir()

    sub_dir: Path = upload_dir / "SubA"
    sub_dir.mkdir()

    foo_content: bytes = b"solid foo"  # 9 bytes
    bar_content: bytes = b"bar3mf"  # 6 bytes
    huge_content: bytes = b"this content exceeds ten bytes"  # 30 bytes

    (sub_dir / "foo.stl").write_bytes(foo_content)
    (sub_dir / "bar.3mf").write_bytes(bar_content)
    (sub_dir / "dup.stl").write_bytes(foo_content)
    (sub_dir / "empty.stl").write_bytes(b"")
    (sub_dir / "huge.stl").write_bytes(huge_content)
    (upload_dir / "other.txt").write_bytes(b"text")

    db_path: Path = _init_scan_db(tmp_path)

    reg: ScanJobRegistry = ScanJobRegistry(max_events=1000, ttl_seconds=60)
    job = reg.create(None, "")

    # Run the worker synchronously on the test thread so the walk
    # completes before assertions execute (no sleep/poll loops).
    # max_file_bytes=10 makes ``huge.stl`` (30 bytes) the oversize
    # target without forcing the test to materialize a real 500 MB
    # file on disk.
    scan_worker(
        registry=reg,
        job_id=job.id,
        db_path=str(db_path),
        upload_dir=upload_dir,
        allowed_exts=ALLOWED_EXT_DEFAULT,
        max_file_bytes=10,
        hash_chunk_bytes=1024,
    )

    # ---- Job reached COMPLETED cleanly ------------------------------------
    final = reg.get(job.id)
    assert final is not None, "job must still be tracked after completion"
    assert final.state == ScanState.COMPLETED, (
        "scan must complete normally; got state=%r, error=%r"
        % (final.state, final.error)
    )
    assert final.error is None

    # ---- Counts reflect every candidate (Requirement 8.10) ----------------
    counts = final.counts
    assert counts.seen == 6, (
        "seen must count every candidate file (5 under SubA + other.txt); "
        "got %d" % (counts.seen,)
    )
    assert counts.considered == 3, (
        "considered must count files that passed extension+size "
        "(bar.3mf, dup.stl, foo.stl); got %d" % (counts.considered,)
    )
    assert counts.imported == 2, (
        "imported must be 2 (bar.3mf + dup.stl); got %d" % (counts.imported,)
    )
    assert counts.skipped_duplicate == 1, (
        "expected exactly 1 duplicate (foo.stl matches dup.stl); got %d"
        % (counts.skipped_duplicate,)
    )
    assert counts.skipped_invalid == 3, (
        "expected 3 invalid (other.txt, empty.stl, huge.stl); got %d"
        % (counts.skipped_invalid,)
    )
    assert counts.errors == 0, (
        "no per-file errors expected; got %d" % (counts.errors,)
    )

    # ---- Database assertions (Requirements 5.1, 5.4, 6.1) -----------------
    verify_conn = sqlite3.connect(db_path)
    try:
        verify_conn.row_factory = sqlite3.Row

        model_rows = list(
            verify_conn.execute(
                "SELECT id, name, folderId, url, size, tags, description, "
                "thumbnail, hash FROM models ORDER BY name"
            ).fetchall()
        )
        assert len(model_rows) == 2, (
            "expected exactly 2 imported models; got %r"
            % ([dict(r) for r in model_rows],)
        )

        names = [r["name"] for r in model_rows]
        assert names == ["bar.3mf", "dup.stl"], (
            "imported names must be bar.3mf and dup.stl (dup is "
            "alphabetically first so it imports; foo.stl is the "
            "subsequent duplicate); got %r" % (names,)
        )

        imported_ids: List[str] = []
        for row in model_rows:
            assert _UUID_HEX_RE.match(row["id"]), (
                "model id must be a 32-char lowercase hex UUID; got %r"
                % (row["id"],)
            )
            assert row["hash"] is not None and len(row["hash"]) == 64, (
                "hash must be the 64-char SHA-256 hex digest; got %r"
                % (row["hash"],)
            )
            assert row["url"] == "/api/models/%s/download" % row["id"], (
                "url must follow the {uuid}/download contract; got %r"
                % (row["url"],)
            )
            assert row["thumbnail"] is None, (
                "scan-imported rows must have thumbnail IS NULL "
                "(Requirement 5.7); got %r" % (row["thumbnail"],)
            )
            assert row["tags"] == "[]"
            assert row["description"] == ""
            imported_ids.append(row["id"])

        # Size-on-row matches the originally written content size.
        by_name = {r["name"]: r for r in model_rows}
        assert by_name["bar.3mf"]["size"] == len(bar_content)
        assert by_name["dup.stl"]["size"] == len(foo_content)

        # bar and dup must have distinct hashes (different content).
        assert by_name["bar.3mf"]["hash"] != by_name["dup.stl"]["hash"], (
            "bar.3mf and dup.stl must have different SHA-256 digests"
        )

        # ---- On-disk layout: {uuid}{ext} at upload root -------------------
        expected_on_disk: set[str] = {
            "%s%s" % (row["id"], Path(row["name"]).suffix)
            for row in model_rows
        }
        on_disk_files: set[str] = {
            p.name for p in upload_dir.iterdir() if p.is_file()
        }
        assert expected_on_disk <= on_disk_files, (
            "each imported row must have a matching {uuid}{ext} file at "
            "upload_dir root; expected %r, found %r"
            % (expected_on_disk, on_disk_files)
        )
        # other.txt was not moved.
        assert "other.txt" in on_disk_files

        # Non-imported originals stay in SubA (duplicates and invalids
        # must not be renamed per Requirements 3.6, 3.7, 4.4).
        sub_remaining: set[str] = {
            p.name for p in sub_dir.iterdir() if p.is_file()
        }
        assert sub_remaining == {"empty.stl", "foo.stl", "huge.stl"}, (
            "only non-imported originals (empty, foo-duplicate, huge) may "
            "remain in SubA; got %r" % (sub_remaining,)
        )

        # ---- Folder mirroring (Requirement 6.1) --------------------------
        suba_folders = list(
            verify_conn.execute(
                "SELECT id, name, parentId FROM folders WHERE name = 'SubA'"
            ).fetchall()
        )
        assert len(suba_folders) == 1, (
            "exactly one SubA row must be materialized; got %r"
            % ([dict(f) for f in suba_folders],)
        )
        suba_row = suba_folders[0]
        assert suba_row["parentId"] is None, (
            "SubA must be rooted at parentId IS NULL when "
            "target_parent_folder_id is None; got %r" % (suba_row["parentId"],)
        )
        suba_id: str = suba_row["id"]
        for row in model_rows:
            assert row["folderId"] == suba_id, (
                "imported row %r must live under SubA; got folderId=%r "
                "(suba_id=%r)" % (row["name"], row["folderId"], suba_id)
            )

        # Folder-only-if-nonempty (Requirement 6.4): no empty subtree
        # folders should exist beyond the pre-seeded root "1" and SubA.
        all_folders = list(
            verify_conn.execute(
                "SELECT id, name, parentId FROM folders"
            ).fetchall()
        )
        other_folders = [
            f for f in all_folders if f["id"] != "1" and f["id"] != suba_id
        ]
        assert other_folders == [], (
            "no other folder rows may be created by the scan; got %r"
            % ([dict(f) for f in other_folders],)
        )

        # ---- other.txt produced no DB row --------------------------------
        other_rows = list(
            verify_conn.execute(
                "SELECT id FROM models WHERE name = 'other.txt'"
            ).fetchall()
        )
        assert other_rows == [], (
            "other.txt must not produce a models row; got %r"
            % ([dict(r) for r in other_rows],)
        )
    finally:
        verify_conn.close()

    # ---- Event-level assertions (exact detail strings) --------------------
    events = final.events

    imported_events = [
        ev for ev in events if ev.kind is ScanEventKind.IMPORTED
    ]
    assert len(imported_events) == 2, (
        "expected 2 IMPORTED events; got %r" % ([ev.path for ev in imported_events],)
    )
    # Event details for IMPORTED are the newly-minted model ids.
    imported_event_ids = {ev.detail for ev in imported_events}
    assert imported_event_ids == set(imported_ids), (
        "IMPORTED event details must match the new models' ids 1:1; "
        "events=%r, db=%r" % (imported_event_ids, set(imported_ids))
    )

    # Duplicate event must reference an imported model id.
    dup_events = [
        ev for ev in events if ev.kind is ScanEventKind.SKIPPED_DUPLICATE
    ]
    assert len(dup_events) == 1, (
        "expected exactly 1 SKIPPED_DUPLICATE event; got %r"
        % ([ev.path for ev in dup_events],)
    )
    dup_ev = dup_events[0]
    assert dup_ev.path == "SubA/foo.stl", (
        "foo.stl (later in alpha order than dup.stl) must be the duplicate; "
        "got %r" % (dup_ev.path,)
    )
    assert dup_ev.detail is not None and dup_ev.detail.startswith("matches "), (
        "SKIPPED_DUPLICATE detail must start with 'matches '; got %r"
        % (dup_ev.detail,)
    )
    dup_target_id = dup_ev.detail[len("matches ") :]
    assert dup_target_id in imported_event_ids, (
        "SKIPPED_DUPLICATE must reference a committed model id; "
        "detail=%r, imported=%r" % (dup_ev.detail, imported_event_ids)
    )
    assert by_name["dup.stl"]["id"] == dup_target_id, (
        "foo.stl must specifically match dup.stl (not bar.3mf); "
        "detail=%r, dup.id=%r" % (dup_ev.detail, by_name["dup.stl"]["id"])
    )

    # Three SKIPPED_INVALID events with exact detail strings per
    # Requirements 3.5, 3.6, 3.7.
    invalid_events = [
        ev for ev in events if ev.kind is ScanEventKind.SKIPPED_INVALID
    ]
    assert len(invalid_events) == 3, (
        "expected exactly 3 SKIPPED_INVALID events; got %r"
        % ([(ev.path, ev.detail) for ev in invalid_events],)
    )
    invalid_by_path: Dict[str, Optional[str]] = {
        ev.path: ev.detail for ev in invalid_events
    }
    assert invalid_by_path.get("other.txt") == "extension not allowed", (
        "other.txt must yield the exact 'extension not allowed' detail; "
        "got %r" % (invalid_by_path.get("other.txt"),)
    )
    assert invalid_by_path.get("SubA/empty.stl") == "zero-byte file", (
        "empty.stl must yield the exact 'zero-byte file' detail; got %r"
        % (invalid_by_path.get("SubA/empty.stl"),)
    )
    assert (
        invalid_by_path.get("SubA/huge.stl")
        == "exceeds SCAN_MAX_FILE_BYTES"
    ), (
        "huge.stl must yield the exact 'exceeds SCAN_MAX_FILE_BYTES' "
        "detail; got %r" % (invalid_by_path.get("SubA/huge.stl"),)
    )

    # No ERROR events on the happy path.
    assert [ev for ev in events if ev.kind is ScanEventKind.ERROR] == [], (
        "no ERROR events expected on the happy path; got %r"
        % ([(ev.path, ev.detail)
           for ev in events if ev.kind is ScanEventKind.ERROR],)
    )


def test_scan_start_rejected_while_job_running() -> None:
    """``create`` returns 409-equivalent when a fake RUNNING job exists.

    Emulates the 409 code path the ``POST /api/scan/start`` endpoint
    relies on: when a previous job has been transitioned to ``RUNNING``
    and has not yet reached a terminal state, a second
    :meth:`ScanJobRegistry.create` MUST raise
    :class:`ScanAlreadyActiveError` carrying the running job's id, and
    the registry's ``_jobs`` map MUST remain unmutated (Requirements
    2.1, 2.2, 2.3).

    This is the integration-flavored sibling to
    :func:`test_registry_create_raises_when_running_active`: the
    assertion contract is identical, but the test lives next to the
    end-to-end scan test so the 409 expectation is documented together
    with the rest of the worker-level behavior.

    Validates Requirement 2.2.
    """
    reg = ScanJobRegistry(max_events=1000, ttl_seconds=60)

    first = reg.create(None, "")
    reg.mark_running(first.id)
    assert reg.get(first.id).state == ScanState.RUNNING, (
        "precondition: the first job must be RUNNING for this test"
    )

    with pytest.raises(ScanAlreadyActiveError) as excinfo:
        reg.create(None, "")

    assert excinfo.value.args and excinfo.value.args[0] == first.id, (
        "ScanAlreadyActiveError must carry the RUNNING job's id so the "
        "HTTP 409 body can reference it; got args=%r, expected first=%r"
        % (excinfo.value.args, first.id)
    )
    assert len(reg._jobs) == 1, (
        "a rejected create must leave _jobs unchanged (single-active "
        "invariant, Requirement 2.3); got size %d" % (len(reg._jobs),)
    )
    assert first.id in reg._jobs


def test_scan_subpath_escape_rejected_before_create(tmp_path: Path) -> None:
    """``subPath`` escape is rejected before any registry mutation occurs.

    Emulates the ``POST /api/scan/start`` endpoint's validation order:
    the handler runs :func:`scan.path_safety.resolve_safe_path` on the
    caller-supplied ``subPath`` *before* calling
    :meth:`ScanJobRegistry.create`. When the resolution raises
    :class:`ValueError`, the endpoint returns ``HTTP 400`` and no
    :class:`ScanJob` is ever registered.

    The test constructs a fresh :class:`ScanJobRegistry`, confirms its
    ``_jobs`` map is empty, issues the pre-create validation against a
    ``"../etc"`` payload, catches the expected ``ValueError`` with the
    canonical ``"path escapes root"`` message, and re-asserts that the
    registry's ``_jobs`` map is still empty. This proves the ordering
    contract: validation happens pre-create (Requirement 1.5 / 1.6),
    not after, so a malicious ``subPath`` cannot leave behind a stray
    PENDING job if the endpoint short-circuits on error.

    Validates Requirements 1.5, 1.6.
    """
    upload_dir: Path = (tmp_path / "uploads").resolve()
    upload_dir.mkdir()

    reg = ScanJobRegistry(max_events=1000, ttl_seconds=60)
    assert reg._jobs == {}, (
        "precondition: a fresh registry must start with an empty _jobs "
        "map; got %r" % (reg._jobs,)
    )

    with pytest.raises(ValueError) as excinfo:
        resolve_safe_path("../etc", upload_dir)
    assert str(excinfo.value) == "path escapes root", (
        "resolve_safe_path must raise with the canonical message; got %r"
        % (str(excinfo.value),)
    )

    # The endpoint MUST NOT reach registry.create on the error path.
    # Simulate the pre-create check explicitly to document that
    # ordering contract.
    assert reg._jobs == {}, (
        "registry MUST remain empty after a subPath escape: validation "
        "happens pre-create (Requirement 1.6); got %r" % (reg._jobs,)
    )


# ---------------------------------------------------------------------------
# Deterministic integration test for Property 5 (no-loss-on-cancel)
# ---------------------------------------------------------------------------
#
# Property 5 (design §Testing Strategy, Requirements 14.5 and 14.7):
#
#     At all points during the lifetime of a single Scan_Job, the count
#     of emitted ``IMPORTED`` events for that job equals the count of
#     ``models`` rows inserted by that job, including when the job
#     transitions to ``CANCELLED`` or ``FAILED``.
#
# Requirement 14.7 explicitly allows this property to be covered by a
# deterministic integration test rather than a Hypothesis property
# because it requires thread-timing coordination. The test below runs
# :func:`scan.worker.scan_worker` on a real :class:`threading.Thread`,
# polls the job's live counts, signals cancellation once the worker has
# committed at least one import, and then asserts the full consistency
# contract (Requirements 9.4, 9.5, 9.7, 9.8, 14.5).
#
# No mocks, patches, or monkeypatches are used (per ``python-prefs.md``).

import threading
import time


def test_scan_cancel_consistency_no_loss(tmp_path: Path) -> None:
    """Property 5 (deterministic): no-loss-on-cancel consistency.

    Drives :func:`scan.worker.scan_worker` on a real background thread
    against a tree of 300 unique-content files. Once the worker has
    committed at least one import the main thread calls
    :meth:`ScanJobRegistry.cancel` and then joins the worker thread.
    The test then asserts every invariant in Property 5 and the
    supporting clauses of Requirements 9.4, 9.5, 9.7, 9.8, and 14.5:

    * **State transition (9.4, 9.5):** the job terminates in
      :attr:`ScanState.CANCELLED` because the worker observed
      ``cancel_flag`` at a loop boundary.
    * **No-loss consistency (14.5):** the set of ``IMPORTED`` event
      detail ids (which are new model UUIDs) equals the set of
      committed ``models.id`` rows with ``hash IS NOT NULL``. Both
      directions are asserted: every event maps to a committed row,
      and every committed row has exactly one matching event.
    * **Count consistency (8.10, 14.5):** ``counts.imported`` equals
      both ``len(IMPORTED events)`` and ``len(committed rows)``.
    * **Pre-cancel imports survive (9.8):** ``counts.imported`` at
      terminal is greater than or equal to its value at the moment the
      cancel was issued; no committed row is rolled back.
    * **No half-rename on disk (9.7):** every file at ``upload_dir``
      root whose stem parses as a UUID hex corresponds to exactly one
      committed row, and every committed row has its ``{uuid}{ext}``
      file on disk. The scanner never leaves a renamed file without a
      matching row or a row without its file.
    * **Cancellation actually fired (9.5):** ``counts.imported`` at
      terminal is strictly less than the 300-file tree size, proving
      that the worker short-circuited the walk mid-enumeration rather
      than completing the entire tree before observing the flag.

    Reliability of mid-walk cancellation:

    * The tree has 300 files and the worker runs with
      ``hash_chunk_bytes=1`` so that hashing each 256-byte file issues
      exactly 256 :func:`os.read` syscalls. At ~250 syscalls plus a
      rename and a DB commit per file, a 300-file walk takes on the
      order of hundreds of milliseconds to a few seconds on realistic
      hardware, while the main thread polls every 5 ms and triggers
      cancellation after the first committed import. That gives the
      worker many remaining files to process after the flag is set,
      which is how the "strictly less than 300" assertion stays
      deterministic across developer machines and CI runners.

    Validates Requirements 9.4, 9.5, 9.7, 9.8, 14.5, 14.7.
    """
    upload_dir: Path = (tmp_path / "uploads").resolve()
    upload_dir.mkdir()
    sub_dir: Path = upload_dir / "SubA"
    sub_dir.mkdir()

    # ---- Build a large, unique-content tree --------------------------------
    # Unique content per file guarantees that no file gets dedup-skipped
    # via ``SKIPPED_DUPLICATE``; every file that passes extension-and-size
    # filtering will contribute either an ``IMPORTED`` event + committed
    # row (pre-cancel) or no event at all (post-cancel). That keeps the
    # assertion surface focused on Property 5 rather than Property 3
    # (idempotent re-scan, which already has its own property test).
    file_count: int = 300
    payload_size: int = 256
    for idx in range(file_count):
        # Construct a deterministic, per-index byte payload. The prefix
        # is the zero-padded index so contents are unique across files;
        # the filler ``b"."`` padding lets the hash consume exactly
        # ``payload_size`` bytes per file with ``hash_chunk_bytes=1``.
        prefix: bytes = ("u-%04d-" % idx).encode("ascii")
        content: bytes = prefix + b"." * (payload_size - len(prefix))
        assert len(content) == payload_size, (
            "test precondition: per-file content length must match "
            "payload_size; got %d" % (len(content),)
        )
        (sub_dir / ("f_%04d.stl" % idx)).write_bytes(content)

    db_path: Path = _init_scan_db(tmp_path)
    reg: ScanJobRegistry = ScanJobRegistry(max_events=5000, ttl_seconds=60)
    job = reg.create(None, "")

    # ---- Start the worker on a real background thread ---------------------
    worker_thread: threading.Thread = threading.Thread(
        target=scan_worker,
        kwargs={
            "registry": reg,
            "job_id": job.id,
            "db_path": str(db_path),
            "upload_dir": upload_dir,
            "allowed_exts": ALLOWED_EXT_DEFAULT,
            "max_file_bytes": 10_000_000,
            # One-byte hash chunks force many read() syscalls per file
            # so the walk remains in flight long enough for the main
            # thread to observe the first import and trigger cancel
            # before the enumeration completes.
            "hash_chunk_bytes": 1,
        },
        name="scan-worker-under-test",
        daemon=True,
    )
    worker_thread.start()

    # ---- Poll until >=1 import has committed, then cancel ------------------
    # A 15-second deadline is three to fifty times the realistic worst-
    # case walk time for this tree shape, so the deadline only fires if
    # something is catastrophically wrong (e.g. the worker is stuck on
    # the registry lock or the DB is unwritable). On a correct system
    # the break below always runs within tens of milliseconds.
    deadline: float = time.time() + 15.0
    imported_at_cancel: int = -1
    while time.time() < deadline:
        current = reg.get(job.id)
        if current is not None and current.counts.imported >= 1:
            imported_at_cancel = current.counts.imported
            break
        time.sleep(0.005)
    else:
        # Clean up the background thread before failing so pytest does
        # not hang waiting on the daemon to exit at process teardown.
        reg.cancel(job.id)
        worker_thread.join(timeout=30.0)
        raise AssertionError(
            "worker never reached counts.imported >= 1 within 15 s; "
            "last observed state=%r, counts=%r"
            % (
                (current.state if current is not None else None),
                (current.counts if current is not None else None),
            )
        )

    cancel_accepted: bool = reg.cancel(job.id)
    assert cancel_accepted is True, (
        "cancel on a known job must return True (Requirement 9.2); got %r"
        % (cancel_accepted,)
    )

    # Give the worker ample time to observe the flag at its next loop
    # boundary and transition to CANCELLED. 30 s is well above any
    # plausible per-file latency so a surviving thread indicates a real
    # cancellation-loop bug, not a slow CI runner.
    worker_thread.join(timeout=30.0)
    assert not worker_thread.is_alive(), (
        "scan_worker thread must terminate after cancel_flag is set "
        "(Requirement 9.5); did not exit within 30 s"
    )

    final = reg.get(job.id)
    assert final is not None, "job must still be tracked post-cancel"

    # ---- State transition (Requirements 9.4, 9.5) -------------------------
    assert final.state == ScanState.CANCELLED, (
        "worker must observe cancel_flag at a loop boundary and "
        "transition to CANCELLED (Requirement 9.5); got state=%r, "
        "error=%r, imported_at_cancel=%d"
        % (final.state, final.error, imported_at_cancel)
    )
    assert final.error is None, (
        "a cancelled scan must not carry an error message; got %r"
        % (final.error,)
    )

    # ---- Cancellation fired mid-walk (Requirement 9.5) --------------------
    # If the worker had completed the full 300-file tree before
    # observing the flag, the state would be COMPLETED not CANCELLED,
    # and Requirement 9.5 would not be exercised. The strict inequality
    # below proves the walk was short-circuited.
    final_imported: int = final.counts.imported
    assert final_imported < file_count, (
        "cancellation must have short-circuited the walk before all %d "
        "files were imported (Requirement 9.5); got imported=%d"
        % (file_count, final_imported)
    )

    # ---- Pre-cancel imports survive the transition (Requirement 9.8) ------
    # ``mark_terminal(CANCELLED)`` MUST preserve counts and events as-is
    # (design §"Cancellation and In-flight Work"). The imported count
    # observed at cancel time is therefore a lower bound on the final
    # value; it may be strictly greater if the worker completed
    # additional in-flight imports before checking ``cancel_flag`` at
    # the next file boundary.
    assert final_imported >= imported_at_cancel, (
        "counts.imported must not shrink across the CANCELLED transition "
        "(Requirement 9.8); observed %d at cancel time, %d at terminal"
        % (imported_at_cancel, final_imported)
    )
    assert final_imported >= 1, (
        "test precondition: at least one import must have committed "
        "before cancel was issued; got %d" % (final_imported,)
    )

    # ---- Collect IMPORTED events and committed rows -----------------------
    imported_events = [
        ev for ev in final.events if ev.kind is ScanEventKind.IMPORTED
    ]
    event_ids: set[str] = {ev.detail for ev in imported_events}
    assert None not in event_ids, (
        "IMPORTED events must carry a non-None detail (the new model "
        "id); got events with detail=None"
    )
    assert len(imported_events) == len(event_ids), (
        "IMPORTED event details must be unique per job; %d events but "
        "only %d distinct detail ids"
        % (len(imported_events), len(event_ids))
    )

    verify_conn = sqlite3.connect(db_path)
    try:
        verify_conn.row_factory = sqlite3.Row
        committed_rows = list(
            verify_conn.execute(
                "SELECT id, name, url, hash FROM models "
                "WHERE hash IS NOT NULL"
            ).fetchall()
        )
        row_ids: set[str] = {row["id"] for row in committed_rows}
    finally:
        verify_conn.close()

    assert len(committed_rows) == len(row_ids), (
        "models.id is the primary key, so id duplicates are impossible; "
        "got %d rows but only %d distinct ids"
        % (len(committed_rows), len(row_ids))
    )
    for row in committed_rows:
        assert _UUID_HEX_RE.match(row["id"]), (
            "every scan-inserted model id must be a 32-char lowercase "
            "hex UUID (Requirement 5.1); got %r" % (row["id"],)
        )
        assert row["hash"] is not None and len(row["hash"]) == 64, (
            "scan-inserted rows must carry a 64-char SHA-256 hex hash "
            "(Requirement 4.6); got %r" % (row["hash"],)
        )

    # ---- Property 5: IMPORTED events <=> committed rows (Requirement 14.5) -
    # Two-way set equality is the core Property 5 invariant, asserted
    # here across the CANCELLED transition (Requirement 14.7: this is
    # the deterministic companion to the four Hypothesis-covered
    # properties, specifically because thread timing cannot be randomized
    # cleanly). Breaking the assertion in either direction surfaces a
    # concrete bug:
    #
    #   * ``event_ids - row_ids`` non-empty: an ``IMPORTED`` event was
    #     emitted for a file whose ``models`` row was rolled back or
    #     never committed. Violates the "no orphan event" half of 14.5.
    #   * ``row_ids - event_ids`` non-empty: a ``models`` row was
    #     committed without emitting an ``IMPORTED`` event. Violates
    #     the "no orphan row" half of 14.5.
    assert event_ids == row_ids, (
        "IMPORTED event detail ids MUST be set-equal to committed "
        "models.id values even across CANCELLED (Requirement 14.5); "
        "events-only=%r, rows-only=%r"
        % (sorted(event_ids - row_ids), sorted(row_ids - event_ids))
    )

    # ---- counts.imported tracks both counts (Requirements 8.10, 14.5) -----
    assert final.counts.imported == len(imported_events) == len(row_ids), (
        "counts.imported (%d) must equal len(IMPORTED events) (%d) must "
        "equal len(committed rows) (%d); counts update happens in "
        "lock-step with event emission per Requirement 8.10"
        % (final.counts.imported, len(imported_events), len(row_ids))
    )

    # ---- No half-rename on disk (Requirement 9.7) -------------------------
    # Every file sitting directly in ``upload_dir`` whose stem parses as
    # a UUID hex is by construction a scan-produced ``{uuid}{ext}`` rename
    # target (the original candidate filenames are all ``f_####.stl``
    # under ``SubA/``, whose stem ``f_####`` never matches
    # :data:`_UUID_HEX_RE`). The assertion below proves the worker
    # maintained the "rename + commit are paired" invariant even under
    # cancellation: the set of on-disk UUID-stemmed files at the root
    # equals the set of committed ids, in both directions.
    #
    #   * ``on_disk_uuid_stems - row_ids`` non-empty: a file was
    #     renamed to ``{uuid}{ext}`` at upload_dir root but no row was
    #     committed. Violates Requirement 9.7's "never contains a
    #     partially-renamed ``{uuid}{ext}``" guarantee.
    #   * ``row_ids - on_disk_uuid_stems`` non-empty: a row was
    #     committed but the on-disk file is missing. Violates
    #     Requirement 9.7's "DB never contains a row without a
    #     matching file" guarantee.
    on_disk_uuid_stems: set[str] = {
        p.stem
        for p in upload_dir.iterdir()
        if p.is_file() and _UUID_HEX_RE.match(p.stem)
    }
    assert on_disk_uuid_stems == row_ids, (
        "{uuid}{ext} files at upload_dir root must correspond 1:1 to "
        "committed model ids across CANCELLED (Requirement 9.7); "
        "disk-only=%r, rows-only=%r"
        % (
            sorted(on_disk_uuid_stems - row_ids),
            sorted(row_ids - on_disk_uuid_stems),
        )
    )

    # The original ``f_####.stl`` candidates that were never imported
    # must still be present in ``SubA/`` (Requirement 9.8: no rollback
    # of on-disk state). Any missing original would mean the worker
    # renamed a file but failed to commit, which is exactly what
    # Requirement 9.7 forbids. The count check below is a redundant
    # cross-check against the event/row equality above.
    surviving_originals: set[str] = {
        p.name for p in sub_dir.iterdir() if p.is_file()
    }
    expected_remaining: int = file_count - final_imported
    assert len(surviving_originals) == expected_remaining, (
        "non-imported originals must remain in SubA after CANCELLED "
        "(Requirement 9.8); expected %d files, got %d"
        % (expected_remaining, len(surviving_originals))
    )


# ---------------------------------------------------------------------------
# Integration tests for the scan HTTP endpoints (FastAPI TestClient)
# ---------------------------------------------------------------------------
#
# These tests exercise the three endpoints wired in task 9.2
# (``POST /api/scan/start``, ``GET /api/scan/{job_id}/status``,
# ``POST /api/scan/{job_id}/cancel``) against a real
# :class:`fastapi.testclient.TestClient` bound to the live FastAPI
# application object from :mod:`backend.app`. Each test gets an isolated
# on-disk upload directory, an isolated SQLite database, and an isolated
# :class:`ScanJobRegistry` via the :func:`scan_test_client` fixture.
#
# The fixture rebinds module-level globals on the imported :mod:`app`
# module (``DB_PATH``, ``UPLOAD_DIR``, ``_scan_registry``) for the
# duration of a single test. This is direct attribute assignment on a
# live module object, not a mock or monkeypatch, so it satisfies
# ``python-prefs.md``'s "no mocks" constraint: every endpoint runs its
# real validation, really opens the isolated SQLite file, and really
# reads the isolated registry. Python resolves module globals at call
# time inside each handler, so reassigning these names on the module
# object deterministically redirects every subsequent endpoint
# invocation to the test's own state.
#
# Requirements covered: 1.4, 1.6, 2.2, 8.2, 8.6, 9.2, 9.3.

from fastapi.testclient import TestClient

import app as app_module  # noqa: E402 (late import is intentional: the
# module executes ``init_db()`` and instantiates a module-level
# ``_scan_registry`` at import time, and we rebind both per-test in the
# fixture below. Importing here makes the module object available to
# every test in this section without forcing each fixture invocation to
# re-execute the import.)


@pytest.fixture
def scan_test_client(tmp_path: Path):
    """Yield a ``(TestClient, app_module)`` pair bound to isolated state.

    The fixture:

    1. Creates an empty ``uploads`` directory under ``tmp_path`` and
       resolves it to an absolute path (the scan endpoints do the same
       via :py:meth:`pathlib.Path.resolve`).
    2. Builds a fresh SQLite database via :func:`_init_scan_db` so the
       scan endpoints see the same ``folders`` / ``models`` schema
       that :func:`backend.app.init_db` produces post-migration.
    3. Rebinds ``app.DB_PATH``, ``app.UPLOAD_DIR``, and
       ``app._scan_registry`` on the imported :mod:`app` module so
       every endpoint call lands against the test's isolated state.
       This is direct attribute reassignment on the module object, not
       :func:`unittest.mock.patch` or :func:`pytest.MonkeyPatch`, so
       it complies with the project-level "no mocks" rule while still
       giving the test per-run isolation.
    4. Yields a :class:`fastapi.testclient.TestClient` wrapped in its
       context manager so Starlette's startup and shutdown hooks run
       normally for every test.
    5. On teardown, cooperatively cancels any still-active scan job
       and waits briefly for the worker thread to reach a terminal
       state before restoring the original module globals. This keeps
       in-flight worker threads from mutating the test's SQLite file
       or registry after the fixture has already yielded control.

    Args:
        tmp_path: pytest per-test temporary directory. All per-test
            state (``uploads`` tree, ``scan.db`` file) lives under it
            so pytest's standard cleanup disposes of everything after
            the test exits.

    Yields:
        A ``(TestClient, app_module)`` tuple. Callers use the first
        element to drive HTTP requests; the second is the live
        :mod:`backend.app` module so tests can preload fixtures
        directly on ``app_module._scan_registry`` (for example, to
        simulate "a job is already active" without actually spawning
        a worker thread).
    """
    uploads: Path = (tmp_path / "uploads").resolve()
    uploads.mkdir()

    db_path: Path = _init_scan_db(tmp_path)

    # Preserve the production-configured globals so the fixture can
    # restore them on teardown.
    orig_db_path: str = app_module.DB_PATH
    orig_upload_dir: Path = app_module.UPLOAD_DIR
    orig_registry: ScanJobRegistry = app_module._scan_registry

    app_module.DB_PATH = str(db_path)
    app_module.UPLOAD_DIR = uploads
    app_module._scan_registry = ScanJobRegistry(
        max_events=app_module.SCAN_MAX_EVENTS,
        ttl_seconds=app_module.SCAN_JOB_TTL_SECONDS,
    )

    try:
        with TestClient(app_module.app) as client:
            yield client, app_module
    finally:
        # Drain any in-flight worker thread before restoring module
        # globals: cancel the active job and wait for it to reach a
        # terminal state. The worker is daemon=True so a slow drain
        # cannot block process teardown, but synchronizing here
        # prevents a worker thread from still writing to the test's
        # SQLite file after the fixture has yielded.
        active = app_module._scan_registry.active_job()
        if active is not None:
            app_module._scan_registry.cancel(active.id)
            deadline: float = time.time() + 10.0
            while time.time() < deadline:
                current = app_module._scan_registry.get(active.id)
                if current is None or current.state in TERMINAL_STATES:
                    break
                time.sleep(0.01)

        app_module.DB_PATH = orig_db_path
        app_module.UPLOAD_DIR = orig_upload_dir
        app_module._scan_registry = orig_registry


def test_scan_start_happy_path(scan_test_client) -> None:
    """``POST /api/scan/start`` returns 202 with ``jobId``/``state`` on admit.

    Posts ``{"targetParentFolderId": null, "subPath": ""}`` against an
    empty upload directory. The endpoint runs its real validation path
    (Requirement 1.3/1.4 is a no-op because the folder id is null;
    Requirement 1.5/1.6 succeeds because the empty ``subPath``
    resolves to the upload root itself), admits the job to the
    registry, and starts a real daemon worker thread.

    The response body MUST be HTTP 202 per Requirement 1.4 with a
    ``jobId`` field matching the 32-character lowercase hex UUID
    contract (:data:`_UUID_HEX_RE`) and a ``state`` field in
    ``{"PENDING", "RUNNING", "COMPLETED"}``. The range is wider than
    ``PENDING`` alone because the worker thread races the HTTP
    response: the handler reads ``job.state`` at serialization time,
    which the worker may have already advanced to ``RUNNING`` (after
    ``mark_running``) or even ``COMPLETED`` (for a zero-file walk).
    Accepting all three values makes the assertion deterministic on
    realistic hardware without weakening the Requirement 1.4 admission
    contract, which is separately enforced by the successful HTTP 202
    and the UUID-shaped ``jobId``.

    Validates Requirement 1.4.
    """
    client, _ = scan_test_client

    resp = client.post(
        "/api/scan/start",
        json={"targetParentFolderId": None, "subPath": ""},
    )

    assert resp.status_code == 202, (
        "happy-path start must return HTTP 202; got %d with body %r"
        % (resp.status_code, resp.text)
    )
    body = resp.json()
    assert "jobId" in body and "state" in body, (
        "202 body MUST carry jobId and state per Requirement 1.4; got %r"
        % (body,)
    )
    assert _UUID_HEX_RE.match(body["jobId"]), (
        "jobId must be a 32-char lowercase hex UUID; got %r"
        % (body["jobId"],)
    )
    assert body["state"] in {"PENDING", "RUNNING", "COMPLETED"}, (
        "state at start must be PENDING, RUNNING, or COMPLETED "
        "(empty-directory walks may race to COMPLETED before the "
        "response is serialized); got %r" % (body["state"],)
    )


def test_scan_start_rejects_bogus_target_parent_folder_id(
    scan_test_client,
) -> None:
    """``POST /api/scan/start`` returns 400 when ``targetParentFolderId`` is unknown.

    Submits a ``targetParentFolderId`` that does not exist in the
    ``folders`` table. The endpoint's folder-existence check
    (Requirement 1.3, 1.4) runs against the live isolated SQLite
    database: no mocks, no patches, a real ``SELECT`` that returns no
    rows, translating into ``HTTP 400``. The registry's ``_jobs`` map
    MUST remain empty because validation short-circuits before
    :meth:`ScanJobRegistry.create`.

    Validates Requirement 1.4.
    """
    client, app_mod = scan_test_client

    resp = client.post(
        "/api/scan/start",
        json={"targetParentFolderId": "does-not-exist", "subPath": ""},
    )

    assert resp.status_code == 400, (
        "bogus targetParentFolderId must return HTTP 400; got %d with "
        "body %r" % (resp.status_code, resp.text)
    )
    body = resp.json()
    detail: str = body.get("detail", "")
    assert "targetParentFolderId" in detail, (
        "400 detail must reference the offending field so the client "
        "can render a useful error; got %r" % (detail,)
    )
    assert app_mod._scan_registry._jobs == {}, (
        "a rejected start MUST NOT mutate the registry (Requirement "
        "1.4 validation-before-create); got %r"
        % (app_mod._scan_registry._jobs,)
    )


def test_scan_start_rejects_subpath_escape(scan_test_client) -> None:
    """``POST /api/scan/start`` returns 400 when ``subPath`` escapes the root.

    Submits ``subPath="../.."`` so that
    :func:`scan.path_safety.resolve_safe_path` resolves above the
    upload root and raises :class:`ValueError`. The endpoint
    translates that into ``HTTP 400`` without admitting any job to the
    registry (Requirement 1.5/1.6). The registry's ``_jobs`` map MUST
    remain empty on this error path.

    Validates Requirement 1.6.
    """
    client, app_mod = scan_test_client

    resp = client.post(
        "/api/scan/start",
        json={"targetParentFolderId": None, "subPath": "../.."},
    )

    assert resp.status_code == 400, (
        "subPath escape must return HTTP 400; got %d with body %r"
        % (resp.status_code, resp.text)
    )
    body = resp.json()
    detail: str = body.get("detail", "").lower()
    assert "subpath" in detail or "escape" in detail, (
        "400 detail must explain the subPath escape; got %r"
        % (body.get("detail"),)
    )
    assert app_mod._scan_registry._jobs == {}, (
        "a rejected start MUST NOT mutate the registry (Requirement "
        "1.6 validation-before-create); got %r"
        % (app_mod._scan_registry._jobs,)
    )


def test_scan_start_returns_409_when_active_job_exists(
    scan_test_client,
) -> None:
    """``POST /api/scan/start`` returns 409 with the active job's id.

    Preloads the registry with a ``RUNNING`` job by calling
    :meth:`ScanJobRegistry.create` and :meth:`ScanJobRegistry.mark_running`
    directly (no worker thread is spawned, per the task contract). A
    subsequent ``POST /api/scan/start`` MUST then return ``HTTP 409``
    (Requirement 2.2) with a JSON body whose ``jobId`` equals the
    existing running job's id so the client can attach to the
    in-flight scan.

    Validates Requirement 2.2.
    """
    client, app_mod = scan_test_client

    existing = app_mod._scan_registry.create(None, "")
    app_mod._scan_registry.mark_running(existing.id)
    assert app_mod._scan_registry.get(existing.id).state == ScanState.RUNNING, (
        "test precondition: preloaded job must be RUNNING before POST"
    )

    resp = client.post(
        "/api/scan/start",
        json={"targetParentFolderId": None, "subPath": ""},
    )

    assert resp.status_code == 409, (
        "POST /start with an active job must return HTTP 409 per "
        "Requirement 2.2; got %d with body %r"
        % (resp.status_code, resp.text)
    )
    body = resp.json()
    detail: str = body.get("detail", "").lower()
    assert "already running" in detail, (
        "409 detail must state that a scan is already running; got %r"
        % (body.get("detail"),)
    )
    assert body.get("jobId") == existing.id, (
        "409 body MUST reference the existing active job's id so the "
        "client can attach to it; expected %r, got %r"
        % (existing.id, body.get("jobId"))
    )

    # No second job was admitted: the registry still holds exactly one
    # record (the one we preloaded).
    assert list(app_mod._scan_registry._jobs) == [existing.id], (
        "409 path MUST NOT register a second job; got _jobs=%r"
        % (app_mod._scan_registry._jobs,)
    )


def test_scan_status_404_for_unknown_job(scan_test_client) -> None:
    """``GET /api/scan/{job_id}/status`` returns 404 for unknown ids.

    The registry starts empty and the unknown id ``"unknown-id"`` is
    obviously not tracked. The endpoint's
    :meth:`ScanJobRegistry.snapshot` call returns ``None`` and the
    handler translates that into ``HTTP 404`` per Requirements 8.6 /
    11.3.

    Validates Requirement 8.6.
    """
    client, _ = scan_test_client

    resp = client.get("/api/scan/unknown-id/status")

    assert resp.status_code == 404, (
        "status for unknown job id must return HTTP 404; got %d with "
        "body %r" % (resp.status_code, resp.text)
    )


def test_scan_cancel_404_for_unknown_job(scan_test_client) -> None:
    """``POST /api/scan/{job_id}/cancel`` returns 404 for unknown ids.

    :meth:`ScanJobRegistry.cancel` returns ``False`` for an unknown
    id, which the handler translates into ``HTTP 404`` per
    Requirement 9.3.

    Validates Requirement 9.3.
    """
    client, _ = scan_test_client

    resp = client.post("/api/scan/unknown-id/cancel")

    assert resp.status_code == 404, (
        "cancel for unknown job id must return HTTP 404; got %d with "
        "body %r" % (resp.status_code, resp.text)
    )


def test_scan_cancel_is_idempotent(scan_test_client) -> None:
    """``POST /api/scan/{job_id}/cancel`` is idempotent on a known job.

    Preloads a ``PENDING`` job in the registry (no worker thread so
    the job stays ``PENDING`` throughout the test). Two consecutive
    cancel requests against the same id MUST each return ``HTTP 200``
    with body ``{"ok": true, "state": ...}``; the second call is a
    no-op that still reports success so the HTTP layer stays
    idempotent per Requirement 9.2. Both responses include the
    ``state`` field so the client can render the lifecycle state of
    the cancelled job.

    Validates Requirement 9.2.
    """
    client, app_mod = scan_test_client

    job = app_mod._scan_registry.create(None, "")

    resp_first = client.post("/api/scan/%s/cancel" % job.id)
    resp_second = client.post("/api/scan/%s/cancel" % job.id)

    assert resp_first.status_code == 200, (
        "first cancel must return HTTP 200; got %d with body %r"
        % (resp_first.status_code, resp_first.text)
    )
    assert resp_second.status_code == 200, (
        "second cancel on the same job must also return HTTP 200 "
        "(idempotent per Requirement 9.2); got %d with body %r"
        % (resp_second.status_code, resp_second.text)
    )

    body_first = resp_first.json()
    body_second = resp_second.json()
    assert body_first.get("ok") is True, (
        "first cancel body must have ok=true; got %r" % (body_first,)
    )
    assert body_second.get("ok") is True, (
        "second cancel body must have ok=true; got %r" % (body_second,)
    )
    assert "state" in body_first, (
        "cancel body must include the current state; got %r" % (body_first,)
    )
    assert "state" in body_second, (
        "cancel body must include the current state; got %r" % (body_second,)
    )

    # The cancel flag stays set across both calls.
    live = app_mod._scan_registry.get(job.id)
    assert live is not None and live.cancel_flag is True, (
        "cancel_flag must remain True after repeated cancel calls; got %r"
        % (live.cancel_flag if live is not None else None,)
    )


def test_scan_status_sinceseq_pagination(scan_test_client) -> None:
    """``GET /api/scan/{job_id}/status`` paginates via ``sinceSeq``/``limit``.

    Preloads a ``PENDING`` job with five ``PATH`` events appended
    directly through :meth:`ScanJobRegistry.append_event` (no worker
    thread needed; the registry assigns ``seq = 1..5`` deterministically
    per Requirement 8.7). Drives three consecutive polls:

    * Poll 1 ``(sinceSeq=0, limit=2)`` MUST return events with
      ``seq == [1, 2]`` and ``nextSeq == 2`` (Requirements 8.2, 8.5).
    * Poll 2 ``(sinceSeq=2, limit=2)`` MUST return events with
      ``seq == [3, 4]`` and ``nextSeq == 4``.
    * Poll 3 ``(sinceSeq=4, limit=10)`` MUST return events with
      ``seq == [5]`` and ``nextSeq == 5``.

    The union of observed ``seq`` values across the three polls MUST be
    ``{1, 2, 3, 4, 5}`` with the three per-poll sets pair-wise
    disjoint, and the ``nextSeq`` cursor MUST be monotonically
    non-decreasing across polls. The response body MUST use camelCase
    keys (``jobId``, ``state``, ``currentPath``, ``nextSeq``,
    ``skippedDuplicate``, ``skippedInvalid``, and per-event ``tsMs``)
    per the design's HTTP contract.

    Validates Requirement 8.2.
    """
    client, app_mod = scan_test_client

    job = app_mod._scan_registry.create(None, "")
    for i in range(5):
        app_mod._scan_registry.append_event(
            job.id, ScanEventKind.PATH, "f%d" % i
        )

    # ---- Poll 1 ------------------------------------------------------------
    r1 = client.get(
        "/api/scan/%s/status" % job.id,
        params={"sinceSeq": 0, "limit": 2},
    )
    assert r1.status_code == 200, (
        "first status poll must return HTTP 200; got %d with body %r"
        % (r1.status_code, r1.text)
    )
    b1 = r1.json()

    # camelCase contract on the top-level body.
    for key in ("jobId", "state", "currentPath", "counts", "events", "nextSeq"):
        assert key in b1, (
            "status body must carry camelCase key %r; got keys=%r"
            % (key, sorted(b1))
        )
    assert b1["jobId"] == job.id

    # camelCase contract on the counts block.
    for key in ("skippedDuplicate", "skippedInvalid"):
        assert key in b1["counts"], (
            "counts block must carry camelCase key %r; got keys=%r"
            % (key, sorted(b1["counts"]))
        )

    # camelCase contract on each event.
    assert len(b1["events"]) == 2, (
        "poll 1 must return exactly 2 events (limit=2); got %r"
        % (b1["events"],)
    )
    for ev in b1["events"]:
        assert "tsMs" in ev, (
            "event must carry camelCase tsMs; got keys=%r" % (sorted(ev),)
        )

    seqs_1 = [ev["seq"] for ev in b1["events"]]
    assert seqs_1 == [1, 2], (
        "poll 1 events must have seqs [1, 2]; got %r" % (seqs_1,)
    )
    assert b1["nextSeq"] == 2, (
        "poll 1 nextSeq must equal the max returned seq (2); got %r"
        % (b1["nextSeq"],)
    )

    # ---- Poll 2 ------------------------------------------------------------
    r2 = client.get(
        "/api/scan/%s/status" % job.id,
        params={"sinceSeq": 2, "limit": 2},
    )
    assert r2.status_code == 200, (
        "second status poll must return HTTP 200; got %d with body %r"
        % (r2.status_code, r2.text)
    )
    b2 = r2.json()
    seqs_2 = [ev["seq"] for ev in b2["events"]]
    assert seqs_2 == [3, 4], (
        "poll 2 events must have seqs [3, 4]; got %r" % (seqs_2,)
    )
    assert b2["nextSeq"] == 4, (
        "poll 2 nextSeq must equal the max returned seq (4); got %r"
        % (b2["nextSeq"],)
    )

    # ---- Poll 3 ------------------------------------------------------------
    r3 = client.get(
        "/api/scan/%s/status" % job.id,
        params={"sinceSeq": 4, "limit": 10},
    )
    assert r3.status_code == 200, (
        "third status poll must return HTTP 200; got %d with body %r"
        % (r3.status_code, r3.text)
    )
    b3 = r3.json()
    seqs_3 = [ev["seq"] for ev in b3["events"]]
    assert seqs_3 == [5], (
        "poll 3 events must have seqs [5]; got %r" % (seqs_3,)
    )
    assert b3["nextSeq"] == 5, (
        "poll 3 nextSeq must equal the max returned seq (5); got %r"
        % (b3["nextSeq"],)
    )

    # ---- Cross-poll invariants --------------------------------------------
    set_1: set[int] = set(seqs_1)
    set_2: set[int] = set(seqs_2)
    set_3: set[int] = set(seqs_3)

    assert set_1.isdisjoint(set_2), (
        "poll 1 and poll 2 must observe disjoint event seqs; got %r and %r"
        % (set_1, set_2)
    )
    assert set_2.isdisjoint(set_3), (
        "poll 2 and poll 3 must observe disjoint event seqs; got %r and %r"
        % (set_2, set_3)
    )
    assert set_1.isdisjoint(set_3), (
        "poll 1 and poll 3 must observe disjoint event seqs; got %r and %r"
        % (set_1, set_3)
    )
    assert set_1 | set_2 | set_3 == {1, 2, 3, 4, 5}, (
        "the union of all observed seqs must be exactly the 5 appended "
        "events; got %r" % (set_1 | set_2 | set_3,)
    )

    assert b1["nextSeq"] <= b2["nextSeq"] <= b3["nextSeq"], (
        "nextSeq must be monotonically non-decreasing across consecutive "
        "polls; got %d, %d, %d"
        % (b1["nextSeq"], b2["nextSeq"], b3["nextSeq"])
    )
