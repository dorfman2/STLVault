"""Property-based tests for the ``backend.scan`` primitives.

This module holds Hypothesis-driven property tests that cover the
universally-quantified correctness properties from the design document
(§ Correctness Properties) for the root-folder-scan-import feature.

Properties implemented here
---------------------------

* **Property 1 - Path containment** (task 2.2).
  For every string ``p`` and for the shared module-level absolute,
  already-resolved ``root``, if
  :func:`backend.scan.path_safety.resolve_safe_path` returns a path ``q``
  without raising, then ``q == q.resolve(strict=False)`` **and**
  (``q == root`` OR ``root`` is an ancestor of ``q``). Otherwise, the
  function raised :class:`ValueError`.

  **Validates: Requirements 7.2, 14.1.**

* **Property 2 - Hash determinism across chunk sizes** (task 3.2).
  For every ``body: bytes`` and every positive integer ``chunk_bytes``,
  :func:`backend.scan.hashing.hash_stream` applied to a file containing
  ``body`` returns the same hex digest as
  ``hashlib.sha256(body).hexdigest()``. Chunk size affects I/O
  granularity only, never the digest.

  **Validates: Requirements 4.2, 14.2.**

* **Property 3 - Idempotent re-scan** (task 7.4).
  For every generated on-disk file tree ``T`` (a ``dict`` mapping
  POSIX-relative paths to byte bodies with allowed extensions), after a
  first scan completes, running a second scan over the unchanged
  on-disk state yields ``counts.imported == 0``. Re-scanning a tree the
  scanner has already ingested must never re-import anything: renamed
  ``{uuid}{ext}`` files at the upload root are rejected as
  already-managed (Requirement 3.8), and any originals left in place
  after scan 1 are content-hash duplicates of models already in the DB
  (Requirement 4.4).

  **Validates: Requirements 4.4, 14.3.**

* **Property 4 - Folder-only-if-nonempty** (task 7.5).
  For every generated on-disk file tree ``T`` and for every folder row
  created by a single scan over ``T``, at least one model row inserted
  by that same scan has ``folderId`` equal to the folder's id **or**
  ``folderId`` resolves (via the ``folders.parentId`` chain) to a
  descendant of that folder. Equivalently: the scanner never creates
  an empty folder.

  **Validates: Requirements 6.4, 14.4.**

All four Hypothesis properties are now implemented in this module.
Property 5 (folder-tree vs. directory-tree structural mirroring) is
covered by a deterministic integration test in ``test_scan.py``
rather than a property test, per task 7.6.

Fixture scoping note
--------------------
Hypothesis ``@given`` tests cannot reuse pytest's function-scoped
``tmp_path`` fixture (Hypothesis resets the fixture's state between
examples, which triggers the ``function_scoped_fixture`` health check and
can cross-contaminate runs). The tests in this module therefore share a
single resolved root directory created with :func:`tempfile.mkdtemp` at
import time and removed with :func:`shutil.rmtree` at interpreter exit.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import shutil
import sqlite3
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from scan.hashing import hash_stream
from scan.path_safety import ALLOWED_EXT_DEFAULT, resolve_safe_path
from scan.registry import ScanJobRegistry, ScanState
from scan.worker import scan_worker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared module-level root
# ---------------------------------------------------------------------------

# A single real, empty directory whose path is absolute and already resolved.
# ``resolve_safe_path`` asserts both of those preconditions, so we resolve
# the ``mkdtemp`` result before handing it to the function under test.
_ROOT: Path = Path(tempfile.mkdtemp(prefix="stlvault_scan_pbt_root_")).resolve()


@atexit.register
def _cleanup_root() -> None:
    """Remove the shared property-test root directory on interpreter exit.

    Failures are logged (not raised) because ``atexit`` handlers must not
    leak exceptions out of the interpreter shutdown sequence. Lazy ``%s``
    formatting per the project's logging standards.
    """
    try:
        shutil.rmtree(_ROOT, ignore_errors=True)
    except OSError:  # pragma: no cover - defensive; ignore_errors=True above
        logger.debug("Failed to clean up PBT root %s", _ROOT, exc_info=True)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Alphabet for individual path-name components. Excludes:
#   * surrogate code points (``Cs``) and ASCII/C1 control chars (``Cc``),
#     which would make ``Path.resolve`` raise ``OSError`` or ``ValueError``
#     for reasons unrelated to the containment contract under test;
#   * ``\x00`` (embedded NUL rejected by ``os.path.abspath``);
#   * ``/`` and ``\\`` (would turn a "name" into a multi-segment path);
#   * Windows-reserved filename characters ``<>:"|?*``, which would raise
#     ``OSError`` from ``Path.resolve`` on Windows.
_NAME_ALPHABET: st.SearchStrategy[str] = st.characters(
    blacklist_categories=("Cs", "Cc"),
    blacklist_characters="\x00/\\<>:\"|?*",
)

_NAME_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=_NAME_ALPHABET,
    min_size=1,
    max_size=8,
)

# Same alphabet but allows multi-segment text for the "unicode" variant.
_FREEFORM_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=_NAME_ALPHABET,
    min_size=0,
    max_size=40,
)


@st.composite
def _path_strings(draw: st.DrawFn) -> str:
    """Generate path-like strings that exercise ``resolve_safe_path``.

    Six shapes are sampled uniformly, each targeting a distinct branch of
    the containment contract (Requirements 7.2 / 14.1):

    * ``"empty"`` - the empty string; must resolve to ``_ROOT`` itself.
    * ``"abs_posix"`` - POSIX-style absolute path (e.g. ``/etc/passwd``);
      must escape and raise ``ValueError``.
    * ``"abs_windows"`` - Windows-style absolute path (e.g.
      ``C:\\Windows\\system32``); must escape and raise on Windows, and
      is treated as a relative path on POSIX where it stays inside root.
    * ``"relative"`` - a plain relative path of 1-4 name components;
      stays inside root.
    * ``"traversal"`` - a relative path prefixed with 1-8 ``..`` segments
      to exercise the ``..`` escape path.
    * ``"unicode"`` - arbitrary non-surrogate text (including non-ASCII)
      to ensure exotic characters do not violate the contract.

    Returns:
        A single path-like string drawn from one of the six shapes.
    """
    kind = draw(
        st.sampled_from(
            [
                "empty",
                "abs_posix",
                "abs_windows",
                "relative",
                "traversal",
                "unicode",
            ]
        )
    )
    if kind == "empty":
        return ""
    if kind == "abs_posix":
        parts = draw(st.lists(_NAME_TEXT, min_size=0, max_size=4))
        return "/" + "/".join(parts)
    if kind == "abs_windows":
        drive = draw(st.sampled_from(["C:", "D:", "Z:"]))
        parts = draw(st.lists(_NAME_TEXT, min_size=0, max_size=4))
        return drive + "\\" + "\\".join(parts)
    if kind == "relative":
        parts = draw(st.lists(_NAME_TEXT, min_size=1, max_size=4))
        return "/".join(parts)
    if kind == "traversal":
        depth = draw(st.integers(min_value=1, max_value=8))
        tail = draw(st.lists(_NAME_TEXT, min_size=0, max_size=3))
        return "/".join([".."] * depth + list(tail))
    # "unicode"
    return draw(_FREEFORM_TEXT)


# ---------------------------------------------------------------------------
# Property 1 - Path containment
# ---------------------------------------------------------------------------


@given(candidate=_path_strings())
@settings(max_examples=200)
def test_path_containment(candidate: str) -> None:
    """Property 1: every successful resolve stays inside ``_ROOT``.

    **Validates: Requirements 7.2, 14.1.**

    For each generated ``candidate``, ``resolve_safe_path(candidate, _ROOT)``
    must either:

    1. return a path ``q`` such that ``q == q.resolve(strict=False)`` AND
       (``q == _ROOT`` OR ``_ROOT`` is an ancestor of ``q``); or
    2. raise :class:`ValueError` (per Requirement 7.3, escaping paths must
       raise ``ValueError`` with message ``"path escapes root"``; embedded
       null bytes in the candidate also raise ``ValueError`` from
       ``os.path.abspath`` during resolution, which is also permitted).

    Any other exception type, or a returned path that is not a descendant
    of ``_ROOT``, is a contract violation and fails the property.
    """
    # The generator excludes NUL bytes already, but guard defensively in
    # case future strategy tweaks reintroduce them: such inputs would raise
    # a platform-dependent ValueError from ``os.path.abspath`` that is
    # unrelated to containment.
    assume("\x00" not in candidate)

    try:
        q = resolve_safe_path(candidate, _ROOT)
    except ValueError:
        return  # Permitted outcome per Requirement 7.3.

    # Returned path must be absolute, idempotent under resolve, and
    # contained within the shared root.
    assert q.is_absolute(), f"resolve_safe_path returned relative path: {q!r}"
    assert q == q.resolve(strict=False), (
        f"resolve_safe_path returned non-idempotent path: {q!r}"
    )
    assert q == _ROOT or _ROOT in q.parents, (
        f"resolve_safe_path returned escaping path: {q!r} not under {_ROOT!r}"
    )


# ---------------------------------------------------------------------------
# Property 2 - Hash determinism across chunk sizes
# ---------------------------------------------------------------------------


@given(
    body=st.binary(max_size=4096),
    chunk_bytes=st.integers(min_value=1, max_value=4096),
)
@settings(max_examples=200)
def test_hash_determinism_across_chunk_sizes(
    body: bytes, chunk_bytes: int
) -> None:
    """Property 2: streaming hash equals one-shot hash for any positive chunk.

    **Validates: Requirements 4.2, 14.2.**

    For every ``body: bytes`` and every positive integer ``chunk_bytes``,
    :func:`scan.hashing.hash_stream` applied to a file whose contents are
    exactly ``body`` must return the same lowercase hex digest as
    ``hashlib.sha256(body).hexdigest()``. The chunk size is an I/O-layer
    parameter only and must never influence the resulting digest.

    Each example writes ``body`` to a fresh temporary file created inside
    the shared ``_ROOT`` directory (so cleanup piggybacks on the module's
    ``atexit`` handler as a safety net) and deletes the file eagerly in a
    ``finally`` block to keep per-run disk usage bounded even at
    ``max_examples=200``.
    """
    with tempfile.NamedTemporaryFile(
        dir=_ROOT, delete=False, suffix=".bin"
    ) as tf:
        tf.write(body)
        tmp_path = Path(tf.name)
    try:
        expected = hashlib.sha256(body).hexdigest()
        actual = hash_stream(tmp_path, chunk_bytes)
        assert actual == expected, (
            f"hash_stream({tmp_path!r}, {chunk_bytes}) = {actual!r} "
            f"!= hashlib.sha256(body).hexdigest() = {expected!r} "
            f"for body of length {len(body)}"
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Property 3 - Idempotent re-scan
# ---------------------------------------------------------------------------
#
# The strategy and helpers below are used only by ``test_idempotent_rescan``.
# They are placed at module scope (not inside the test) so Hypothesis can
# cache the strategy object and so the helpers are reusable by future tasks
# that share the ``file_tree_strategy`` shape (design §Property 4, task 7.5).


# Name alphabet for Property 3 file-tree paths. Restricted to 1-5 lowercase
# ASCII letters per design §Property 3; this deliberately narrow alphabet:
#
#   * never produces a 32-character hex string, so generated stems cannot
#     accidentally trigger the "already-managed file" reject path
#     (Requirement 3.8);
#   * contains no dots, slashes, backslashes, reserved Windows characters,
#     surrogates, or control codes, so ``Path.resolve`` and ``os.rename``
#     succeed on every supported host OS;
#   * keeps the Hypothesis shrinker's search space small, which is useful
#     because every example runs two full ``scan_worker`` invocations over
#     a real SQLite database and a real temp directory.
#
# The alphabet matches the ``alphabet="abcde"`` form in design §Property 3
# but expanded to the full lowercase ASCII range to exercise slightly more
# name diversity; both forms satisfy the requirements above.
_P3_NAME_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=st.characters(
        min_codepoint=ord("a"), max_codepoint=ord("z")
    ),
    min_size=1,
    max_size=5,
)

# Allowed-extension set, sampled from for every generated file. Exactly
# the four extensions in :data:`ALLOWED_EXT_DEFAULT`; written literally
# here so the strategy has no ordering dependency on frozenset iteration.
_P3_ALLOWED_EXTS: tuple[str, ...] = (".stl", ".3mf", ".step", ".stp")


@st.composite
def _file_tree_strategy(draw: st.DrawFn) -> dict[str, bytes]:
    """Generate an on-disk file tree: POSIX-relative paths to byte bodies.

    Shape per design §Property 3:

    * 0 to 12 files per tree (``n``).
    * Each file lives at depth 0-3 under the tree root.
    * Each path component is 1-5 lowercase ASCII letters (see
      :data:`_P3_NAME_TEXT` for why the alphabet is so narrow).
    * Each filename's extension is drawn from
      :data:`_P3_ALLOWED_EXTS` (the default allowed set), so every
      generated file clears the extension allowlist check.
    * Each body is ``st.binary(min_size=1, max_size=256)`` — non-empty
      (so zero-byte rejection is not exercised) and small (so hashing
      stays fast at 100+ examples).

    If two draws produce the same relative path, later writes overwrite
    earlier ones in the returned dict; that is fine because the on-disk
    state is what the scanner sees, and identical paths always collapse
    to a single filesystem entry anyway.

    Args:
        draw: Hypothesis draw callable supplied by ``@st.composite``.

    Returns:
        A dict mapping POSIX-relative paths (``"a/b/foo.stl"``,
        ``"root.3mf"``, ...) to byte bodies of length 1-256. The empty
        dict is a valid draw and exercises the "scan an empty tree"
        edge case.
    """
    n: int = draw(st.integers(min_value=0, max_value=12))
    tree: dict[str, bytes] = {}
    for _ in range(n):
        depth: int = draw(st.integers(min_value=0, max_value=3))
        comps: list[str] = [draw(_P3_NAME_TEXT) for _ in range(depth)]
        stem: str = draw(_P3_NAME_TEXT)
        ext: str = draw(st.sampled_from(_P3_ALLOWED_EXTS))
        rel_path: str = "/".join(comps + [stem + ext])
        body: bytes = draw(st.binary(min_size=1, max_size=256))
        tree[rel_path] = body
    return tree


def _materialize_tree(root: Path, tree: dict[str, bytes]) -> None:
    """Write every ``(rel_path, body)`` pair in *tree* under *root*.

    Creates any intermediate directories on demand with
    :py:meth:`pathlib.Path.mkdir` (``parents=True, exist_ok=True``).
    Files are written atomically via
    :py:meth:`pathlib.Path.write_bytes`.

    Args:
        root: Already-existing absolute directory that will become the
            ``upload_dir`` of the scan under test. MUST be writable.
        tree: Mapping from POSIX-relative path to raw byte content as
            produced by :func:`_file_tree_strategy`. Keys are expected
            to use ``/`` separators regardless of host OS; this helper
            joins them onto *root* with :py:class:`pathlib.Path`
            arithmetic so the real host separator is applied.
    """
    for rel_path, body in tree.items():
        abs_path: Path = root / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(body)


def _init_scan_db(db_path: Path) -> None:
    """Build a fresh SQLite database for a scan integration example.

    Mirrors :func:`backend.tests.test_scan._init_scan_db`: creates the
    ``folders`` and ``models`` tables with the post-migration schema
    (``models.hash`` column plus ``idx_models_hash`` index) and seeds
    the legacy default root folder row (``id = "1"``) required by the
    worker's folder-fallback contract (Requirement 6.5). The helper is
    inlined here rather than imported from ``test_scan`` to keep the
    two test modules independent: deleting or rewriting one must not
    break the other.

    Args:
        db_path: Target SQLite file path. The file MUST NOT already
            exist; :func:`sqlite3.connect` creates it on first access.
    """
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            "CREATE TABLE folders ("
            "id TEXT PRIMARY KEY, "
            "name TEXT NOT NULL, "
            "parentId TEXT);"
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
            "hash TEXT);"
            "CREATE INDEX IF NOT EXISTS idx_models_hash ON models(hash);"
            "INSERT INTO folders(id, name, parentId) "
            "VALUES ('1', 'Default', NULL);"
        )
        conn.commit()
    finally:
        conn.close()


@given(tree=_file_tree_strategy())
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=(HealthCheck.too_slow,),
)
def test_idempotent_rescan(tree: dict[str, bytes]) -> None:
    """Property 3: re-scanning an unchanged on-disk state imports 0 files.

    **Validates: Requirements 4.4, 14.3.**

    For every generated ``tree`` (a dict mapping POSIX-relative paths
    to byte bodies drawn from :func:`_file_tree_strategy`), this test
    materializes the tree under a fresh temp ``upload_dir``, runs
    :func:`scan.worker.scan_worker` to ``COMPLETED``, then runs a
    second scan over the unchanged on-disk state and asserts that the
    second job's ``counts.imported`` is exactly zero.

    Why ``imported == 0`` must hold after scan 1, for any tree:

    * Files imported by scan 1 were renamed in place to
      ``upload_dir/{uuid.uuid4().hex}{ext}`` (Requirements 5.1, 5.3).
      On scan 2, those stems parse as UUID hex and trigger the
      "already-managed file" reject path (Requirement 3.8 / worker
      step 3), so they never reach the hash step.
    * Files left on disk after scan 1 (duplicates within the same
      scan, or non-imported originals) are content-hash duplicates of
      rows already in ``models`` by the time scan 2 reaches them.
      They hit the dedup lookup (Requirement 4.3) and emit
      ``SKIPPED_DUPLICATE`` (Requirement 4.4), never ``IMPORTED``.

    Hence, regardless of the generated tree's shape or content, the
    second scan's ``counts.imported`` must equal zero. Any non-zero
    value is a regression.

    Hypothesis configuration:

    * ``max_examples=100`` satisfies the "at least 100 generated
      examples" mandate of Requirement 14.6.
    * ``deadline=None`` because every example runs two real scans
      against a real SQLite DB and a real filesystem, and I/O timing
      varies substantially between hosts; a per-example timeout would
      cause spurious flakiness without surfacing real bugs.
    * ``suppress_health_check=(HealthCheck.too_slow,)`` for the same
      reason — tree generation plus two scans routinely exceeds
      Hypothesis's default fast-example threshold on slow disks.

    Each example mints a fresh per-example subdirectory under the
    shared ``_ROOT`` via :func:`tempfile.mkdtemp` (rather than reusing
    a pytest ``tmp_path``, which is function-scoped and would be
    recycled across Hypothesis examples). The subdirectory and its
    contents are removed in a ``finally`` block so per-run disk usage
    stays bounded across 100 examples.

    Args:
        tree: Drawn from :func:`_file_tree_strategy`. MAY be empty
            (the "scan an empty tree" edge case, for which both scans
            import 0 trivially).
    """
    run_dir: Path = Path(tempfile.mkdtemp(dir=_ROOT)).resolve()
    try:
        upload_dir: Path = (run_dir / "uploads").resolve()
        upload_dir.mkdir()
        _materialize_tree(upload_dir, tree)

        db_path: Path = run_dir / "scan.db"
        _init_scan_db(db_path)

        reg: ScanJobRegistry = ScanJobRegistry(
            max_events=10_000, ttl_seconds=60
        )

        # ---- Scan 1: ingest the tree from scratch -------------------------
        job1 = reg.create(None, "")
        scan_worker(
            registry=reg,
            job_id=job1.id,
            db_path=str(db_path),
            upload_dir=upload_dir,
            allowed_exts=ALLOWED_EXT_DEFAULT,
            max_file_bytes=10_000_000,
            hash_chunk_bytes=4096,
        )
        first = reg.get(job1.id)
        assert first is not None, "scan 1 job record must still be tracked"
        assert first.state == ScanState.COMPLETED, (
            "scan 1 must reach COMPLETED; got state=%r, error=%r "
            "(tree has %d entries)"
            % (first.state, first.error, len(tree))
        )

        # ---- Scan 2: re-scan the unchanged on-disk state ------------------
        job2 = reg.create(None, "")
        scan_worker(
            registry=reg,
            job_id=job2.id,
            db_path=str(db_path),
            upload_dir=upload_dir,
            allowed_exts=ALLOWED_EXT_DEFAULT,
            max_file_bytes=10_000_000,
            hash_chunk_bytes=4096,
        )
        second = reg.get(job2.id)
        assert second is not None, "scan 2 job record must still be tracked"
        assert second.state == ScanState.COMPLETED, (
            "scan 2 must reach COMPLETED; got state=%r, error=%r "
            "(tree has %d entries)"
            % (second.state, second.error, len(tree))
        )

        # ---- Property 3 core assertion ------------------------------------
        assert second.counts.imported == 0, (
            "idempotent re-scan must import 0 files; got imported=%d, "
            "skipped_duplicate=%d, skipped_invalid=%d, errors=%d "
            "(tree had %d entries, scan 1 imported %d)"
            % (
                second.counts.imported,
                second.counts.skipped_duplicate,
                second.counts.skipped_invalid,
                second.counts.errors,
                len(tree),
                first.counts.imported,
            )
        )
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Property 4 - Folder-only-if-nonempty
# ---------------------------------------------------------------------------


@given(tree=_file_tree_strategy())
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=(HealthCheck.too_slow,),
)
def test_folder_only_if_nonempty(tree: dict[str, bytes]) -> None:
    """Property 4: every scan-created folder has a descendant model row.

    **Validates: Requirements 6.4, 14.4.**

    For every generated on-disk file tree ``tree`` (drawn from
    :func:`_file_tree_strategy`), this test materializes the tree
    under a fresh ``upload_dir``, snapshots the pre-scan set of
    ``folders.id`` values, runs one :func:`scan.worker.scan_worker`
    invocation to ``COMPLETED``, and then asserts that for every new
    ``folders`` row created by that scan (``post - pre``) there exists
    at least one ``models`` row whose ``folderId`` is either:

    * exactly the new folder's id, or
    * a transitive descendant of the new folder's id when the
      ``folders.parentId`` chain is walked upward from the model's
      ``folderId`` toward the root (``parentId IS NULL``).

    Equivalently: the scanner never materializes an empty folder.
    This is the "folder-only-if-nonempty" contract from design
    §Correctness Properties, Property 4, covering Requirements 6.4
    and 14.4.

    The ancestor walk starts at each model's ``folderId`` and follows
    ``all_folders[current] -> parentId`` until it either hits the
    target folder id (descendant match) or reaches ``None`` (root).
    ``dict.get`` returning ``None`` terminates the loop naturally for
    ids that are unreachable from the current model — this can only
    happen for pre-scan folder rows that live in an unrelated
    subtree, which is irrelevant to the property.

    Hypothesis configuration mirrors Property 3:

    * ``max_examples=100`` satisfies the "at least 100 generated
      examples" mandate of Requirement 14.6.
    * ``deadline=None`` because every example runs a real scan
      against a real SQLite DB plus real filesystem I/O; per-example
      timing varies substantially between hosts.
    * ``suppress_health_check=(HealthCheck.too_slow,)`` for the same
      reason — tree generation plus a real scan routinely exceeds
      Hypothesis's default fast-example threshold on slow disks.

    Each example mints a fresh per-example subdirectory under the
    shared ``_ROOT`` via :func:`tempfile.mkdtemp` and removes it in a
    ``finally`` block to keep per-run disk usage bounded.

    Args:
        tree: Drawn from :func:`_file_tree_strategy`. MAY be empty,
            in which case ``scan_created`` is also empty and the
            assertion loop is a no-op (vacuously true).
    """
    run_dir: Path = Path(tempfile.mkdtemp(dir=_ROOT)).resolve()
    try:
        upload_dir: Path = (run_dir / "uploads").resolve()
        upload_dir.mkdir()
        _materialize_tree(upload_dir, tree)

        db_path: Path = run_dir / "scan.db"
        _init_scan_db(db_path)

        # ---- Snapshot pre-scan folder ids --------------------------------
        conn = sqlite3.connect(db_path)
        try:
            pre_scan_folder_ids: set[str] = {
                row[0]
                for row in conn.execute(
                    "SELECT id FROM folders"
                ).fetchall()
            }
        finally:
            conn.close()

        # ---- Run a single scan to COMPLETED ------------------------------
        reg: ScanJobRegistry = ScanJobRegistry(
            max_events=10_000, ttl_seconds=60
        )
        job = reg.create(None, "")
        scan_worker(
            registry=reg,
            job_id=job.id,
            db_path=str(db_path),
            upload_dir=upload_dir,
            allowed_exts=ALLOWED_EXT_DEFAULT,
            max_file_bytes=10_000_000,
            hash_chunk_bytes=4096,
        )
        result = reg.get(job.id)
        assert result is not None, "scan job record must still be tracked"
        assert result.state == ScanState.COMPLETED, (
            "scan must reach COMPLETED; got state=%r, error=%r "
            "(tree has %d entries)"
            % (result.state, result.error, len(tree))
        )

        # ---- Collect post-scan folder graph and model folderIds ----------
        conn = sqlite3.connect(db_path)
        try:
            # Map every folder id to its parentId (may be None for roots).
            all_folders: dict[str, str | None] = {
                row[0]: row[1]
                for row in conn.execute(
                    "SELECT id, parentId FROM folders"
                ).fetchall()
            }
            model_folder_ids: list[str] = [
                row[0]
                for row in conn.execute(
                    "SELECT folderId FROM models"
                ).fetchall()
            ]
        finally:
            conn.close()

        scan_created: set[str] = set(all_folders.keys()) - pre_scan_folder_ids

        # ---- Property 4 core assertion -----------------------------------
        # For every folder row created by this scan, at least one model
        # row inserted by the same scan must have folderId == f.id OR
        # f.id must be a transitive ancestor of that model's folderId.
        for folder_id in scan_created:
            has_descendant_model: bool = False
            for model_folder_id in model_folder_ids:
                current: str | None = model_folder_id
                while current is not None:
                    if current == folder_id:
                        has_descendant_model = True
                        break
                    current = all_folders.get(current)
                if has_descendant_model:
                    break
            assert has_descendant_model, (
                "scan-created folder %r has no descendant model row "
                "(scan imported %d models, created %d new folders, "
                "tree had %d entries)"
                % (
                    folder_id,
                    result.counts.imported,
                    len(scan_created),
                    len(tree),
                )
            )
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
