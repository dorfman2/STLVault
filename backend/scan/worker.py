"""Scan worker per-file processing pipeline.

This module implements :func:`process_file`, the per-file portion of the
Root Folder Scan & Import feature's background worker. See
``.kiro/specs/root-folder-scan-import/design.md`` §"Import, Rename, and
Persistence" for the end-to-end design; this file encodes exactly the
algorithm specified there, translated into Python.

The function is intentionally pure-per-file: it receives an already
resolved absolute path (``abs_file``), runs the full pre-check → hash →
dedup → materialize-folder → rename → insert → emit pipeline for that
single file, and returns ``None``. The top-level walker
(``scan_worker``, implemented in task 7.2) is responsible for the
``os.walk`` loop, cancel-flag polling, per-file exception handling, and
lifecycle transitions; this module deliberately does not wrap anything
in a ``try/except`` block so those concerns compose cleanly at the
caller.

Design intent:
    * All sanity checks happen before the expensive SHA-256 hash so that
      we never read more than ``os.path.getsize`` bytes from a file that
      would be rejected anyway (Requirements 3.5–3.7, 4.2).
    * Folder rows materialize only at the moment a file is about to be
      imported, preserving the "empty folders never persist" invariant
      (Requirements 6.1, 6.4).
    * The rename + insert pair commits atomically from the DB's
      perspective via a single ``conn.commit()`` so a crash between the
      two steps leaves at most an orphan on-disk file (which a future
      admin sweep can reconcile) and never an orphan row (Requirement
      5.5).
    * Event paths are recorded in POSIX form (``rel_file.as_posix()``)
      so that events are byte-identical regardless of host OS, which
      matters for property-based tests and cross-platform determinism.

Requirements covered: 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 4.2, 4.3, 4.4,
4.5, 4.6, 4.7, 5.1, 5.2, 5.3, 5.4, 5.5, 5.7, 6.1, 6.5, 7.4, 8.10.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Optional, Union

from .folders import ensure_folder_path
from .hashing import hash_stream
from .path_safety import is_allowed_ext, resolve_safe_path
from .registry import ScanEventKind, ScanJobRegistry

logger: logging.Logger = logging.getLogger(__name__)


def _is_uuid_hex_stem(stem: str) -> bool:
    """Report whether ``stem`` parses as a 32-character UUID hex string.

    STLVault renames every imported file to ``{uuid.uuid4().hex}{ext}``
    so that the stem of an already-managed file is exactly the
    ``.hex`` form of a UUID. A candidate file whose stem also parses as
    a UUID hex is therefore almost certainly a file that was already
    imported by a previous scan or upload, and re-importing it would
    duplicate the row under a freshly-generated UUID. Requirement 3.8
    mandates rejecting such files with the ``SKIPPED_INVALID "already-
    managed file"`` event.

    The check is intentionally strict: ``uuid.UUID(hex=...)`` accepts
    only the 32-character lowercase-or-uppercase hex form that
    :py:meth:`uuid.UUID.hex` emits, not the hyphenated form. That
    matches what the rename step produces and avoids false positives
    on unrelated 36-character names.

    Args:
        stem: Filename stem (``Path.stem``) to classify. May be any
            string; non-hex values are simply rejected.

    Returns:
        ``True`` if ``stem`` parses as a UUID hex; ``False`` on any
        :class:`ValueError` or :class:`TypeError` raised by
        :class:`uuid.UUID`.

    Examples:
        >>> _is_uuid_hex_stem(uuid.uuid4().hex)
        True
        >>> _is_uuid_hex_stem("not-a-uuid")
        False
        >>> _is_uuid_hex_stem("")
        False
    """
    try:
        uuid.UUID(hex=stem)
    except (ValueError, TypeError):
        return False
    return True


def process_file(
    *,
    registry: ScanJobRegistry,
    job_id: str,
    conn: sqlite3.Connection,
    upload_dir: Path,
    abs_file: Path,
    rel_file: Path,
    target_parent_folder_id: Optional[str],
    allowed_exts: Union[frozenset[str], set[str]],
    max_file_bytes: int,
    hash_chunk_bytes: int,
) -> None:
    """Run the full scan pipeline for a single candidate file.

    The function executes the eleven-step per-file algorithm described
    in design.md §"Import, Rename, and Persistence" in strict order,
    returning early after any ``SKIPPED_INVALID`` or
    ``SKIPPED_DUPLICATE`` emission. Each step is sequenced so that the
    cheapest checks run first and the expensive SHA-256 streaming hash
    only executes for files that have already cleared extension,
    size, stem, and post-walk-containment gating.

    High-level sequence:

    1. Emit ``PATH`` event and increment ``counts.seen`` (Requirement
       8.10).
    2. Re-validate containment via :func:`resolve_safe_path`; emit
       ``SKIPPED_INVALID "path escapes root after walk"`` on mismatch
       (Requirements 3.3, 3.4, 7.4).
    3. Reject filenames whose stem parses as a UUID hex as
       already-managed (Requirement 3.8).
    4. Reject disallowed extensions via :func:`is_allowed_ext`
       (Requirement 3.5).
    5. Reject zero-byte files and files larger than ``max_file_bytes``
       (Requirements 3.6, 3.7).
    6. Increment ``counts.considered`` and stream-hash the file
       (Requirements 4.2, 8.10).
    7. Look up an existing ``models.hash`` match; emit
       ``SKIPPED_DUPLICATE "matches {existing.id}"`` on hit
       (Requirements 4.3, 4.4, 4.7).
    8. Resolve the leaf folder via :func:`ensure_folder_path`, falling
       back to folder ``"1"`` only when both ``target_parent_folder_id``
       is ``None`` and the relative parent is empty (Requirements 6.1,
       6.5).
    9. Generate a new UUID and ``os.rename`` the candidate to
       ``{upload_dir}/{uuid}{ext}`` (Requirements 5.1, 5.2, 5.3).
    10. Insert a ``models`` row carrying the original display name,
        leaf folder id, hash, and empty tags/description, and commit
        (Requirements 5.4, 5.5, 5.7).
    11. Emit ``IMPORTED`` with the new model id in ``detail`` (auto-
        increments ``counts.imported`` via ``append_event``).

    This function intentionally does not wrap its body in a
    ``try/except`` block; the walker (``scan_worker``, task 7.2)
    owns per-file exception handling and converts any raised
    exception into an ``ERROR`` event.

    Args:
        registry: Registry that owns the target :class:`ScanJob`.
            Event emission, count mutation, and progress reads all go
            through this instance.
        job_id: Id returned by :meth:`ScanJobRegistry.create`. The
            worker holds the same id for the full duration of a scan;
            this function does not cache it across calls.
        conn: Open :class:`sqlite3.Connection` dedicated to this
            worker thread (Requirement 5.8). MUST expose the
            ``models`` table including the ``hash`` column added by
            ``_ensure_hash_column``.
        upload_dir: Already-resolved absolute path of ``UPLOAD_DIR``.
            Satisfies ``upload_dir == upload_dir.resolve()`` so that
            :func:`resolve_safe_path`'s preconditions hold.
        abs_file: Absolute path of the candidate file yielded by the
            walker. Guaranteed by the caller to exist and be a regular
            file; re-validated for containment by step 2.
        rel_file: Path of the candidate expressed relative to
            ``upload_dir``. Used both for event ``path`` strings (in
            POSIX form) and to derive the folder chain for step 8.
        target_parent_folder_id: Folder id under which the on-disk
            subtree is mirrored, or ``None`` to mirror into the
            library root. Passed through to
            :func:`ensure_folder_path`.
        allowed_exts: Case-insensitive extension allowlist. Accepted
            as either a :class:`frozenset` or :class:`set` so callers
            MAY pass the cached default from
            :data:`ALLOWED_EXT_DEFAULT` or a parsed
            ``SCAN_ALLOWED_EXTS`` value without conversion.
        max_file_bytes: Upper size bound from
            ``SCAN_MAX_FILE_BYTES``. Files strictly greater than this
            value are rejected (Requirement 3.7).
        hash_chunk_bytes: Per-read chunk size passed to
            :func:`hash_stream`. Typically ``SCAN_HASH_CHUNK_BYTES``
            (default 1 MiB).

    Returns:
        ``None``. All outcomes are communicated via the emitted
        :class:`ScanEvent` sequence; the worker inspects those events
        (or the job's counters) rather than a return value.

    Raises:
        OSError: :func:`os.rename` or :func:`os.path.getsize` failed
            for reasons outside the scanner's control (permission
            denied, disk full on rename target, etc.). Propagated so
            the walker can convert it to an ``ERROR`` event.
        sqlite3.DatabaseError: The dedup ``SELECT``, folder chain
            inserts, or model ``INSERT`` raised a database error.
            Propagated for the same reason.
        ValueError: :func:`ensure_folder_path` rejected a component
            containing a path separator (Requirement 6.6). This
            should be unreachable from ``os.walk`` output but is left
            visible rather than swallowed.
    """
    rel_posix: str = rel_file.as_posix()

    # ---- Step 1: PATH event + seen increment -------------------------------
    # PATH events carry no count impact inside ``append_event``; the worker
    # owns ``counts.seen``/``counts.considered`` per Requirement 8.10. Direct
    # attribute writes against the live ``ScanJob`` are safe because the
    # worker is the sole writer and snapshot readers deepcopy under the
    # registry lock (``int`` assignment is atomic under the GIL).
    registry.append_event(job_id, ScanEventKind.PATH, rel_posix, None)
    job = registry.get(job_id)
    if job is not None:
        job.counts.seen += 1

    # ---- Step 2: re-validate containment (Requirements 3.3, 3.4, 7.4) ------
    try:
        checked: Path = resolve_safe_path(str(abs_file), upload_dir)
    except ValueError:
        logger.debug(
            "scan: path escapes root after walk; rel=%s abs=%s",
            rel_posix,
            abs_file,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "path escapes root after walk",
        )
        return
    if checked != abs_file.resolve(strict=False):
        logger.debug(
            "scan: resolved mismatch after walk; rel=%s abs=%s checked=%s",
            rel_posix,
            abs_file,
            checked,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "path escapes root after walk",
        )
        return

    # ---- Step 3: already-managed-file stem check (Requirement 3.8) ---------
    if _is_uuid_hex_stem(abs_file.stem):
        logger.debug(
            "scan: skipping already-managed file; rel=%s stem=%s",
            rel_posix,
            abs_file.stem,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "already-managed file",
        )
        return

    # ---- Step 4: extension allowlist (Requirements 3.5, 3.11) --------------
    if not is_allowed_ext(abs_file, allowed_exts):
        logger.debug(
            "scan: extension not allowed; rel=%s suffix=%s",
            rel_posix,
            abs_file.suffix,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "extension not allowed",
        )
        return

    # ---- Step 5: size checks (Requirements 3.6, 3.7) -----------------------
    size: int = os.path.getsize(abs_file)
    if size == 0:
        logger.debug("scan: zero-byte file rejected; rel=%s", rel_posix)
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "zero-byte file",
        )
        return
    if size > max_file_bytes:
        logger.debug(
            "scan: oversize file rejected; rel=%s size=%d max=%d",
            rel_posix,
            size,
            max_file_bytes,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_INVALID,
            rel_posix,
            "exceeds SCAN_MAX_FILE_BYTES",
        )
        return

    # ---- Step 6: considered += 1 and stream hash (Requirements 4.2, 8.10) --
    if job is not None:
        job.counts.considered += 1
    digest: str = hash_stream(abs_file, hash_chunk_bytes)

    # ---- Step 7: content dedup lookup (Requirements 4.3, 4.4, 4.7) ---------
    row = conn.execute(
        "SELECT id FROM models WHERE hash = ? LIMIT 1", (digest,)
    ).fetchone()
    if row is not None:
        existing_id: str = row[0]
        logger.debug(
            "scan: duplicate content; rel=%s matches existing id=%s",
            rel_posix,
            existing_id,
        )
        registry.append_event(
            job_id,
            ScanEventKind.SKIPPED_DUPLICATE,
            rel_posix,
            "matches %s" % existing_id,
        )
        return

    # ---- Step 8: leaf folder resolution (Requirements 6.1, 6.5) ------------
    # ``Path("foo.stl").parent`` is ``Path(".")`` whose ``.parts`` is ``()``,
    # so root-level files produce an empty ``components`` list naturally.
    # Defensive filter drops any "." or empty string entries that some
    # Path implementations may expose when joining edge-case segments.
    components: list[str] = [
        c for c in rel_file.parent.parts if c and c != "."
    ]
    leaf_folder_id: Optional[str] = ensure_folder_path(
        conn, target_parent_folder_id, components
    )
    if leaf_folder_id is None:
        # Only reachable when both target_parent_folder_id is None AND
        # components is empty; ensure_folder_path returns its parent_id
        # verbatim in that case. Map to the legacy root folder "1"
        # required by the existing app.py upload contract.
        leaf_folder_id = "1"

    # ---- Step 9: rename to {uuid}{ext} (Requirements 5.1, 5.2, 5.3) --------
    new_mid: str = uuid.uuid4().hex
    ext: str = abs_file.suffix
    new_abs: Path = upload_dir / ("%s%s" % (new_mid, ext))
    os.rename(abs_file, new_abs)
    logger.info(
        "scan: renamed %s -> %s (size=%d, folder=%s)",
        rel_posix,
        new_abs.name,
        size,
        leaf_folder_id,
    )

    # ---- Step 10: persist models row + commit (Requirements 5.4, 5.5, 5.7) -
    now_ms: int = int(time.time() * 1000)
    conn.execute(
        "INSERT INTO models("
        "id,name,folderId,url,size,dateAdded,tags,description,thumbnail,hash"
        ") VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            new_mid,
            abs_file.name,
            leaf_folder_id,
            "/api/models/%s/download" % new_mid,
            size,
            now_ms,
            "[]",
            "",
            None,
            digest,
        ),
    )
    conn.commit()

    # ---- Step 11: IMPORTED event (auto-increments counts.imported) ---------
    registry.append_event(
        job_id, ScanEventKind.IMPORTED, rel_posix, new_mid
    )


def scan_worker(
    *,
    registry: ScanJobRegistry,
    job_id: str,
    db_path: str,
    upload_dir: Path,
    allowed_exts: Union[frozenset[str], set[str]],
    max_file_bytes: int,
    hash_chunk_bytes: int,
) -> None:
    """Top-level thread entry for a scan job.

    Walks ``scan_root`` (derived from the job's ``sub_path`` relative to
    ``upload_dir``), invoking :func:`process_file` for each regular file
    encountered, polling ``cancel_flag`` at every directory and file
    boundary, and ultimately transitioning the :class:`ScanJob` to one of
    the three terminal states (``COMPLETED``, ``CANCELLED``, ``FAILED``).

    Thread-safety and DB handling:

    * The worker owns a single :class:`sqlite3.Connection` opened on this
      thread and configured with :class:`sqlite3.Row` as the row factory.
      Per Requirement 5.8 this connection MUST NOT be shared with the
      FastAPI request handlers; the endpoint layer uses its own
      connections, so the only reference to this connection lives on the
      worker's stack. The connection is closed in ``finally`` so even a
      fatal exception cannot leak it.
    * All ``ScanJob`` mutations go through the registry, which guards
      them with its own :class:`threading.RLock`. The worker reads
      ``cancel_flag`` via ``registry.get(job_id).cancel_flag`` rather
      than caching a ``ScanJob`` reference so that every read observes
      the live value set by the cancel endpoint under the lock
      (Requirement 9.4).

    Cancellation and in-flight work:

    * ``cancel_flag`` is polled at each directory boundary (before
      sorting that directory's contents) and before each file entry
      (Requirement 9.4). On observation the worker appends no event and
      immediately transitions to ``CANCELLED`` via
      :meth:`ScanJobRegistry.mark_terminal` (Requirement 9.5).
    * A file that has already begun :func:`process_file` is allowed to
      run to completion — the hash, rename, insert, commit sequence is
      atomic from the DB's perspective and partway-cancelled files would
      leave either an orphan on-disk rename or an orphan ``models`` row
      (Requirement 9.7). Because we only check ``cancel_flag`` between
      ``process_file`` calls, this invariant holds trivially.
    * Imports committed before the cancellation observation are never
      rolled back (Requirement 9.8); :meth:`ScanJobRegistry.mark_terminal`
      preserves ``counts`` and ``events`` as-is on the transition.

    Per-file errors vs. fatal errors:

    * Any exception raised inside :func:`process_file` is caught by the
      per-file ``try/except`` here, logged with the full traceback
      (Requirement 15.4), and converted into a single ``ERROR`` event
      whose ``detail`` is truncated to 500 characters (Requirement
      10.1). Enumeration continues with the next file.
    * Any exception that escapes the per-file block (``os.walk`` fails,
      ``resolve_safe_path`` rejects ``sub_path`` — which should be
      unreachable from the validated endpoint, ``registry`` mutations
      somehow raise, etc.) is caught by the top-level ``try/except``
      and transitioned to ``FAILED`` with a truncated ``error``
      (Requirement 10.2). The exception is NOT re-raised; the thread
      terminates cleanly so the orchestrating process stays healthy.

    Deterministic ordering:

    * ``dirnames`` and ``filenames`` are sorted ascending in place per
      directory yielded by :func:`os.walk` (Requirement 3.2). This
      gives property-based tests a canonical enumeration order across
      Python versions and filesystems, which in turn makes the
      "idempotent re-scan" property (14.3) and the "no-loss-on-cancel"
      property (14.5) reproducible under deterministic inputs.

    Args:
        registry: Process-wide :class:`ScanJobRegistry` that owns the
            target :class:`ScanJob`. Supplied by the HTTP endpoint
            layer; the worker does not construct its own.
        job_id: UUID hex id returned by
            :meth:`ScanJobRegistry.create`. Used for every subsequent
            registry call; the worker MUST NOT mutate any other job
            through this id.
        db_path: Filesystem path to the SQLite database. Passed to
            :func:`sqlite3.connect` exactly once at the top of the
            function; the resulting connection is closed in
            ``finally`` (Requirement 5.8).
        upload_dir: Already-resolved absolute path of the upload root.
            MUST satisfy ``upload_dir == upload_dir.resolve()`` so that
            :func:`resolve_safe_path`'s preconditions hold on every
            derived call.
        allowed_exts: Extension allowlist forwarded to
            :func:`process_file`. Accepted as either a
            :class:`frozenset` or :class:`set` so the endpoint MAY pass
            the cached default from
            :data:`~backend.scan.path_safety.ALLOWED_EXT_DEFAULT` or a
            parsed ``SCAN_ALLOWED_EXTS`` value without conversion.
        max_file_bytes: Upper size bound from
            ``SCAN_MAX_FILE_BYTES``; forwarded unchanged to
            :func:`process_file` (Requirement 3.7).
        hash_chunk_bytes: Per-read chunk size forwarded to
            :func:`process_file` and ultimately to :func:`hash_stream`
            (Requirement 4.2).

    Returns:
        ``None``. All outcomes are observable through
        :meth:`ScanJobRegistry.snapshot`:

        * Successful walk: job state ``COMPLETED``, ``current_path =
          None``, ``finished_ms`` set.
        * Cancelled walk: job state ``CANCELLED``, ``current_path`` is
          whatever directory/file was in progress when the flag was
          observed, ``finished_ms`` set.
        * Fatal failure: job state ``FAILED``, ``error`` populated with
          the truncated exception message, ``finished_ms`` set.
    """
    # Defer the ScanState import to function scope to keep the top-of-
    # module surface minimal and to avoid a circular-import risk if
    # registry.py ever grows a worker-side import. The cost of a dict
    # lookup per worker invocation is negligible compared to os.walk.
    from .registry import ScanState  # noqa: PLC0415  (deliberate local import)

    conn: sqlite3.Connection = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        # ---- Transition PENDING -> RUNNING (Requirement 15.3 logs it) -----
        registry.mark_running(job_id)

        # ---- Load the job record for sub_path / target_parent_folder_id --
        job = registry.get(job_id)
        if job is None:
            logger.warning(
                "scan: worker found no job record for id=%s; aborting", job_id
            )
            registry.mark_terminal(
                job_id,
                ScanState.FAILED,
                error="job disappeared before worker start",
            )
            return

        target_parent_folder_id: Optional[str] = job.target_parent_folder_id

        # ---- Resolve scan_root with defense-in-depth (Requirement 7.5) ---
        # The POST /api/scan/start endpoint already validated sub_path via
        # resolve_safe_path, but the worker re-validates because the
        # endpoint's check happened against upload_dir at request time and
        # the value lived in-memory across a thread boundary; a second
        # check costs nothing and localizes the guarantee here.
        try:
            scan_root: Path = resolve_safe_path(job.sub_path or "", upload_dir)
        except ValueError:
            logger.warning(
                "scan: sub_path escapes upload root for job %s (sub_path=%s)",
                job_id,
                job.sub_path,
            )
            registry.mark_terminal(
                job_id,
                ScanState.FAILED,
                error="sub_path escapes upload root",
            )
            return

        if not scan_root.is_dir():
            logger.warning(
                "scan: scan_root is not a directory for job %s (scan_root=%s)",
                job_id,
                scan_root,
            )
            registry.mark_terminal(
                job_id,
                ScanState.FAILED,
                error="scan root is not a directory",
            )
            return

        logger.info(
            "scan: job %s walking scan_root=%s (target_parent_folder_id=%s)",
            job_id,
            scan_root,
            target_parent_folder_id,
        )

        # ---- Walk the tree (Requirements 3.1, 3.2, 7.5) ------------------
        # followlinks=False prevents a rogue symlink inside scan_root from
        # walking the worker out into the filesystem at large; re-
        # validation inside process_file covers the same concern for the
        # symlink-as-file case.
        for current_dir, dirnames, filenames in os.walk(
            scan_root, followlinks=False
        ):
            # --- Cancel check at directory boundary (Requirement 9.4) ----
            job_now = registry.get(job_id)
            if job_now is None or job_now.cancel_flag:
                if job_now is None:
                    logger.warning(
                        "scan: job %s disappeared mid-walk; stopping", job_id
                    )
                else:
                    logger.info(
                        "scan: job %s cancel observed at directory boundary "
                        "(current_dir=%s)",
                        job_id,
                        current_dir,
                    )
                registry.mark_terminal(job_id, ScanState.CANCELLED)
                return

            # --- Deterministic enumeration order (Requirement 3.2) -------
            # Sort in-place so os.walk's recursion order is also
            # deterministic: os.walk inspects dirnames after yielding to
            # decide which subdirectories to descend into.
            dirnames.sort()
            filenames.sort()

            # --- Surface progress to the status endpoint -----------------
            try:
                rel_dir: str = (
                    Path(current_dir).relative_to(upload_dir).as_posix()
                )
            except ValueError:
                # Should be unreachable because scan_root is contained in
                # upload_dir and followlinks=False; record the anomaly but
                # keep walking so a single misclassified entry does not
                # break the scan.
                logger.warning(
                    "scan: os.walk yielded current_dir=%s outside upload_dir=%s "
                    "(job=%s)",
                    current_dir,
                    upload_dir,
                    job_id,
                )
                rel_dir = ""
            if rel_dir == ".":
                rel_dir = ""
            registry.set_current_path(job_id, rel_dir)

            # --- Per-file loop -------------------------------------------
            for filename in filenames:
                # Re-check cancel before opening the next file
                # (Requirement 9.4).
                job_now = registry.get(job_id)
                if job_now is None or job_now.cancel_flag:
                    if job_now is None:
                        logger.warning(
                            "scan: job %s disappeared mid-file-loop; stopping",
                            job_id,
                        )
                    else:
                        logger.info(
                            "scan: job %s cancel observed before file "
                            "(current_dir=%s, filename=%s)",
                            job_id,
                            current_dir,
                            filename,
                        )
                    registry.mark_terminal(job_id, ScanState.CANCELLED)
                    return

                abs_file: Path = Path(current_dir) / filename
                try:
                    rel_file: Path = abs_file.relative_to(upload_dir)
                except ValueError:
                    logger.warning(
                        "scan: file %s outside upload_dir=%s; skipping "
                        "(job=%s)",
                        abs_file,
                        upload_dir,
                        job_id,
                    )
                    continue

                rel_posix: str = rel_file.as_posix()
                try:
                    process_file(
                        registry=registry,
                        job_id=job_id,
                        conn=conn,
                        upload_dir=upload_dir,
                        abs_file=abs_file,
                        rel_file=rel_file,
                        target_parent_folder_id=target_parent_folder_id,
                        allowed_exts=allowed_exts,
                        max_file_bytes=max_file_bytes,
                        hash_chunk_bytes=hash_chunk_bytes,
                    )
                except Exception as exc:  # noqa: BLE001  (per-file boundary)
                    # Requirements 10.1, 15.4: log full traceback, append
                    # a bounded ERROR event, continue enumeration.
                    logger.exception(
                        "scan: per-file failure on %s (job=%s)",
                        rel_posix,
                        job_id,
                    )
                    registry.append_event(
                        job_id,
                        ScanEventKind.ERROR,
                        rel_posix,
                        str(exc)[:500],
                    )

        # ---- Walk completed without cancel or fatal error -----------------
        registry.set_current_path(job_id, None)
        registry.mark_terminal(job_id, ScanState.COMPLETED)
        logger.info("scan: job %s walk completed", job_id)

    except Exception as exc:  # noqa: BLE001  (top-level boundary)
        # Requirement 10.2: any escape from the per-file boundary
        # transitions the job to FAILED with a truncated error message.
        # The traceback is already captured by logger.exception; we do
        # not re-raise because the thread owns no caller to propagate to.
        logger.exception("scan: worker fatal failure (job=%s)", job_id)
        registry.mark_terminal(
            job_id, ScanState.FAILED, error=str(exc)[:500]
        )
    finally:
        conn.close()
