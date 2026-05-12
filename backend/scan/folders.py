"""Lazy folder materialization for the scan worker.

This module exposes :func:`ensure_folder_path`, the scanner's single entry
point for turning an on-disk directory path (as a sequence of individual
name components) into a chain of rows in the ``folders`` table. It walks
one component at a time, reusing any ``(parentId, name)`` pair that
already exists and inserting a fresh row with a newly generated UUID
whenever one is missing.

Design intent (lazy materialization, Requirement 6.4):
    ``ensure_folder_path`` is intentionally called **per imported file**
    by :mod:`backend.scan.worker`, not once per directory yielded by
    ``os.walk``. This is what guarantees the "folder-only-if-nonempty"
    invariant: a folder row materializes only at the moment the scanner
    is about to insert a ``models`` row under it, so subtrees that
    contained no importable files never produce a ``folders`` row.
    Pre-creating rows during enumeration would break this property.

Transactional boundaries:
    This function issues ``INSERT`` statements against the passed
    :class:`sqlite3.Connection` but deliberately does **not** call
    :py:meth:`~sqlite3.Connection.commit`. The scan worker commits once
    per imported file, after both the folder chain and the ``models``
    row have been inserted, so that a crash between the two inserts
    cannot leave an orphan folder row (see design §"Import, Rename, and
    Persistence" and Requirement 5.5).

Requirements covered: 6.1, 6.2, 6.3, 6.6.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from typing import Optional, Sequence

logger = logging.getLogger(__name__)


def ensure_folder_path(
    conn: sqlite3.Connection,
    parent_id: Optional[str],
    components: Sequence[str],
) -> Optional[str]:
    """Ensure a chain of ``folders`` rows exists for *components*, returning the leaf id.

    Walks the supplied ``components`` in order. For each component, looks
    up an existing row with ``(parentId, name) == (current_parent_id,
    component)``; if one exists, descends into it. If none exists,
    inserts a new row with a freshly generated ``uuid.uuid4().hex``
    identifier and descends into the new row. The ``parentId`` predicate
    uses ``IS NULL`` when the current parent is ``None`` and ``= ?``
    otherwise, so root-level folders (``parentId IS NULL``) form a
    distinct namespace from children of any concrete folder row.

    When ``components`` is empty, the function returns ``parent_id``
    verbatim without touching the database. This is the common case for
    a file that sits directly under the Target Parent Folder (or, with
    ``parent_id=None``, directly under the scan root). The caller
    (``scan_worker``) is responsible for mapping the ``None`` return to
    the legacy root folder id ``"1"`` when appropriate — this function
    never fabricates that id itself (Requirement 6.5 is handled in the
    worker, per task 7.1).

    Transactional contract:
        The function does **not** call ``conn.commit()``. Every insert
        is left pending on the connection so the caller can commit the
        folder chain and the associated ``models`` row in a single
        transaction and avoid orphaned folders on crash. Callers MUST
        commit (or roll back) the connection after this function
        returns.

    Args:
        conn: Open :class:`sqlite3.Connection` to the STLVault database.
            Must have the existing ``folders(id TEXT PRIMARY KEY, name
            TEXT, parentId TEXT)`` schema. Thread ownership follows the
            scan worker's "one connection per worker thread" rule
            (Requirement 5.8); callers MUST NOT share a connection with
            the FastAPI request handlers.
        parent_id: Identifier of the folder under which the chain is
            rooted, or ``None`` to root the chain at the library root
            (``parentId IS NULL``). The caller has already validated
            that a non-``None`` value refers to an existing row
            (Requirement 1.3).
        components: Ordered sequence of individual folder names to
            materialize, typically ``rel_file.parent.parts``. An empty
            sequence is valid and causes the function to short-circuit.
            Each component MUST be a non-empty string that contains
            neither ``/`` nor ``\\`` path separators (Requirement 6.6);
            any component that fails this check raises
            :class:`ValueError` before any database mutation occurs.

    Returns:
        The identifier of the leaf folder in the chain. When
        ``components`` is empty, the input ``parent_id`` is returned
        unchanged (which may itself be ``None``). When ``components`` is
        non-empty, the return value is always a concrete ``str``
        identifier — either reused from an existing row or freshly
        minted via :py:func:`uuid.uuid4`.

    Raises:
        ValueError: A component contains a ``/`` or ``\\`` separator,
            or is the empty string. No ``INSERT`` is issued in this
            case.
        sqlite3.DatabaseError: The underlying database rejects a
            ``SELECT`` or ``INSERT`` (e.g. schema missing, constraint
            violation). The connection is left in whatever partial
            state the failure produced; callers SHOULD ``rollback`` on
            exception.

    Example:
        >>> import sqlite3
        >>> conn = sqlite3.connect(":memory:")
        >>> _ = conn.execute(
        ...     "CREATE TABLE folders ("
        ...     "id TEXT PRIMARY KEY, name TEXT, parentId TEXT)"
        ... )
        >>> leaf = ensure_folder_path(conn, None, ["SubA", "SubB"])
        >>> conn.commit()
        >>> # A second call reuses the same rows rather than duplicating them.
        >>> leaf == ensure_folder_path(conn, None, ["SubA", "SubB"])
        True
        >>> # Empty components short-circuits and returns the input parent id.
        >>> ensure_folder_path(conn, "root-id", []) == "root-id"
        True
        >>> ensure_folder_path(conn, None, []) is None
        True
    """
    if not components:
        return parent_id

    # Validate all components up front so a bad entry near the end of the
    # sequence cannot leave a half-built chain behind.
    for component in components:
        if not isinstance(component, str) or component == "":
            raise ValueError("folder component must be a non-empty string")
        if "/" in component or "\\" in component:
            raise ValueError(
                "folder component must not contain path separators: %r"
                % (component,)
            )

    current_parent: Optional[str] = parent_id
    for component in components:
        if current_parent is None:
            row = conn.execute(
                "SELECT id FROM folders "
                "WHERE parentId IS NULL AND name = ? LIMIT 1",
                (component,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id FROM folders "
                "WHERE parentId = ? AND name = ? LIMIT 1",
                (current_parent, component),
            ).fetchone()

        if row is not None:
            # ``row`` may be a ``sqlite3.Row`` or a plain tuple depending
            # on the connection's ``row_factory``; both support
            # ``row[0]`` to fetch the ``id`` column.
            existing_id = row[0]
            logger.debug(
                "ensure_folder_path reusing folder id=%s name=%s parent=%s",
                existing_id,
                component,
                current_parent,
            )
            current_parent = existing_id
            continue

        new_id = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO folders (id, name, parentId) VALUES (?, ?, ?)",
            (new_id, component, current_parent),
        )
        logger.debug(
            "ensure_folder_path inserted folder id=%s name=%s parent=%s",
            new_id,
            component,
            current_parent,
        )
        current_parent = new_id

    # After a non-empty ``components`` loop, ``current_parent`` is always
    # a concrete folder id (the loop either reused or inserted a row on
    # every iteration), so narrowing to ``str`` here is safe.
    return current_parent
