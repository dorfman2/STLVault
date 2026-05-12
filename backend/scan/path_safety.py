"""Path safety utilities for the scan package.

This module provides the two small, pure primitives that every other part of
the scanner leans on to stay inside ``UPLOAD_DIR``:

* :func:`resolve_safe_path` — resolves a caller-supplied or walker-yielded
  path against a trusted root and rejects anything that escapes the root
  (absolute paths pointing elsewhere, ``..`` traversal, symlinks whose
  target lies outside the root).
* :func:`is_allowed_ext` — case-insensitive filename-extension check against
  an allowlist.

The module also exports :data:`ALLOWED_EXT_DEFAULT`, the default allowlist
(``.stl``, ``.3mf``, ``.step``, ``.stp``) used when ``SCAN_ALLOWED_EXTS`` is
unset.

Both functions are pure and have no side effects on the filesystem or
database; they MAY call :py:meth:`pathlib.Path.resolve` which will follow
symbolic links on disk as a byproduct of canonicalizing paths.

Requirements covered: 7.1, 7.2, 7.3, 7.4, 3.9, 3.11.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable, Union

logger = logging.getLogger(__name__)


ALLOWED_EXT_DEFAULT: frozenset[str] = frozenset({".stl", ".3mf", ".step", ".stp"})
"""Default file-extension allowlist for the scanner.

Lowercased, dot-prefixed suffixes. Used by :mod:`backend.app` when the
``SCAN_ALLOWED_EXTS`` environment variable is unset (Requirement 3.9 and
12.2).
"""


# ``os.PathLike`` is not subscriptable on Python 3.9 at runtime, so the
# ``Union`` alias is defined via string-deferred annotations (``from __future__
# import annotations`` above) and this alias is only referenced in signatures.
_PathInput = Union[str, "os.PathLike[str]"]


def resolve_safe_path(candidate: _PathInput, root: Path) -> Path:
    """Resolve *candidate* and verify it lies within *root*.

    The function uses :py:meth:`pathlib.Path.resolve` with ``strict=False``
    so that non-existent paths still canonicalize. Symbolic links in the
    candidate are followed during resolution, which means a symlink whose
    target escapes ``root`` is rejected just like a ``..`` traversal would
    be.

    Containment is verified via :py:meth:`pathlib.Path.relative_to`: if the
    resolved candidate is not equal to ``root`` and ``root`` is not one of
    its ancestors, ``relative_to`` raises :class:`ValueError`, which this
    function re-raises as :class:`ValueError` with the canonical message
    ``"path escapes root"``.

    Args:
        candidate: User-supplied or walker-yielded path. MAY be absolute or
            relative. When relative, it is joined onto ``root`` before
            resolution.
        root: Already-resolved absolute root directory. Callers MUST pass a
            path satisfying ``root.is_absolute() and root == root.resolve()``;
            violating this precondition is a programmer error and raises
            :class:`AssertionError`.

    Returns:
        The resolved absolute :class:`pathlib.Path`. Guaranteed to equal
        ``root`` or have ``root`` as an ancestor, and to equal its own
        :py:meth:`~pathlib.Path.resolve` (i.e. ``q == q.resolve()``).

    Raises:
        AssertionError: ``root`` is not absolute or not already resolved.
        ValueError: The resolved candidate escapes ``root``. The exception's
            ``args[0]`` is exactly ``"path escapes root"``.

    Examples:
        >>> from pathlib import Path
        >>> root = Path("/app/uploads").resolve()
        >>> resolve_safe_path("SubA/foo.stl", root)  # doctest: +SKIP
        PosixPath('/app/uploads/SubA/foo.stl')
        >>> resolve_safe_path("../etc/passwd", root)  # doctest: +SKIP
        Traceback (most recent call last):
        ValueError: path escapes root
    """
    assert root.is_absolute(), "root must be absolute"
    assert root == root.resolve(), "root must already be resolved"

    candidate_path = Path(os.fspath(candidate))
    if candidate_path.is_absolute():
        resolved = candidate_path.resolve(strict=False)
    else:
        resolved = (root / candidate_path).resolve(strict=False)

    try:
        resolved.relative_to(root)
    except ValueError:
        logger.debug(
            "resolve_safe_path rejected escaping path: candidate=%s root=%s resolved=%s",
            candidate,
            root,
            resolved,
        )
        raise ValueError("path escapes root")

    return resolved


def is_allowed_ext(path: _PathInput, allowed: Iterable[str]) -> bool:
    """Report whether *path*'s extension is in *allowed* (case-insensitive).

    The comparison lowercases both the path's suffix and every entry in
    ``allowed``. Entries in ``allowed`` are expected to be dot-prefixed
    (e.g. ``.stl``); the caller is responsible for parsing environment
    input into that form (see Requirement 12.3).

    Args:
        path: Any path-like value. Only the final suffix
            (:py:attr:`pathlib.PurePath.suffix`) is inspected; directory
            components and stems are ignored.
        allowed: Iterable of dot-prefixed extensions to accept. MAY be a
            :class:`frozenset`, :class:`set`, :class:`list`, or any other
            iterable. Each entry is lowercased for comparison so mixed-case
            entries are tolerated.

    Returns:
        ``True`` when the path's lowercased suffix is present in the
        lowercased form of ``allowed``; ``False`` otherwise, including when
        the path has no suffix.

    Examples:
        >>> is_allowed_ext("foo.STL", {".stl", ".3mf"})
        True
        >>> is_allowed_ext("foo.txt", {".stl", ".3mf"})
        False
        >>> is_allowed_ext("nosuffix", {".stl"})
        False
        >>> is_allowed_ext("a.Step", [".STEP"])
        True
    """
    suffix = Path(os.fspath(path)).suffix.lower()
    if not suffix:
        return False
    return suffix in {entry.lower() for entry in allowed}
