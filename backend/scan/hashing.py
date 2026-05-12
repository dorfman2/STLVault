"""Streaming SHA-256 hasher for scan-time content deduplication.

This module exposes :func:`hash_stream`, a small helper used by the scan
worker to compute a content hash of a candidate file without ever holding
the whole file in memory. The scan pipeline uses the returned digest to
look up a matching ``models.hash`` row and skip re-importing duplicate
content (see design §"SHA-256 Content Dedup" and Requirement 4.2).

Why streaming matters:
    Candidate files may be up to ``SCAN_MAX_FILE_BYTES`` (default 500 MB)
    in size. Reading the whole file into a ``bytes`` object would balloon
    the worker's resident set by that full size per file. Streaming in
    fixed-size chunks keeps memory usage at ``O(chunk_bytes)`` regardless
    of file size, so a 500 MB STL hashes with the same footprint as a
    1 KB one.

The chunk size is controlled by the caller (typically
``SCAN_HASH_CHUNK_BYTES``, default 1 MB) rather than hard-coded here, so
operators can tune it per deployment without editing source.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def hash_stream(path: Path, chunk_bytes: int) -> str:
    """Compute the SHA-256 hex digest of the file at ``path`` by streaming.

    The file is opened in binary mode and read in fixed-size chunks of
    ``chunk_bytes`` bytes. Each chunk is fed into a :class:`hashlib.sha256`
    instance. Reading stops as soon as ``fh.read(chunk_bytes)`` returns
    an empty bytes object, at which point the hasher's lowercase
    hexadecimal digest is returned. Memory usage is ``O(chunk_bytes)``
    regardless of file size.

    The returned digest is byte-for-byte identical to
    ``hashlib.sha256(<whole-file-bytes>).hexdigest()`` for any positive
    ``chunk_bytes``; the chunk size only affects I/O granularity, never
    the result. This invariant is verified by the property test in
    ``backend/tests/test_scan_properties.py`` (Property 2 / Requirement
    14.2).

    Args:
        path: Filesystem path to an existing regular file to hash. The
            caller is expected to have already validated that ``path``
            lies inside ``UPLOAD_DIR`` via ``resolve_safe_path`` before
            handing it to this function.
        chunk_bytes: Positive number of bytes to read per iteration.
            Typical production value is ``SCAN_HASH_CHUNK_BYTES``
            (default ``1048576``, i.e. 1 MiB).

    Returns:
        The lowercase 64-character SHA-256 hexadecimal digest of the
        file's byte content.

    Raises:
        ValueError: ``chunk_bytes`` is less than or equal to zero.
        FileNotFoundError: ``path`` does not refer to an existing file.
        PermissionError: The current process cannot open ``path`` for
            reading.
        OSError: Any other operating-system error surfaced during
            ``open`` or ``read``.

    Example:
        >>> from pathlib import Path
        >>> p = Path("/tmp/sample.stl")
        >>> p.write_bytes(b"solid\\n")
        6
        >>> hash_stream(p, 4096)
        'f1d32e...a9b4'  # doctest: +SKIP
    """
    if chunk_bytes <= 0:
        logger.error(
            "hash_stream called with non-positive chunk_bytes=%d for path %s",
            chunk_bytes,
            path,
        )
        raise ValueError("chunk_bytes must be positive")

    hasher = hashlib.sha256()
    logger.debug(
        "Streaming SHA-256 of %s in %d-byte chunks", path, chunk_bytes
    )
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()
