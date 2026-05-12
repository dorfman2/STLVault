import logging
import os
import threading
import uuid
import time
import shutil
import sqlite3
import base64
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.cors import CORSMiddleware
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel


from importers import printables
from scan.path_safety import ALLOWED_EXT_DEFAULT, resolve_safe_path
from scan.registry import ScanAlreadyActiveError, ScanJobRegistry, ScanState
from scan.worker import scan_worker

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "data.db")
UPLOAD_DIR = Path(os.getenv("FILE_STORAGE", "./app/uploads"))
WEBUI_URL = os.getenv("WEBUI_URL", "http://localhost:8989")
# Storage cap displayed on the UI. If STORAGE_TOTAL is unset or 0, the
# endpoint reports the underlying filesystem's total size for UPLOAD_DIR.
STORAGE_TOTAL: int = int(os.getenv("STORAGE_TOTAL", "0"))


def _parse_allowed_exts(raw: Optional[str]) -> frozenset[str]:
    """Parse the ``SCAN_ALLOWED_EXTS`` env var into a normalized allowlist.

    The raw value is split on commas; each entry is stripped of surrounding
    whitespace, lowercased, and ignored when empty. Entries that lack the
    leading dot are defensively dot-prefixed so callers who set
    ``SCAN_ALLOWED_EXTS=stl,3mf`` get the same behavior as
    ``SCAN_ALLOWED_EXTS=.stl,.3mf``. When the input is falsy or yields no
    entries after normalization, the function returns
    :data:`ALLOWED_EXT_DEFAULT` so the scanner always has a sensible
    allowlist (Requirement 12.2).

    Args:
        raw: Raw environment value, typically from
            ``os.getenv("SCAN_ALLOWED_EXTS")``. May be ``None`` when the
            variable is unset.

    Returns:
        A :class:`frozenset` of lowercased, dot-prefixed extension strings.
        Never empty.
    """
    if not raw:
        return ALLOWED_EXT_DEFAULT
    parsed = {entry.strip().lower() for entry in raw.split(",") if entry.strip()}
    normalized: frozenset[str] = frozenset(
        (e if e.startswith(".") else f".{e}") for e in parsed
    )
    return normalized or ALLOWED_EXT_DEFAULT


def _parse_positive_int_env(name: str, default: int) -> int:
    """Parse a positive-integer environment variable with safe fallback.

    Reads ``os.getenv(name)``. The function returns ``default`` when the
    value is unset, blank, non-numeric, or less than 1, logging a warning
    in the non-numeric and non-positive cases so misconfiguration is
    discoverable in operations (Requirement 12.5).

    Args:
        name: Environment variable name to read.
        default: Fallback value used when the env var is unset, empty,
            non-numeric, or ``< 1``. MUST itself be ``>= 1``.

    Returns:
        The parsed integer when valid, else ``default``.
    """
    raw = os.getenv(name, "")
    if not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%s; using default %d", name, raw, default)
        return default
    if val < 1:
        logger.warning("Non-positive %s=%d; using default %d", name, val, default)
        return default
    return val


SCAN_ALLOWED_EXTS: frozenset[str] = _parse_allowed_exts(os.getenv("SCAN_ALLOWED_EXTS"))
SCAN_MAX_FILE_BYTES: int = _parse_positive_int_env("SCAN_MAX_FILE_BYTES", 524288000)
SCAN_HASH_CHUNK_BYTES: int = _parse_positive_int_env("SCAN_HASH_CHUNK_BYTES", 1048576)
SCAN_JOB_TTL_SECONDS: int = _parse_positive_int_env("SCAN_JOB_TTL_SECONDS", 3600)
SCAN_MAX_EVENTS: int = _parse_positive_int_env("SCAN_MAX_EVENTS", 10000)

_scan_registry: ScanJobRegistry = ScanJobRegistry(
    max_events=SCAN_MAX_EVENTS,
    ttl_seconds=SCAN_JOB_TTL_SECONDS,
)


class FolderData(BaseModel):
    name: str
    parentId: Union[str, None] = None


class ScanStartRequest(BaseModel):
    """Request body for ``POST /api/scan/start``.

    Attributes:
        targetParentFolderId: Existing folder id under which the on-disk
            subtree will be mirrored, or ``None`` to mirror into the
            library root. Validated against the ``folders`` table by the
            endpoint handler (Requirement 1.3, 1.4).
        subPath: Path relative to ``UPLOAD_DIR`` restricting the scan to a
            subtree. Empty string means "scan the whole root". Validated
            against path traversal by the endpoint handler (Requirement
            1.5, 1.6).
    """

    targetParentFolderId: Optional[str] = None
    subPath: str = ""


class ScanStartResponse(BaseModel):
    """Response body for ``POST /api/scan/start``.

    Attributes:
        jobId: Newly-created :class:`~scan.registry.ScanJob` id
            (``uuid.uuid4().hex``) that the frontend uses to poll status
            and to issue cancel requests.
        state: Lifecycle state of the job at the moment the response was
            constructed. Always :attr:`~scan.registry.ScanState.PENDING`
            for a successful start, but typed as ``ScanState`` to allow
            the same model to serialize any state the registry might
            report in future extensions.
    """

    jobId: str
    state: ScanState


app = FastAPI(title="STLVault API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development, or use [WEBUI_URL] for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_hash_column(conn: sqlite3.Connection) -> None:
    """Idempotently add ``models.hash`` and its lookup index.

    Existing STLVault deployments pre-date the scan/import feature and do
    not carry the ``hash`` column used for SHA-256 content dedup. This
    helper inspects the current ``models`` schema via ``PRAGMA
    table_info(models)`` and only runs ``ALTER TABLE`` when the column is
    missing, so repeat calls on an already-migrated database are no-ops.
    The ``idx_models_hash`` index is (re)created with ``IF NOT EXISTS`` so
    that a partially-migrated database (column present, index missing) is
    repaired as well.

    Args:
        conn: Open SQLite connection for the STLVault database. The
            connection is left open; only the changes made by this helper
            are committed.

    Returns:
        None.
    """
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(models)")
    existing_columns = {row[1] for row in cur.fetchall()}
    if "hash" not in existing_columns:
        cur.execute("ALTER TABLE models ADD COLUMN hash TEXT")
        logger.info("Added %s column to %s table", "hash", "models")
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_models_hash ON models(hash)"
    )
    conn.commit()


def init_db():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS folders (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            parentId TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            folderId TEXT NOT NULL,
            url TEXT NOT NULL,
            size INTEGER,
            dateAdded INTEGER,
            tags TEXT,
            description TEXT,
            thumbnail TEXT
        )
        """
    )
    conn.commit()

    # seed folders if empty
    cur.execute("SELECT COUNT(*) as c FROM folders")
    if cur.fetchone()[0] == 0:
        seed = [
            ("1", "Characters", None),
            ("2", "Vehicles", None),
            ("3", "Terrain", None),
            ("4", "Tanks", "2"),
        ]
        cur.executemany("INSERT INTO folders(id,name,parentId) VALUES (?,?,?)", seed)
        conn.commit()

    _ensure_hash_column(conn)

    conn.close()


init_db()


def now_ms() -> int:
    return int(time.time() * 1000)


def row_to_folder(row: sqlite3.Row) -> Dict[str, Any]:
    return {"id": row["id"], "name": row["name"], "parentId": row["parentId"]}


def row_to_model(row: sqlite3.Row) -> Dict[str, Any]:
    tags = []
    if row["tags"]:
        try:
            tags = json.loads(row["tags"])
        except Exception:
            tags = []
    return {
        "id": row["id"],
        "name": row["name"],
        "folderId": row["folderId"],
        "url": row["url"],
        "size": row["size"],
        "dateAdded": row["dateAdded"],
        "tags": tags,
        "description": row["description"] or "",
        "thumbnail": row["thumbnail"],
    }


def save_upload_file(upload_file: UploadFile, dest_path: str) -> int:
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    size = os.path.getsize(dest_path)
    return size


# --- Folder endpoints ---
@app.get("/api/folders")
def get_folders():
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute("SELECT id,name,parentId FROM folders")
    rows = cur.fetchall()
    conn.close()
    return [row_to_folder(r) for r in rows]


@app.post("/api/folders")
def create_folder(item: FolderData):
    fid = str(uuid.uuid4())
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO folders(id,name,parentId) VALUES (?,?,?)",
        (fid, item.name, item.parentId),
    )
    conn.commit()
    conn.close()
    return {"id": fid, "name": item.name, "parentId": item.parentId}


@app.patch("/api/folders/{folder_id}")
def update_folder(folder_id: str, item: FolderData):
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute("UPDATE folders SET name=? WHERE id=?", (item.name, folder_id))
    if cur.rowcount == 0:
        conn.close()
        raise HTTPException(status_code=404, detail="Folder not found")
    conn.commit()
    cur.execute("SELECT id,name,parentId FROM folders WHERE id=?", (folder_id,))
    row = cur.fetchone()
    conn.close()
    return row_to_folder(row)


@app.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str):
    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM models WHERE folderId=? LIMIT 1", (folder_id,))
    if cur.fetchone():
        conn.close()
        raise HTTPException(status_code=400, detail="Folder must be empty to delete")
    cur.execute("SELECT 1 FROM folders WHERE parentId=? LIMIT 1", (folder_id,))
    if cur.fetchone():
        conn.close()
        raise HTTPException(status_code=400, detail="Folder must be empty to delete")
    cur.execute("DELETE FROM folders WHERE id=?", (folder_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


# --- Model endpoints ---
@app.get("/api/models")
def get_models(folderId: Optional[str] = None):
    conn = get_db_conn()
    cur = conn.cursor()
    if folderId and folderId != "all":
        cur.execute("SELECT * FROM models WHERE folderId=?", (folderId,))
    else:
        cur.execute("SELECT * FROM models")
    rows = cur.fetchall()
    conn.close()
    return [row_to_model(r) for r in rows]

def get_model_info(modelId):
    conn = get_db_conn()
    cur = conn.cursor()
    m = None
    if modelId is not None:
        m = cur.execute("SELECT * FROM models WHERE id=?", (modelId,)).fetchone()
    else:
        return None
    conn.close()
    return row_to_model(m)

@app.post("/api/models/upload")
def upload_model(
    file: UploadFile = File(...),
    folderId: str = Form("1"),
    thumbnail: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
):
    mid = str(uuid.uuid4())
    
    # Ensure that file.filename is a string before passing it to os.path.splitext, providing a default value if it is None
    filename_str = file.filename or ".stl"
    ext = os.path.splitext(filename_str)[1] or ".stl"
    
    filename = f"{mid}{ext}"
    path = os.path.join(UPLOAD_DIR, filename)
    size = save_upload_file(file, path)

    tag_list: List[str] = []
    if tags:
        try:
            tag_list = json.loads(tags)
        except Exception:
            tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()]

    model = {
        "id": mid,
        "name": file.filename,
        "folderId": folderId if folderId != "all" else "1",
        "url": f"/api/models/{mid}/download",
        "size": size,
        "dateAdded": now_ms(),
        "tags": tag_list,
        "description": "",
        "thumbnail": thumbnail,
    }

    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO models(id,name,folderId,url,size,dateAdded,tags,description,thumbnail) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            model["id"],
            model["name"],
            model["folderId"],
            model["url"],
            model["size"],
            model["dateAdded"],
            json.dumps(model["tags"]),
            model["description"],
            model["thumbnail"],
        ),
    )
    conn.commit()
    conn.close()
    return model


@app.patch("/api/models/{model_id}")
def update_model(model_id: str, updates: dict):
    conn = get_db_conn()
    cur = conn.cursor()
    m = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    if not m:
        conn.close()
        raise HTTPException(status_code=404, detail="Model not found")

    # Build update statement
    allowed = ["name", "folderId", "tags", "description", "thumbnail"]
    fields = []
    values = []
    for k in allowed:
        if k in updates:
            if k == "tags":
                values.append(json.dumps(updates[k] or []))
            else:
                values.append(updates[k])
            fields.append(f"{k}=?")

    if fields:
        sql = f"UPDATE models SET {', '.join(fields)} WHERE id=?"
        cur.execute(sql, (*values, model_id))
        conn.commit()

    row = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    conn.close()
    return row_to_model(row)


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    conn = get_db_conn()
    cur = conn.cursor()
    m = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    if not m:
        conn.close()
        raise HTTPException(status_code=404, detail="Model not found")
    # Delete file if exists
    for fname in os.listdir(UPLOAD_DIR):
        if fname.startswith(model_id):
            try:
                os.remove(os.path.join(UPLOAD_DIR, fname))
            except Exception:
                pass
    cur.execute("DELETE FROM models WHERE id=?", (model_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/models/{model_id}/download")
def download_model(model_id: str):
    # Find file matching id
    m_info = get_model_info(model_id)
    for fname in os.listdir(UPLOAD_DIR):
        if fname.startswith(model_id):
            return FileResponse(
                os.path.join(UPLOAD_DIR, fname),
                media_type="application/octet-stream",
                filename=m_info["name"],
            )
    raise HTTPException(status_code=404, detail="File not found")


@app.post("/api/models/bulk-delete")
def bulk_delete(payload: dict):
    ids = payload.get("ids", [])
    conn = get_db_conn()
    cur = conn.cursor()
    for mid in ids:
        # delete files
        for fname in os.listdir(UPLOAD_DIR):
            if fname.startswith(mid):
                try:
                    os.remove(os.path.join(UPLOAD_DIR, fname))
                except Exception:
                    pass
        cur.execute("DELETE FROM models WHERE id=?", (mid,))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.post("/api/models/bulk-move")
def bulk_move(payload: dict):
    ids = payload.get("ids", [])
    folderId = payload.get("folderId")
    conn = get_db_conn()
    cur = conn.cursor()
    for mid in ids:
        cur.execute("UPDATE models SET folderId=? WHERE id=?", (folderId, mid))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.post("/api/models/bulk-tag")
def bulk_tag(payload: dict):
    ids = payload.get("ids", [])
    tags = payload.get("tags", [])
    conn = get_db_conn()
    cur = conn.cursor()
    for mid in ids:
        row = cur.execute("SELECT tags FROM models WHERE id=?", (mid,)).fetchone()
        if not row:
            continue
        existing = []
        if row["tags"]:
            try:
                existing = json.loads(row["tags"])
            except Exception:
                existing = []
        merged = list(dict.fromkeys(existing + tags))
        cur.execute("UPDATE models SET tags=? WHERE id=?", (json.dumps(merged), mid))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.put("/api/models/{model_id}/file")
def replace_model_file(
    model_id: str, file: UploadFile = File(...), thumbnail: Optional[str] = Form(None)
):
    conn = get_db_conn()
    cur = conn.cursor()
    m = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    if not m:
        conn.close()
        raise HTTPException(status_code=404, detail="Model not found")
    # remove existing files that start with model_id
    for fname in os.listdir(UPLOAD_DIR):
        if fname.startswith(model_id):
            try:
                os.remove(os.path.join(UPLOAD_DIR, fname))
            except Exception:
                pass

    filename_str = file.filename or ".stl"
    ext = os.path.splitext(filename_str)[-1] or ".stl"
    filename = f"{model_id}{ext}"
    path = os.path.join(UPLOAD_DIR, filename)
    size = save_upload_file(file, path)

    cur.execute(
        "UPDATE models SET url=?, size=?, thumbnail=? WHERE id=?",
        (f"/api/models/{model_id}/download", size, thumbnail, model_id),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    conn.close()
    return row_to_model(row)


@app.put("/api/models/{model_id}/thumbnail")
def replace_model_thumbnail(
    model_id: str, file: UploadFile = File(...)
):
    filename_str = file.filename
    ext = os.path.splitext(filename_str)[-1]
    if not ext:
        raise HTTPException(status_code=429, detail="File not Valid, Extension not found")
    
    filebytes = file.file.read()
    encoded_string = base64.b64encode(filebytes)
    baseext = ext[1:]
    thumbnail =  "data:image/" + baseext + ";base64," + encoded_string.decode()
    
    conn = get_db_conn()
    cur = conn.cursor()
    
    m = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    if not m:
        conn.close()
        raise HTTPException(status_code=404, detail="Model not found")

    cur.execute(
        "UPDATE models SET thumbnail=? WHERE id=?",
        (thumbnail, model_id),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    conn.close()
    return row_to_model(row)


@app.get("/api/storage-stats")
def storage_stats() -> Dict[str, int]:
    """Return bytes used by uploaded files and the total storage capacity.

    The ``used`` value is the sum of file sizes in ``UPLOAD_DIR``. The
    ``total`` value comes from the ``STORAGE_TOTAL`` env var (in bytes) when
    set and positive; otherwise it falls back to the total size of the
    filesystem hosting ``UPLOAD_DIR``.

    Returns:
        Dict[str, int]: Mapping with ``used`` and ``total`` byte counts.
    """
    used: int = 0
    for fname in os.listdir(UPLOAD_DIR):
        used += os.path.getsize(os.path.join(UPLOAD_DIR, fname))
    if STORAGE_TOTAL > 0:
        total: int = STORAGE_TOTAL
    else:
        total = shutil.disk_usage(UPLOAD_DIR).total
    return {"used": used, "total": total}


## PRINTABLES IMPORTS
@app.post("/api/printables/importid")
def import_model_by_id(payload: dict):
    importer = printables.PrintablesImporter()
    modelId = payload.get("id")
    modelName = payload.get("name")
    parentId = payload.get("parentId")
    previewPath = payload.get("previewPath")
    folderId = payload.get("folderId", "1")
    typeName = payload.get("typeName")
    mid = str(uuid.uuid4())
    
    # we only save stl for now
    ext = typeName if typeName is not None else ".stl"
    
    filename = f"{mid}.{ext}"
    path = os.path.join(UPLOAD_DIR, filename)

    # Check if url is not None before calling importer
    try:
        if modelId is not None:
            file, thumbnail = importer.importfromId(modelId, parentId, previewPath)
            if file is not None:
                with open(path, "wb") as fh:
                    fh.write(file.content)
                size = os.path.getsize(path)
            else:
                raise ValueError("File Is Empty")
        else:
            raise ValueError("URL is None")
    except Exception as e:
        raise e

    model = {
        "id": mid,
        "name": modelName,
        "folderId": folderId if folderId != "all" else "1",
        "url": f"/api/models/{mid}/download",
        "size": size,
        "dateAdded": now_ms(),
        "tags": ["imported"],
        "description": "Imported from Printables",
        "thumbnail": thumbnail
    }

    conn = get_db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO models(id,name,folderId,url,size,dateAdded,tags,description,thumbnail) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            model["id"],
            model["name"],
            model["folderId"],
            model["url"],
            model["size"],
            model["dateAdded"],
            json.dumps(model["tags"]),
            model["description"],
            model["thumbnail"],
        ),
    )
    conn.commit()
    conn.close()
    return model


@app.post("/api/printables/options")
def import_model_options(payload: dict):
    importer = printables.PrintablesImporter()
    url = payload.get("url")

    # Check if url is not None before calling importer
    try:
        if url is not None:
            modelData = importer.getModelOptions(url)
            if modelData is not None:
                return modelData
            raise ValueError("Collection Is Empty")
        raise ValueError("URL is None")
    except Exception as e:
        raise e


# --- Scan endpoints ---
@app.post("/api/scan/start", status_code=202, response_model=ScanStartResponse)
def start_scan(body: ScanStartRequest):
    """Start a new scan job against ``UPLOAD_DIR``.

    The endpoint validates the request body, admits the job into the
    module-level :data:`_scan_registry`, and spawns a daemon worker
    thread that runs :func:`scan.worker.scan_worker` to completion.

    Validation order mirrors the design:

    1. ``targetParentFolderId``: when non-``None``, MUST identify an
       existing row in the ``folders`` table; otherwise the endpoint
       returns ``HTTP 400`` (Requirements 1.3, 1.4).
    2. ``subPath``: validated via :func:`resolve_safe_path` against the
       resolved ``UPLOAD_DIR``; absolute paths, ``..`` traversal, and
       symlinks escaping the root all return ``HTTP 400``
       (Requirements 1.5, 1.6).
    3. :meth:`ScanJobRegistry.create` enforces the single-active-job
       invariant. :class:`ScanAlreadyActiveError` is translated into
       ``HTTP 409`` with a JSON body carrying the existing active
       job's id so the client can attach to the running scan
       (Requirements 2.2, 9.1).
    4. The worker thread is spawned as ``daemon=True`` so a server
       shutdown does not hang on in-flight scans. If ``thread.start()``
       itself raises, the freshly-created job is transitioned directly
       to :attr:`ScanState.FAILED` with an explanatory ``error`` so the
       client's next status poll sees the terminal state (Requirement
       10.3).

    Args:
        body: Parsed :class:`ScanStartRequest` from the JSON request
            body. Both fields are optional at the schema level; they
            are revalidated here against the live ``folders`` table
            and the upload root.

    Returns:
        :class:`ScanStartResponse` on success (HTTP 202) carrying the
        newly-created job's id and state (``PENDING`` in the happy
        path, ``FAILED`` when ``thread.start`` raised).

        A :class:`fastapi.responses.JSONResponse` with status 409 and
        body ``{"detail": "A scan is already running", "jobId": ...}``
        when another job is currently active.

    Raises:
        HTTPException: ``400`` when ``targetParentFolderId`` does not
            exist in ``folders`` or ``subPath`` fails path-safety
            validation.
    """
    # Requirement 1.3, 1.4: validate targetParentFolderId exists (when non-null).
    if body.targetParentFolderId is not None:
        conn = get_db_conn()
        try:
            row = conn.execute(
                "SELECT id FROM folders WHERE id = ? LIMIT 1",
                (body.targetParentFolderId,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            logger.info(
                "scan: start rejected; targetParentFolderId=%s not found",
                body.targetParentFolderId,
            )
            raise HTTPException(
                status_code=400,
                detail="targetParentFolderId not found in folders",
            )

    # Requirement 1.5, 1.6: validate subPath against upload root via resolve_safe_path.
    upload_dir_resolved: Path = UPLOAD_DIR.resolve()
    try:
        resolve_safe_path(body.subPath or "", upload_dir_resolved)
    except ValueError:
        logger.info(
            "scan: start rejected; subPath=%s escapes upload root",
            body.subPath,
        )
        raise HTTPException(
            status_code=400,
            detail="subPath escapes upload root",
        )

    # Requirement 1.2, 2.2: create the job; translate the single-active
    # invariant violation into HTTP 409 with the existing active id.
    try:
        job = _scan_registry.create(body.targetParentFolderId, body.subPath or "")
    except ScanAlreadyActiveError as exc:
        existing_id: str = exc.args[0] if exc.args else ""
        logger.info(
            "scan: start rejected; active job %s already in flight", existing_id
        )
        return JSONResponse(
            status_code=409,
            content={
                "detail": "A scan is already running",
                "jobId": existing_id,
            },
        )

    # Requirement 10.3: spawn worker; failure to start transitions the
    # newly-created job to FAILED so status polls surface the terminal state.
    thread: threading.Thread = threading.Thread(
        target=scan_worker,
        kwargs={
            "registry": _scan_registry,
            "job_id": job.id,
            "db_path": DB_PATH,
            "upload_dir": upload_dir_resolved,
            "allowed_exts": SCAN_ALLOWED_EXTS,
            "max_file_bytes": SCAN_MAX_FILE_BYTES,
            "hash_chunk_bytes": SCAN_HASH_CHUNK_BYTES,
        },
        daemon=True,
        name="scan-worker-%s" % job.id[:8],
    )
    try:
        thread.start()
    except Exception as exc:  # noqa: BLE001 (top-level boundary, logged)
        logger.exception(
            "scan: failed to start worker thread for job %s", job.id
        )
        _scan_registry.mark_terminal(
            job.id,
            ScanState.FAILED,
            error=("Failed to start worker thread: %s" % exc)[:500],
        )
        current = _scan_registry.get(job.id)
        current_state: ScanState = (
            current.state if current is not None else ScanState.FAILED
        )
        return ScanStartResponse(jobId=job.id, state=current_state)

    logger.info("scan: started worker thread for job %s", job.id)
    return ScanStartResponse(jobId=job.id, state=job.state)


@app.get("/api/scan/{job_id}/status")
def get_scan_status(
    job_id: str, sinceSeq: int = 0, limit: int = 500
) -> Dict[str, Any]:
    """Return a paginated status snapshot of a scan job.

    Implements Requirement 8's read side. The endpoint opportunistically
    prunes TTL-expired terminal jobs before resolving the request so a
    status poll against an aged job deterministically returns
    ``HTTP 404`` (Requirement 11.3) rather than stale data.

    The response body is camelCase-only: the internal
    :class:`~scan.registry.ScanStatusSnapshot` fields are translated
    into ``jobId``, ``currentPath``, ``nextSeq``, ``skippedDuplicate``,
    ``skippedInvalid``, and ``tsMs`` as required by the frontend
    contract in design.md §"GET /api/scan/{jobId}/status".

    Args:
        job_id: UUID hex id returned by ``POST /api/scan/start``.
        sinceSeq: Cursor from the previous poll; only events with
            ``seq > sinceSeq`` are returned (Requirement 8.3).
            Defaults to ``0`` so the first poll returns the full
            retained log.
        limit: Maximum number of events in the response (Requirement
            8.4). Defaults to ``500``; the client keeps polling until
            ``events.length < limit``.

    Returns:
        A mapping with keys ``jobId``, ``state``, ``currentPath``,
        ``counts``, ``events``, ``nextSeq``, and ``error``. Event
        entries carry ``seq``, ``tsMs``, ``kind``, ``path``, and
        ``detail``.

    Raises:
        HTTPException: ``404`` when the job is not tracked, either
            because the id was never registered or because its TTL
            window has elapsed (Requirements 8.6, 11.3).
    """
    # Requirement 11.1-11.3: prune TTL-expired jobs opportunistically so
    # a poll against an aged job returns 404 rather than stale state.
    _scan_registry.prune_expired(int(time.time() * 1000))

    snap = _scan_registry.snapshot(job_id, since_seq=sinceSeq, limit=limit)
    if snap is None:
        raise HTTPException(status_code=404, detail="scan job not found")

    state_value: str = (
        snap.state.value if hasattr(snap.state, "value") else str(snap.state)
    )
    return {
        "jobId": snap.job_id,
        "state": state_value,
        "currentPath": snap.current_path,
        "counts": {
            "seen": snap.counts.seen,
            "considered": snap.counts.considered,
            "imported": snap.counts.imported,
            "skippedDuplicate": snap.counts.skipped_duplicate,
            "skippedInvalid": snap.counts.skipped_invalid,
            "errors": snap.counts.errors,
        },
        "events": [
            {
                "seq": ev.seq,
                "tsMs": ev.ts_ms,
                "kind": ev.kind.value if hasattr(ev.kind, "value") else str(ev.kind),
                "path": ev.path,
                "detail": ev.detail,
            }
            for ev in snap.events
        ],
        "nextSeq": snap.next_seq,
        "error": snap.error,
    }


@app.post("/api/scan/{job_id}/cancel")
def cancel_scan(job_id: str) -> Dict[str, Any]:
    """Set the cancel flag on a scan job; idempotent per Requirement 9.2.

    The flag flip is performed by :meth:`ScanJobRegistry.cancel`. The
    worker observes the flag at loop boundaries (directory and
    per-file) and transitions the job to
    :attr:`~scan.registry.ScanState.CANCELLED` at the next boundary,
    so the ``state`` returned here may still be ``PENDING`` or
    ``RUNNING`` until the worker reads the flag.

    Args:
        job_id: UUID hex id returned by ``POST /api/scan/start``.

    Returns:
        ``{"ok": True, "state": "<current state>"}`` for known jobs,
        where ``state`` is the live lifecycle state at the moment the
        cancel request was processed.

    Raises:
        HTTPException: ``404`` when the job id is not tracked by the
            registry (Requirement 9.3).
    """
    if not _scan_registry.cancel(job_id):
        raise HTTPException(status_code=404, detail="scan job not found")
    job = _scan_registry.get(job_id)
    current_state: str = (
        job.state.value if job is not None else ScanState.FAILED.value
    )
    return {"ok": True, "state": current_state}


if __name__ == "__main__":
    import uvicorn
    
    # Ensure upload directory exists
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    port = int(os.getenv("PORT", "5173"))
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )
