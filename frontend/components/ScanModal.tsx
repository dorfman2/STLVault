import React, { useEffect, useState, useMemo, useRef } from "react";
import { X, FolderSearch, AlertTriangle } from "lucide-react";
import { Folder } from "../types";
import {
  ScanState,
  ScanEvent,
  ScanEventKind,
  ScanCounts,
  ScanStatus,
} from "../services/api";

interface ScanModalProps {
  isOpen: boolean;
  jobId: string | null;
  scanStatus: ScanStatus | null;
  folders: Folder[];
  onStart: (targetParentFolderId: string | null, subPath: string) => void;
  onCancel: () => void;
  onClose: () => void;
}

const MAX_RENDERED_EVENTS = 2000;

const TERMINAL_STATES = new Set<ScanState>([
  "COMPLETED",
  "CANCELLED",
  "FAILED",
]);

const STATE_BADGE_CLASSES: Record<ScanState, string> = {
  PENDING: "bg-slate-600 text-slate-100",
  RUNNING: "bg-blue-600 text-white",
  COMPLETED: "bg-green-600 text-white",
  CANCELLED: "bg-yellow-600 text-white",
  FAILED: "bg-red-600 text-white",
};

const EVENT_KIND_CLASSES: Record<ScanEventKind, string> = {
  IMPORTED: "text-green-400",
  SKIPPED_DUPLICATE: "text-slate-400",
  SKIPPED_INVALID: "text-amber-400",
  ERROR: "text-red-400",
  PATH: "text-slate-500",
};

const ZERO_COUNTS: ScanCounts = {
  seen: 0,
  considered: 0,
  imported: 0,
  skippedDuplicate: 0,
  skippedInvalid: 0,
  errors: 0,
};

const ScanModal: React.FC<ScanModalProps> = ({
  isOpen,
  jobId,
  scanStatus,
  folders,
  onStart,
  onCancel,
  onClose,
}) => {
  const [targetParentFolderId, setTargetParentFolderId] = useState<string>("");
  const [subPath, setSubPath] = useState<string>("");
  const titleId = "scan-modal-title";
  const logContainerRef = useRef<HTMLDivElement | null>(null);

  // ESC-to-close while open
  useEffect(() => {
    if (!isOpen) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [isOpen, onClose]);

  const state: ScanState = scanStatus?.state ?? "PENDING";
  const isTerminal = TERMINAL_STATES.has(state);
  const counts: ScanCounts = scanStatus?.counts ?? ZERO_COUNTS;

  // Cap rendered event list at MAX_RENDERED_EVENTS, keeping most recent.
  const renderedEvents: ScanEvent[] = useMemo(() => {
    const events = scanStatus?.events ?? [];
    if (events.length <= MAX_RENDERED_EVENTS) return events;
    return events.slice(-MAX_RENDERED_EVENTS);
  }, [scanStatus?.events]);

  // Auto-scroll the event log to the bottom on new events while running.
  useEffect(() => {
    if (!isOpen || jobId === null) return;
    const el = logContainerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [isOpen, jobId, renderedEvents.length]);

  if (!isOpen) return null;

  const handleStartClick = () => {
    onStart(targetParentFolderId || null, subPath);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="fixed inset-0 z-[100] flex flex-col bg-vault-900 text-slate-200"
    >
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-4 border-b border-vault-700 bg-vault-800">
        <h2
          id={titleId}
          className="text-xl font-bold text-white flex items-center gap-2"
        >
          <FolderSearch className="w-5 h-5 text-blue-400" />
          Scan Upload Folder
        </h2>
        <button
          onClick={onClose}
          className="flex items-center justify-center w-9 h-9 rounded-lg bg-vault-700 hover:bg-vault-600 text-slate-300 hover:text-white transition-colors"
          aria-label="Close scan modal"
          type="button"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        {jobId === null ? (
          <StartPanel
            folders={folders}
            targetParentFolderId={targetParentFolderId}
            subPath={subPath}
            onTargetParentFolderIdChange={setTargetParentFolderId}
            onSubPathChange={setSubPath}
            onStart={handleStartClick}
          />
        ) : (
          <ProgressPanel
            state={state}
            currentPath={scanStatus?.currentPath ?? null}
            counts={counts}
            events={renderedEvents}
            logContainerRef={logContainerRef}
            error={scanStatus?.error ?? null}
            isTerminal={isTerminal}
          />
        )}
      </div>

      {/* Footer */}
      {jobId !== null && (
        <div className="flex items-center justify-end gap-3 px-6 py-4 border-t border-vault-700 bg-vault-800">
          {state === "RUNNING" && (
            <button
              type="button"
              onClick={onCancel}
              className="px-4 py-2 rounded-lg bg-yellow-600 hover:bg-yellow-500 text-white font-medium transition-colors"
            >
              Cancel Scan
            </button>
          )}
          {isTerminal && (
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors"
            >
              Close
            </button>
          )}
        </div>
      )}
    </div>
  );
};

interface StartPanelProps {
  folders: Folder[];
  targetParentFolderId: string;
  subPath: string;
  onTargetParentFolderIdChange: (value: string) => void;
  onSubPathChange: (value: string) => void;
  onStart: () => void;
}

const StartPanel: React.FC<StartPanelProps> = ({
  folders,
  targetParentFolderId,
  subPath,
  onTargetParentFolderIdChange,
  onSubPathChange,
  onStart,
}) => {
  return (
    <div className="max-w-xl mx-auto space-y-6">
      <div className="bg-vault-800 border border-vault-700 rounded-lg p-4">
        <p className="text-sm text-slate-400">
          Walk the server's upload directory, deduplicate discovered files by
          content hash, and import new ones into the library. Files are moved
          into STLVault's managed layout.
        </p>
      </div>

      <div>
        <label
          htmlFor="scan-target-folder"
          className="block text-sm font-medium text-slate-300 mb-1"
        >
          Target parent folder
        </label>
        <select
          id="scan-target-folder"
          value={targetParentFolderId}
          onChange={(e) => onTargetParentFolderIdChange(e.target.value)}
          className="w-full bg-vault-900 border border-vault-700 rounded-md px-3 py-2 text-white focus:border-indigo-500 outline-none"
        >
          <option value="">Library root</option>
          {folders.map((folder) => (
            <option key={folder.id} value={folder.id}>
              {folder.name}
            </option>
          ))}
        </select>
        <p className="text-xs text-slate-500 mt-1">
          Discovered subdirectories will be mirrored under this folder.
        </p>
      </div>

      <div>
        <label
          htmlFor="scan-sub-path"
          className="block text-sm font-medium text-slate-300 mb-1"
        >
          Sub-path (optional)
        </label>
        <input
          id="scan-sub-path"
          type="text"
          value={subPath}
          onChange={(e) => onSubPathChange(e.target.value)}
          placeholder=""
          className="w-full bg-vault-900 border border-vault-700 rounded-md px-3 py-2 text-white focus:border-indigo-500 outline-none placeholder:text-slate-600"
        />
        <p className="text-xs text-slate-500 mt-1">
          Relative path below the upload root to restrict the scan. Leave empty
          to scan the entire upload volume.
        </p>
      </div>

      <div className="pt-2">
        <button
          type="button"
          onClick={onStart}
          className="w-full py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors"
        >
          Start Scan
        </button>
      </div>
    </div>
  );
};

interface ProgressPanelProps {
  state: ScanState;
  currentPath: string | null;
  counts: ScanCounts;
  events: ScanEvent[];
  logContainerRef: React.MutableRefObject<HTMLDivElement | null>;
  error: string | null;
  isTerminal: boolean;
}

const ProgressPanel: React.FC<ProgressPanelProps> = ({
  state,
  currentPath,
  counts,
  events,
  logContainerRef,
  error,
  isTerminal,
}) => {
  const currentPathDisplay = isTerminal
    ? ""
    : `Now scanning: ${currentPath || "(starting…)"}`;

  return (
    <div className="max-w-4xl mx-auto space-y-4">
      {/* State badge + current path */}
      <div className="flex flex-wrap items-center gap-3">
        <span
          className={`inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wide ${STATE_BADGE_CLASSES[state]}`}
        >
          {state}
        </span>
        {currentPathDisplay !== "" && (
          <span className="text-sm text-slate-400 truncate">
            {currentPathDisplay}
          </span>
        )}
      </div>

      {/* Terminal error banner */}
      {isTerminal && error && (
        <div className="flex items-start gap-3 bg-red-900/30 border border-red-500/50 rounded-lg p-4">
          <AlertTriangle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
          <div className="text-sm text-red-200 break-words">{error}</div>
        </div>
      )}

      {/* Counts grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        <CountCell label="Seen" value={counts.seen} />
        <CountCell
          label="Imported"
          value={counts.imported}
          tone="text-green-400"
        />
        <CountCell
          label="Duplicate"
          value={counts.skippedDuplicate}
          tone="text-slate-300"
        />
        <CountCell
          label="Invalid"
          value={counts.skippedInvalid}
          tone="text-amber-400"
        />
        <CountCell
          label="Errors"
          value={counts.errors}
          tone="text-red-400"
        />
      </div>

      {/* Event log */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h3 className="text-sm font-semibold text-slate-300">Event log</h3>
          <span className="text-xs text-slate-500">
            {events.length} event{events.length === 1 ? "" : "s"}
          </span>
        </div>
        <div
          ref={logContainerRef}
          className="bg-black border border-vault-700 rounded-lg h-72 overflow-y-auto font-mono text-xs"
        >
          {events.length === 0 ? (
            <div className="px-3 py-2 text-slate-600 italic">
              No events yet.
            </div>
          ) : (
            <ul className="divide-y divide-vault-800">
              {events.map((evt) => (
                <li
                  key={evt.seq}
                  className="px-3 py-1 flex gap-2 hover:bg-vault-900/50"
                >
                  <span className="text-slate-600 w-12 flex-shrink-0 text-right">
                    {evt.seq}
                  </span>
                  <span
                    className={`w-40 flex-shrink-0 font-semibold ${EVENT_KIND_CLASSES[evt.kind]}`}
                  >
                    {evt.kind}
                  </span>
                  <span className="text-slate-300 flex-1 break-all">
                    {evt.path}
                  </span>
                  {evt.detail && (
                    <span className="text-slate-500 flex-shrink-0 max-w-xs truncate">
                      {evt.detail}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
};

interface CountCellProps {
  label: string;
  value: number;
  tone?: string;
}

const CountCell: React.FC<CountCellProps> = ({
  label,
  value,
  tone = "text-white",
}) => (
  <div className="bg-vault-800 border border-vault-700 rounded-lg p-3">
    <div className="text-xs text-slate-500 uppercase tracking-wide">
      {label}
    </div>
    <div className={`text-xl font-bold mt-1 ${tone}`}>{value}</div>
  </div>
);

export default ScanModal;
