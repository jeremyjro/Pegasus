"use client";

/**
 * Transcripts page — add-only file management, backed by the Amphoreus mirror.
 *
 * What it does:
 *   - Lists every transcript the mirror knows about for this client: both
 *     Jacquard-synced rows (``source='jacquard'``, badged gray) and
 *     Amphoreus-uploaded rows (``source='amphoreus'``, badged green).
 *   - Lets any authorized user UPLOAD a file (drag/drop or picker). Body
 *     lands in Supabase Storage, row lands in ``meetings`` with
 *     ``_source='amphoreus'``.
 *   - Lets any authorized user PASTE text; saved the same way as an upload,
 *     under a synthesised ``paste-{ts}.md`` filename.
 *
 * Admin-only deletion is available via a trash-can icon on each row,
 * but ONLY for Amphoreus-uploaded rows. Jacquard-sourced rows refuse
 * delete (they'd just resync) — fix those upstream in Jacquard.
 *
 * Stelle/Cyrene do NOT yet read from the mirror — that's the read-cutover
 * and a separate piece of work. Until then, Amphoreus-uploaded rows are
 * visible to humans but not to the agents.
 */

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { transcriptsApi, type MirrorTranscript, type UploadKind } from "@/lib/api";
import { useMe } from "@/lib/auth-context";

function formatTime(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString();
}

function formatDuration(seconds: number | null): string {
  if (seconds == null || seconds <= 0) return "";
  const mins = Math.round(seconds / 60);
  if (mins < 60) return `${mins}m`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m ? `${h}h ${m}m` : `${h}h`;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function SourceBadge({ source }: { source: MirrorTranscript["source"] }) {
  if (source === "amphoreus") {
    return (
      <span className="inline-flex items-center rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-emerald-700">
        amphoreus
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full bg-stone-200 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-stone-600">
      jacquard
    </span>
  );
}

/** Badge for meeting_subtype. Interviews are the high-signal type we
 *  most want operators to scan-identify at a glance; syncs are the
 *  background noise. Coloured accordingly. */
function SubtypeBadge({ subtype }: { subtype: MirrorTranscript["meeting_subtype"] }) {
  if (!subtype) return <span className="text-stone-300">—</span>;
  const style =
    subtype === "content_interview"
      ? "bg-fuchsia-100 text-fuchsia-700"
      : subtype === "sync"
        ? "bg-stone-100 text-stone-500"
        : "bg-stone-100 text-stone-600";
  const label =
    subtype === "content_interview" ? "interview" : subtype;
  return (
    <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide ${style}`}>
      {label}
    </span>
  );
}

/** Routing-kind picker used in both the upload and paste flows.
 *  transcript/call → meetings (<slug>/transcripts/).
 *  article/briefing/notes → context_files (<slug>/context/).
 *
 *  Kept inline rather than a separate component file since it's 20
 *  lines and only used on this page.
 */
function KindPicker({
  value,
  onChange,
  className = "",
}: {
  value: UploadKind;
  onChange: (v: UploadKind) => void;
  className?: string;
}) {
  const options: { value: UploadKind; label: string; hint: string }[] = [
    { value: "transcript", label: "Call transcript", hint: "dialogue with speakers — Stelle reads it as a conversation" },
    { value: "article",    label: "Article",         hint: "web article / blog post — stored as reference context" },
    { value: "briefing",   label: "Briefing",        hint: "internal briefing doc / case study / deck notes" },
    { value: "notes",      label: "Notes",           hint: "free-form notes — miscellaneous reference material" },
  ];
  return (
    <div className={`flex flex-wrap gap-1.5 ${className}`}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          title={o.hint}
          className={`rounded-full border px-3 py-1 text-xs transition-colors ${
            value === o.value
              ? "border-stone-900 bg-stone-900 text-white"
              : "border-stone-300 bg-white text-stone-600 hover:border-stone-500"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}


export default function TranscriptsPage() {
  const params = useParams();
  const company = params.company as string;
  const { me } = useMe();
  const isAdmin = me?.is_admin ?? false;

  const [rows, setRows] = useState<MirrorTranscript[]>([]);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [showPasteModal, setShowPasteModal] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [pasteLabel, setPasteLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const [flash, setFlash] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  // Multi-file pending queue. The <input type="file" multiple> gives us
  // a FileList; we stash the Files here so the operator can review what
  // they picked before committing, drop individual files from the batch,
  // and see per-file progress once the upload kicks off.
  const [pendingFiles, setPendingFiles] = useState<File[]>([]);
  // Per-file UI state, keyed by a stable local id (we can't key by name
  // because the operator might legitimately pick two files with the same
  // name from different directories via consecutive picks).
  type FileState = "pending" | "uploading" | "done" | "error";
  const [fileState, setFileState] = useState<Record<string, FileState>>({});
  const [fileError, setFileError] = useState<Record<string, string>>({});
  const [uploadLabel, setUploadLabel] = useState("");
  // Upload kind routes the content to the right Stelle mount.
  // transcript/call → meetings (<slug>/transcripts/) — expects dialogue shape.
  // article/briefing/notes → context_files (<slug>/context/) — free-form reference.
  // Default is transcript because this is the Transcripts tab; operators can
  // flip the radio when they're actually pasting/uploading a reference doc.
  const [uploadKind, setUploadKind] = useState<UploadKind>("transcript");
  const [pasteKind, setPasteKind] = useState<UploadKind>("transcript");

  const reload = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = await transcriptsApi.list(company);
      setRows(res.transcripts);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [company]);

  useEffect(() => {
    void reload();
  }, [reload]);

  function flashSuccess(msg: string) {
    setFlash(msg);
    setErrorMsg(null);
    setTimeout(() => setFlash(null), 4000);
  }

  function flashError(msg: string) {
    setErrorMsg(msg);
    setFlash(null);
    setTimeout(() => setErrorMsg(null), 6000);
  }

  // Stable per-file id so React keys don't collide when two picked files
  // share a name. File objects are reference-identity, so a Map keyed by
  // File would work, but a sibling id map keeps rendering simple.
  const fileIdRef = useRef<WeakMap<File, string>>(new WeakMap());
  function idFor(f: File): string {
    let id = fileIdRef.current.get(f);
    if (!id) {
      id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      fileIdRef.current.set(f, id);
    }
    return id;
  }

  function handleFilesPicked(files: File[]) {
    // Append rather than replace — the browser's file picker only
    // surfaces the most-recent pick session, so appending lets the
    // operator stage files from multiple directories before uploading.
    // De-dupe on (name, size, lastModified) so back-to-back picks of
    // the same file don't queue twice.
    const existing = new Set(pendingFiles.map((f) => `${f.name}|${f.size}|${f.lastModified}`));
    const fresh = files.filter((f) => !existing.has(`${f.name}|${f.size}|${f.lastModified}`));
    if (fresh.length === 0) return;
    setPendingFiles((prev) => [...prev, ...fresh]);
    setFileState((prev) => {
      const next = { ...prev };
      for (const f of fresh) next[idFor(f)] = "pending";
      return next;
    });
    // Default description = the first file's name, for the common
    // single-file flow. For multi-file batches the operator overrides.
    if (!uploadLabel.trim() && fresh.length > 0) {
      setUploadLabel(fresh.length === 1 ? fresh[0].name : `Batch upload ${new Date().toISOString().slice(0, 10)}`);
    }
  }

  function removePendingFile(f: File) {
    const id = idFor(f);
    setPendingFiles((prev) => prev.filter((x) => x !== f));
    setFileState((prev) => {
      const n = { ...prev };
      delete n[id];
      return n;
    });
    setFileError((prev) => {
      const n = { ...prev };
      delete n[id];
      return n;
    });
  }

  function resetUploadForm() {
    setPendingFiles([]);
    setFileState({});
    setFileError({});
    setUploadLabel("");
    setUploadKind("transcript");
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  async function doUpload() {
    if (pendingFiles.length === 0 || !uploadLabel.trim()) return;
    setBusy(true);

    // Upload serially, not in parallel. Two reasons:
    //   1. Supabase Storage PUTs against the same bucket ID from one
    //      client in parallel sometimes race on the multipart boundary
    //      handler; serial is reliable.
    //   2. The per-file AI description call (image path) is rate-
    //      limited on Anthropic's side. Serial keeps us under the cap
    //      even on a 20-image dump.
    // Track per-file outcome so the UI can render a summary and let
    // the operator retry individual failures without re-uploading the
    // successful ones.
    // Skip files that already succeeded in a previous Save — this lets
    // the operator retry failures without re-uploading the successes.
    const queue = pendingFiles.filter((f) => fileState[idFor(f)] !== "done");
    if (queue.length === 0) {
      setBusy(false);
      return;
    }
    let successes = 0;
    let failures = 0;
    let firstTargetLabel: string | null = null;

    for (const file of queue) {
      const id = idFor(file);
      setFileState((prev) => ({ ...prev, [id]: "uploading" }));
      setFileError((prev) => {
        const n = { ...prev };
        delete n[id];
        return n;
      });
      try {
        // For multi-file uploads the description applies uniformly to
        // every file. Operator can rename rows individually after the
        // batch lands if they want finer-grained labels.
        const res = await transcriptsApi.uploadToMirror(
          company,
          file,
          uploadLabel.trim(),
          undefined,
          uploadKind,
        );
        if (firstTargetLabel === null) {
          firstTargetLabel = res.target === "context_files" ? "context" : "transcripts";
        }
        setFileState((prev) => ({ ...prev, [id]: "done" }));
        successes += 1;
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        setFileState((prev) => ({ ...prev, [id]: "error" }));
        setFileError((prev) => ({ ...prev, [id]: msg }));
        failures += 1;
      }
      // Refresh the list eagerly per-file so the operator sees rows
      // arriving live in the table below, rather than a big dump at the end.
      await reload();
    }

    if (failures === 0) {
      flashSuccess(
        successes === 1
          ? `Uploaded 1 file → ${firstTargetLabel ?? "transcripts"}/`
          : `Uploaded ${successes} files → ${firstTargetLabel ?? "transcripts"}/`
      );
      resetUploadForm();
    } else {
      flashError(
        `Uploaded ${successes}/${successes + failures}. ` +
        `${failures} failed — check the file list for details.`,
      );
      // Keep the form open so the operator can see which files failed,
      // fix (remove, replace), and retry. Successful files are already
      // marked "done" in fileState so a subsequent click on Save won't
      // re-upload them (doUpload only processes files with state !== "done").
    }

    setBusy(false);
  }

  async function handleDelete(row: MirrorTranscript) {
    // Backend refuses to delete Jacquard rows regardless, but gate here too
    // so the trash button never renders for them in the first place.
    if (row.source !== "amphoreus") return;
    const label = row.filename || row.name || row.id;
    if (!window.confirm(`Delete "${label}"? This removes the transcript from the Amphoreus mirror permanently.`)) {
      return;
    }
    setDeletingId(row.id);
    try {
      await transcriptsApi.deleteFromMirror(row.id);
      flashSuccess(`Deleted ${label}`);
      setRows((prev) => prev.filter((r) => r.id !== row.id));
    } catch (e) {
      flashError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeletingId(null);
    }
  }

  // When the operator pastes into the textarea and the clipboard
  // contains image data (screenshot from a Slack thread, Figma, Loom
  // frame, product UI), we intercept the image items, upload each
  // one via /api/mirror/transcripts/paste-image, and splice the
  // returned markdown marker into the textarea at the cursor. The
  // non-image portion of the clipboard (text) falls through to the
  // default paste behavior so the operator's typed/pasted prose
  // keeps flowing inline. Result: an operator can copy a Slack
  // thread with embedded screenshots and paste the whole thing into
  // the textarea — prose goes inline, screenshots get uploaded + AI-
  // described, and the saved transcript still reads naturally.
  const [imageUploading, setImageUploading] = useState(false);
  const pasteTextareaRef = useRef<HTMLTextAreaElement | null>(null);

  async function handleTextareaPaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const items = Array.from(e.clipboardData?.items || []);
    const imageItems = items.filter((it) => it.kind === "file" && it.type.startsWith("image/"));
    if (imageItems.length === 0) return; // let default text paste happen

    // Only prevent default if we actually have images to handle —
    // otherwise operator's intended text paste would be swallowed.
    e.preventDefault();

    // Keep the text portion of the clipboard intact by inserting it
    // first, then the image markers after, so ordering in the final
    // transcript matches what the operator saw in their source app.
    const clipText = e.clipboardData?.getData("text/plain") || "";
    const textarea = e.currentTarget;
    const start = textarea.selectionStart ?? pasteText.length;
    const end = textarea.selectionEnd ?? pasteText.length;

    setImageUploading(true);
    try {
      // Upload every image item in parallel. Each returns its marker_text.
      const markerResults = await Promise.all(
        imageItems.map(async (item) => {
          const file = item.getAsFile();
          if (!file) return null;
          const buf = await file.arrayBuffer();
          // Base64 encode via a FileReader-style loop that handles
          // large binary inputs without hitting the call-stack limit
          // of String.fromCharCode.apply.
          let binary = "";
          const bytes = new Uint8Array(buf);
          const chunk = 0x8000;
          for (let i = 0; i < bytes.length; i += chunk) {
            binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
          }
          const b64 = btoa(binary);
          try {
            const res = await transcriptsApi.pasteImageToMirror(
              company,
              b64,
              file.type || "image/png",
              {
                filename: file.name || undefined,
                description: pasteLabel.trim() || "pasted image",
              },
            );
            return res.marker_text;
          } catch (err) {
            flashError(err instanceof Error ? err.message : String(err));
            return null;
          }
        }),
      );

      const markers = markerResults.filter((m): m is string => Boolean(m));
      const insertion = [clipText, ...markers].filter(Boolean).join("\n\n");
      const next = pasteText.slice(0, start) + insertion + pasteText.slice(end);
      setPasteText(next);
      // Put the caret at the end of the insertion so the operator can
      // keep typing naturally after the paste.
      const nextCaret = start + insertion.length;
      // Defer to after React renders the new value so the selection
      // lands on the updated DOM text.
      requestAnimationFrame(() => {
        const ta = pasteTextareaRef.current;
        if (ta) {
          ta.focus();
          ta.setSelectionRange(nextCaret, nextCaret);
        }
      });

      if (markers.length > 0) {
        flashSuccess(
          markers.length === 1
            ? "Pasted image uploaded (AI description stored in context_files)"
            : `Pasted ${markers.length} images (AI descriptions stored in context_files)`,
        );
      }
    } finally {
      setImageUploading(false);
    }
  }

  async function doPaste() {
    if (!pasteText.trim() || !pasteLabel.trim()) return;
    setBusy(true);
    try {
      const res = await transcriptsApi.pasteToMirror(
        company,
        pasteText,
        pasteLabel.trim(),
        undefined,
        pasteKind,
      );
      const where = res.target === "context_files" ? "context" : "transcripts";
      flashSuccess(`Saved ${res.filename} (${formatSize(res.size_bytes)}) → ${where}/`);
      setPasteText("");
      setPasteLabel("");
      setPasteKind("transcript");
      setShowPasteModal(false);
      await reload();
    } catch (e) {
      flashError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-5xl flex-col px-6 py-10">
      {/* Header */}
      <header className="flex items-center gap-3 border-b border-stone-200 pb-4">
        <Link href="/home" className="text-sm text-stone-400 hover:text-stone-600">
          &larr;
        </Link>
        <h1 className="text-2xl font-semibold tracking-tight">Transcripts</h1>
        <span className="rounded bg-stone-100 px-2 py-0.5 text-xs text-stone-600">{company}</span>
        <div className="flex-1" />
      </header>

      {/* Flash messages */}
      {flash && (
        <div className="mt-4 rounded border border-emerald-200 bg-emerald-50 px-4 py-2 text-sm text-emerald-800">
          {flash}
        </div>
      )}
      {errorMsg && (
        <div className="mt-4 rounded border border-red-200 bg-red-50 px-4 py-2 text-sm text-red-700">
          {errorMsg}
        </div>
      )}

      {/* Add controls */}
      <section className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
        {/* Upload file(s) */}
        <div className="rounded-xl border border-stone-200 bg-white p-5">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-stone-500">
            Upload files
          </h2>
          <p className="mt-1 text-xs text-stone-400">
            Transcript, PDF, Markdown, image, etc. Pick multiple at once to
            batch-upload. Saved to the Amphoreus mirror. Max 200 MB each.
          </p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            onChange={(e) => {
              const fs = e.target.files;
              if (fs && fs.length > 0) handleFilesPicked(Array.from(fs));
              // Clear the input value so picking the same file again
              // re-triggers onChange (browser dedupes by default).
              if (fileInputRef.current) fileInputRef.current.value = "";
            }}
            className="mt-3 block w-full text-sm text-stone-600 file:mr-3 file:rounded-lg file:border-0 file:bg-stone-100 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-stone-700 hover:file:bg-stone-200"
          />
          {pendingFiles.length > 0 && (
            <div className="mt-3 space-y-3">
              {/* File queue */}
              <div className="rounded-lg border border-stone-200 bg-stone-50">
                <div className="flex items-center justify-between border-b border-stone-200 px-3 py-1.5 text-[11px] font-medium uppercase tracking-wide text-stone-500">
                  <span>
                    {pendingFiles.length} file{pendingFiles.length === 1 ? "" : "s"} queued
                    {(() => {
                      const done = pendingFiles.filter((f) => fileState[idFor(f)] === "done").length;
                      const err = pendingFiles.filter((f) => fileState[idFor(f)] === "error").length;
                      const up = pendingFiles.filter((f) => fileState[idFor(f)] === "uploading").length;
                      const parts: string[] = [];
                      if (done) parts.push(`${done} done`);
                      if (up) parts.push(`${up} uploading`);
                      if (err) parts.push(`${err} failed`);
                      return parts.length ? ` · ${parts.join(", ")}` : "";
                    })()}
                  </span>
                  {!busy && (
                    <button
                      type="button"
                      onClick={resetUploadForm}
                      className="text-[11px] font-normal normal-case text-stone-400 hover:text-stone-600"
                    >
                      Clear all
                    </button>
                  )}
                </div>
                <ul className="max-h-48 divide-y divide-stone-200 overflow-y-auto">
                  {pendingFiles.map((f) => {
                    const id = idFor(f);
                    const st = fileState[id] ?? "pending";
                    const err = fileError[id];
                    const icon =
                      st === "done" ? "✓"
                      : st === "uploading" ? "…"
                      : st === "error" ? "✗"
                      : "○";
                    const tone =
                      st === "done" ? "text-emerald-600"
                      : st === "uploading" ? "text-sky-600"
                      : st === "error" ? "text-red-600"
                      : "text-stone-400";
                    return (
                      <li key={id} className="flex items-center gap-2 px-3 py-1.5 text-xs">
                        <span className={`inline-block w-4 text-center font-mono ${tone}`} title={st}>
                          {icon}
                        </span>
                        <span className="flex-1 truncate text-stone-700" title={f.name}>
                          {f.name}
                        </span>
                        <span className="text-stone-400">{formatSize(f.size)}</span>
                        {!busy && st !== "done" && (
                          <button
                            type="button"
                            onClick={() => removePendingFile(f)}
                            className="text-stone-400 hover:text-red-500"
                            title="Remove from queue"
                          >
                            ×
                          </button>
                        )}
                        {err && (
                          <span
                            className="ml-1 max-w-[14rem] truncate text-red-600"
                            title={err}
                          >
                            {err}
                          </span>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </div>

              <label className="block text-xs font-medium text-stone-500">
                What are these? <span className="text-stone-400">(routes to the right Stelle mount, applies to every file)</span>
              </label>
              <KindPicker value={uploadKind} onChange={setUploadKind} />
              <label className="mt-2 block text-xs font-medium text-stone-500">
                Description <span className="text-stone-400">
                  (required, {pendingFiles.length > 1 ? "shared across every file" : "for this file"})
                </span>
              </label>
              <input
                type="text"
                value={uploadLabel}
                onChange={(e) => setUploadLabel(e.target.value)}
                placeholder={uploadKind === "transcript" || uploadKind === "call" ? "e.g. Calls with Cyrene this week" : "e.g. Q2 strategy decks"}
                className="w-full rounded-lg border border-stone-300 px-3 py-1.5 text-sm focus:border-stone-500 focus:outline-none"
              />
              <div className="flex items-center gap-2">
                <button
                  onClick={doUpload}
                  disabled={busy || !uploadLabel.trim() || pendingFiles.every((f) => fileState[idFor(f)] === "done")}
                  className="rounded-lg bg-stone-900 px-4 py-1.5 text-sm font-medium text-white transition-colors hover:bg-stone-800 disabled:opacity-40"
                >
                  {busy
                    ? "Uploading…"
                    : (() => {
                        const pending = pendingFiles.filter((f) => fileState[idFor(f)] !== "done").length;
                        return pending > 1 ? `Save ${pending} uploads` : "Save upload";
                      })()}
                </button>
                <button
                  onClick={resetUploadForm}
                  disabled={busy}
                  className="text-xs text-stone-400 hover:text-stone-600"
                >
                  Cancel
                </button>
                <span className="ml-auto text-xs text-stone-400">
                  {formatSize(pendingFiles.reduce((sum, f) => sum + f.size, 0))} total
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Paste text */}
        <div className="rounded-xl border border-stone-200 bg-white p-5">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-stone-500">
            Paste text
          </h2>
          <p className="mt-1 text-xs text-stone-400">
            Drop notes, a raw transcript, or any plain text. Saved to the mirror as a
            generated <code className="rounded bg-stone-100 px-1">paste-*.md</code> file.
          </p>
          <button
            onClick={() => setShowPasteModal(true)}
            className="mt-3 rounded-lg bg-stone-900 px-4 py-1.5 text-sm font-medium text-white transition-colors hover:bg-stone-800"
          >
            Paste &amp; save
          </button>
        </div>
      </section>

      {/* File list */}
      <section className="mt-8 flex-1">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-stone-500">
          Files ({rows.length})
        </h2>
        {loading ? (
          <p className="mt-4 text-sm text-stone-400">Loading…</p>
        ) : loadError ? (
          <p className="mt-4 text-sm text-red-600">Failed to load: {loadError}</p>
        ) : rows.length === 0 ? (
          <p className="mt-4 rounded border border-dashed border-stone-300 bg-stone-50 p-6 text-center text-sm text-stone-400">
            No transcripts yet. Upload a file or paste text above to get started.
          </p>
        ) : (
          <div className="mt-3 overflow-hidden rounded-xl border border-stone-200 bg-white">
            <table className="w-full text-sm">
              <thead className="border-b border-stone-200 bg-stone-50 text-xs font-medium uppercase tracking-wide text-stone-500">
                <tr>
                  <th className="px-4 py-2 text-left">Source</th>
                  <th className="px-4 py-2 text-left">Mount</th>
                  <th className="px-4 py-2 text-left">Type</th>
                  <th className="px-4 py-2 text-left">Name</th>
                  <th className="px-4 py-2 text-left">Description</th>
                  <th className="px-4 py-2 text-left">When</th>
                  <th className="px-4 py-2 text-left">By</th>
                  {isAdmin && <th className="w-10 px-2 py-2 text-right"></th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {rows.map((r) => (
                  <tr key={r.id} className="hover:bg-stone-50">
                    <td className="px-4 py-2">
                      <SourceBadge source={r.source} />
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={
                          r.mount === "context"
                            ? "inline-flex items-center rounded-full bg-indigo-100 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-indigo-700"
                            : "inline-flex items-center rounded-full bg-sky-100 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-sky-700"
                        }
                        title={
                          r.mount === "context"
                            ? "Stelle sees this at <slug>/context/ (reference material, not dialogue)"
                            : "Stelle sees this at <slug>/transcripts/ (dialogue — call / interview)"
                        }
                      >
                        {r.mount ?? "transcripts"}
                      </span>
                      {/* Scope badge — only shown for context rows. null
                          user_id = shared across every FOC at the company
                          (Jacquard-mirrored / legacy). Set = scoped to
                          this specific FOC, invisible to other teammates'
                          agents. Matters at shared-slug companies like
                          Trimble (heather + mark) where a context doc
                          uploaded for one teammate shouldn't pollute the
                          other's prompt. */}
                      {r.mount === "context" && r.source === "amphoreus" && (
                        <span
                          className={
                            r.user_id
                              ? "ml-1 inline-flex items-center rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-emerald-700"
                              : "ml-1 inline-flex items-center rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-stone-600"
                          }
                          title={
                            r.user_id
                              ? "Scoped to this FOC only — other teammates at the same company can't see it"
                              : "Shared across every FOC at this company — upload via a pseudo-slug URL (e.g. trimble-mark) to scope to a single FOC"
                          }
                        >
                          {r.user_id ? "for this foc" : "shared"}
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2">
                      <SubtypeBadge subtype={r.meeting_subtype} />
                    </td>
                    <td className="px-4 py-2">
                      <div className="text-stone-800">{r.name}</div>
                      {r.filename && r.filename !== r.name && (
                        <div className="mt-0.5 font-mono text-[11px] text-stone-400">
                          {r.filename}
                        </div>
                      )}
                      {r.duration_seconds != null && r.duration_seconds > 0 && (
                        <div className="mt-0.5 text-[11px] text-stone-400">
                          {formatDuration(r.duration_seconds)}
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-2 text-xs text-stone-600">
                      {r.description ?? <span className="italic text-stone-300">—</span>}
                    </td>
                    <td className="px-4 py-2 text-xs text-stone-500">
                      {formatTime(r.start_time ?? r.created_at)}
                    </td>
                    <td className="px-4 py-2 text-xs text-stone-500">
                      {r.uploaded_by ?? <span className="italic text-stone-300">—</span>}
                    </td>
                    {isAdmin && (
                      <td className="w-10 px-2 py-2 text-right">
                        {r.source === "amphoreus" ? (
                          <button
                            onClick={() => void handleDelete(r)}
                            disabled={deletingId === r.id}
                            title="Delete this transcript from the mirror (admin-only)"
                            className="rounded p-1 text-stone-400 transition-colors hover:bg-red-50 hover:text-red-600 disabled:opacity-40"
                            aria-label="Delete transcript"
                          >
                            {deletingId === r.id ? (
                              <span className="text-[10px]">…</span>
                            ) : (
                              // Trash-can glyph. Inline SVG so no icon lib dependency.
                              <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                                <polyline points="3 6 5 6 21 6"></polyline>
                                <path d="M19 6l-2 14a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2L5 6"></path>
                                <path d="M10 11v6"></path>
                                <path d="M14 11v6"></path>
                                <path d="M9 6V4a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"></path>
                              </svg>
                            )}
                          </button>
                        ) : (
                          // Empty cell for Jacquard rows so the column stays aligned.
                          <span className="inline-block h-4 w-4" />
                        )}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Paste modal */}
      {showPasteModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
          <div className="w-full max-w-2xl rounded-xl bg-white p-6 shadow-xl">
            <h3 className="text-lg font-semibold">Paste &amp; save text</h3>
            <p className="mt-1 text-xs text-stone-500">
              Saved to the Amphoreus mirror as a new Markdown file.
            </p>
            <label className="mt-4 block text-xs font-medium text-stone-600">
              What is this?
            </label>
            <KindPicker value={pasteKind} onChange={setPasteKind} className="mt-1" />
            <label className="mt-4 block text-xs font-medium text-stone-600">
              Description
            </label>
            <input
              type="text"
              value={pasteLabel}
              onChange={(e) => setPasteLabel(e.target.value)}
              placeholder={pasteKind === "transcript" || pasteKind === "call" ? "e.g. Call with Cyrene 2026-04-21" : "e.g. Slack thread from Cyrene about pricing"}
              className="mt-1 w-full rounded-lg border border-stone-300 px-3 py-1.5 text-sm focus:border-stone-500 focus:outline-none"
            />
            <label className="mt-4 flex items-baseline justify-between text-xs font-medium text-stone-600">
              <span>Text</span>
              <span className="font-normal text-[11px] text-stone-400">
                {imageUploading
                  ? "Uploading pasted image…"
                  : "Paste images inline — they upload + get AI-described automatically"}
              </span>
            </label>
            <textarea
              ref={pasteTextareaRef}
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              onPaste={handleTextareaPaste}
              rows={12}
              placeholder={pasteKind === "transcript" || pasteKind === "call" ? "Paste the call transcript here… (screenshots paste inline too)" : "Paste the article / briefing / notes here… (screenshots paste inline too)"}
              className="mt-1 w-full rounded-lg border border-stone-300 px-3 py-2 font-mono text-xs focus:border-stone-500 focus:outline-none"
            />
            <div className="mt-4 flex items-center justify-end gap-2">
              <button
                onClick={() => setShowPasteModal(false)}
                disabled={busy}
                className="rounded-lg px-4 py-1.5 text-sm text-stone-500 hover:text-stone-800"
              >
                Cancel
              </button>
              <button
                onClick={doPaste}
                disabled={busy || !pasteText.trim() || !pasteLabel.trim()}
                className="rounded-lg bg-stone-900 px-4 py-1.5 text-sm font-medium text-white transition-colors hover:bg-stone-800 disabled:opacity-40"
              >
                {busy ? "Saving…" : "Save"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
