# Zip Upload Scan — Design

**Date:** 2026-05-26
**Status:** Design approved, ready for implementation plan

---

## 1. Overview

Add a "Upload Zip" tab to the existing **Start Scan** card on the frontend. The frontend uploads a `.zip` file to a new `POST /scan/upload` multipart endpoint. The backend safely extracts the archive into a temporary directory, runs the existing `DirectoryScanner` against it, persists results (with paths rewritten to the in-zip relative form), and cleans up. The streaming NDJSON event protocol is reused unchanged, so the existing progress UI and scan-detail page continue to work without modification.

### Approach considered & rejected

Scanning zip entries in place (without extraction) — would require refactoring `DirectoryScanner` to accept an iterator of `(path, bytes)` instead of an on-disk directory. More elegant for archive-only workloads, but a much larger change. Out of scope for v1; revisit if archive scanning becomes the dominant use case.

---

## 2. Decisions (locked in during brainstorming)

| Topic | Decision |
|---|---|
| UI placement | Two tabs inside the existing Start Scan card: **Directory path** (existing flow, unchanged) and **Upload zip** (new) |
| Max upload size | 100 MB |
| Persistence | Extract → scan → delete; nothing kept on disk after the scan completes |
| History display | `directory_path` stored as `zip://<original-filename>`; history row shows the bare filename plus a small **ZIP** badge |
| Safety in v1 | Path-traversal guard, zip-bomb cap (uncompressed-size guard), skip symlink entries. Encrypted-zip handling deferred |
| API shape | New `POST /scan/upload` (multipart/form-data) — `POST /scan` (JSON) untouched |

---

## 3. Backend

### 3.1 New endpoint — `POST /scan/upload`

- **Content-Type:** `multipart/form-data`
- **Body field:** `file` — the `.zip` upload (required)
- **Response:** `StreamingResponse(media_type="application/x-ndjson")` emitting the **same** events as `POST /scan`:
  - `{"type": "start", "scan_id": "..."}` (always first)
  - `{"type": "progress", "files_scanned": N, "total_files": N, "current_file": "..."}`
  - `{"type": "threat", "file_path": "...", ...}` — `file_path` already rewritten to the in-zip form
  - `{"type": "complete", "scan_metadata": {...}, "summary": {...}, "threats": [...]}`
  - `{"type": "error", "error": "..."}`

### 3.2 Flow

1. Validate the request has multipart content and a `file` field. If not → emit a single `error` NDJSON line and return.
2. Reject if `Content-Length > 100 MB` → `error` event, return.
3. Stream the upload body to a temp file (`tempfile.NamedTemporaryFile(suffix=".zip", delete=False)`). If the actual streamed size exceeds 100 MB mid-upload, abort and emit `error`.
4. Inspect the zip with `zipfile.ZipFile`:
   - If the file is not a valid zip (`zipfile.BadZipFile`) → `error: "File is not a valid zip archive"`.
   - Reject if any entry name contains `..` segments or starts with `/` → path traversal.
   - Reject if total uncompressed size > 1 GB **or** > 10× the zip size → zip bomb.
   - Mark entries whose external attributes indicate a symlink (`(zinfo.external_attr >> 16) & 0xF000 == 0xA000`) as skipped during extraction.
5. Create a fresh extraction dir: `tempfile.mkdtemp(prefix="sentinel-zip-")`.
6. Extract sanitized entries (skipping symlinks). Re-resolve each output path with `os.path.realpath` and assert it stays under the extraction dir before writing.
7. Insert a new scan row in SQLite with `directory_path = f"zip://{original_filename}"`.
8. Run `DirectoryScanner.scan_directory(extraction_dir, on_progress=..., on_threat=...)` exactly like `/scan` does.
9. **Path rewriting:** before persisting and emitting a `threat` event, replace the `extraction_dir` prefix in `file_path` with `original_filename`. Example: `/tmp/sentinel-zip-abc/src/bad.exe` → `myproj.zip/src/bad.exe`. Same rewrite is applied in the `complete` event's `threats` list and in the `current_file` of `progress` events.
10. In a `try/finally`, always `shutil.rmtree(extraction_dir, ignore_errors=True)` and `os.unlink(temp_zip_path)`.

### 3.3 New module — `backend/upload.py`

Keeps `main.py` focused on HTTP wiring.

Public surface:

- `MAX_UPLOAD_BYTES = 100 * 1024 * 1024`
- `MAX_UNCOMPRESSED_BYTES = 1 * 1024 * 1024 * 1024`
- `MAX_COMPRESSION_RATIO = 10`
- `class ZipValidationError(Exception)` — raised by validators with a user-safe message.
- `validate_zip(zip_path: str) -> list[zipfile.ZipInfo]` — opens the zip, runs path-traversal + zip-bomb checks, returns the list of entries safe to extract (symlinks filtered out).
- `extract_zip_safely(zip_path: str, dest_dir: str, entries: list[zipfile.ZipInfo]) -> None` — extracts only the given entries, re-checks each resolved output path stays under `dest_dir`.
- `rewrite_path(file_path: str, extraction_dir: str, display_name: str) -> str` — `extraction_dir`-prefix → `display_name`-prefix rewriter used by both the threat callback and the final summary build.

`main.py` consumes these helpers and owns the FastAPI handler, the SQLite row, the `loop.run_in_executor` plumbing, and the NDJSON `event_generator` — mirroring the existing `/scan` handler.

### 3.4 Reusing the existing event pipeline

The `scan_directory_stream` handler in `backend/main.py` already implements the producer/consumer pattern (thread-safe `asyncio.Queue`, sentinel, `event_generator`). The upload handler reuses the **same** pattern; only the source of the directory differs. Most of the existing logic can be lifted into a small helper to avoid duplication, but factoring is an implementation-time detail, not a design constraint.

---

## 4. Frontend

### 4.1 Files

| File | Change |
|---|---|
| `frontend/components/ScanForm.tsx` | Wrap its current contents in shadcn `<Tabs>` with two tab triggers: **Directory path** (existing UI, unchanged) and **Upload zip** (renders the new component) |
| `frontend/components/ZipUploadForm.tsx` | New — drop-zone + Start Scan button + progress UI |
| `frontend/components/ScanHistory.tsx` | If `directory_path` starts with `zip://`, render the bare filename plus a small **ZIP** badge |
| `frontend/lib/api.ts` (if needed) | Add a tiny helper `uploadZipForScan(file, onUploadProgress)` that wraps `XMLHttpRequest` |

### 4.2 `ZipUploadForm.tsx`

- shadcn-styled drop zone: drag-and-drop **and** click-to-pick, both bound to a hidden `<input type="file" accept=".zip,application/zip">`.
- On file selected: show the filename + human-readable size. Reject client-side if `> 100 MB` (show an `Alert`).
- **Start Scan** button:
  - Disabled while no file is chosen or while a scan is in progress.
  - On click, POST `multipart/form-data` to `/scan/upload` via `XMLHttpRequest` (not `fetch`) so we can drive an **upload progress** bar from `xhr.upload.onprogress`. The browser `fetch` API does not expose upload progress today.
  - **Response-side streaming:** XHR exposes a growing `responseText` plus a `progress` event each time more bytes arrive. We add a small `parseStreamEventsFromXhr(xhr, onEvent)` helper that, on each XHR `progress` event, slices new bytes off `responseText`, splits on `\n`, and feeds each complete line through the same JSON parsing + dispatch logic that lives in `parseStreamEvents`. The shared parsing core should be factored into `lib/streamParser.ts` once, consumed by both the fetch path and the XHR path, so the event-handling logic stays in one place.
  - Once `start` arrives, capture the `scan_id` and reuse the existing progress UI (file count, current file, threat count, elapsed seconds). On `complete`, navigate to `/scan/<id>`. On `error`, surface the message exactly like the path-based flow.
- Error states:
  - File too large (client) → inline alert, no request sent.
  - Server `error` event during scan → reuse the existing alert rendering in `ScanForm`.
  - Network failure → "Upload failed. Please try again." in an alert.

### 4.3 Scan history badge

In `ScanHistory.tsx`, when rendering a row:

```ts
const isUpload = scan.directory_path.startsWith("zip://");
const display = isUpload ? scan.directory_path.slice("zip://".length) : scan.directory_path;
// next to the title: {isUpload && <Badge variant="secondary">ZIP</Badge>}
```

No backend changes are needed for history — the storage convention (`zip://<filename>`) is enough for the UI to discriminate.

---

## 5. Error handling

| Scenario | Backend response | UX |
|---|---|---|
| Field `file` missing / not multipart | `error: "No zip file uploaded"` | Alert in upload card |
| File is not a valid zip (`BadZipFile`) | `error: "File is not a valid zip archive"` | Alert |
| Upload > 100 MB (header or streamed) | `error: "Zip exceeds 100 MB limit"` | Alert (also blocked client-side first) |
| Zip entry escapes destination | `error: "Zip contains unsafe paths"` | Alert |
| Uncompressed size > cap | `error: "Zip exceeds extraction size limit (possible zip bomb)"` | Alert |
| Symlink entry | Silently skipped during extraction | None |
| Disk full during extract | `error: "Server out of disk space"`; cleanup still runs | Alert |
| Empty zip | Scan completes normally with 0 files / 0 threats | Result page renders empty summary |
| Permission errors inside extracted files | Logged + skipped (same as today's path scan) | None |

All `error` events use the existing NDJSON `{type: "error", error: "..."}` shape so the frontend stream parser needs no changes.

---

## 6. Testing

### 6.1 Backend unit tests — `backend/tests/test_upload.py` (new)

- `validate_zip` accepts a normal safe zip and returns the expected entries.
- `validate_zip` rejects a zip with a `..` traversal entry.
- `validate_zip` rejects a zip whose uncompressed size exceeds the cap (synthetic small zip with a big declared uncompressed size).
- `validate_zip` filters out symlink entries.
- `extract_zip_safely` writes files in the destination and only there; double-check on a crafted absolute-path entry.
- `rewrite_path` transforms `/tmp/sentinel-zip-xxx/a/b.txt` → `my.zip/a/b.txt`, no-ops when the prefix doesn't match.
- Cleanup: after a successful run **and** after an exception, the temp dir and temp zip no longer exist.

### 6.2 Backend integration test — extend `backend/tests/test_main.py`

- `POST /scan/upload` with a zip containing the EICAR file. Assert the streamed NDJSON contains a `threat` event with `file_path` starting with `"<name>.zip/"` and a final `complete` event whose `summary.threats_found >= 1`.
- `POST /scan/upload` with a malformed body (no `file` field) returns a single `error` event.

### 6.3 Frontend manual verification

Start the dev server, upload a small zip containing EICAR. Confirm:

- Drag-and-drop works; click-to-pick works.
- File-too-large is rejected before upload.
- Upload-progress bar advances during upload, then the existing per-file progress UI takes over.
- On completion, the browser navigates to `/scan/<id>` and the threat list shows in-zip paths (e.g. `mytest.zip/eicar.com`).
- Scan history shows the new row with a **ZIP** badge.

---

## 7. Out of scope (v1)

- Other archive formats (`.tar`, `.tar.gz`, `.7z`).
- Encrypted/password-protected zips beyond a clean error message — actual password support is deferred.
- Native folder upload via `webkitdirectory`.
- Re-scanning a previously uploaded archive (would require retention).
- Background/async upload queue — uploads block their own request, same as the existing `/scan` flow.
