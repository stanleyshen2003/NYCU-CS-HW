"""FastAPI app for Sentinel Scanner — NDJSON streaming + scan history endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import uuid
from datetime import datetime

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from db import (
    add_threat,
    complete_scan,
    create_scan,
    get_all_scans,
    get_scan_by_id,
    init_db,
)
from models import (
    ErrorResponse,
    EvidenceRecord,
    ScanDetailResponse,
    ScanListItem,
    ScanListResponse,
    ScanMetadata,
    ScanRequest,
    ScanSummary,
    ThreatResult,
)
from scanner import DirectoryScanner
from upload import (
    MAX_UPLOAD_BYTES,
    ZipValidationError,
    extract_nested_zips,
    extract_zip_safely,
    rewrite_path,
    validate_zip,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Sentinel Scanner API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

try:
    scanner = DirectoryScanner()
except Exception as e:
    logger.error(f"Failed to initialize scanner: {e}")
    scanner = None


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/scan")
async def scan_directory_stream(request: ScanRequest):
    """Stream scan progress and threats in real-time as NDJSON."""
    if scanner is None:
        async def err_init():
            yield json.dumps({
                "type": "error",
                "error": "Scanner not initialized",
            }) + "\n"
        return StreamingResponse(err_init(), media_type="application/x-ndjson")

    if not os.path.isdir(request.directory_path):
        async def err_path():
            yield json.dumps({
                "type": "error",
                "error": f"Invalid directory path: {request.directory_path}",
            }) + "\n"
        return StreamingResponse(err_path(), media_type="application/x-ndjson")

    scan_id = create_scan(request.directory_path)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    SENTINEL = object()

    def push_event(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def on_threat(threat: dict) -> None:
        try:
            add_threat(
                scan_id=scan_id,
                file_path=threat["file_path"],
                file_size_bytes=threat["file_size_bytes"],
                tier=threat["tier"],
                evidence=threat.get("evidence", []),
                skipped_reason=threat.get("skipped_reason"),
            )
        except Exception:
            logger.exception("Failed to persist threat")
        push_event({
            "type": "threat",
            "file_path": threat["file_path"],
            "file_size_bytes": threat["file_size_bytes"],
            "tier": threat["tier"],
            "evidence": threat.get("evidence", []),
            "skipped_reason": threat.get("skipped_reason"),
            "size_limit_bytes": threat.get("size_limit_bytes"),
            "detected_timestamp": datetime.utcnow().isoformat(),
        })

    def on_progress(files_scanned: int, total_files: int, current_file: str) -> None:
        push_event({
            "type": "progress",
            "files_scanned": files_scanned,
            "total_files": total_files,
            "current_file": current_file,
        })

    def run_scan() -> None:
        try:
            threats_raw, total_files, scan_duration = scanner.scan_directory(
                request.directory_path,
                on_progress=on_progress,
                on_threat=on_threat,
            )
            tiers = [t["tier"] for t in threats_raw]
            summary = {
                "high_count": tiers.count("high"),
                "suspicious_count": tiers.count("suspicious"),
                "clean_count": tiers.count("clean"),
                "skipped_count": tiers.count("skipped"),
            }
            scan_metadata = {
                "scan_time": datetime.utcnow().isoformat(),
                "directory_scanned": request.directory_path,
                "total_files_scanned": total_files,
                "scan_duration_seconds": scan_duration,
            }
            # threats_found counts only reportable (non-skipped) rows.
            threats_found = summary["high_count"] + summary["suspicious_count"]
            complete_scan(scan_id, total_files, threats_found)

            push_event({
                "type": "complete",
                "scan_metadata": scan_metadata,
                "summary": summary,
                "threats": [
                    {
                        "file_path": t["file_path"],
                        "file_size_bytes": t["file_size_bytes"],
                        "tier": t["tier"],
                        "evidence": t.get("evidence", []),
                        "skipped_reason": t.get("skipped_reason"),
                        "size_limit_bytes": t.get("size_limit_bytes"),
                    }
                    for t in threats_raw
                ],
            })
        except PermissionError as e:
            logger.warning(f"Permission error during scan: {e}")
            push_event({"type": "error", "error": f"Permission denied: {str(e)}"})
        except ValueError as e:
            logger.error(f"Validation error during scan: {e}")
            push_event({"type": "error", "error": f"Invalid input: {str(e)}"})
        except OSError as e:
            logger.warning(f"File system error during scan: {e}")
            push_event({"type": "error", "error": f"File system error: {str(e)}"})
        except Exception as e:
            logger.exception("Scan failed with unexpected error")
            push_event({"type": "error", "error": f"Scan failed: {str(e)}"})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, SENTINEL)

    async def event_generator():
        yield json.dumps({"type": "start", "scan_id": scan_id}) + "\n"
        loop.run_in_executor(None, run_scan)
        while True:
            event = await queue.get()
            if event is SENTINEL:
                break
            yield json.dumps(event) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/scan/upload")
async def scan_upload_stream(file: UploadFile = File(...)):
    """Stream scan progress for an uploaded zip archive as NDJSON."""
    if scanner is None:
        async def err_init():
            yield json.dumps({"type": "error", "error": "Scanner not initialized"}) + "\n"
        return StreamingResponse(err_init(), media_type="application/x-ndjson")

    original_filename = file.filename or f"upload-{uuid.uuid4().hex}.zip"

    # Stream upload to a temp file with a size cap.
    tmp_zip = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp_zip_path = tmp_zip.name
    bytes_written = 0
    try:
        while chunk := await file.read(1024 * 1024):
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                tmp_zip.close()
                os.unlink(tmp_zip_path)
                async def err_too_big():
                    yield json.dumps({
                        "type": "error",
                        "error": f"Zip exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    }) + "\n"
                return StreamingResponse(err_too_big(), media_type="application/x-ndjson")
            tmp_zip.write(chunk)
        tmp_zip.close()
    except Exception as e:
        tmp_zip.close()
        try:
            os.unlink(tmp_zip_path)
        except OSError:
            pass
        async def err_upload():
            yield json.dumps({"type": "error", "error": f"Upload failed: {e}"}) + "\n"
        return StreamingResponse(err_upload(), media_type="application/x-ndjson")

    # Validate → extract → create scan → schedule run_scan.
    # scan_scheduled is flipped to True only after run_in_executor succeeds so
    # that the outer finally can clean up both temp artefacts when anything
    # raises before run_scan's own finally has a chance to fire.
    scan_scheduled = False
    extraction_dir: str | None = None

    try:
        # --- validate ---
        try:
            entries = validate_zip(tmp_zip_path)
        except ZipValidationError as e:
            error_msg = str(e)
            async def err_validate():
                yield json.dumps({"type": "error", "error": error_msg}) + "\n"
            return StreamingResponse(err_validate(), media_type="application/x-ndjson")

        # --- mkdtemp ---
        extraction_dir = tempfile.mkdtemp(prefix="sentinel-zip-")

        # --- extract ---
        try:
            extract_zip_safely(tmp_zip_path, extraction_dir, entries)
        except ZipValidationError as e:
            error_msg = str(e)
            async def err_extract():
                yield json.dumps({"type": "error", "error": error_msg}) + "\n"
            return StreamingResponse(err_extract(), media_type="application/x-ndjson")

        # --- recursively unpack nested zips so the scanner can see their contents ---
        # Each nested zip file is replaced by a directory of the same name; the
        # rewrite_path() display rule then renders `<outer>/inner.zip/eicar.txt`.
        extract_nested_zips(extraction_dir)

        # --- create scan row + wire up callbacks ---
        directory_label = f"zip://{original_filename}"
        scan_id = create_scan(directory_label)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        SENTINEL = object()

        def push_event(event: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def on_threat(threat: dict) -> None:
            rewritten = rewrite_path(threat["file_path"], extraction_dir, original_filename)
            try:
                add_threat(
                    scan_id=scan_id,
                    file_path=rewritten,
                    file_size_bytes=threat["file_size_bytes"],
                    tier=threat["tier"],
                    evidence=threat.get("evidence", []),
                    skipped_reason=threat.get("skipped_reason"),
                )
            except Exception:
                logger.exception("Failed to persist threat")
            push_event({
                "type": "threat",
                "file_path": rewritten,
                "file_size_bytes": threat["file_size_bytes"],
                "tier": threat["tier"],
                "evidence": threat.get("evidence", []),
                "skipped_reason": threat.get("skipped_reason"),
                "size_limit_bytes": threat.get("size_limit_bytes"),
                "detected_timestamp": datetime.utcnow().isoformat(),
            })

        def on_progress(files_scanned: int, total_files: int, current_file: str) -> None:
            push_event({
                "type": "progress",
                "files_scanned": files_scanned,
                "total_files": total_files,
                "current_file": rewrite_path(current_file, extraction_dir, original_filename),
            })

        def run_scan() -> None:
            try:
                threats_raw, total_files, scan_duration = scanner.scan_directory(
                    extraction_dir,
                    on_progress=on_progress,
                    on_threat=on_threat,
                )
                tiers = [t["tier"] for t in threats_raw]
                summary = {
                    "high_count": tiers.count("high"),
                    "suspicious_count": tiers.count("suspicious"),
                    "clean_count": tiers.count("clean"),
                }
                scan_metadata = {
                    "scan_time": datetime.utcnow().isoformat(),
                    "directory_scanned": directory_label,
                    "total_files_scanned": total_files,
                    "scan_duration_seconds": scan_duration,
                }
                threats_found = summary["high_count"] + summary["suspicious_count"]
                complete_scan(scan_id, total_files, threats_found)
                push_event({
                    "type": "complete",
                    "scan_metadata": scan_metadata,
                    "summary": summary,
                    "threats": [
                        {
                            "file_path": rewrite_path(t["file_path"], extraction_dir, original_filename),
                            "file_size_bytes": t["file_size_bytes"],
                            "tier": t["tier"],
                            "evidence": t.get("evidence", []),
                            "skipped_reason": t.get("skipped_reason"),
                            "size_limit_bytes": t.get("size_limit_bytes"),
                        }
                        for t in threats_raw
                    ],
                })
            except Exception as e:
                logger.exception("Upload scan failed")
                push_event({"type": "error", "error": f"Scan failed: {e}"})
            finally:
                # Always clean up extraction artefacts.
                shutil.rmtree(extraction_dir, ignore_errors=True)
                try:
                    os.unlink(tmp_zip_path)
                except OSError:
                    pass
                loop.call_soon_threadsafe(queue.put_nowait, SENTINEL)

        async def event_generator():
            yield json.dumps({"type": "start", "scan_id": scan_id}) + "\n"
            loop.run_in_executor(None, run_scan)
            while True:
                event = await queue.get()
                if event is SENTINEL:
                    break
                yield json.dumps(event) + "\n"

        # Mark scan as scheduled before returning — the executor's finally owns cleanup now.
        scan_scheduled = True
        return StreamingResponse(event_generator(), media_type="application/x-ndjson")

    except Exception as e:
        logger.exception("Failed to start upload scan")
        async def err_start(msg=str(e)):
            yield json.dumps({"type": "error", "error": f"Scan failed to start: {msg}"}) + "\n"
        return StreamingResponse(err_start(), media_type="application/x-ndjson")

    finally:
        if not scan_scheduled:
            # run_scan never started → its finally will never fire; clean up here.
            if extraction_dir is not None:
                shutil.rmtree(extraction_dir, ignore_errors=True)
            try:
                os.unlink(tmp_zip_path)
            except OSError:
                pass


@app.get("/scans")
def list_scans(limit: int = 20, offset: int = 0) -> ScanListResponse | ErrorResponse:
    try:
        scans_data, total = get_all_scans(limit=limit, offset=offset)
        scans_list = [
            ScanListItem(
                id=s["id"],
                directory_path=s["directory_path"],
                status=s["status"],
                scan_start_time=s["scan_start_time"],
                scan_end_time=s.get("scan_end_time"),
                total_files_scanned=s.get("total_files_scanned"),
                threats_found=s.get("threats_found", 0),
                high_count=s.get("high_count", 0),
                suspicious_count=s.get("suspicious_count", 0),
                clean_count=s.get("clean_count", 0),
                skipped_count=s.get("skipped_count", 0),
            )
            for s in scans_data
        ]
        return ScanListResponse(
            status="success",
            scans=scans_list,
            total=total,
            limit=limit,
            offset=offset,
        )
    except Exception as e:
        logger.exception("Failed to list scans")
        return ErrorResponse(status="error", error=f"Failed to retrieve scans: {str(e)}")


@app.get("/scan/{scan_id}")
def get_scan(scan_id: str) -> ScanDetailResponse:
    try:
        scan_data = get_scan_by_id(scan_id)
        if not scan_data:
            return ScanDetailResponse(status="error", error=f"Scan not found: {scan_id}")

        threats_list = [
            ThreatResult(
                file_path=t["file_path"],
                file_size_bytes=t["file_size_bytes"],
                tier=t["tier"],
                evidence=[EvidenceRecord(**e) for e in t.get("evidence", [])],
                skipped_reason=t.get("skipped_reason"),
                detected_timestamp=t["detected_timestamp"],
            )
            for t in scan_data["threats"]
        ]
        return ScanDetailResponse(
            status="success",
            scan_id=scan_id,
            scan_metadata=ScanMetadata(**scan_data["scan_metadata"]),
            summary=ScanSummary(**scan_data["summary"]),
            threats=threats_list,
        )
    except ValueError as e:
        return ScanDetailResponse(status="error", error=f"Invalid scan ID: {str(e)}")
    except Exception as e:
        logger.exception(f"Failed to fetch scan {scan_id}")
        return ScanDetailResponse(status="error", error=f"Failed to retrieve scan: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
