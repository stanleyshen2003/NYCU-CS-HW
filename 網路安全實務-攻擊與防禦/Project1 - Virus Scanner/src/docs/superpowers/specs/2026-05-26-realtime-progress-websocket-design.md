# Real-Time Progress Display with Streaming API
**Date:** 2026-05-26
**Feature:** Real-time scan progress via HTTP Streaming
**Status:** Design Approved

---

## Overview

Upgrade the synchronous `/scan` HTTP endpoint to return a streaming response, providing real-time scan progress updates to the frontend as files are scanned.

**Goal:** Users see a live progress bar and threat detections appearing in real-time as the scanner works through the directory.

---

## Architecture

### Backend Changes

**Updated Endpoint:** `POST /scan` (now returns streaming response)

**Request:**
```json
{
  "directory_path": "/path/to/scan"
}
```

**Response:** Streaming JSON Lines (NDJSON)

Each line is a JSON object representing an event:

**Event Types:**

```json
// Progress update (sent every N files)
{"type": "progress", "files_scanned": 150, "total_files": 500, "current_file": "/path/to/file.exe"}

// Threat detected (sent immediately when found)
{"type": "threat", "file_path": "/path/to/malware.txt", "threat_level": "critical", "detection_reason": "EICAR Test File Match"}

// Scan complete (sent once at end)
{"type": "complete", "scan_metadata": {...}, "summary": {...}, "threats": [...]}

// Error (sent if scan fails)
{"type": "error", "error": "Permission denied for directory"}
```

**Stream Format:** NDJSON (one JSON object per line)

**Implementation Details:**
- Update existing `/scan` endpoint to stream responses
- Modify `scanner.py` to use callback functions for progress updates
- Emit progress every 50 files or every 0.5 seconds (whichever comes first)
- Use `StreamingResponse` from FastAPI with generator function
- Each event is a JSON line followed by `\n`

### Frontend Changes

**ScanForm Component:**
- Input: directory path (text or file picker)
- Button: "Start Scan"
- On submit: fetch `/scan` endpoint with streaming response

**New ProgressIndicator Component:**
- Progress bar with percentage (files_scanned / total_files)
- Current file path display
- Elapsed time
- Estimated time remaining (based on scan rate)

**Real-Time Results:**
- Start showing threats as they arrive via stream
- Live threat table that updates as new threats are found
- Summary stats update in real-time
- When stream completes, finalize the report

**Filter Bar Component:**
- Filter by threat level: `All` / `Critical` / `High` / `Medium` / `Low` / `Info`
- Filter by file extension: Text input or dropdown (e.g., `.exe`, `.dll`, `.txt`)
- Search by file path: Text input for substring matching
- All filters work in real-time (update table as new threats arrive and filters apply)
- Filters are optional—can view all results or filtered subset

**Page Flow:**
```
ScanForm (input directory)
    ↓
POST /scan with streaming response
    ↓
Show ProgressIndicator (live progress bar)
    ↓
Show FilterBar + real-time ThreatList (threats appear as found, filters apply)
    ↓
Stream ends → Show final StatsSummary (below filtered results)
```

**Filter Behavior:**
- Filters are applied **client-side** to the threat list
- Filters don't affect progress bar (shows all files scanned)
- Filters apply in real-time as user changes them
- All threat data is kept in memory, filters are just display logic
- No API calls needed for filtering (entirely frontend)

---

## Data Flow

```
Frontend: User enters path, clicks "Start Scan"
    ↓
Frontend: fetch('http://localhost:8000/scan', {method: 'POST', body: JSON.stringify({directory_path: '...'})})
    ↓
Backend: Load signatures, start traversing directory
    ↓
Backend: For each file:
  • Compute hash, check signatures
  • If threat found → yield JSON line
  • Every N files → yield progress JSON line
    ↓
Backend: Scan complete → yield final "complete" JSON line, close stream
    ↓
Frontend: Read stream line by line using response.body.getReader()
    ↓
Frontend: Update progress bar, threat list in real-time
    ↓
Stream closes: Show final report
```

---

## Error Handling

| Scenario | Backend | Frontend |
|----------|---------|----------|
| Invalid directory path | Send `{"type": "error", "error": "..."}` as JSON line, close stream | Show error, allow retry |
| Permission denied | Send error message, close stream | Show error |
| Network disconnect | Stream closes abruptly | Show "Scan interrupted" or "Connection lost" |
| Large directory timeout | Send error message after timeout | Show "Scan timeout" |

---

## Implementation Checklist

### Backend (Python + FastAPI)
- [ ] Modify `/scan` endpoint to return `StreamingResponse`
- [ ] Modify `scanner.py` to accept callback functions for progress/threat events
- [ ] Implement progress emission logic (every N files or time interval)
- [ ] Emit threat events immediately when found
- [ ] Handle errors and send error messages as JSON lines
- [ ] Test with sample directories

### Frontend (Next.js + React)
- [ ] Create `ProgressIndicator` component (progress bar + metadata)
- [ ] Update `ScanForm` to fetch `/scan` with streaming response
- [ ] Create `FilterBar` component (threat level, extension, path search)
- [ ] Update `ResultsTable` to support real-time additions and filtering
- [ ] Create streaming response parser (read NDJSON line by line)
- [ ] Update main page layout with progress + filters + results
- [ ] Handle network errors and stream interruptions
- [ ] Add loading and error states

### Testing
- [ ] Backend: Test streaming response with sample directory
- [ ] Frontend: Test stream parsing and real-time updates
- [ ] Frontend: Test all filter combinations
- [ ] End-to-end: Scan with known threats and verify filters work correctly

---

## Success Criteria

✅ Streaming response stable for 30+ second scans
✅ Progress bar updates smoothly (no jumping)
✅ Threats appear in real-time as detected via stream
✅ NDJSON stream parsing works correctly
✅ Final report matches synchronous `/scan` results
✅ Frontend handles network errors gracefully
✅ Scan can be interrupted cleanly
✅ All filters work in real-time with streaming data

---

## Tech Details

- **Backend streaming:** FastAPI `StreamingResponse` with generator function
- **Frontend parsing:** `response.body.getReader()` with `TextDecoder`
- **Message format:** NDJSON (newline-delimited JSON)
- **Encoding:** UTF-8
- **No external dependencies needed** (built-in browser APIs)

---

## Notes

- The `/scan` endpoint is now streaming by default (no backward compatibility needed)
- Progress estimate: total_files is approximate (from initial directory walk)
- All times in ISO 8601 format
- Threat objects match existing ResultsTable format
- NDJSON format ensures each event can be parsed independently
- Frontend should handle partial JSON lines gracefully
