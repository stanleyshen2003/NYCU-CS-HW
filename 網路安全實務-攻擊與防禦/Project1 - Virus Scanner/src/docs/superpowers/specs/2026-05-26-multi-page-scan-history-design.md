# Multi-Page Scan History with SQLite
**Date:** 2026-05-26
**Feature:** Dynamic scan result pages + scan history with database persistence
**Status:** Design Approved

---

## Overview

Extend the real-time streaming progress feature with multi-page architecture and SQLite-based scan history. Each scan gets a unique page (`/scan/[id]`) with persistent results, and all scans are tracked on the home page.

**Goal:** Users can scan directories, see real-time progress on dedicated result pages, filter results, and view complete scan history.

---

## Architecture

### Database Schema (SQLite)

```sql
CREATE TABLE scans (
  id TEXT PRIMARY KEY,
  directory_path TEXT NOT NULL,
  status TEXT NOT NULL,  -- 'running', 'completed', 'error'
  scan_start_time DATETIME NOT NULL,
  scan_end_time DATETIME,
  total_files_scanned INTEGER,
  threats_found INTEGER,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE threats (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  scan_id TEXT NOT NULL,
  file_path TEXT NOT NULL,
  file_size_bytes INTEGER,
  threat_level TEXT NOT NULL,  -- 'critical', 'high', 'medium', 'low', 'info'
  detection_reason TEXT,
  hash_sha256 TEXT,
  detected_timestamp DATETIME,
  FOREIGN KEY (scan_id) REFERENCES scans(id)
);

CREATE TABLE scan_summaries (
  scan_id TEXT PRIMARY KEY,
  critical_count INTEGER DEFAULT 0,
  high_count INTEGER DEFAULT 0,
  medium_count INTEGER DEFAULT 0,
  low_count INTEGER DEFAULT 0,
  info_count INTEGER DEFAULT 0,
  FOREIGN KEY (scan_id) REFERENCES scans(id)
);
```

### Backend Changes

**New Endpoints:**

1. **POST /scan** (existing, now with DB persistence)
   - Request: `{"directory_path": "..."}`
   - Response: Streaming NDJSON (same as before)
   - **Side effects:** Creates a record in `scans` table, inserts threats into `threats` table in real-time

2. **GET /scans** (new)
   - Returns list of all scans with summary metadata
   - Response:
   ```json
   {
     "scans": [
       {
         "id": "scan_abc123",
         "directory_path": "/path/to/dir",
         "status": "completed",
         "scan_start_time": "2026-05-26T10:00:00Z",
         "scan_end_time": "2026-05-26T10:00:05Z",
         "total_files_scanned": 500,
         "threats_found": 3,
         "critical_count": 1,
         "high_count": 1,
         "medium_count": 1
       }
     ]
   }
   ```

3. **GET /scan/{scan_id}** (new)
   - Returns complete scan result with all threats
   - Response: Same as the final "complete" event from `/scan` streaming

**Implementation Details:**
- Initialize SQLite database on backend startup
- Run migrations if needed
- When `/scan` is called, generate unique `scan_id` (UUID)
- Emit progress + threat events during scan
- Insert each threat into `threats` table as they're found
- Update scan status and timestamps when complete
- Keep threat data in database for permanent history

### Frontend Routes

**Route Structure:**
```
/                          - Home page (scan form + history list)
/scan/[id]                - Scan result page (progress + filters + results)
```

**Home Page (`/`):**
- Scan form: Input directory path, "Start Scan" button
- Scan history table: List of all past scans
  - Columns: Directory, Status, Time, Threats Found, Actions
  - Action: Click row to go to `/scan/[id]`
- Latest scan highlighted or linked from form

**Scan Result Page (`/scan/[id]`):**
- Shows current or completed scan result
- If scan is running: Show live progress indicator
- If scan completed: Show final results with filters
- Filters: Threat level, file extension, path search
- Back button to return to home page

### Frontend Components

**New/Updated Components:**
1. `ScanHistory` - Table showing all scans on home page
2. `ScanResultPage` - Dynamic page for each scan result
3. `ScanProgressPage` - Progress display during active scan (same as before, but on dedicated page)
4. `HistoryTable` - List of past scans with links

**Data Flow:**
```
Home Page
    ↓
User enters path → POST /scan
    ↓
Server returns scan_id
    ↓
Frontend redirects to /scan/[id]
    ↓
/scan/[id] page fetches scan progress stream
    ↓
Shows real-time progress + results
    ↓
When user goes back to home (/), list updated with new scan
```

---

## Database Initialization

**Backend startup:**
- Check if SQLite database exists
- If not, run migrations to create tables
- Keep database file at `backend/sentinel.db` (or `.env` configurable)

---

## API Sequence

```
1. User on home page clicks "Start Scan"
   → POST /scan with {"directory_path": "..."}

2. Backend generates scan_id, creates scans record with status='running'
   → Returns scan_id immediately

3. Frontend receives scan_id, redirects to /scan/[id]

4. /scan/[id] page fetches streaming response from /scan
   → Shows live progress + threats

5. Backend emits progress + threat events
   → Each threat is saved to threats table

6. When scan completes, backend sends final "complete" event
   → Updates scans record with status='completed', timestamps, counts

7. Frontend closes stream, shows final results

8. User can filter results, go back home, see scan in history
```

---

## Filter Implementation

**Filters on /scan/[id]:**
- Threat level: `All` / `Critical` / `High` / `Medium` / `Low` / `Info`
- File extension: Text input (e.g., `.exe`, `.dll`)
- File path: Substring search

**Implementation:**
- All threat data kept in frontend state
- Filters applied client-side (no API calls)
- Filters work in real-time as user types

---

## Error Handling

| Scenario | Handling |
|----------|----------|
| Scan fails | Set status='error' in DB, show error on page |
| Network disconnect | Stream closes, show "Scan interrupted" message |
| Invalid directory | Backend returns error in stream |
| Database error | Log error, graceful degradation (scan still works, just not persistent) |

---

## Implementation Checklist

### Backend
- [ ] Add SQLite dependency to `pyproject.toml`
- [ ] Create database schema and migration script
- [ ] Implement database initialization on startup
- [ ] Modify `/scan` endpoint to generate scan_id and create record
- [ ] Modify `/scan` streaming to save threats to database
- [ ] Update scan status when complete
- [ ] Implement `GET /scans` endpoint
- [ ] Implement `GET /scan/{scan_id}` endpoint
- [ ] Test database persistence

### Frontend
- [ ] Update routing: Add `/scan/[id]` dynamic route
- [ ] Create `ScanResultPage` component for `/scan/[id]`
- [ ] Create `ScanHistory` component for home page
- [ ] Update home page to show scan history
- [ ] Modify scan form to redirect to `/scan/[id]` after starting scan
- [ ] Implement progress indicator (reuse from streaming design)
- [ ] Implement filter bar
- [ ] Test all routes and filters

### Testing
- [ ] Backend: Test database creation and migrations
- [ ] Backend: Test `/scans` and `/scan/{id}` endpoints
- [ ] Frontend: Test navigation between home and scan pages
- [ ] End-to-end: Scan, check history, view old scans

---

## Success Criteria

✅ Scans are persisted in SQLite database
✅ Each scan has unique ID and dedicated page `/scan/[id]`
✅ Scan history visible on home page
✅ Filtering works on result pages
✅ Navigation between home and result pages works smoothly
✅ Old scans can be viewed from history

---

## Tech Stack

- **Backend:** Python, FastAPI, SQLite (built-in, no external DB)
- **Frontend:** Next.js 14+ with App Router, dynamic routes `[id]`
- **Database:** SQLite (file-based, lightweight)

---

## Notes

- Scan ID: Use UUID for uniqueness (e.g., `uuid.uuid4()`)
- Database file: Keep in `backend/sentinel.db` for simplicity
- No external database server needed (SQLite is perfect for this scale)
- Consider adding pagination to scan history if it grows large
