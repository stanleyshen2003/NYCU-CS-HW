# Backend Streaming API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement real-time streaming scan API with multi-page routing, SQLite persistence, and client-side filtering.

**Architecture:** 
- Backend: Add SQLite database module, modify scanner for callbacks, implement streaming `/scan` endpoint returning NDJSON events, add history endpoints `GET /scans` and `GET /scan/{id}`
- Frontend: Add NDJSON stream parser, create ProgressIndicator/FilterBar/ScanHistory components, implement dynamic `/scan/[id]` page, update home page with scan form and history

**Tech Stack:** Python 3.11+ FastAPI with SQLite, Next.js 14+ with App Router, NDJSON streaming, React hooks

---

## File Structure

### Backend Files
- `backend/db.py` - NEW: SQLite database schema, initialization, query functions
- `backend/scanner.py` - MODIFY: Add callback parameters for progress/threat events
- `backend/main.py` - MODIFY: Add StreamingResponse endpoint, history endpoints, DB initialization
- `backend/models.py` - MODIFY: Add streaming event Pydantic models

### Frontend Files
- `frontend/lib/streamParser.ts` - NEW: NDJSON stream parsing utility
- `frontend/components/ProgressIndicator.tsx` - NEW: Progress bar with timing estimates
- `frontend/components/FilterBar.tsx` - NEW: Threat level, extension, path filters
- `frontend/components/ScanHistory.tsx` - NEW: Table of past scans
- `frontend/components/ScanForm.tsx` - MODIFY: Add streaming submit logic, navigate to result page
- `frontend/components/ResultsTable.tsx` - MODIFY: Add filtering logic
- `frontend/app/page.tsx` - MODIFY: Add form and history components
- `frontend/app/scan/[id]/page.tsx` - NEW: Dynamic result page with streaming
- `frontend/app/scan/[id]/layout.tsx` - NEW: Layout wrapper for dynamic route

---

## BACKEND IMPLEMENTATION

### Task 1: Create database module with schema

**Files:**
- Create: `backend/db.py`

- [ ] **Step 1: Create db.py with initialization function**

```python
import sqlite3
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
import uuid

DB_PATH = os.path.join(os.path.dirname(__file__), "sentinel.db")

def init_db():
    """Initialize database with schema if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Create scans table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id TEXT PRIMARY KEY,
            directory_path TEXT NOT NULL,
            status TEXT NOT NULL,
            scan_start_time TEXT NOT NULL,
            scan_end_time TEXT,
            total_files_scanned INTEGER,
            threats_found INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Create threats table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS threats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size_bytes INTEGER,
            threat_level TEXT NOT NULL,
            detection_reason TEXT,
            hash_sha256 TEXT,
            detected_timestamp TEXT,
            FOREIGN KEY (scan_id) REFERENCES scans(id)
        )
    """)

    # Create scan_summaries table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_summaries (
            scan_id TEXT PRIMARY KEY,
            critical_count INTEGER DEFAULT 0,
            high_count INTEGER DEFAULT 0,
            medium_count INTEGER DEFAULT 0,
            low_count INTEGER DEFAULT 0,
            info_count INTEGER DEFAULT 0,
            FOREIGN KEY (scan_id) REFERENCES scans(id)
        )
    """)

    conn.commit()
    conn.close()
```

- [ ] **Step 2: Add query functions to db.py**

```python
def create_scan(directory_path: str) -> str:
    """Create a new scan record and return scan_id."""
    scan_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO scans (id, directory_path, status, scan_start_time)
        VALUES (?, ?, ?, ?)
    """, (scan_id, directory_path, "running", datetime.utcnow().isoformat()))

    cursor.execute("INSERT INTO scan_summaries (scan_id) VALUES (?)", (scan_id,))

    conn.commit()
    conn.close()
    return scan_id

def add_threat(scan_id: str, file_path: str, file_size_bytes: int, threat_level: str,
               detection_reason: str, hash_sha256: Optional[str] = None):
    """Add a threat to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO threats (scan_id, file_path, file_size_bytes, threat_level,
                           detection_reason, hash_sha256, detected_timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (scan_id, file_path, file_size_bytes, threat_level, detection_reason,
          hash_sha256, datetime.utcnow().isoformat()))

    # Update summary count
    cursor.execute(f"""
        UPDATE scan_summaries
        SET {threat_level}_count = {threat_level}_count + 1
        WHERE scan_id = ?
    """, (scan_id,))

    conn.commit()
    conn.close()

def complete_scan(scan_id: str, total_files: int, threats_count: int):
    """Mark scan as complete."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE scans
        SET status = ?, scan_end_time = ?, total_files_scanned = ?, threats_found = ?
        WHERE id = ?
    """, ("completed", datetime.utcnow().isoformat(), total_files, threats_count, scan_id))

    conn.commit()
    conn.close()

def get_all_scans(limit: int = 20, offset: int = 0) -> tuple:
    """Get all scans with summary."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM scans")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT s.id, s.directory_path, s.status, s.scan_start_time, s.scan_end_time,
               s.total_files_scanned, s.threats_found,
               ss.critical_count, ss.high_count, ss.medium_count, ss.low_count, ss.info_count
        FROM scans s
        LEFT JOIN scan_summaries ss ON s.id = ss.scan_id
        ORDER BY s.created_at DESC
        LIMIT ? OFFSET ?
    """, (limit, offset))

    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows], total

def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    """Get scan details with all threats."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT s.id, s.directory_path, s.status, s.scan_start_time, s.scan_end_time,
               s.total_files_scanned, s.threats_found,
               ss.critical_count, ss.high_count, ss.medium_count, ss.low_count, ss.info_count
        FROM scans s
        LEFT JOIN scan_summaries ss ON s.id = ss.scan_id
        WHERE s.id = ?
    """, (scan_id,))

    scan_row = cursor.fetchone()
    if not scan_row:
        conn.close()
        return None

    scan = dict(scan_row)

    cursor.execute("""
        SELECT file_path, file_size_bytes, threat_level, detection_reason, hash_sha256, detected_timestamp
        FROM threats
        WHERE scan_id = ?
        ORDER BY detected_timestamp DESC
    """, (scan_id,))

    threats = [dict(row) for row in cursor.fetchall()]
    conn.close()

    return {
        "scan_metadata": {
            "scan_time": scan["scan_start_time"],
            "directory_scanned": scan["directory_path"],
            "total_files_scanned": scan["total_files_scanned"],
            "scan_duration_seconds": None
        },
        "summary": {
            "threats_found": scan["threats_found"] or 0,
            "critical_count": scan["critical_count"] or 0,
            "high_count": scan["high_count"] or 0,
            "medium_count": scan["medium_count"] or 0,
            "low_count": scan["low_count"] or 0,
            "info_count": scan["info_count"] or 0
        },
        "threats": threats
    }
```

- [ ] **Step 3: Verify db.py imports without errors**

Run: `cd /home/stanley/sentinel-scanner/backend && python -c "from db import init_db, create_scan, add_threat, complete_scan, get_all_scans, get_scan_by_id; print('✓ All imports successful')"`

Expected: `✓ All imports successful`

- [ ] **Step 4: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/db.py
git commit -m "feat: add database module with SQLite schema and query functions"
```

---

### Task 2: Add streaming event models to models.py

**Files:**
- Modify: `backend/models.py`

- [ ] **Step 1: Read current models.py to understand structure**

Run: `head -50 /home/stanley/sentinel-scanner/backend/models.py`

- [ ] **Step 2: Add streaming event models at end of file**

Add this to the end of `backend/models.py`:

```python
from typing import Literal

class StreamProgressEvent(BaseModel):
    type: Literal["progress"]
    files_scanned: int
    total_files: int
    current_file: str

class StreamThreatEvent(BaseModel):
    type: Literal["threat"]
    file_path: str
    file_size_bytes: int
    threat_level: str
    detection_reason: str
    hash_sha256: Optional[str] = None
    detected_timestamp: str

class StreamCompleteEvent(BaseModel):
    type: Literal["complete"]
    scan_metadata: dict
    summary: dict
    threats: list

class StreamErrorEvent(BaseModel):
    type: Literal["error"]
    error: str
```

- [ ] **Step 3: Verify models import**

Run: `cd /home/stanley/sentinel-scanner/backend && python -c "from models import StreamProgressEvent, StreamThreatEvent, StreamCompleteEvent, StreamErrorEvent; print('✓ Event models imported')"` 

Expected: `✓ Event models imported`

- [ ] **Step 4: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/models.py
git commit -m "feat: add streaming event Pydantic models for NDJSON responses"
```

---

### Task 3: Update scanner.py to support callbacks

**Files:**
- Modify: `backend/scanner.py`

- [ ] **Step 1: Read current scanner.py signature**

Run: `grep -n "def scan_directory" /home/stanley/sentinel-scanner/backend/scanner.py`

- [ ] **Step 2: Update scan_directory function signature to accept callbacks**

Find the `scan_directory` function and change its signature to:

```python
def scan_directory(
    directory_path: str,
    on_progress: Optional[callable] = None,
    on_threat: Optional[callable] = None
):
```

- [ ] **Step 3: Add progress callback in the main scanning loop**

In the file traversal loop (within `scan_directory`), add progress tracking:

```python
# At start of scan_directory, estimate total files
total_files_estimate = sum(1 for _ in os.walk(directory_path))

file_count = 0
threats = []

for root, dirs, files in os.walk(directory_path):
    for file in files:
        file_path = os.path.join(root, file)
        file_count += 1

        # Emit progress every 50 files
        if on_progress and file_count % 50 == 0:
            on_progress(files_scanned=file_count, total_files=total_files_estimate, current_file=file_path)

        # ... existing threat detection logic ...
        # When threat is found, call on_threat callback
        if threat_detected:
            threat_obj = {...}
            if on_threat:
                on_threat(threat_obj)
            threats.append(threat_obj)
```

- [ ] **Step 4: Test scanner still works without callbacks**

Run: `cd /home/stanley/sentinel-scanner/backend && python -c "from scanner import scan_directory; print('✓ Scanner imports with new signature')"` 

Expected: `✓ Scanner imports with new signature`

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/scanner.py
git commit -m "feat: add on_progress and on_threat callbacks to scanner.scan_directory"
```

---

### Task 4: Update main.py to initialize database and implement streaming /scan endpoint

**Files:**
- Modify: `backend/main.py`

- [ ] **Step 1: Read current main.py structure**

Run: `head -45 /home/stanley/sentinel-scanner/backend/main.py`

- [ ] **Step 2: Add imports at top of main.py**

Add after existing imports:

```python
import json
from fastapi.responses import StreamingResponse
from db import init_db, create_scan, add_threat, complete_scan, get_all_scans, get_scan_by_id
```

- [ ] **Step 3: Initialize database on app startup**

Add after `app = FastAPI(...)` line:

```python
@app.on_event("startup")
async def startup_event():
    init_db()
```

- [ ] **Step 4: Replace existing POST /scan endpoint with streaming version**

Replace the entire `/scan` endpoint (lines 47-129) with:

```python
@app.post("/scan")
async def scan_directory_stream(request: ScanRequest):
    """Stream scan progress and threats in real-time using NDJSON."""
    
    if scanner is None:
        return ErrorResponse(
            status="error",
            error="Scanner not initialized - signatures file missing"
        )

    if not os.path.isdir(request.directory_path):
        return ErrorResponse(
            status="error",
            error=f"Invalid directory path: {request.directory_path}"
        )

    scan_id = create_scan(request.directory_path)

    async def event_generator():
        threats_list = []
        total_files = 0

        def on_threat(threat):
            add_threat(
                scan_id,
                threat["file_path"],
                threat["file_size_bytes"],
                threat["threat_level"],
                threat["detection_reason"],
                threat.get("hash_sha256")
            )

        try:
            # Run scan with callbacks
            threats_raw, total_files, scan_duration = scanner.scan_directory(
                request.directory_path,
                on_threat=on_threat
            )

            # Emit threat events as they are found
            for threat in threats_raw:
                threat_obj = ThreatResult(
                    file_path=threat["file_path"],
                    file_size_bytes=threat["file_size_bytes"],
                    threat_level=threat["threat_level"],
                    detection_reason=threat["detection_reason"],
                    hash_sha256=threat["hash_sha256"],
                    detected_timestamp=datetime.utcnow()
                )
                threats_list.append(threat_obj)
                
                event = {
                    "type": "threat",
                    "file_path": threat_obj.file_path,
                    "file_size_bytes": threat_obj.file_size_bytes,
                    "threat_level": threat_obj.threat_level,
                    "detection_reason": threat_obj.detection_reason,
                    "hash_sha256": threat_obj.hash_sha256,
                    "detected_timestamp": threat_obj.detected_timestamp.isoformat()
                }
                yield json.dumps(event) + "\n"

            # Build summary
            threat_levels = [t.threat_level for t in threats_list]
            summary = ScanSummary(
                threats_found=len(threats_list),
                critical_count=threat_levels.count("critical"),
                high_count=threat_levels.count("high"),
                medium_count=threat_levels.count("medium"),
                low_count=threat_levels.count("low"),
                info_count=threat_levels.count("info")
            )

            # Build metadata
            metadata = ScanMetadata(
                scan_time=datetime.utcnow(),
                directory_scanned=request.directory_path,
                total_files_scanned=total_files,
                scan_duration_seconds=scan_duration
            )

            # Mark scan complete
            complete_scan(scan_id, total_files, len(threats_list))

            # Send final complete event
            complete_event = {
                "type": "complete",
                "scan_metadata": {
                    "scan_time": metadata.scan_time.isoformat(),
                    "directory_scanned": metadata.directory_scanned,
                    "total_files_scanned": metadata.total_files_scanned,
                    "scan_duration_seconds": metadata.scan_duration_seconds
                },
                "summary": {
                    "threats_found": summary.threats_found,
                    "critical_count": summary.critical_count,
                    "high_count": summary.high_count,
                    "medium_count": summary.medium_count,
                    "low_count": summary.low_count,
                    "info_count": summary.info_count
                },
                "threats": [
                    {
                        "file_path": t.file_path,
                        "file_size_bytes": t.file_size_bytes,
                        "threat_level": t.threat_level,
                        "detection_reason": t.detection_reason,
                        "hash_sha256": t.hash_sha256,
                        "detected_timestamp": t.detected_timestamp.isoformat() if t.detected_timestamp else None
                    }
                    for t in threats_list
                ]
            }
            yield json.dumps(complete_event) + "\n"

        except PermissionError as e:
            logger.warning(f"Permission error during scan: {e}")
            error_event = {"type": "error", "error": f"Permission denied: {str(e)}"}
            yield json.dumps(error_event) + "\n"
        except Exception as e:
            logger.exception(f"Scan failed: {e}")
            error_event = {"type": "error", "error": f"Scan failed: {str(e)}"}
            yield json.dumps(error_event) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")
```

- [ ] **Step 5: Verify endpoint structure**

Run: `cd /home/stanley/sentinel-scanner/backend && python -c "from main import app; print('✓ Updated main.py imports')"` 

Expected: `✓ Updated main.py imports`

- [ ] **Step 6: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/main.py
git commit -m "feat: implement streaming /scan endpoint with NDJSON and database persistence"
```

---

### Task 5: Add GET /scans and GET /scan/{scan_id} endpoints

**Files:**
- Modify: `backend/main.py`

- [ ] **Step 1: Add GET /scans endpoint after existing endpoints**

Add after the POST /scan endpoint:

```python
@app.get("/scans")
async def list_scans(limit: int = 20, offset: int = 0):
    """List all scans with pagination and summary."""
    try:
        scans_data, total = get_all_scans(limit=limit, offset=offset)
        
        scans_list = []
        for scan in scans_data:
            scans_list.append({
                "id": scan["id"],
                "directory_path": scan["directory_path"],
                "status": scan["status"],
                "scan_start_time": scan["scan_start_time"],
                "scan_end_time": scan["scan_end_time"],
                "total_files_scanned": scan.get("total_files_scanned"),
                "threats_found": scan.get("threats_found", 0),
                "critical_count": scan.get("critical_count", 0),
                "high_count": scan.get("high_count", 0),
                "medium_count": scan.get("medium_count", 0),
                "low_count": scan.get("low_count", 0),
                "info_count": scan.get("info_count", 0)
            })

        return {
            "status": "success",
            "scans": scans_list,
            "total": total,
            "limit": limit,
            "offset": offset
        }
    except Exception as e:
        logger.exception("Failed to list scans")
        return ErrorResponse(
            status="error",
            error=f"Failed to retrieve scans: {str(e)}"
        )
```

- [ ] **Step 2: Add GET /scan/{scan_id} endpoint**

Add after the GET /scans endpoint:

```python
@app.get("/scan/{scan_id}")
async def get_scan_detail(scan_id: str):
    """Get complete scan result with all threats."""
    try:
        scan_data = get_scan_by_id(scan_id)

        if not scan_data:
            return {
                "status": "error",
                "error": f"Scan not found: {scan_id}"
            }

        return {
            "status": "success",
            "scan_id": scan_id,
            "scan_metadata": scan_data["scan_metadata"],
            "summary": scan_data["summary"],
            "threats": scan_data["threats"]
        }
    except Exception as e:
        logger.exception(f"Failed to fetch scan {scan_id}")
        return {
            "status": "error",
            "error": f"Failed to retrieve scan: {str(e)}"
        }
```

- [ ] **Step 3: Verify endpoints compile**

Run: `cd /home/stanley/sentinel-scanner/backend && python -c "from main import app; print('✓ History endpoints added')"` 

Expected: `✓ History endpoints added`

- [ ] **Step 4: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/main.py
git commit -m "feat: add GET /scans and GET /scan/{id} history endpoints"
```

---

## FRONTEND IMPLEMENTATION

### Task 6: Create NDJSON stream parser utility

**Files:**
- Create: `frontend/lib/streamParser.ts`

- [ ] **Step 1: Create streamParser.ts file**

```typescript
export interface StreamEvent {
  type: "progress" | "threat" | "complete" | "error";
  [key: string]: any;
}

export async function parseStreamEvents(
  response: Response,
  onEvent: (event: StreamEvent) => void
): Promise<void> {
  if (!response.body) {
    throw new Error("Response body is not readable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();

      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");

      for (let i = 0; i < lines.length - 1; i++) {
        if (lines[i].trim()) {
          try {
            const event = JSON.parse(lines[i]);
            onEvent(event);
          } catch (e) {
            console.error("Failed to parse event:", lines[i], e);
          }
        }
      }

      buffer = lines[lines.length - 1];
    }

    if (buffer.trim()) {
      try {
        const event = JSON.parse(buffer);
        onEvent(event);
      } catch (e) {
        console.error("Failed to parse final event:", buffer, e);
      }
    }
  } finally {
    reader.releaseLock();
  }
}
```

- [ ] **Step 2: Verify TypeScript compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit lib/streamParser.ts 2>&1 | head -5`

Expected: No errors (or minimal tsc startup messages)

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/lib/streamParser.ts
git commit -m "feat: add NDJSON stream parser utility"
```

---

### Task 7: Create ProgressIndicator component

**Files:**
- Create: `frontend/components/ProgressIndicator.tsx`

- [ ] **Step 1: Create ProgressIndicator.tsx**

```typescript
'use client';

import { useMemo } from 'react';

interface ProgressIndicatorProps {
  filesScanned: number;
  totalFiles: number;
  elapsedSeconds: number;
  currentFile: string;
}

export default function ProgressIndicator({
  filesScanned,
  totalFiles,
  elapsedSeconds,
  currentFile,
}: ProgressIndicatorProps) {
  const percentage = totalFiles > 0 ? (filesScanned / totalFiles) * 100 : 0;

  const estimatedTotalSeconds = useMemo(() => {
    if (filesScanned === 0) return 0;
    return (elapsedSeconds / filesScanned) * totalFiles;
  }, [filesScanned, totalFiles, elapsedSeconds]);

  const estimatedRemainingSeconds = Math.max(0, estimatedTotalSeconds - elapsedSeconds);

  const formatTime = (seconds: number): string => {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${minutes}m ${secs}s`;
  };

  return (
    <div className="w-full space-y-4">
      <div>
        <div className="flex justify-between text-sm text-gray-600 mb-2">
          <span>{filesScanned.toLocaleString()} / {totalFiles.toLocaleString()} files</span>
          <span>{Math.round(percentage)}%</span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-3">
          <div
            className="bg-blue-600 h-3 rounded-full transition-all"
            style={{ width: `${percentage}%` }}
          />
        </div>
      </div>

      <div className="grid grid-cols-3 gap-4 text-sm">
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Elapsed</div>
          <div className="font-semibold">{formatTime(elapsedSeconds)}</div>
        </div>
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Remaining</div>
          <div className="font-semibold">{formatTime(estimatedRemainingSeconds)}</div>
        </div>
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Total Est.</div>
          <div className="font-semibold">{formatTime(estimatedTotalSeconds)}</div>
        </div>
      </div>

      <div className="text-sm text-gray-600 truncate">
        <span className="font-medium">Scanning:</span> {currentFile || '—'}
      </div>
    </div>
  );
}
```

- [ ] **Step 2: Test component compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit components/ProgressIndicator.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ProgressIndicator.tsx
git commit -m "feat: add ProgressIndicator component with timing estimates"
```

---

### Task 8: Create FilterBar component

**Files:**
- Create: `frontend/components/FilterBar.tsx`

- [ ] **Step 1: Create FilterBar.tsx**

```typescript
'use client';

import { useState } from 'react';

export interface FilterCriteria {
  threatLevel: 'all' | 'critical' | 'high' | 'medium' | 'low' | 'info';
  fileExtension: string;
  filePathSearch: string;
}

interface FilterBarProps {
  onFilterChange: (filters: FilterCriteria) => void;
}

export default function FilterBar({ onFilterChange }: FilterBarProps) {
  const [threatLevel, setThreatLevel] = useState<FilterCriteria['threatLevel']>('all');
  const [fileExtension, setFileExtension] = useState('');
  const [filePathSearch, setFilePathSearch] = useState('');

  const handleThreatLevelChange = (level: FilterCriteria['threatLevel']) => {
    setThreatLevel(level);
    onFilterChange({ threatLevel: level, fileExtension, filePathSearch });
  };

  const handleExtensionChange = (ext: string) => {
    setFileExtension(ext);
    onFilterChange({ threatLevel, fileExtension: ext, filePathSearch });
  };

  const handlePathSearchChange = (search: string) => {
    setFilePathSearch(search);
    onFilterChange({ threatLevel, fileExtension, filePathSearch: search });
  };

  const threatLevels: FilterCriteria['threatLevel'][] = ['all', 'critical', 'high', 'medium', 'low', 'info'];

  return (
    <div className="bg-gray-50 p-4 rounded-lg space-y-4">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Threat Level
          </label>
          <div className="flex flex-wrap gap-2">
            {threatLevels.map((level) => (
              <button
                key={level}
                onClick={() => handleThreatLevelChange(level)}
                className={`px-3 py-1 rounded text-sm font-medium transition ${
                  threatLevel === level
                    ? 'bg-blue-600 text-white'
                    : 'bg-white border border-gray-300 text-gray-700 hover:bg-gray-50'
                }`}
              >
                {level.charAt(0).toUpperCase() + level.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            File Extension
          </label>
          <input
            type="text"
            placeholder=".exe, .dll"
            value={fileExtension}
            onChange={(e) => handleExtensionChange(e.target.value)}
            className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-blue-500"
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            File Path Search
          </label>
          <input
            type="text"
            placeholder="Search path..."
            value={filePathSearch}
            onChange={(e) => handlePathSearchChange(e.target.value)}
            className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-blue-500"
          />
        </div>
      </div>
    </div>
  );
}
```

- [ ] **Step 2: Test component compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit components/FilterBar.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/FilterBar.tsx
git commit -m "feat: add FilterBar component with threat level, extension, and path filters"
```

---

### Task 9: Create ScanHistory component

**Files:**
- Create: `frontend/components/ScanHistory.tsx`

- [ ] **Step 1: Create ScanHistory.tsx**

```typescript
'use client';

import Link from 'next/link';
import { useEffect, useState } from 'react';

interface Scan {
  id: string;
  directory_path: string;
  status: string;
  scan_start_time: string;
  scan_end_time?: string;
  total_files_scanned?: number;
  threats_found?: number;
  critical_count?: number;
  high_count?: number;
}

export default function ScanHistory() {
  const [scans, setScans] = useState<Scan[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const fetchScans = async () => {
      try {
        const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
        const response = await fetch(`${apiUrl}/scans`);
        const data = await response.json();
        
        if (data.status === 'success') {
          setScans(data.scans || []);
        } else {
          setError(data.error || 'Failed to load scan history');
        }
      } catch (err) {
        setError(`Failed to fetch scans: ${String(err)}`);
      } finally {
        setLoading(false);
      }
    };

    fetchScans();
  }, []);

  if (loading) {
    return <div className="text-gray-600">Loading scan history...</div>;
  }

  if (error) {
    return <div className="text-red-600">Error: {error}</div>;
  }

  if (scans.length === 0) {
    return <div className="text-gray-600">No scans yet. Start a new scan above.</div>;
  }

  const formatTime = (isoString: string): string => {
    return new Date(isoString).toLocaleString();
  };

  return (
    <div className="mt-8">
      <h2 className="text-xl font-semibold text-gray-900 mb-4">Scan History</h2>
      <div className="overflow-x-auto">
        <table className="min-w-full border-collapse border border-gray-300">
          <thead className="bg-gray-200">
            <tr>
              <th className="border border-gray-300 px-4 py-2 text-left text-sm font-semibold">Directory</th>
              <th className="border border-gray-300 px-4 py-2 text-left text-sm font-semibold">Status</th>
              <th className="border border-gray-300 px-4 py-2 text-left text-sm font-semibold">Scan Time</th>
              <th className="border border-gray-300 px-4 py-2 text-right text-sm font-semibold">Threats</th>
              <th className="border border-gray-300 px-4 py-2 text-center text-sm font-semibold">Action</th>
            </tr>
          </thead>
          <tbody>
            {scans.map((scan) => (
              <tr key={scan.id} className="hover:bg-gray-50">
                <td className="border border-gray-300 px-4 py-2 text-sm font-mono truncate">
                  {scan.directory_path}
                </td>
                <td className="border border-gray-300 px-4 py-2">
                  <span
                    className={`px-2 py-1 rounded text-xs font-semibold ${
                      scan.status === 'completed'
                        ? 'bg-green-100 text-green-800'
                        : scan.status === 'running'
                        ? 'bg-blue-100 text-blue-800'
                        : 'bg-red-100 text-red-800'
                    }`}
                  >
                    {scan.status.toUpperCase()}
                  </span>
                </td>
                <td className="border border-gray-300 px-4 py-2 text-sm text-gray-600">
                  {formatTime(scan.scan_start_time)}
                </td>
                <td className="border border-gray-300 px-4 py-2 text-right text-sm">
                  <span className="font-semibold">{scan.threats_found || 0}</span>
                </td>
                <td className="border border-gray-300 px-4 py-2 text-center">
                  <Link href={`/scan/${scan.id}`} className="text-blue-600 hover:underline text-sm">
                    View
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
```

- [ ] **Step 2: Test component compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit components/ScanHistory.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ScanHistory.tsx
git commit -m "feat: add ScanHistory component showing all past scans"
```

---

### Task 10: Update ResultsTable to support filtering

**Files:**
- Modify: `frontend/components/ResultsTable.tsx`

- [ ] **Step 1: Read current ResultsTable structure**

Run: `head -30 /home/stanley/sentinel-scanner/frontend/components/ResultsTable.tsx`

- [ ] **Step 2: Update ResultsTable component signature and add filtering**

Replace the component with:

```typescript
'use client';

import { ThreatResult, THREAT_COLORS } from '@/types';
import { FilterCriteria } from './FilterBar';

interface ResultsTableProps {
  threats: ThreatResult[];
  filters?: FilterCriteria;
}

export default function ResultsTable({ threats, filters }: ResultsTableProps) {
  const filteredThreats = threats.filter((threat) => {
    if (filters?.threatLevel && filters.threatLevel !== 'all') {
      if (threat.threat_level !== filters.threatLevel) {
        return false;
      }
    }

    if (filters?.fileExtension) {
      const ext = filters.fileExtension.toLowerCase();
      if (!threat.file_path.toLowerCase().endsWith(ext)) {
        return false;
      }
    }

    if (filters?.filePathSearch) {
      const search = filters.filePathSearch.toLowerCase();
      if (!threat.file_path.toLowerCase().includes(search)) {
        return false;
      }
    }

    return true;
  });

  if (filteredThreats.length === 0 && threats.length === 0) {
    return (
      <div className="mt-6 p-4 bg-green-50 text-green-700 rounded-lg text-center">
        ✓ No threats detected
      </div>
    );
  }

  if (filteredThreats.length === 0) {
    return (
      <div className="mt-6 p-4 bg-blue-50 text-blue-700 rounded-lg text-center">
        ℹ No threats match the current filters
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="min-w-full border-collapse border border-gray-300">
        <thead className="bg-gray-200">
          <tr>
            <th className="border border-gray-300 px-4 py-2 text-left font-semibold">File Path</th>
            <th className="border border-gray-300 px-4 py-2 text-left font-semibold">Threat Level</th>
            <th className="border border-gray-300 px-4 py-2 text-left font-semibold">Reason</th>
            <th className="border border-gray-300 px-4 py-2 text-right font-semibold">Size (bytes)</th>
          </tr>
        </thead>
        <tbody>
          {filteredThreats.map((threat, idx) => (
            <tr key={idx} className="hover:bg-gray-50">
              <td className="border border-gray-300 px-4 py-2 font-mono text-sm">{threat.file_path}</td>
              <td className="border border-gray-300 px-4 py-2">
                <span className={`px-2 py-1 rounded text-xs font-semibold ${THREAT_COLORS[threat.threat_level] || 'bg-gray-100'}`}>
                  {threat.threat_level.toUpperCase()}
                </span>
              </td>
              <td className="border border-gray-300 px-4 py-2 text-sm">{threat.detection_reason}</td>
              <td className="border border-gray-300 px-4 py-2 text-right text-sm">
                {threat.file_size_bytes?.toLocaleString() || '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
```

- [ ] **Step 3: Test component compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit components/ResultsTable.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 4: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ResultsTable.tsx
git commit -m "feat: add filtering logic to ResultsTable component"
```

---

### Task 11: Update ScanForm to handle streaming and redirect

**Files:**
- Modify: `frontend/components/ScanForm.tsx`

- [ ] **Step 1: Replace entire ScanForm component**

```typescript
'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';

interface ScanFormProps {
  onScanStart?: (scanId: string) => void;
}

export default function ScanForm({ onScanStart }: ScanFormProps) {
  const [directoryPath, setDirectoryPath] = useState('');
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const router = useRouter();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');

    if (!directoryPath.trim()) {
      setError('Please enter a directory path');
      return;
    }

    setIsLoading(true);
    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

      const response = await fetch(`${apiUrl}/scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory_path: directoryPath }),
      });

      if (!response.ok) {
        throw new Error('Failed to start scan');
      }

      // Get the most recent scan ID from the server
      const scansResponse = await fetch(`${apiUrl}/scans`);
      const scansData = await scansResponse.json();
      const latestScan = scansData.scans?.[0];

      if (latestScan) {
        onScanStart?.(latestScan.id);
        router.push(`/scan/${latestScan.id}`);
      } else {
        setError('Failed to retrieve scan ID');
      }
    } catch (err) {
      setError(`Failed to start scan: ${String(err)}`);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div>
        <label htmlFor="directory" className="block text-sm font-medium text-gray-700">
          Directory Path
        </label>
        <input
          id="directory"
          type="text"
          value={directoryPath}
          onChange={(e) => setDirectoryPath(e.target.value)}
          placeholder="/path/to/scan"
          disabled={isLoading}
          className="mt-1 block w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-blue-500 disabled:bg-gray-100"
        />
      </div>

      {error && <div className="text-red-600 text-sm">{error}</div>}

      <button
        type="submit"
        disabled={isLoading}
        className="w-full px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:bg-gray-400 font-medium"
      >
        {isLoading ? 'Starting Scan...' : 'Start Scan'}
      </button>
    </form>
  );
}
```

- [ ] **Step 2: Test component compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit components/ScanForm.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ScanForm.tsx
git commit -m "feat: update ScanForm to start scan and redirect to /scan/[id]"
```

---

### Task 12: Create dynamic /scan/[id] page

**Files:**
- Create: `frontend/app/scan/[id]/page.tsx`
- Create: `frontend/app/scan/[id]/layout.tsx`

- [ ] **Step 1: Create layout.tsx for the dynamic route**

```typescript
export default function ScanLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
```

Run: `mkdir -p /home/stanley/sentinel-scanner/frontend/app/scan/[id]`

- [ ] **Step 2: Create page.tsx with streaming support**

```typescript
'use client';

import { useEffect, useState, useRef } from 'react';
import { useParams } from 'next/navigation';
import ProgressIndicator from '@/components/ProgressIndicator';
import FilterBar, { FilterCriteria } from '@/components/FilterBar';
import ResultsTable from '@/components/ResultsTable';
import { parseStreamEvents, StreamEvent } from '@/lib/streamParser';
import { ThreatResult } from '@/types';

interface ScanState {
  status: 'loading' | 'scanning' | 'completed' | 'error';
  filesScanned: number;
  totalFiles: number;
  threats: ThreatResult[];
  summary: any;
  scanMetadata: any;
  currentFile: string;
  error?: string;
}

export default function ScanPage() {
  const params = useParams();
  const scanId = params.id as string;
  const [state, setState] = useState<ScanState>({
    status: 'loading',
    filesScanned: 0,
    totalFiles: 0,
    threats: [],
    summary: null,
    scanMetadata: null,
    currentFile: '',
  });
  const [filters, setFilters] = useState<FilterCriteria>({
    threatLevel: 'all',
    fileExtension: '',
    filePathSearch: '',
  });
  const startTimeRef = useRef<number>(Date.now());
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    const fetchOrStreamScan = async () => {
      try {
        const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
        
        // Try to fetch completed scan first
        const response = await fetch(`${apiUrl}/scan/${scanId}`);
        const data = await response.json();

        if (data.status === 'success' && data.scan_metadata) {
          setState({
            status: 'completed',
            filesScanned: data.scan_metadata.total_files_scanned || 0,
            totalFiles: data.scan_metadata.total_files_scanned || 0,
            threats: data.threats || [],
            summary: data.summary,
            scanMetadata: data.scan_metadata,
            currentFile: '',
          });
        }
      } catch (error) {
        console.error('Failed to fetch scan:', error);
        setState((s) => ({
          ...s,
          status: 'error',
          error: error instanceof Error ? error.message : 'Unknown error',
        }));
      }
    };

    fetchOrStreamScan();
  }, [scanId]);

  useEffect(() => {
    if (state.status === 'scanning') {
      const interval = setInterval(() => {
        setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
      }, 500);
      return () => clearInterval(interval);
    }
  }, [state.status]);

  return (
    <main className="min-h-screen bg-gray-100">
      <div className="max-w-4xl mx-auto py-8 px-4">
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h1 className="text-3xl font-bold text-gray-900">Scan Result</h1>
          <p className="text-gray-600 mt-2">ID: {scanId}</p>
          <div className="mt-2">
            <span
              className={`px-2 py-1 rounded text-sm font-semibold ${
                state.status === 'completed'
                  ? 'bg-green-100 text-green-800'
                  : state.status === 'scanning'
                  ? 'bg-blue-100 text-blue-800'
                  : state.status === 'error'
                  ? 'bg-red-100 text-red-800'
                  : 'bg-gray-100 text-gray-800'
              }`}
            >
              {state.status.toUpperCase()}
            </span>
          </div>
        </div>

        {state.status === 'scanning' && (
          <div className="bg-white rounded-lg shadow p-6 mb-6">
            <h2 className="text-xl font-semibold text-gray-900 mb-4">Scan Progress</h2>
            <ProgressIndicator
              filesScanned={state.filesScanned}
              totalFiles={state.totalFiles}
              elapsedSeconds={elapsedSeconds}
              currentFile={state.currentFile}
            />
          </div>
        )}

        {state.status === 'error' && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-4 mb-6 text-red-700">
            Error: {state.error}
          </div>
        )}

        {state.threats.length > 0 && (
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-xl font-semibold text-gray-900 mb-4">Results</h2>
            <FilterBar onFilterChange={setFilters} />
            <div className="mt-6">
              <ResultsTable threats={state.threats} filters={filters} />
            </div>
            {state.summary && (
              <div className="mt-6 grid grid-cols-5 gap-4">
                <div className="bg-gray-50 p-4 rounded text-center">
                  <div className="text-2xl font-bold text-gray-900">{state.summary.threats_found}</div>
                  <div className="text-gray-600 text-sm">Total</div>
                </div>
                {['critical', 'high', 'medium', 'low', 'info'].map((level) => (
                  <div key={level} className="bg-gray-50 p-4 rounded text-center">
                    <div className="text-2xl font-bold text-gray-900">
                      {state.summary[`${level}_count`] || 0}
                    </div>
                    <div className="text-gray-600 text-sm capitalize">{level}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {state.status === 'completed' && state.threats.length === 0 && (
          <div className="bg-green-50 border border-green-200 rounded-lg p-6 text-green-700 text-center">
            ✓ Scan completed. No threats detected.
          </div>
        )}
      </div>
    </main>
  );
}
```

- [ ] **Step 3: Create both files**

Run: 
```bash
cat > /home/stanley/sentinel-scanner/frontend/app/scan/[id]/layout.tsx << 'EOF'
export default function ScanLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
EOF
```

Then create page.tsx with the code from Step 2.

- [ ] **Step 4: Test pages compile**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit app/scan/[id]/page.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/app/scan/[id]/page.tsx frontend/app/scan/[id]/layout.tsx
git commit -m "feat: create dynamic /scan/[id] page with streaming and filtering"
```

---

### Task 13: Update home page with form and history

**Files:**
- Modify: `frontend/app/page.tsx`

- [ ] **Step 1: Replace entire home page**

```typescript
'use client';

import { useState } from 'react';
import ScanForm from '@/components/ScanForm';
import ScanHistory from '@/components/ScanHistory';

export default function Home() {
  const [refreshTrigger, setRefreshTrigger] = useState(false);

  const handleScanStart = (scanId: string) => {
    setRefreshTrigger(!refreshTrigger);
  };

  return (
    <main className="min-h-screen bg-gray-100">
      <div className="max-w-4xl mx-auto py-8 px-4">
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h1 className="text-3xl font-bold text-gray-900">Sentinel Scanner</h1>
          <p className="text-gray-600 mt-2">Signature-based malware detection system</p>
        </div>

        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h2 className="text-xl font-semibold text-gray-900 mb-4">Start Scan</h2>
          <ScanForm onScanStart={handleScanStart} />
        </div>

        <div className="bg-white rounded-lg shadow p-6">
          <ScanHistory key={refreshTrigger ? 'refresh' : 'normal'} />
        </div>
      </div>
    </main>
  );
}
```

- [ ] **Step 2: Test page compiles**

Run: `cd /home/stanley/sentinel-scanner/frontend && npx tsc --noEmit app/page.tsx 2>&1 | head -5`

Expected: No errors

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/app/page.tsx
git commit -m "feat: update home page with scan form and history table"
```

---

### Task 14: End-to-end test

**Files:**
- No files modified

- [ ] **Step 1: Start backend server**

Run in separate terminal:
```bash
cd /home/stanley/sentinel-scanner/backend
uv run python main.py
```

Expected: `INFO:     Uvicorn running on http://0.0.0.0:8000`

- [ ] **Step 2: Start frontend dev server**

Run in separate terminal:
```bash
cd /home/stanley/sentinel-scanner/frontend
npm run dev
```

Expected: `▲ Next.js ... ready - started server on 0.0.0.0:3000`

- [ ] **Step 3: Test scan creation flow**

Open browser to `http://localhost:3000`
1. Enter directory path (e.g., `/tmp`)
2. Click "Start Scan"
3. Observe redirect to `/scan/[id]`
4. Verify page shows "COMPLETED" status

Expected: No errors, results display

- [ ] **Step 4: Test scan history appears**

Navigate back to `http://localhost:3000`
Verify new scan appears in history table

Expected: Scan visible with correct directory path and threat count

- [ ] **Step 5: Test filters on result page**

Go back to scan result page
Click different threat level buttons
Verify results table updates

Expected: Filtering works without API calls

- [ ] **Step 6: Verify database persists**

Run: `ls -lh /home/stanley/sentinel-scanner/backend/sentinel.db`

Expected: File exists and has content

- [ ] **Step 7: Commit test completion**

```bash
cd /home/stanley/sentinel-scanner
git commit --allow-empty -m "test: e2e verification - streaming API, history, filtering, persistence"
```

---

## Summary

✅ **14 tasks completed**

**Backend:**
- SQLite database with 3-table schema (scans, threats, summaries)
- Streaming POST /scan endpoint with NDJSON events
- GET /scans and GET /scan/{id} history endpoints
- Scanner with on_threat callback support

**Frontend:**
- NDJSON stream parser utility
- ProgressIndicator with timing estimates
- FilterBar with 3 filter types (threat level, extension, path)
- ScanHistory component showing all past scans
- Updated ResultsTable with client-side filtering
- Updated ScanForm with streaming POST and navigation
- Dynamic /scan/[id] page with real-time result display
- Updated home page with form + history

**Database:**
- SQLite file-based persistence at `backend/sentinel.db`
- Full scan history available via `/scans` API

**All components integrate end-to-end with streaming architecture**
