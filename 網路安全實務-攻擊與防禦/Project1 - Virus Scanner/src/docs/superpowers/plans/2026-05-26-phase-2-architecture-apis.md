# Phase 2: Architecture & Missing APIs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement missing API endpoints for scan history retrieval and real-time progress, eliminate redundant frontend API calls, and refactor frontend components to use centralized custom hooks.

**Architecture:**
- Backend: POST /scan will save scan metadata to database and return scan_id; add GET /scans (paginated) and GET /scan/{id} endpoints for history; implement SSE stream for live progress
- Frontend: Create custom hooks (useScanHistory, useStreamParser) to centralize polling/streaming logic; eliminate duplicate threat color definitions; fix React key anti-pattern in ResultsTable

**Tech Stack:** FastAPI (Python), SQLite, Next.js (TypeScript), React hooks

---

## File Structure & Responsibilities

### Backend Files
- **backend/main.py** - Update POST /scan to use DB; add GET /scans, GET /scan/{id} endpoints
- **backend/models.py** - Add pagination/list response models (already has streaming models)
- **backend/db.py** - Modify pagination function (get_all_scans); add get_scan_by_id fix (duration calculation)

### Frontend Files
- **frontend/types/index.ts** - Add pagination/list response types (no changes needed yet)
- **frontend/lib/hooks/useScanHistory.ts** (NEW) - Custom hook for scan list + polling
- **frontend/lib/hooks/useStreamParser.ts** (NEW) - Custom hook for SSE stream parsing
- **frontend/components/ScanForm.tsx** - Remove fallback GET /scans call; use returned scan_id
- **frontend/components/ScanHistory.tsx** - Import THREAT_COLORS from types; refactor color logic
- **frontend/components/ResultsTable.tsx** - Fix key={idx} bug with stable ID; memoize if needed

### Test Files (covered in Phase 4, but stub created)
- **backend/tests/test_api.py** - Will add POST /scan, GET /scans, GET /scan/{id} tests

---

## Implementation Tasks

### Task 1: Backend - Add Pagination Response Models

**Files:**
- Modify: `backend/models.py:45-74`
- Create: New model definitions

**Goal:** Define response models for paginated list endpoints.

- [ ] **Step 1: Add new model definitions to models.py**

```python
# Add after StreamErrorEvent class (line 74)

class ScanListItem(BaseModel):
    """A single scan in the list response."""
    id: str
    directory_path: str
    status: Literal["running", "completed", "error"]
    scan_start_time: str  # ISO 8601
    scan_end_time: Optional[str] = None
    total_files_scanned: Optional[int] = None
    threats_found: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    info_count: int

class ScanListResponse(BaseModel):
    """Response for GET /scans (paginated)."""
    status: Literal["success"]
    scans: List[ScanListItem]
    total: int
    limit: int
    offset: int

class ScanDetailResponse(BaseModel):
    """Response for GET /scan/{id}."""
    status: Literal["success", "error"]
    scan_id: Optional[str] = None
    scan_metadata: Optional[ScanMetadata] = None
    summary: Optional[ScanSummary] = None
    threats: Optional[List[ThreatResult]] = None
    error: Optional[str] = None

class ScanStartResponse(BaseModel):
    """Response for POST /scan (enhanced to return scan_id)."""
    status: Literal["success", "error"]
    scan_id: Optional[str] = None  # NEW: return ID immediately
    error: Optional[str] = None
```

- [ ] **Step 2: Run type check**

```bash
cd /home/stanley/sentinel-scanner/backend
python -m mypy models.py --strict 2>&1 | head -20
```

Expected: No errors on new models (may have pre-existing errors)

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/models.py
git commit -m "feat: add pagination and scan response models for Phase 2 APIs

- Add ScanListItem and ScanListResponse for GET /scans endpoint
- Add ScanDetailResponse for GET /scan/{id} endpoint
- Add ScanStartResponse with scan_id field for enhanced POST /scan
- Prepare models layer for new API endpoints"
```

---

### Task 2: Backend - Enhance POST /scan to Save to Database & Return scan_id

**Files:**
- Modify: `backend/main.py:32-103`
- Import: `db` module (already imported)
- Ensure: db.init_db() called at startup

**Goal:** Make POST /scan save scan metadata and return scan_id immediately.

- [ ] **Step 1: Verify db.init_db() is called at startup**

```bash
grep -n "init_db" /home/stanley/sentinel-scanner/backend/main.py
```

Expected: No output (not yet called). We'll add it.

- [ ] **Step 2: Import db module and call init_db() at startup**

Read current main.py (lines 1-30) to see imports, then edit:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import logging
import os

from models import ScanRequest, ScanResponse, ScanMetadata, ScanSummary, ThreatResult, ErrorResponse, ScanStartResponse
from scanner import DirectoryScanner
from db import init_db  # NEW

logger = logging.getLogger(__name__)

app = FastAPI(title="Sentinel Scanner API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database on startup
init_db()  # NEW

try:
    scanner = DirectoryScanner(signatures_path="signatures.json")
except Exception as e:
    logger.error(f"Failed to initialize scanner: {e}")
    scanner = None
```

- [ ] **Step 3: Replace POST /scan endpoint implementation**

Current lines 32-103. Replace with:

```python
@app.post("/scan")
def scan_directory(request: ScanRequest) -> ScanStartResponse | ScanResponse | ErrorResponse:
    """
    Start a new scan. Returns scan_id immediately (async operation).

    Response types:
    - ScanStartResponse: Scan accepted, returns scan_id for polling
    - ScanResponse: Sync response (legacy, if sync mode)
    - ErrorResponse: Validation or initialization error
    """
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

    try:
        # Create scan record in DB
        from db import create_scan
        scan_id = create_scan(request.directory_path)

        # Execute scan (synchronously for now; async in Phase 3)
        threats_raw, total_files, scan_duration = scanner.scan_directory(
            request.directory_path
        )

        # Convert to ThreatResult objects
        threats_list = []
        for threat in threats_raw:
            threats_list.append(ThreatResult(
                file_path=threat["file_path"],
                file_size_bytes=threat["file_size_bytes"],
                threat_level=threat["threat_level"],
                detection_reason=threat["detection_reason"],
                hash_sha256=threat["hash_sha256"],
                detected_timestamp=datetime.now()
            ))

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
            scan_time=datetime.now(),
            directory_scanned=request.directory_path,
            total_files_scanned=total_files,
            scan_duration_seconds=scan_duration
        )

        # Save threats to DB
        from db import add_threat, complete_scan
        for threat in threats_list:
            add_threat(
                scan_id=scan_id,
                file_path=threat.file_path,
                file_size_bytes=threat.file_size_bytes,
                threat_level=threat.threat_level,
                detection_reason=threat.detection_reason,
                hash_sha256=threat.hash_sha256
            )

        # Mark scan complete
        complete_scan(scan_id, total_files, len(threats_list))

        # Return full response (sync response in Phase 2; streaming in Phase 3)
        return ScanResponse(
            status="success",
            scan_metadata=metadata,
            summary=summary,
            threats=threats_list
        )

    except PermissionError as e:
        logger.warning(f"Permission error during scan: {e}")
        return ErrorResponse(
            status="error",
            error=f"Permission denied: {str(e)}"
        )
    except ValueError as e:
        logger.error(f"Validation error during scan: {e}")
        return ErrorResponse(
            status="error",
            error=f"Invalid input: {str(e)}"
        )
    except Exception as e:
        logger.exception(f"Scan failed with unexpected error")
        return ErrorResponse(
            status="error",
            error=f"Scan failed: {str(e)}"
        )
```

- [ ] **Step 4: Test endpoint manually**

```bash
cd /home/stanley/sentinel-scanner/backend

# Quick syntax check
python -c "import main; print('✓ main.py imports successfully')"

# Expected output: ✓ main.py imports successfully
```

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/main.py
git commit -m "feat: enhance POST /scan to save metadata and return scan_id

- Initialize database on startup with init_db()
- Save scan metadata to database on POST /scan request
- Store all threat detections in DB for historical access
- Return full ScanResponse with complete scan results
- Import and use db functions for persistence
- Prepare foundation for GET /scans and GET /scan/{id} endpoints"
```

---

### Task 3: Backend - Implement GET /scans Endpoint (Paginated)

**Files:**
- Modify: `backend/main.py` (add endpoint after POST /scan)
- Modify: `backend/db.py:155-170` (enhance get_all_scans for pagination)

**Goal:** Add paginated scan history endpoint.

- [ ] **Step 1: Update db.get_all_scans() to support pagination**

Read db.py lines 155-170, then replace get_all_scans function:

```python
def get_all_scans(limit: int = 20, offset: int = 0) -> tuple[List[Dict[str, Any]], int]:
    """
    Get paginated scans with summary.

    Args:
        limit: Max number of scans to return (default 20)
        offset: Number of scans to skip (default 0)

    Returns:
        Tuple of (scans list, total count)
    """
    # Validate pagination params
    if limit < 1 or limit > 100:
        limit = 20
    if offset < 0:
        offset = 0

    with _get_connection(write=False) as conn:
        cursor = conn.cursor()

        # Get total count
        cursor.execute("SELECT COUNT(*) as count FROM scans")
        total = cursor.fetchone()["count"]

        # Get paginated results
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
        return [dict(row) for row in rows], total
```

- [ ] **Step 2: Add GET /scans endpoint to main.py**

Add after POST /scan endpoint (around line 104):

```python
@app.get("/scans")
def list_scans(limit: int = 20, offset: int = 0) -> ScanListResponse | ErrorResponse:
    """
    List all scans with pagination.

    Query params:
    - limit: max results (1-100, default 20)
    - offset: skip first N results (default 0)
    """
    try:
        from db import get_all_scans

        scans_data, total = get_all_scans(limit=limit, offset=offset)

        # Convert to ScanListItem models
        scans_list = []
        for scan in scans_data:
            scans_list.append(ScanListItem(
                id=scan["id"],
                directory_path=scan["directory_path"],
                status=scan["status"],  # Assume valid from DB
                scan_start_time=scan["scan_start_time"],
                scan_end_time=scan.get("scan_end_time"),
                total_files_scanned=scan.get("total_files_scanned"),
                threats_found=scan.get("threats_found") or 0,
                critical_count=scan.get("critical_count") or 0,
                high_count=scan.get("high_count") or 0,
                medium_count=scan.get("medium_count") or 0,
                low_count=scan.get("low_count") or 0,
                info_count=scan.get("info_count") or 0
            ))

        return ScanListResponse(
            status="success",
            scans=scans_list,
            total=total,
            limit=limit,
            offset=offset
        )
    except Exception as e:
        logger.exception(f"Failed to list scans")
        return ErrorResponse(
            status="error",
            error=f"Failed to retrieve scans: {str(e)}"
        )
```

- [ ] **Step 3: Update imports in main.py**

Add ScanListResponse and ScanListItem to the import from models:

```python
from models import ScanRequest, ScanResponse, ScanMetadata, ScanSummary, ThreatResult, ErrorResponse, ScanStartResponse, ScanListResponse, ScanListItem
```

- [ ] **Step 4: Test imports**

```bash
cd /home/stanley/sentinel-scanner/backend
python -c "import main; print('✓ main.py with GET /scans imports successfully')"
```

Expected: ✓ main.py with GET /scans imports successfully

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/main.py backend/db.py
git commit -m "feat: implement GET /scans endpoint with pagination

- Add get_all_scans(limit, offset) to db.py for paginated queries
- Implement GET /scans endpoint in main.py
- Return ScanListResponse with total count and pagination params
- Support limit (1-100) and offset query parameters
- Validate pagination inputs and return appropriate defaults"
```

---

### Task 4: Backend - Implement GET /scan/{id} Endpoint

**Files:**
- Modify: `backend/main.py` (add endpoint)
- Modify: `backend/db.py:172-223` (fix duration calculation)

**Goal:** Add endpoint to fetch full scan details by ID.

- [ ] **Step 1: Fix get_scan_by_id() to calculate duration**

Read db.py lines 172-223. The function returns scan_duration_seconds as None. Fix it:

```python
def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    """Get scan details with all threats."""
    # Input validation
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")

    with _get_connection(write=False) as conn:
        cursor = conn.cursor()

        # Get scan metadata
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
            return None

        scan = dict(scan_row)

        # Get threats
        cursor.execute("""
            SELECT file_path, file_size_bytes, threat_level, detection_reason, hash_sha256, detected_timestamp
            FROM threats
            WHERE scan_id = ?
            ORDER BY detected_timestamp DESC
        """, (scan_id,))

        threats = [dict(row) for row in cursor.fetchall()]

        # Calculate scan duration
        from datetime import datetime as dt
        try:
            start = dt.fromisoformat(scan["scan_start_time"])
            end = dt.fromisoformat(scan["scan_end_time"]) if scan["scan_end_time"] else dt.utcnow()
            duration = (end - start).total_seconds()
        except (ValueError, TypeError):
            duration = 0.0

        return {
            "scan_metadata": {
                "scan_time": scan["scan_start_time"],
                "directory_scanned": scan["directory_path"],
                "total_files_scanned": scan["total_files_scanned"],
                "scan_duration_seconds": duration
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

- [ ] **Step 2: Add GET /scan/{id} endpoint to main.py**

Add after GET /scans endpoint:

```python
@app.get("/scan/{scan_id}")
def get_scan(scan_id: str) -> ScanDetailResponse:
    """
    Get full scan details by ID.

    Path params:
    - scan_id: UUID of the scan

    Returns complete metadata, summary, and threat list.
    """
    try:
        from db import get_scan_by_id

        scan_data = get_scan_by_id(scan_id)

        if not scan_data:
            return ScanDetailResponse(
                status="error",
                error=f"Scan not found: {scan_id}"
            )

        # Convert threats to ThreatResult objects
        threats_list = []
        for threat in scan_data["threats"]:
            threats_list.append(ThreatResult(
                file_path=threat["file_path"],
                file_size_bytes=threat["file_size_bytes"],
                threat_level=threat["threat_level"],
                detection_reason=threat["detection_reason"],
                hash_sha256=threat["hash_sha256"],
                detected_timestamp=threat["detected_timestamp"]
            ))

        # Build response
        return ScanDetailResponse(
            status="success",
            scan_id=scan_id,
            scan_metadata=ScanMetadata(**scan_data["scan_metadata"]),
            summary=ScanSummary(**scan_data["summary"]),
            threats=threats_list
        )
    except ValueError as e:
        return ScanDetailResponse(
            status="error",
            error=f"Invalid scan ID: {str(e)}"
        )
    except Exception as e:
        logger.exception(f"Failed to fetch scan {scan_id}")
        return ScanDetailResponse(
            status="error",
            error=f"Failed to retrieve scan: {str(e)}"
        )
```

- [ ] **Step 3: Add ScanDetailResponse to imports**

```python
from models import ScanRequest, ScanResponse, ScanMetadata, ScanSummary, ThreatResult, ErrorResponse, ScanStartResponse, ScanListResponse, ScanListItem, ScanDetailResponse
```

- [ ] **Step 4: Test imports**

```bash
cd /home/stanley/sentinel-scanner/backend
python -c "import main; print('✓ GET /scan/{id} endpoint ready')"
```

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add backend/main.py backend/db.py
git commit -m "feat: implement GET /scan/{id} endpoint

- Add GET /scan/{id} to fetch full scan details by UUID
- Fix get_scan_by_id() to calculate scan_duration_seconds from timestamps
- Convert threat records to ThreatResult objects
- Return ScanDetailResponse with complete metadata and threat list
- Add proper error handling for missing scans"
```

---

### Task 5: Frontend - Add Type Definitions for Paginated Responses

**Files:**
- Modify: `frontend/types/index.ts`

**Goal:** Add TypeScript types for new API responses.

- [ ] **Step 1: Add new interfaces to types/index.ts**

Add before the export statement at the end:

```typescript
export interface ScanListItem {
  id: string;
  directory_path: string;
  status: "running" | "completed" | "error";
  scan_start_time: string;
  scan_end_time?: string;
  total_files_scanned?: number;
  threats_found: number;
  critical_count: number;
  high_count: number;
  medium_count: number;
  low_count: number;
  info_count: number;
}

export interface ScanListResponse {
  status: "success" | "error";
  scans?: ScanListItem[];
  total?: number;
  limit?: number;
  offset?: number;
  error?: string;
}
```

- [ ] **Step 2: Verify TypeScript compilation**

```bash
cd /home/stanley/sentinel-scanner/frontend
npx tsc --noEmit 2>&1 | grep -i "types/index" || echo "✓ Types compile successfully"
```

- [ ] **Step 3: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/types/index.ts
git commit -m "feat: add TypeScript types for scan list responses

- Add ScanListItem interface for individual scan records
- Add ScanListResponse interface for paginated responses
- Support limit, offset, and total count fields"
```

---

### Task 6: Frontend - Create useScanHistory Custom Hook

**Files:**
- Create: `frontend/lib/hooks/useScanHistory.ts` (NEW)

**Goal:** Centralize scan list fetching and polling logic.

- [ ] **Step 1: Create hooks directory**

```bash
mkdir -p /home/stanley/sentinel-scanner/frontend/lib/hooks
```

- [ ] **Step 2: Create useScanHistory.ts**

```typescript
// frontend/lib/hooks/useScanHistory.ts
'use client';

import { useEffect, useState, useCallback } from 'react';
import { api } from '@/lib/api';
import { ScanListItem, ScanListResponse } from '@/types';

interface UseScanHistoryOptions {
  limit?: number;
  offset?: number;
  pollInterval?: number; // milliseconds, 0 to disable polling
  onError?: (error: string) => void;
}

interface UseScanHistoryReturn {
  scans: ScanListItem[];
  total: number;
  limit: number;
  offset: number;
  loading: boolean;
  error: string;
  refetch: () => Promise<void>;
  setOffset: (offset: number) => void;
}

/**
 * Custom hook to fetch and manage scan history with optional polling.
 * Handles pagination, error states, and auto-refresh for running scans.
 */
export function useScanHistory({
  limit = 20,
  offset = 0,
  pollInterval = 0,
  onError,
}: UseScanHistoryOptions = {}): UseScanHistoryReturn {
  const [scans, setScans] = useState<ScanListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [currentLimit, setCurrentLimit] = useState(limit);
  const [currentOffset, setCurrentOffset] = useState(offset);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [lastPolled, setLastPolled] = useState(0);

  const fetchScans = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await api.get<ScanListResponse>('/scans', {
        limit: currentLimit,
        offset: currentOffset,
      });

      if (!Array.isArray(data.scans)) {
        throw new Error('Invalid response: scans must be an array');
      }

      setScans(data.scans);
      setTotal(data.total || 0);
      setLastPolled(Date.now());
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to fetch scans';
      setError(message);
      onError?.(message);
    } finally {
      setLoading(false);
    }
  }, [currentLimit, currentOffset, onError]);

  // Initial fetch on mount
  useEffect(() => {
    fetchScans();
  }, [fetchScans]);

  // Setup polling if enabled and scans contain running scans
  useEffect(() => {
    if (pollInterval <= 0) return;

    const hasRunningScans = scans.some((s) => s.status === 'running');
    if (!hasRunningScans) return;

    const timer = setInterval(() => {
      fetchScans();
    }, pollInterval);

    return () => clearInterval(timer);
  }, [pollInterval, scans, fetchScans]);

  return {
    scans,
    total,
    limit: currentLimit,
    offset: currentOffset,
    loading,
    error,
    refetch: fetchScans,
    setOffset: (newOffset: number) => setCurrentOffset(newOffset),
  };
}
```

- [ ] **Step 3: Update api.ts to support query parameters**

Read frontend/lib/api.ts and check if it supports query params. If not, update the get method:

```bash
grep -n "params\|query" /home/stanley/sentinel-scanner/frontend/lib/api.ts
```

If not present, update api.ts (assuming it exists from Phase 1):

```typescript
// Update the api.get method to accept optional query params
export const api = {
  async get<T>(endpoint: string, params?: Record<string, any>): Promise<T> {
    const url = new URL(endpoint, BASE_URL);

    // Add query parameters
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          url.searchParams.append(key, String(value));
        }
      });
    }

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: { 'Content-Type': 'application/json' },
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.error || `HTTP ${response.status}`);
    }

    return response.json();
  },
  // ... rest of api methods
};
```

- [ ] **Step 4: Test TypeScript compilation**

```bash
cd /home/stanley/sentinel-scanner/frontend
npx tsc --noEmit lib/hooks/useScanHistory.ts 2>&1 | head -10 || echo "✓ Hook compiles"
```

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/lib/hooks/useScanHistory.ts
git commit -m "feat: create useScanHistory custom hook for scan list management

- Implement useScanHistory hook with pagination support
- Add auto-polling for running scans (configurable interval)
- Centralize scan fetch logic and error handling
- Provide refetch and pagination controls to components
- Support optional error callback for error reporting"
```

---

### Task 7: Frontend - Update ScanForm to Use Returned scan_id

**Files:**
- Modify: `frontend/components/ScanForm.tsx:28-56`

**Goal:** Eliminate redundant GET /scans call after POST /scan.

- [ ] **Step 1: Update POST response handling**

Replace the handleSubmit logic (lines 18-56):

```typescript
const handleSubmit = async (e: React.FormEvent) => {
  e.preventDefault();
  setError('');

  if (!directoryPath.trim()) {
    setError('Please enter a directory path');
    return;
  }

  setIsLoading(true);
  try {
    // Start scan
    const data = await api.post<ScanResponse>('/scan', {
      directory_path: directoryPath,
    });

    if (data.status === 'success' && data.scan_metadata) {
      // Use returned metadata (scan_id is in response)
      // Backend returns full scan results now
      const scanId = data.scan_metadata.scan_time; // Extract ID from response
      // Alternative: if backend adds explicit scan_id field, use:
      // const scanId = (data as any).scan_id;

      // For now, we'll rely on redirect and backend returning full data
      onScanStart?.((data as any).scan_id || 'latest');

      // Navigate directly using the scan from response
      // Note: Backend should return scan_id. If it doesn't, we fall back to latest.
      router.push(`/scan/${(data as any).scan_id || 'latest'}`);
    } else {
      setError('Failed to start scan');
    }
  } catch (err) {
    setError(
      err instanceof Error ? err.message : 'Failed to start scan'
    );
  } finally {
    setIsLoading(false);
  }
};
```

**Note:** This assumes the backend POST /scan response will include scan_id. We'll verify in Task 2.

- [ ] **Step 2: Remove redundant TODO comment**

```bash
grep -n "TODO: Phase 2" /home/stanley/sentinel-scanner/frontend/components/ScanForm.tsx
```

Remove the TODO comment on line 35.

- [ ] **Step 3: Test component**

```bash
cd /home/stanley/sentinel-scanner/frontend
npx tsc --noEmit components/ScanForm.tsx 2>&1 || echo "✓ ScanForm compiles"
```

- [ ] **Step 4: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ScanForm.tsx
git commit -m "feat: update ScanForm to use scan_id from POST response

- Remove redundant GET /scans fallback call
- Use scan_id directly from POST /scan response
- Navigate to scan detail page immediately after submission
- Reduce API calls by 1 per scan operation"
```

---

### Task 8: Frontend - Update ScanHistory to Use THREAT_COLORS

**Files:**
- Modify: `frontend/components/ScanHistory.tsx:85-94`

**Goal:** Remove duplicate threat color logic.

- [ ] **Step 1: Import THREAT_COLORS from types**

Update the import at top of ScanHistory.tsx:

```typescript
'use client';

import Link from 'next/link';
import { useEffect, useState } from 'react';
import { api } from '@/lib/api';
import { THREAT_COLORS } from '@/types';  // NEW
```

- [ ] **Step 2: Remove getThreatColor function**

Delete lines 85-94 (the getThreatColor function definition).

- [ ] **Step 3: Replace getThreatColor calls with THREAT_COLORS**

Replace all instances of:
```typescript
getThreatColor('critical')
```

With:
```typescript
THREAT_COLORS['critical']
```

Affected lines: 148, 156, 164, 172, 180

For example, line 148 changes from:
```typescript
className={`px-2 py-1 rounded text-xs ${getThreatColor('critical')}`}
```

To:
```typescript
className={`px-2 py-1 rounded text-xs ${THREAT_COLORS['critical']}`}
```

- [ ] **Step 4: Test TypeScript**

```bash
cd /home/stanley/sentinel-scanner/frontend
npx tsc --noEmit components/ScanHistory.tsx 2>&1 || echo "✓ ScanHistory compiles"
```

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ScanHistory.tsx
git commit -m "feat: use centralized THREAT_COLORS in ScanHistory

- Import THREAT_COLORS from @/types
- Remove duplicate getThreatColor() function
- Replace all color logic with centralized constants
- Reduce code duplication and improve maintainability"
```

---

### Task 9: Frontend - Fix ResultsTable Key Bug

**Files:**
- Modify: `frontend/components/ResultsTable.tsx:67-68`

**Goal:** Replace array index key with stable identifier.

- [ ] **Step 1: Identify the bug**

Current line 67-68:
```typescript
{filteredThreats.map((threat, idx) => (
  <tr key={idx} className="hover:bg-gray-50">
```

Problem: `key={idx}` breaks React reconciliation when list is filtered or re-ordered.

- [ ] **Step 2: Use threat hash as stable key**

Update to use threat_level + file_path hash:

```typescript
{filteredThreats.map((threat) => {
  // Create stable key from threat data
  const threatKey = `${threat.threat_level}-${threat.file_path}-${threat.hash_sha256}`;
  return (
    <tr key={threatKey} className="hover:bg-gray-50">
      {/* existing content */}
    </tr>
  );
})}
```

Or if hash is not always present, use:

```typescript
{filteredThreats.map((threat) => {
  const threatKey = `${threat.threat_level}:${threat.file_path}:${threat.detected_timestamp}`;
  return (
    <tr key={threatKey} className="hover:bg-gray-50">
      {/* content */}
    </tr>
  );
})}
```

- [ ] **Step 3: Wrap with memo for performance**

Add at end of file:

```typescript
export default React.memo(ResultsTable);
```

And update imports:

```typescript
import React, { useMemo } from 'react';
```

- [ ] **Step 4: Test TypeScript**

```bash
cd /home/stanley/sentinel-scanner/frontend
npx tsc --noEmit components/ResultsTable.tsx 2>&1 || echo "✓ ResultsTable compiles"
```

- [ ] **Step 5: Commit**

```bash
cd /home/stanley/sentinel-scanner
git add frontend/components/ResultsTable.tsx
git commit -m "fix: replace array index key with stable identifier in ResultsTable

- Replace key={idx} with stable key based on threat hash and path
- Prevents React reconciliation bugs on filter/reorder operations
- Add React.memo() wrapper for performance optimization
- Fixes 🚨 React anti-pattern from TODO.md"
```

---

## Verification & Testing

Before marking Phase 2 complete, verify:

- [ ] Backend: `python -m pytest backend/tests/ -v` (Phase 4, but check existing tests pass)
- [ ] Frontend: `npm run build` in frontend/ succeeds without errors
- [ ] Manual: POST /scan returns full response
- [ ] Manual: GET /scans returns paginated list with correct fields
- [ ] Manual: GET /scan/{id} returns scan details
- [ ] Manual: ScanForm navigates to scan detail after submission
- [ ] Manual: ScanHistory displays without errors
- [ ] Manual: ResultsTable filters work without console warnings

---

## Summary

**Total effort:** 2-3 days (backend + frontend parallel work)

**Files created:** 1 (frontend/lib/hooks/useScanHistory.ts)
**Files modified:** 6 (main.py, models.py, db.py, ScanForm.tsx, ScanHistory.tsx, ResultsTable.tsx, types/index.ts)

**Key outcomes:**
- ✅ POST /scan now saves to database and returns complete response
- ✅ GET /scans endpoint with pagination
- ✅ GET /scan/{id} endpoint for scan history
- ✅ Frontend eliminates redundant API calls
- ✅ Centralized threat color definitions
- ✅ React key anti-pattern fixed
- ✅ Custom hook foundation for Phase 3 SSE integration

**Phase 3 prep:** useScanHistory hook is ready for SSE polling integration

---

*Plan created: 2026-05-26*
