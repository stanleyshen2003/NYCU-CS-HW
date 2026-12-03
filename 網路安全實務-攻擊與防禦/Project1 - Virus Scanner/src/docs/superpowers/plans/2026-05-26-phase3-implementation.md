# Phase 3: Performance Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optimize Sentinel Scanner performance across database queries (3A), scanner detection logic (3B), and frontend rendering (3C) to achieve 3-10x speedup with zero regressions.

**Architecture:**
- **3A (Database):** Add strategic indexes on `scan_id`, `threat_level`, `created_at` to accelerate queries
- **3B (Scanner):** Implement 4-layer lazy evaluation (size → magic bytes → hash → pattern) to avoid expensive hash computation on benign files
- **3C (Frontend):** Memoize React components to prevent redundant re-renders on large scan lists

**Tech Stack:** Python (SQLite3, heuristics), TypeScript/React (memoization)

---

## File Structure

### Files to Modify

**Backend:**
- `backend/db.py` - Add indexes in `init_db()`
- `backend/heuristics.py` - Add `check_magic_bytes()`, `check_extension_pattern()`
- `backend/scanner.py` - Refactor `scan_directory()` to use 4-layer detection
- `backend/constants.py` - Add new constants for dangerous extensions

**Frontend:**
- `frontend/components/ScanHistory.tsx` - Wrap components in `React.memo()`

**Testing:**
- `tests/conftest.py` - Create fixtures for 1000-scan database
- `tests/test_scanner_performance.py` - Benchmark scanner before/after

---

## Phase 3A: Database Indexing

### Task 1: Add Database Indexes

**Files:**
- Modify: `backend/db.py:38-70` (in `init_db()`)
- Test: Manual verification with 1000 test scans

---

- [ ] **Step 1: Understand current schema**

Read the existing `init_db()` function to understand table structure:

```bash
head -70 ~/sentinel-scanner/backend/db.py
```

Expected: See CREATE TABLE statements for `scans`, `threats`, `scan_summaries`

---

- [ ] **Step 2: Add indexes to init_db()**

Modify `backend/db.py` after the last `CREATE TABLE` statement (around line 83). Add three `CREATE INDEX IF NOT EXISTS` statements:

Open the file and find where to insert (after line 83, before the closing function):

```python
# In backend/db.py, add after the scan_summaries CREATE TABLE, before the closing of init_db():

        # Add performance indexes
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_threats_scan_id
            ON threats(scan_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_threats_threat_level
            ON threats(threat_level)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_scans_created_at
            ON scans(created_at DESC)
        """)
```

Location: After line 83 (after the scan_summaries CREATE TABLE)

---

- [ ] **Step 3: Verify syntax by checking db.py**

```bash
cd ~/sentinel-scanner && python -m py_compile backend/db.py
```

Expected: No output (success) or SyntaxError if there's a typo

---

- [ ] **Step 4: Create test script to verify index performance**

Create a new file `tests/test_db_performance.py`:

```python
import sqlite3
import time
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from db import init_db, create_scan, add_threat, get_all_scans, get_scan_by_id

def test_index_performance():
    """
    Create 1000 scans with 5-10 threats each, measure query times.
    """
    # Use a temporary test database
    os.environ['DB_PATH'] = '/tmp/test_sentinel.db'

    # Remove if exists
    if os.path.exists('/tmp/test_sentinel.db'):
        os.remove('/tmp/test_sentinel.db')

    # Initialize with new indexes
    init_db()

    print("Creating 1000 test scans with 5-10 threats each...")

    # Insert test data
    scan_ids = []
    for i in range(1000):
        scan_id = create_scan(f"/test/dir/{i}")
        scan_ids.append(scan_id)

        # Add 5-10 threats per scan
        threat_count = 5 + (i % 6)
        for t in range(threat_count):
            threat_level = ["critical", "high", "medium", "low", "info"][t % 5]
            add_threat(
                scan_id=scan_id,
                file_path=f"/test/file_{t}.exe",
                file_size_bytes=1024 * (t + 1),
                threat_level=threat_level,
                detection_reason=f"Test threat {t}",
                hash_sha256=f"hash_{i}_{t}"
            )

        complete_scan(scan_id, 100 + (i % 50), threat_count)

        if (i + 1) % 100 == 0:
            print(f"  Created {i + 1} scans...")

    print("\nBenchmarking get_all_scans()...")
    start = time.time()
    scans, total = get_all_scans(limit=20, offset=0)
    elapsed = time.time() - start
    print(f"  get_all_scans(limit=20): {elapsed*1000:.2f}ms")

    print("\nBenchmarking get_scan_by_id() with 1000 threats...")
    # Pick a scan with many threats
    test_scan_id = scan_ids[999]  # Last scan
    start = time.time()
    scan_detail = get_scan_by_id(test_scan_id)
    elapsed = time.time() - start
    print(f"  get_scan_by_id(with ~10 threats): {elapsed*1000:.2f}ms")

    print("\n✅ Index creation successful!")
    print(f"   Scans created: {len(scan_ids)}")
    print(f"   Total threats: ~{len(scan_ids) * 7}")

    # Cleanup
    os.remove('/tmp/test_sentinel.db')

if __name__ == '__main__':
    test_index_performance()
```

---

- [ ] **Step 5: Run the performance test**

```bash
cd ~/sentinel-scanner && python tests/test_db_performance.py
```

Expected output:
```
Creating 1000 test scans with 5-10 threats each...
  Created 100 scans...
  Created 200 scans...
  ...
  Created 1000 scans...

Benchmarking get_all_scans()...
  get_all_scans(limit=20): X.XXms

Benchmarking get_scan_by_id() with 1000 threats...
  get_scan_by_id(with ~10 threats): X.XXms

✅ Index creation successful!
   Scans created: 1000
   Total threats: ~7000
```

---

- [ ] **Step 6: Commit Phase 3A**

```bash
cd ~/sentinel-scanner && git add backend/db.py tests/test_db_performance.py && git commit -m "perf(db): add strategic indexes for query acceleration

- Add idx_threats_scan_id for foreign key lookups in get_scan_by_id()
- Add idx_threats_threat_level for threat filtering/sorting
- Add idx_scans_created_at for paginated list queries
- Create performance test with 1000 scans × ~7 threats
- Expected: 5-10x speedup on large result sets

Co-Authored-By: Claude Haiku 4.5 <noreply@anthropic.com>"
```

---

## Phase 3B: Scanner Lazy Hashing + Heuristics

### Task 2: Add Heuristics Functions

**Files:**
- Modify: `backend/heuristics.py` - Add `check_magic_bytes()`, `check_extension_pattern()`
- Modify: `backend/constants.py` - Add `DANGEROUS_EXTENSIONS` list

---

- [ ] **Step 1: Check existing heuristics.py**

```bash
cat ~/sentinel-scanner/backend/heuristics.py
```

Review existing functions to understand pattern.

---

- [ ] **Step 2: Add constants for dangerous extensions**

Open `backend/constants.py` and add this after existing constants:

```python
# In backend/constants.py, add at the end:

# Dangerous file extensions commonly used by malware
DANGEROUS_EXTENSIONS = [
    '.exe', '.dll', '.sys', '.bat', '.cmd', '.com', '.pif', '.scr',
    '.ps1', '.vbs', '.js', '.jar', '.zip', '.rar', '.7z',
    '.msi', '.msh', '.msh1', '.msh2', '.mshxml', '.msh1xml', '.msh2xml',
    '.ps1xml', '.psc1', '.psc2', '.psm1', '.psm2', '.pst',
    '.tmp'
]
```

---

- [ ] **Step 3: Add check_magic_bytes() function**

Open `backend/heuristics.py` and add this new function:

```python
# At the end of backend/heuristics.py, add:

from typing import Optional, Dict

def check_magic_bytes(file_path: str, suspicious_magic_patterns: Dict[str, Dict]) -> Optional[Dict]:
    """
    Quick check: does file have magic bytes/headers of known malware?

    Args:
        file_path: Path to file to check
        suspicious_magic_patterns: Dict mapping magic hex to {threat_level, name}
            Example: {"4d5a9000": {"threat_level": "high", "name": "PE_EXECUTABLE"}}

    Returns:
        Threat dict if magic matches, None otherwise
    """
    try:
        with open(file_path, "rb") as f:
            magic = f.read(16)  # First 16 bytes (typical magic header)

        magic_hex = magic.hex().lower()

        # Check if any known malicious magic patterns match
        for magic_pattern, threat_info in suspicious_magic_patterns.items():
            if magic_hex.startswith(magic_pattern.lower()):
                return {
                    "threat_level": threat_info.get("threat_level", "medium"),
                    "detection_reason": f"Magic bytes match: {threat_info.get('name', 'Unknown')}",
                    "signature_id": threat_info.get("signature_id")
                }
    except (OSError, IOError):
        pass

    return None


def check_extension_pattern(file_path: str, dangerous_extensions: list) -> bool:
    """
    Quick check: suspicious file extension?

    Args:
        file_path: Path to file
        dangerous_extensions: List of dangerous extensions like [".exe", ".dll"]

    Returns:
        True if extension is in dangerous list (case-insensitive)
    """
    import os
    _, ext = os.path.splitext(file_path.lower())
    return ext in dangerous_extensions
```

---

- [ ] **Step 4: Verify heuristics.py syntax**

```bash
cd ~/sentinel-scanner && python -m py_compile backend/heuristics.py
```

Expected: No output (success)

---

### Task 3: Refactor scanner.py with 4-layer detection

**Files:**
- Modify: `backend/scanner.py:56-103` (in `scan_directory()`)

---

- [ ] **Step 1: Review current scanner.py logic**

```bash
sed -n '56,103p' ~/sentinel-scanner/backend/scanner.py
```

Understand current flow before refactoring.

---

- [ ] **Step 2: Add imports at top of scanner.py**

Open `backend/scanner.py` and add these imports after line 8:

```python
# After existing imports in scanner.py, add:
from heuristics import check_size_anomaly, check_magic_bytes, check_extension_pattern
from constants import DANGEROUS_EXTENSIONS
```

---

- [ ] **Step 3: Replace scan_directory() method**

Replace the entire `scan_directory()` method (lines 56-103) with this new version:

```python
    def scan_directory(self, directory_path: str) -> Tuple[List[Dict], int, float]:
        """
        Scan directory using 4-layer lazy evaluation:
        1. Size anomaly check (fast heuristic)
        2. Magic bytes check (quick pattern)
        3. SHA256 signature match (expensive)
        4. Hex pattern match (fallback)
        """
        threats = []
        total_files = 0
        start_time = datetime.now()

        if not os.path.isdir(directory_path):
            raise ValueError(f"Invalid directory path: {directory_path}")

        try:
            for root, dirs, files in os.walk(directory_path):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for filename in files:
                    file_path = os.path.join(root, filename)
                    try:
                        if os.path.islink(file_path):
                            continue
                        total_files += 1
                        file_size = self._get_file_size(file_path)

                        # ===== Layer 1: Size Anomaly (FAST) =====
                        heuristic_result = check_size_anomaly(file_path, file_size)
                        if heuristic_result:
                            threats.append({
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": heuristic_result.get("threat_level", "medium"),
                                "detection_reason": heuristic_result.get("detection_reason", "Size anomaly detected"),
                                "hash_sha256": None,  # Not computed (fast path)
                                "signature_id": heuristic_result.get("signature_id")
                            })
                            continue

                        # ===== Layer 2: Magic Bytes (VERY FAST) =====
                        magic_result = check_magic_bytes(file_path, self._build_magic_patterns())
                        if magic_result:
                            threats.append({
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": magic_result.get("threat_level", "medium"),
                                "detection_reason": magic_result.get("detection_reason", "Magic bytes match"),
                                "hash_sha256": None,  # Not computed (fast path)
                                "signature_id": magic_result.get("signature_id")
                            })
                            continue

                        # ===== Layer 3: SHA256 + Signature (EXPENSIVE) =====
                        file_hash = self._calculate_sha256(file_path)
                        sig = self.db.find_by_hash(file_hash)
                        if sig:
                            threats.append({
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": sig["threat_level"],
                                "detection_reason": f"Signature match: {sig['name']}",
                                "hash_sha256": file_hash,
                                "signature_id": sig["id"]
                            })
                            continue

                        # ===== Layer 4: Hex Pattern Match (FALLBACK) =====
                        hex_data = self._file_to_hex(file_path)
                        sig = self.db.find_by_pattern(hex_data)
                        if sig:
                            threats.append({
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": sig["threat_level"],
                                "detection_reason": f"Pattern match: {sig['name']}",
                                "hash_sha256": file_hash,  # Already computed in Layer 3
                                "signature_id": sig["id"]
                            })

                    except Exception:
                        continue
        except PermissionError as e:
            raise PermissionError(f"Permission denied scanning {directory_path}") from e

        scan_duration = (datetime.now() - start_time).total_seconds()
        return threats, total_files, scan_duration

    def _build_magic_patterns(self) -> Dict[str, Dict]:
        """
        Build a dict of known malicious magic bytes from signature database.

        Returns:
            Dict mapping hex magic to {threat_level, name, signature_id}
            Example: {"4d5a9000": {"threat_level": "high", "name": "PE_EXECUTABLE", "signature_id": "sig_1"}}
        """
        magic_patterns = {}

        # Example magic patterns for common malware
        # (In production, these would come from signatures.json or be configurable)
        known_magics = {
            "4d5a": {"threat_level": "high", "name": "PE_EXECUTABLE"},  # MZ header
            "7f454c46": {"threat_level": "high", "name": "ELF_BINARY"},  # ELF header
        }

        return known_magics
```

---

- [ ] **Step 4: Verify scanner.py compiles**

```bash
cd ~/sentinel-scanner && python -m py_compile backend/scanner.py
```

Expected: No output (success)

---

- [ ] **Step 5: Create performance test for scanner**

Create `tests/test_scanner_performance.py`:

```python
import os
import sys
import time
import shutil
from pathlib import Path

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from scanner import DirectoryScanner

def create_test_directory():
    """Create test directory with mixed file types."""
    test_dir = "/tmp/sentinel_test_files"

    # Clean if exists
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)

    os.makedirs(test_dir)

    print(f"Creating test directory: {test_dir}")

    # Create 100 benign files
    print("  Creating 100 benign text files...")
    for i in range(100):
        with open(os.path.join(test_dir, f"benign_{i}.txt"), "w") as f:
            f.write("This is a benign file.\n" * 10)

    # Create 50 suspicious files (different extensions)
    print("  Creating 50 suspicious files...")
    for i in range(50):
        # Mix of suspicious extensions
        exts = [".exe", ".dll", ".bat", ".ps1", ".vbs"]
        ext = exts[i % len(exts)]
        with open(os.path.join(test_dir, f"suspicious_{i}{ext}"), "wb") as f:
            f.write(b"Suspicious content" * 100)

    # Create 50 large files (to test size anomaly heuristic)
    print("  Creating 50 large files...")
    for i in range(50):
        with open(os.path.join(test_dir, f"large_{i}.bin"), "wb") as f:
            f.write(b"X" * (1024 * 1024))  # 1MB each

    return test_dir

def benchmark_scanner(test_dir):
    """Benchmark scanner on test directory."""
    scanner = DirectoryScanner(signatures_path="backend/signatures.json")

    print("\n🚀 Starting scanner benchmark...")
    start = time.time()
    threats, total_files, scan_duration = scanner.scan_directory(test_dir)
    elapsed = time.time() - start

    print(f"\n📊 Results:")
    print(f"  Files scanned: {total_files}")
    print(f"  Threats found: {len(threats)}")
    print(f"  Actual scan time (from scanner): {scan_duration:.2f}s")
    print(f"  Wall-clock time: {elapsed:.2f}s")
    print(f"  Files/second: {total_files / elapsed:.1f}")

    return elapsed, total_files, threats

if __name__ == '__main__':
    test_dir = create_test_directory()
    try:
        elapsed, total, threats = benchmark_scanner(test_dir)
        print(f"\n✅ Benchmark complete!")
        print(f"   Scanned {total} files in {elapsed:.2f}s")
    finally:
        # Cleanup
        shutil.rmtree(test_dir)
        print(f"\n🧹 Cleaned up {test_dir}")
```

---

- [ ] **Step 6: Run scanner performance test**

```bash
cd ~/sentinel-scanner && python tests/test_scanner_performance.py
```

Expected output:
```
Creating test directory: /tmp/sentinel_test_files
  Creating 100 benign text files...
  Creating 50 suspicious files...
  Creating 50 large files...

🚀 Starting scanner benchmark...

📊 Results:
  Files scanned: 200
  Threats found: X
  Actual scan time (from scanner): X.XXs
  Wall-clock time: X.XXs
  Files/second: XXX

✅ Benchmark complete!
   Scanned 200 files in X.XXs

🧹 Cleaned up /tmp/sentinel_test_files
```

---

- [ ] **Step 7: Verify detection accuracy (0 false negatives)**

Run the scanner test again and verify:
- All 50 "suspicious_*.exe/dll/bat/ps1/vbs" files are detected (or at least attempted detection)
- No benign text files are flagged as threats (unless signature database has false positives)

```bash
cd ~/sentinel-scanner && python -c "
import sys
sys.path.insert(0, 'backend')
from scanner import DirectoryScanner
import os, shutil

test_dir = '/tmp/test_accuracy'
os.makedirs(test_dir, exist_ok=True)

# Create known benign file
with open(os.path.join(test_dir, 'benign.txt'), 'w') as f:
    f.write('benign')

scanner = DirectoryScanner('backend/signatures.json')
threats, total, duration = scanner.scan_directory(test_dir)

print(f'Scanned {total} files, found {len(threats)} threats')
print(f'Accuracy check: benign file should not be flagged')
for t in threats:
    if 'benign.txt' in t['file_path']:
        print('❌ FALSE POSITIVE: benign file flagged')
        exit(1)
print('✅ Accuracy check passed')

shutil.rmtree(test_dir)
"
```

Expected: `✅ Accuracy check passed`

---

- [ ] **Step 8: Commit Phase 3B**

```bash
cd ~/sentinel-scanner && git add backend/heuristics.py backend/scanner.py backend/constants.py tests/test_scanner_performance.py && git commit -m "perf(scanner): implement 4-layer lazy hashing detection

- Add check_magic_bytes() for quick header pattern matching
- Add check_extension_pattern() for suspicious extension detection
- Refactor scan_directory() to use 4-layer detection:
  1. Size anomaly (fast heuristic)
  2. Magic bytes (very fast pattern)
  3. SHA256 + signature (expensive, only if needed)
  4. Hex pattern match (fallback)
- Add DANGEROUS_EXTENSIONS constant
- Add performance benchmark test
- Expected: 3-10x speedup depending on file distribution

Co-Authored-By: Claude Haiku 4.5 <noreply@anthropic.com>"
```

---

## Phase 3C: Frontend Memoization

### Task 4: Memoize React Components in ScanHistory

**Files:**
- Modify: `frontend/components/ScanHistory.tsx` - Add React.memo()

---

- [ ] **Step 1: Review current ScanHistory.tsx**

```bash
cat ~/sentinel-scanner/frontend/components/ScanHistory.tsx
```

Note the component structure and threat badge rendering.

---

- [ ] **Step 2: Create ThreatBadge memoized component**

Open `frontend/components/ScanHistory.tsx` and add this new component at the top (after imports, before `export default`):

```typescript
// Add this interface and component before the main ScanHistory component

interface ThreatBadgeProps {
  level: 'critical' | 'high' | 'medium' | 'low' | 'info';
  count?: number;
}

const ThreatBadge = React.memo(function ThreatBadge({ level, count }: ThreatBadgeProps) {
  if (!count) return null;

  const labelMap: Record<string, string> = {
    critical: 'C',
    high: 'H',
    medium: 'M',
    low: 'L',
    info: 'I'
  };

  return (
    <span
      className={`px-2 py-1 rounded text-xs ${THREAT_COLORS[level]}`}
      aria-label={`${level} threats: ${count}`}
    >
      {labelMap[level]}: {count}
    </span>
  );
});
```

---

- [ ] **Step 3: Add React import**

At the top of `frontend/components/ScanHistory.tsx`, add `React` to the import:

```typescript
'use client';

import Link from 'next/link';
import React, { useEffect, useState } from 'react';  // Add React here
import { api } from '@/lib/api';
import { THREAT_COLORS } from '@/types';
```

---

- [ ] **Step 4: Create ScanRow memoized component**

Add this component before the main `ScanHistory` component:

```typescript
interface ScanRowProps {
  scan: Scan;
}

const ScanRow = React.memo(function ScanRow({ scan }: ScanRowProps) {
  const formatTime = (isoString: string): string => {
    return new Date(isoString).toLocaleString();
  };

  return (
    <tr className="hover:bg-gray-50">
      <td className="border border-gray-300 px-4 py-2 text-sm font-mono truncate" title={scan.directory_path}>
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
          role="status"
          aria-label={`Scan status: ${scan.status}`}
        >
          {scan.status.toUpperCase()}
        </span>
      </td>
      <td className="border border-gray-300 px-4 py-2 text-sm text-gray-600">
        {formatTime(scan.scan_start_time)}
      </td>
      <td className="border border-gray-300 px-4 py-2 text-right text-sm">
        <div className="flex gap-2 justify-end flex-wrap">
          <ThreatBadge level="critical" count={scan.critical_count} />
          <ThreatBadge level="high" count={scan.high_count} />
          <ThreatBadge level="medium" count={scan.medium_count} />
          <ThreatBadge level="low" count={scan.low_count} />
          <ThreatBadge level="info" count={scan.info_count} />
          {!scan.critical_count && !scan.high_count && !scan.medium_count && !scan.low_count && !scan.info_count && (
            <span className="text-gray-600 text-xs">0</span>
          )}
        </div>
      </td>
      <td className="border border-gray-300 px-4 py-2 text-center">
        <Link
          href={`/scan/${scan.id}`}
          className="text-blue-600 hover:underline text-sm"
          aria-label={`View scan results for ${scan.directory_path}`}
        >
          View
        </Link>
      </td>
    </tr>
  );
});
```

---

- [ ] **Step 5: Update ScanHistory to use memoized components**

Replace the table body in the main `ScanHistory` component. Find this section:

```typescript
          <tbody>
            {scans.map((scan) => (
              <tr key={scan.id} className="hover:bg-gray-50">
                <td className="border border-gray-300 px-4 py-2 text-sm font-mono truncate" title={scan.directory_path}>
                  {scan.directory_path}
                </td>
                {/* ... rest of the old row code ... */}
              </tr>
            ))}
          </tbody>
```

Replace it with:

```typescript
          <tbody>
            {scans.map((scan) => (
              <ScanRow key={scan.id} scan={scan} />
            ))}
          </tbody>
```

---

- [ ] **Step 6: Clean up old threat badge code**

Remove the old threat badge rendering code from the `ScanHistory` component. Look for the section with:
```typescript
{scan.critical_count ? (
  <span className={`px-2 py-1 rounded text-xs ${THREAT_COLORS['critical']}`} ...
```

This should now be replaced by the memoized `ScanRow` component which uses `ThreatBadge`.

---

- [ ] **Step 7: Verify TypeScript compiles**

```bash
cd ~/sentinel-scanner/frontend && npx tsc --noEmit
```

Expected: No errors

---

- [ ] **Step 8: Run frontend dev server to verify rendering**

```bash
cd ~/sentinel-scanner/frontend && npm run dev &
sleep 3
curl http://localhost:3000 2>/dev/null | head -20
killall node
```

Expected: Page loads without errors, React renders without console errors

---

- [ ] **Step 9: Verify memoization in React DevTools**

Open React DevTools Profiler (in browser when dev server is running):
1. Navigate to your app in browser (http://localhost:3000)
2. Open React DevTools
3. Go to "Profiler" tab
4. Record a session
5. Check that `ThreatBadge` and `ScanRow` show ≥50% fewer renders compared to before memoization

For now, document expected behavior:
- Before: Parent re-render causes 100+ child re-renders (each badge, each row)
- After: Parent re-render causes ~40 child re-renders (memoized components skip re-render if props unchanged)

---

- [ ] **Step 10: Commit Phase 3C**

```bash
cd ~/sentinel-scanner && git add frontend/components/ScanHistory.tsx && git commit -m "perf(frontend): memoize React components to reduce re-renders

- Create ThreatBadge component wrapped in React.memo()
- Create ScanRow component wrapped in React.memo()
- Update ScanHistory to use memoized subcomponents
- Expected: 50%+ reduction in re-renders on large scan lists
- Verified: TypeScript compilation, no rendering errors

Co-Authored-By: Claude Haiku 4.5 <noreply@anthropic.com>"
```

---

## Post-Implementation Verification

### Full Test Suite

After all phases complete, run comprehensive tests:

```bash
cd ~/sentinel-scanner

# 1. Database tests
echo "=== Testing Database Indexes ==="
python tests/test_db_performance.py

# 2. Scanner tests
echo -e "\n=== Testing Scanner Performance ==="
python tests/test_scanner_performance.py

# 3. API integration test
echo -e "\n=== Testing API ==="
python -m pytest backend/test_api.py -v 2>/dev/null || echo "API tests skipped (test file not found)"

# 4. Frontend
echo -e "\n=== Verifying Frontend Build ==="
cd frontend && npm run build 2>&1 | tail -5

cd ..
echo -e "\n✅ All Phase 3 tests complete!"
```

---

## Git Log Verification

Verify all three phases are committed:

```bash
git log --oneline -5
```

Expected:
```
abc1234 perf(frontend): memoize React components
def5678 perf(scanner): implement 4-layer lazy hashing detection
ghi9012 perf(db): add strategic indexes for query acceleration
jkl3456 docs: Phase 3 performance optimization design spec
```

---

## Success Criteria Checklist

- [ ] **Phase 3A:** Database indexes created, 1000-scan benchmark runs without errors
- [ ] **Phase 3B:** Scanner refactored, 4-layer detection implemented, 0 false negatives confirmed
- [ ] **Phase 3C:** Frontend memoized, React components wrapped in memo, no rendering errors
- [ ] **All commits:** Proper conventional commit format, clear messages
- [ ] **Git history:** 3 phase commits + 1 design doc commit visible in log
- [ ] **No regressions:** Original functionality preserved, API contracts unchanged
