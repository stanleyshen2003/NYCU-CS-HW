# Phase 4: Testing & QA Design

**Date:** 2026-05-26
**Status:** Design Approved
**Author:** Claude Code (員工克勞德)

---

## Overview

Phase 4 implements comprehensive unit testing across backend and E2E testing for frontend, with GitHub CI/CD integration. Target: **>80% code coverage** with focus on **functionality verification** (no performance benchmarks).

**Architecture:**
- **Backend:** Pure unit tests with mocked dependencies (no integration testing)
- **Frontend:** Jest unit tests + Playwright E2E tests
- **CI/CD:** GitHub Actions workflow on every push

**Tech Stack:** pytest, Jest, Playwright, GitHub Actions

---

## Phase 4A: Backend Unit Tests (pytest)

### 1. conftest.py - Test Fixtures

**Purpose:** Centralized pytest fixtures for mocked dependencies

**Fixtures to Create:**
```python
# Database fixtures (mocked)
@pytest.fixture
def mock_db():
    """Mock database connection with in-memory SQLite"""

@pytest.fixture
def mock_signatures():
    """Mock signature database with test data"""

# Scanner fixtures
@pytest.fixture
def scanner(mock_signatures):
    """DirectoryScanner instance with mocked signatures"""

@pytest.fixture
def temp_test_files(tmp_path):
    """Create temporary test files and directories"""
    # benign.txt, suspicious.exe, large_file.bin, symlinks, permission errors
```

### 2. test_api.py - API Endpoint Integration Tests

**Coverage:** 3 API endpoints

**Test Cases:**

**POST /scan**
- Valid request → returns scan_id + metadata
- Invalid directory path → 400 error
- Permission denied → 403 error
- Scan completed with threats found
- Scan completed with no threats

**GET /scans**
- List all scans (pagination: limit=20, offset=0)
- Pagination: different limit/offset values
- Empty list (no scans)
- Invalid pagination params (limit > 100)

**GET /scan/{id}**
- Existing scan → full details with threats
- Non-existent scan → 404 error
- Scan with no threats
- Scan with mixed threat levels

**Expected:** ~15 test cases, ~50-60% API coverage

### 3. test_scanner.py - Scanner Logic Tests

**Coverage:** 4-layer detection and edge cases

**Test Cases:**

**Layer 1: Size Anomaly**
- Large file detected (size > threshold)
- Normal file passed through
- Empty file handled

**Layer 2: Magic Bytes**
- PE executable magic bytes match
- ELF binary magic bytes match
- Normal file (no match)
- File too small for magic check

**Layer 3: SHA256 + Signature**
- Hash matches known signature
- Hash doesn't match (continues to Layer 4)

**Layer 4: Hex Pattern**
- Pattern matches in hex data
- No pattern match (benign)

**Edge Cases:**
- Symlinks skipped (not scanned)
- Hidden directories excluded (starts with .)
- Permission errors logged and skipped
- Large directory (100+ files)
- Mixed file types

**Expected:** ~20 test cases, ~70-75% scanner coverage

### 4. test_heuristics.py - Heuristics Functions

**Coverage:** All heuristics functions

**Test Cases:**

**check_size_anomaly()**
- Large file → threat detected
- Normal file → no threat
- Empty file → no threat

**check_magic_bytes()**
- PE executable magic match
- ELF binary magic match
- Unknown magic → no threat
- File not found → handled gracefully

**check_extension_pattern()**
- Dangerous extension (.exe, .dll, .ps1) → True
- Safe extension (.txt, .pdf, .doc) → False
- Case insensitive (.EXE, .Dll) → True

**Expected:** ~15 test cases, ~80-85% heuristics coverage

---

## Phase 4B: Frontend Tests

### 1. Jest Unit Tests

**Components:**

**ScanForm.tsx**
- Form renders with input fields
- Submit button sends POST /scan request
- Error handling: invalid directory
- Loading state during scan
- Success: navigate to results

**ScanHistory.tsx**
- Component renders scan list
- ThreatBadge shows threat counts
- ScanRow renders each scan properly
- Empty state when no scans
- Error state with retry button
- Click "View" navigates to detail page

**ScanRow.tsx**
- Renders table row with all columns
- formatTime converts ISO to local time
- Threat badges show only non-zero counts
- Links to scan detail page

**ThreatBadge.tsx**
- Shows badge when count > 0
- Returns null when count = 0 (memoization optimization)
- Displays correct abbreviation (C, H, M, L, I)

**Libraries:**

**streamParser.ts**
- Parse valid NDJSON stream
- Handle incomplete lines
- UTF-8 multi-byte characters
- Buffer overflow protection
- Error handling: malformed JSON

**api.ts**
- GET request with query params
- POST request with body
- Response error handling
- Automatic JSON parsing

**Expected:** ~20-25 test cases, ~70% frontend component coverage

### 2. Playwright E2E Tests

**Scenarios:**

**Full Scan Flow**
1. User opens app
2. Enters directory path in ScanForm
3. Clicks "Start Scan"
4. Sees loading state
5. Scan completes
6. Results display in ScanHistory
7. Click "View" to see details

**Error Scenarios**
- Invalid directory path → error message
- Permission denied → error message
- Scan timeout → handled gracefully

**Expected:** ~5-8 E2E tests, ~10-15% additional coverage

---

## Phase 4C: GitHub CI/CD

### Workflow File: `.github/workflows/test.yml`

```yaml
name: Tests

on: [push, pull_request]

jobs:
  backend-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      - run: pip install pytest
      - run: cd backend && pytest -v

  frontend-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: '18'
      - run: cd frontend && npm ci
      - run: cd frontend && npm run test
      - run: cd frontend && npx playwright install
      - run: cd frontend && npx playwright test

  coverage:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pytest --cov=backend tests/
      - uses: codecov/codecov-action@v3
```

**On Failure:** Block PR merge with failure status

---

## Coverage Target

| Component | Target | Strategy |
|-----------|--------|----------|
| Backend API | 60%+ | Unit tests (mocked) |
| Backend Scanner | 75%+ | Unit tests (mocked files) |
| Backend Heuristics | 85%+ | Direct function tests |
| Frontend Components | 70%+ | Jest unit tests |
| Frontend E2E | 50%+ | Playwright scenarios |
| **Overall** | **>80%** | Combined coverage |

---

## Implementation Order

1. **conftest.py** - Set up fixtures (foundation)
2. **test_heuristics.py** - Easy to test (no dependencies)
3. **test_scanner.py** - Medium complexity
4. **test_api.py** - Uses scanner + DB
5. **Jest tests** - React component tests
6. **Playwright tests** - E2E full flow
7. **.github/workflows/test.yml** - CI/CD setup

---

## Success Criteria

✅ **Backend:**
- [ ] All unit tests passing (>50 tests)
- [ ] No mocking issues
- [ ] Edge cases covered (symlinks, permissions, large files)
- [ ] >80% backend coverage

✅ **Frontend:**
- [ ] Jest tests passing (>20 tests)
- [ ] Playwright E2E passing (>5 tests)
- [ ] All memoized components verified
- [ ] >70% frontend coverage

✅ **CI/CD:**
- [ ] GitHub Actions workflow runs on push
- [ ] Tests block PR merge on failure
- [ ] Coverage reports generated
- [ ] All green on master

---

## Metrics - Target

| Metric | Target |
|--------|--------|
| Backend Unit Tests | 50+ |
| Frontend Unit Tests | 20+ |
| E2E Tests | 5+ |
| **Total Tests** | **75+** |
| **Overall Coverage** | **>80%** |
| **Test Execution Time** | <2 min |

---

## Non-Scope (Intentionally Excluded)

- ❌ Integration tests (real DB)
- ❌ Performance benchmarks
- ❌ Load testing
- ❌ Security scanning
- ❌ Visual regression testing

---

## Timeline

- **Phase 4A (Backend):** 1 day
- **Phase 4B (Frontend):** 1 day
- **Phase 4C (CI/CD):** 0.5 days
- **Total:** 2-2.5 days to >80% coverage

---

*Last updated: 2026-05-26*
*Next: Implementation Plan*
