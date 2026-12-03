"""Test isolation: redirect the production DB and SigDB to temp paths.

Without this, every API test that constructs `main.app` would (a) write rows
into the real sentinel.db and (b) try to load ~370 MB of signature artifacts
into RAM via the production data/sigdb/, which exhausts memory and hangs the
suite.
"""

from __future__ import annotations

import os
import tempfile
from typing import Iterator

import pytest

# Point the scanner at an empty temp sigdb BEFORE any test module imports main.
_EMPTY_SIGDB = tempfile.mkdtemp(prefix="sentinel_test_sigdb_")
os.environ["SENTINEL_SIGDB_PATH"] = _EMPTY_SIGDB


@pytest.fixture(autouse=True, scope="session")
def _isolate_sentinel_db() -> Iterator[None]:
    import db as db_module

    tmp = tempfile.NamedTemporaryFile(suffix="_test_sentinel.db", delete=False)
    tmp.close()
    original = db_module.DB_PATH
    db_module.DB_PATH = tmp.name
    db_module.init_db()
    try:
        yield
    finally:
        db_module.DB_PATH = original
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        try:
            os.rmdir(_EMPTY_SIGDB)
        except OSError:
            pass
