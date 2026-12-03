"""Pydantic API models for Sentinel Scanner."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel


Tier = Literal["high", "suspicious", "clean", "skipped"]


class EvidenceRecord(BaseModel):
    """Wire-format mirror of evidence.Evidence."""
    kind: Literal["identity", "content", "similarity", "anomaly"]
    detector: str
    reason: str
    payload: Dict[str, Any] = {}


class ScanRequest(BaseModel):
    directory_path: str


class ThreatResult(BaseModel):
    """A single threat / skipped-file result."""
    file_path: str
    file_size_bytes: int
    tier: Tier
    evidence: List[EvidenceRecord] = []
    skipped_reason: Optional[str] = None
    size_limit_bytes: Optional[int] = None
    detected_timestamp: datetime


class ScanSummary(BaseModel):
    """Per-scan tier counts."""
    high_count: int = 0
    suspicious_count: int = 0
    clean_count: int = 0
    skipped_count: int = 0


class ScanMetadata(BaseModel):
    scan_time: datetime
    directory_scanned: str
    total_files_scanned: int
    scan_duration_seconds: float


class ScanResponse(BaseModel):
    status: Literal["success", "error"]
    scan_metadata: ScanMetadata
    summary: ScanSummary
    threats: List[ThreatResult]


class ErrorResponse(BaseModel):
    status: Literal["error"]
    error: str


class StreamProgressEvent(BaseModel):
    type: Literal["progress"]
    files_scanned: int
    total_files: int
    current_file: str


class StreamThreatEvent(BaseModel):
    type: Literal["threat"]
    file_path: str
    file_size_bytes: int
    tier: Tier
    evidence: List[EvidenceRecord] = []
    skipped_reason: Optional[str] = None
    size_limit_bytes: Optional[int] = None
    detected_timestamp: str


class StreamCompleteEvent(BaseModel):
    type: Literal["complete"]
    scan_metadata: ScanMetadata
    summary: ScanSummary
    threats: List[ThreatResult]


class StreamErrorEvent(BaseModel):
    type: Literal["error"]
    error: str


class ScanListItem(BaseModel):
    id: str
    directory_path: str
    status: Literal["running", "completed", "error"]
    scan_start_time: str
    scan_end_time: Optional[str] = None
    total_files_scanned: Optional[int] = None
    threats_found: Optional[int] = 0
    high_count: Optional[int] = 0
    suspicious_count: Optional[int] = 0
    clean_count: Optional[int] = 0
    skipped_count: Optional[int] = 0


class ScanListResponse(BaseModel):
    status: Literal["success"]
    scans: List[ScanListItem]
    total: int
    limit: int
    offset: int


class ScanDetailResponse(BaseModel):
    status: Literal["success", "error"]
    scan_id: Optional[str] = None
    scan_metadata: Optional[ScanMetadata] = None
    summary: Optional[ScanSummary] = None
    threats: Optional[List[ThreatResult]] = None
    error: Optional[str] = None


class ScanStartResponse(BaseModel):
    status: Literal["success", "error"]
    scan_id: Optional[str] = None
    error: Optional[str] = None
