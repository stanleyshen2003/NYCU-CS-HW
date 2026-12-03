// Wire format shared by the streaming /scan endpoint and the /scan/{id} detail.
// Matches backend/models.py (the evidence-classifier schema).

export type Tier = "skipped" | "high" | "suspicious" | "clean";

export type EvidenceKind = "identity" | "content" | "similarity" | "anomaly";

export interface EvidenceRecord {
  kind: EvidenceKind;
  detector: string;
  reason: string;
  payload: Record<string, unknown>;
}

export interface ScanRequest {
  directory_path: string;
}

export interface ThreatResult {
  file_path: string;
  file_size_bytes: number;
  tier: Tier;
  evidence: EvidenceRecord[];
  skipped_reason: string | null;
  size_limit_bytes?: number | null;
  detected_timestamp: string;
}

export interface ScanSummary {
  high_count: number;
  suspicious_count: number;
  clean_count: number;
  skipped_count: number;
}

export interface ScanMetadata {
  scan_time: string;
  directory_scanned: string;
  total_files_scanned: number;
  scan_duration_seconds: number;
}

export interface ScanResponse {
  status: "success" | "error";
  scan_metadata?: ScanMetadata;
  summary?: ScanSummary;
  threats?: ThreatResult[];
  error?: string;
}

export interface ScanListItem {
  id: string;
  directory_path: string;
  status: "running" | "completed" | "error";
  scan_start_time: string;
  scan_end_time?: string;
  total_files_scanned?: number;
  threats_found: number;
  high_count: number;
  suspicious_count: number;
  clean_count: number;
  skipped_count: number;
}

export interface ScanListResponse {
  status: "success" | "error";
  scans?: ScanListItem[];
  total?: number;
  limit?: number;
  offset?: number;
  error?: string;
}

// Tailwind classes used by the few tier-color callsites. Kept here so the
// palette is centralized; component-local Badge variants are derived from
// `TIER_BADGE_VARIANT` instead.
export const TIER_COLORS: Record<Tier, string> = {
  skipped: "bg-amber-600 text-white",
  high: "bg-red-600 text-white",
  suspicious: "bg-yellow-500 text-black",
  clean: "bg-gray-500 text-white",
};
