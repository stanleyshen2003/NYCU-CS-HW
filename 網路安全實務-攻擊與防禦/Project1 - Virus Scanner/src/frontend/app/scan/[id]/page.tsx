'use client';

import { useEffect, useState, useRef } from 'react';
import { useParams } from 'next/navigation';
import ScanResultPage from '@/components/ScanResultPage';
import { FilterCriteria } from '@/components/FilterBar';
import { ScanSummary, ScanMetadata, ThreatResult } from '@/types';
import { api } from '@/lib/api';

// Using ThreatResult from types, aliased as ThreatData for local compatibility
type ThreatData = ThreatResult;

interface ScanState {
  status: 'loading' | 'completed' | 'error';
  filesScanned: number;
  totalFiles: number;
  threats: ThreatData[];
  summary: ScanSummary | null;
  scanMetadata: ScanMetadata | null;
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
  });
  const [filters, setFilters] = useState<FilterCriteria>({
    tier: 'all',
    fileExtension: '',
    filePathSearch: '',
  });
  const startTimeRef = useRef<number>(Date.now());
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    const fetchScan = async () => {
      try {
        const data = await api.get<{
          status: 'success' | 'error';
          scan_metadata?: ScanMetadata;
          summary?: ScanSummary;
          threats?: ThreatData[];
          error?: string;
        }>(`/scan/${scanId}`);

        if (data.status === 'success' && data.scan_metadata) {
          setState({
            status: 'completed',
            filesScanned: data.scan_metadata.total_files_scanned || 0,
            totalFiles: data.scan_metadata.total_files_scanned || 0,
            threats: data.threats || [],
            summary: data.summary || null,
            scanMetadata: data.scan_metadata,
          });
        } else {
          setState((s) => ({
            ...s,
            status: 'error',
            error: data.error || 'Unknown error',
          }));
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

    fetchScan();
  }, [scanId]);


  return (
    <ScanResultPage
      scanId={scanId}
      status={state.status}
      filesScanned={state.filesScanned}
      totalFiles={state.totalFiles}
      threats={state.threats}
      summary={state.summary}
      scanMetadata={state.scanMetadata}
      error={state.error}
      filters={filters}
      onFilterChange={setFilters}
      elapsedSeconds={elapsedSeconds}
    />
  );
}
