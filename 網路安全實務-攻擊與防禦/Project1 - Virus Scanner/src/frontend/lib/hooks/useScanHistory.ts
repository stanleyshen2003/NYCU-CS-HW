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
