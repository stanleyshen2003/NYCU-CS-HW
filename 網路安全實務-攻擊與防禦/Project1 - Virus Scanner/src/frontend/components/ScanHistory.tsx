'use client';

import Link from 'next/link';
import React, { useEffect, useState } from 'react';
import { api } from '@/lib/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Tier } from '@/types';

interface Scan {
  id: string;
  directory_path: string;
  status: string;
  scan_start_time: string;
  scan_end_time?: string;
  total_files_scanned?: number;
  threats_found?: number;
  high_count?: number;
  suspicious_count?: number;
  clean_count?: number;
  skipped_count?: number;
}

type LoadingState = 'loading' | 'success' | 'error';

type BadgeVariant = 'default' | 'secondary' | 'destructive' | 'outline';

interface TierBadgeProps {
  tier: Tier;
  count?: number;
}

const TIER_BADGE_VARIANT: Record<Tier, BadgeVariant> = {
  skipped: 'secondary',
  high: 'destructive',
  suspicious: 'default',
  clean: 'outline',
};

const TIER_LABEL: Record<Tier, string> = {
  skipped: 'SK',
  high: 'H',
  suspicious: 'S',
  clean: 'C',
};

export const TierBadge = React.memo(function TierBadge({
  tier,
  count,
}: TierBadgeProps) {
  if (!count) return null;
  return (
    <Badge
      variant={TIER_BADGE_VARIANT[tier]}
      aria-label={`${tier} threats: ${count}`}
    >
      {TIER_LABEL[tier]}: {count}
    </Badge>
  );
});

interface ScanRowProps {
  scan: Scan;
}

const STATUS_VARIANT: Record<string, BadgeVariant> = {
  completed: 'default',
  running: 'secondary',
  error: 'destructive',
};

export const ScanRow = React.memo(function ScanRow({ scan }: ScanRowProps) {
  const formatTime = (isoString: string): string => {
    return new Date(isoString).toLocaleString();
  };

  const hasThreats =
    !!scan.high_count || !!scan.suspicious_count || !!scan.clean_count || !!scan.skipped_count;

  return (
    <TableRow>
      <TableCell
        className="font-mono text-sm max-w-[280px] truncate"
        title={scan.directory_path}
      >
        {scan.directory_path.startsWith('zip://') ? (
          <span className="inline-flex items-center gap-1.5">
            <span>{scan.directory_path.slice('zip://'.length)}</span>
            <Badge variant="secondary">ZIP</Badge>
          </span>
        ) : (
          scan.directory_path
        )}
      </TableCell>
      <TableCell>
        <Badge
          variant={STATUS_VARIANT[scan.status] ?? 'outline'}
          aria-label={`Scan status: ${scan.status}`}
        >
          {scan.status.toUpperCase()}
        </Badge>
      </TableCell>
      <TableCell className="text-sm text-muted-foreground">
        {formatTime(scan.scan_start_time)}
      </TableCell>
      <TableCell className="text-right">
        <div className="flex gap-1.5 justify-end flex-wrap">
          <TierBadge tier="skipped" count={scan.skipped_count} />
          <TierBadge tier="high" count={scan.high_count} />
          <TierBadge tier="suspicious" count={scan.suspicious_count} />
          <TierBadge tier="clean" count={scan.clean_count} />
          {!hasThreats && (
            <span className="text-muted-foreground text-xs">0</span>
          )}
        </div>
      </TableCell>
      <TableCell className="text-center">
        <Button
          variant="link"
          size="sm"
          nativeButton={false}
          render={
            <Link
              href={`/scan/${scan.id}`}
              aria-label={`View scan results for ${scan.directory_path}`}
            >
              View
            </Link>
          }
        />
      </TableCell>
    </TableRow>
  );
});

export default function ScanHistory() {
  const [scans, setScans] = useState<Scan[]>([]);
  const [status, setStatus] = useState<LoadingState>('loading');
  const [error, setError] = useState<string>('');

  const fetchScans = async () => {
    setStatus('loading');
    setError('');
    try {
      const data = await api.get<{ scans: Scan[] }>('/scans');

      if (!Array.isArray(data.scans)) {
        throw new Error('Invalid response format: scans must be an array');
      }

      setScans(data.scans || []);
      setStatus('success');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unknown error occurred';
      setError(message);
      setStatus('error');
      console.error('Failed to fetch scans:', err);
    }
  };

  useEffect(() => {
    fetchScans();
  }, []);

  if (status === 'loading') {
    return (
      <div className="text-muted-foreground text-sm" role="status" aria-live="polite">
        Loading scan history...
      </div>
    );
  }

  if (status === 'error') {
    return (
      <Alert variant="destructive">
        <AlertTitle>Failed to load scan history</AlertTitle>
        <AlertDescription className="space-y-3">
          <p>{error}</p>
          <Button variant="destructive" size="sm" onClick={fetchScans}>
            Retry
          </Button>
        </AlertDescription>
      </Alert>
    );
  }

  if (scans.length === 0) {
    return (
      <div className="text-muted-foreground text-sm">
        No scans yet. Start a new scan above.
      </div>
    );
  }

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Directory</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>Scan Time</TableHead>
          <TableHead className="text-right">Threats</TableHead>
          <TableHead className="text-center">Action</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {scans.map((scan) => (
          <ScanRow key={scan.id} scan={scan} />
        ))}
      </TableBody>
    </Table>
  );
}
