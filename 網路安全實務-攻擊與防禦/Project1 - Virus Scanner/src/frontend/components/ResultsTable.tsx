'use client';

import React from 'react';
import { ThreatResult, Tier, EvidenceRecord } from '@/types';
import { FilterCriteria } from './FilterBar';
import { Badge } from '@/components/ui/badge';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Alert, AlertDescription } from '@/components/ui/alert';

interface ResultsTableProps {
  threats: ThreatResult[];
  filters?: FilterCriteria;
}

type BadgeVariant = 'default' | 'secondary' | 'destructive' | 'outline';

const TIER_BADGE_VARIANT: Record<Tier, BadgeVariant> = {
  skipped: 'secondary',
  high: 'destructive',
  suspicious: 'default',
  clean: 'outline',
};

const TIER_BADGE_EXTRA: Partial<Record<Tier, string>> = {
  skipped: 'bg-amber-500/30 text-foreground',
  high: 'bg-destructive/20',
  suspicious: 'bg-yellow-500/30 text-foreground',
  clean: 'opacity-70',
};

const TIER_SORT_ORDER: Record<Tier, number> = {
  skipped: 0,
  high: 1,
  suspicious: 2,
  clean: 3,
};

function summarizeEvidence(threat: ThreatResult): string {
  if (threat.skipped_reason) {
    return `Skipped: ${threat.skipped_reason}`;
  }
  if (!threat.evidence.length) {
    return '—';
  }
  return threat.evidence.map((e) => e.reason).join(' · ');
}

function ResultsTable({ threats, filters }: ResultsTableProps) {
  const filteredThreats = threats
    .slice()
    .sort((a, b) => TIER_SORT_ORDER[a.tier] - TIER_SORT_ORDER[b.tier])
    .filter((threat) => {
    if (filters?.tier && filters.tier !== 'all') {
      if (threat.tier !== filters.tier) {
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
      <Alert className="mt-6">
        <AlertDescription>No threats detected.</AlertDescription>
      </Alert>
    );
  }

  if (filteredThreats.length === 0) {
    return (
      <Alert className="mt-6">
        <AlertDescription>No threats match the current filters.</AlertDescription>
      </Alert>
    );
  }

  return (
    <div className="mt-6">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Tier</TableHead>
            <TableHead>File Path</TableHead>
            <TableHead>Evidence</TableHead>
            <TableHead className="text-right">Size</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {filteredThreats.map((threat) => (
            <TableRow
              key={`${threat.tier}:${threat.file_path}:${threat.detected_timestamp}`}
            >
              <TableCell>
                <Badge
                  variant={TIER_BADGE_VARIANT[threat.tier]}
                  className={TIER_BADGE_EXTRA[threat.tier]}
                >
                  {threat.tier.toUpperCase()}
                </Badge>
              </TableCell>
              <TableCell
                className="font-mono text-sm max-w-[320px] truncate"
                title={threat.file_path}
              >
                {threat.file_path}
              </TableCell>
              <TableCell className="text-sm">
                {summarizeEvidence(threat)}
                {threat.evidence.length > 0 && (
                  <div className="mt-1 flex gap-1.5 flex-wrap">
                    {threat.evidence.map((e: EvidenceRecord, idx: number) => (
                      <Badge
                        key={`${e.detector}-${idx}`}
                        variant="secondary"
                        className="text-xs font-normal"
                      >
                        {e.detector}
                      </Badge>
                    ))}
                  </div>
                )}
              </TableCell>
              <TableCell className="text-right text-sm text-muted-foreground">
                {(threat.file_size_bytes / 1024).toFixed(1)} KB
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

export default React.memo(ResultsTable);
