'use client';

import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import FilterBar, { FilterCriteria } from '@/components/FilterBar';
import ResultsTable from '@/components/ResultsTable';
import { ScanSummary, ScanMetadata, ThreatResult } from '@/types';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { ThemeToggle } from '@/components/theme-toggle';

interface ScanResultPageProps {
  scanId: string;
  status: 'loading' | 'completed' | 'error';
  filesScanned: number;
  totalFiles: number;
  threats: ThreatResult[];
  summary: ScanSummary | null;
  scanMetadata: ScanMetadata | null;
  error?: string;
  filters: FilterCriteria;
  onFilterChange: (filters: FilterCriteria) => void;
  elapsedSeconds: number;
}

type BadgeVariant = 'default' | 'secondary' | 'destructive' | 'outline';

const STATUS_VARIANT: Record<
  ScanResultPageProps['status'],
  BadgeVariant
> = {
  completed: 'default',
  error: 'destructive',
  loading: 'secondary',
};

interface StatBlockProps {
  label: string;
  value: number;
  emphasis?: boolean;
}

function StatBlock({ label, value, emphasis }: StatBlockProps) {
  return (
    <div className="rounded-lg bg-muted/40 p-4 text-center">
      <div
        className={
          emphasis
            ? 'text-2xl font-semibold text-foreground'
            : 'text-2xl font-semibold text-foreground'
        }
      >
        {value}
      </div>
      <div className="text-muted-foreground text-xs uppercase tracking-wide mt-1">
        {label}
      </div>
    </div>
  );
}

export default function ScanResultPage({
  scanId,
  status,
  threats,
  summary,
  scanMetadata,
  error,
  filters,
  onFilterChange,
}: ScanResultPageProps) {
  const totalScanned = scanMetadata?.total_files_scanned ?? threats.length;
  return (
    <main className="min-h-screen bg-background">
      <div className="max-w-4xl mx-auto py-8 px-4 space-y-6">
        <div className="flex items-center justify-between">
          <Button
            variant="ghost"
            size="sm"
            nativeButton={false}
            render={
              <Link href="/" aria-label="Back to scans">
                <ArrowLeft className="h-4 w-4 mr-2" />
                Back to scans
              </Link>
            }
          />

          <ThemeToggle />
        </div>

        <Card>
          <CardHeader>
            <div className="flex items-start justify-between gap-4">
              <div className="space-y-1">
                <CardTitle className="text-2xl">Scan Result</CardTitle>
                <CardDescription className="font-mono text-xs">
                  ID: {scanId}
                </CardDescription>
              </div>
              <Badge variant={STATUS_VARIANT[status]}>
                {status.toUpperCase()}
              </Badge>
            </div>
          </CardHeader>
        </Card>

        {status === 'error' && (
          <Alert variant="destructive">
            <AlertTitle>Scan failed</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {threats.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Results</CardTitle>
              <CardDescription>
                {threats.length} of {totalScanned} file{totalScanned === 1 ? '' : 's'} flagged.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <FilterBar onFilterChange={onFilterChange} />
              <ResultsTable threats={threats} filters={filters} />
              {summary && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <StatBlock label="Skipped" value={summary.skipped_count} />
                  <StatBlock label="High" value={summary.high_count} />
                  <StatBlock label="Suspicious" value={summary.suspicious_count} />
                  <StatBlock label="Clean" value={summary.clean_count} />
                </div>
              )}
            </CardContent>
          </Card>
        )}

        {status === 'completed' && threats.length === 0 && (
          <Alert>
            <AlertTitle>Scan completed</AlertTitle>
            <AlertDescription>No threats detected.</AlertDescription>
          </Alert>
        )}
      </div>
    </main>
  );
}
