'use client';

import { useState } from 'react';
import ScanForm from '@/components/ScanForm';
import ScanHistory from '@/components/ScanHistory';
import { ThemeToggle } from '@/components/theme-toggle';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card';

export default function Home() {
  const [refreshHistory, setRefreshHistory] = useState(false);

  const handleScanStart = (_scanId: string) => {
    // Refresh history when scan completes (trigger re-render)
    setTimeout(() => setRefreshHistory(!refreshHistory), 1000);
  };

  return (
    <main className="min-h-screen bg-background">
      <div className="max-w-4xl mx-auto py-8 px-4 space-y-6">
        {/* Header */}
        <header className="flex items-start justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-3xl font-semibold tracking-tight text-foreground">
              Sentinel Scanner
            </h1>
            <p className="text-muted-foreground">
              Signature-based malware detection system
            </p>
          </div>
          <ThemeToggle />
        </header>

        {/* Scan Form */}
        <Card>
          <CardHeader>
            <CardTitle>Start Scan</CardTitle>
            <CardDescription>
              Provide a directory path to begin scanning for threats.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ScanForm onScanStart={handleScanStart} />
          </CardContent>
        </Card>

        {/* Scan History */}
        <Card>
          <CardHeader>
            <CardTitle>Scan History</CardTitle>
            <CardDescription>Past scans and their results.</CardDescription>
          </CardHeader>
          <CardContent>
            <ScanHistory key={refreshHistory ? 'refresh' : 'normal'} />
          </CardContent>
        </Card>
      </div>
    </main>
  );
}
