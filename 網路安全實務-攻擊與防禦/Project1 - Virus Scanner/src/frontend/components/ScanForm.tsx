'use client';

import { useState, useRef } from 'react';
import { useRouter } from 'next/navigation';
import { parseStreamEvents, StreamEvent } from '@/lib/streamParser';
import ProgressIndicator from './ProgressIndicator';
import ZipUploadForm from './ZipUploadForm';
import { getApiBaseUrl } from '@/lib/api';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';

interface ScanFormProps {
  onScanStart?: (scanId: string) => void;
}

type ScanPhase = 'idle' | 'scanning' | 'completing';

function DirectoryScanForm({ onScanStart }: ScanFormProps) {
  const [directoryPath, setDirectoryPath] = useState('');
  const [error, setError] = useState('');
  const [phase, setPhase] = useState<ScanPhase>('idle');
  const [filesScanned, setFilesScanned] = useState(0);
  const [currentFile, setCurrentFile] = useState('');
  const [threatCount, setThreatCount] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const startTimeRef = useRef<number>(0);
  const elapsedIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const router = useRouter();

  const resetState = () => {
    setFilesScanned(0);
    setCurrentFile('');
    setThreatCount(0);
    setElapsedSeconds(0);
    if (elapsedIntervalRef.current) {
      clearInterval(elapsedIntervalRef.current);
      elapsedIntervalRef.current = null;
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (!directoryPath.trim()) {
      setError('Please enter a directory path');
      return;
    }
    setPhase('scanning');
    resetState();
    startTimeRef.current = Date.now();
    elapsedIntervalRef.current = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 500);

    let scanId = '';
    let hadError = false;
    try {
      const response = await fetch(`${getApiBaseUrl()}/scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory_path: directoryPath }),
      });
      if (!response.ok) {
        throw new Error(`Request failed: ${response.status} ${response.statusText}`);
      }
      await parseStreamEvents(response, (event: StreamEvent) => {
        switch (event.type) {
          case 'start':
            scanId = event.scan_id;
            onScanStart?.(scanId);
            break;
          case 'progress':
            setFilesScanned(event.files_scanned);
            setCurrentFile(event.current_file);
            break;
          case 'threat':
            setThreatCount((c) => c + 1);
            break;
          case 'complete':
            setPhase('completing');
            break;
          case 'error':
            hadError = true;
            setError(event.error);
            setPhase('idle');
            break;
        }
      });
      if (scanId && !hadError) {
        router.push(`/scan/${scanId}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run scan');
      setPhase('idle');
    } finally {
      if (elapsedIntervalRef.current) {
        clearInterval(elapsedIntervalRef.current);
        elapsedIntervalRef.current = null;
      }
    }
  };

  const isRunning = phase !== 'idle';

  return (
    <div className="space-y-4">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="directory">Directory Path</Label>
          <Input
            id="directory"
            type="text"
            value={directoryPath}
            onChange={(e) => setDirectoryPath(e.target.value)}
            placeholder="/path/to/scan"
            disabled={isRunning}
          />
        </div>
        {error && (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <Button type="submit" disabled={isRunning} className="w-full">
          {phase === 'scanning' && 'Scanning...'}
          {phase === 'completing' && 'Loading results...'}
          {phase === 'idle' && 'Start Scan'}
        </Button>
      </form>
      {isRunning && (
        <div className="rounded-lg border bg-muted/40 p-4 space-y-3">
          <div className="flex justify-between text-sm">
            <span className="text-muted-foreground">
              <strong className="text-foreground">{filesScanned.toLocaleString()}</strong> files scanned
            </span>
            <span className="text-muted-foreground">
              <strong className="text-foreground">{threatCount}</strong> threats found
            </span>
          </div>
          <ProgressIndicator
            filesScanned={filesScanned}
            totalFiles={filesScanned}
            elapsedSeconds={elapsedSeconds}
            currentFile={currentFile || '—'}
          />
        </div>
      )}
    </div>
  );
}

export default function ScanForm(props: ScanFormProps) {
  return (
    <Tabs defaultValue="directory" className="w-full">
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="directory">Directory path</TabsTrigger>
        <TabsTrigger value="upload">Upload zip</TabsTrigger>
      </TabsList>
      <TabsContent value="directory" className="pt-4">
        <DirectoryScanForm {...props} />
      </TabsContent>
      <TabsContent value="upload" className="pt-4">
        <ZipUploadForm {...props} />
      </TabsContent>
    </Tabs>
  );
}
