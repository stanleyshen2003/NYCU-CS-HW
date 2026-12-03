'use client';

import { useEffect, useRef, useState } from 'react';
import { useRouter } from 'next/navigation';
import { parseStreamEventsFromXhr, StreamEvent } from '@/lib/streamParser';
import { getApiBaseUrl } from '@/lib/api';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import ProgressIndicator from './ProgressIndicator';

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

type Phase = 'idle' | 'uploading' | 'scanning' | 'completing';

interface ZipUploadFormProps {
  onScanStart?: (scanId: string) => void;
}

export default function ZipUploadForm({ onScanStart }: ZipUploadFormProps) {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState('');
  const [phase, setPhase] = useState<Phase>('idle');
  const [uploadPercent, setUploadPercent] = useState(0);
  const [filesScanned, setFilesScanned] = useState(0);
  const [totalFiles, setTotalFiles] = useState(0);
  const [currentFile, setCurrentFile] = useState('');
  const [threatCount, setThreatCount] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const startTimeRef = useRef(0);
  const intervalRef = useRef<NodeJS.Timeout | null>(null);
  const xhrRef = useRef<XMLHttpRequest | null>(null);
  const detachStreamRef = useRef<(() => void) | null>(null);
  const router = useRouter();

  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      if (xhrRef.current) {
        xhrRef.current.abort();
        xhrRef.current = null;
      }
      if (detachStreamRef.current) {
        detachStreamRef.current();
        detachStreamRef.current = null;
      }
    };
  }, []);

  const handleFile = (f: File | null) => {
    setError('');
    if (!f) {
      setFile(null);
      return;
    }
    if (f.size > MAX_UPLOAD_BYTES) {
      setError(`File exceeds 100 MB limit (got ${formatSize(f.size)}).`);
      setFile(null);
      return;
    }
    setFile(f);
  };

  const handleStart = () => {
    if (!file) return;
    setError('');
    setPhase('uploading');
    setUploadPercent(0);
    setFilesScanned(0);
    setTotalFiles(0);
    setCurrentFile('');
    setThreatCount(0);
    setElapsedSeconds(0);
    startTimeRef.current = Date.now();
    intervalRef.current = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 500);

    const xhr = new XMLHttpRequest();
    xhrRef.current = xhr;
    let scanId = '';
    let hadError = false;

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        setUploadPercent(Math.round((evt.loaded / evt.total) * 100));
      }
    };
    xhr.upload.onload = () => setPhase('scanning');

    detachStreamRef.current = parseStreamEventsFromXhr(xhr, (event: StreamEvent) => {
      switch (event.type) {
        case 'start':
          scanId = event.scan_id;
          onScanStart?.(scanId);
          break;
        case 'progress':
          setFilesScanned(event.files_scanned);
          setTotalFiles(event.total_files);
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

    xhr.addEventListener('loadend', () => {
      if (detachStreamRef.current) {
        detachStreamRef.current();
        detachStreamRef.current = null;
      }
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      if (scanId && !hadError) {
        router.push(`/scan/${scanId}`);
      }
    });

    xhr.addEventListener('error', () => {
      if (detachStreamRef.current) {
        detachStreamRef.current();
        detachStreamRef.current = null;
      }
      setError('Upload failed. Please try again.');
      setPhase('idle');
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    });

    const form = new FormData();
    form.append('file', file);
    xhr.open('POST', `${getApiBaseUrl()}/scan/upload`);
    xhr.send(form);
  };

  const isRunning = phase !== 'idle';

  return (
    <div className="space-y-4">
      <div className="space-y-2">
        <Label htmlFor="zip-input">Zip file</Label>
        <div
          className="rounded-lg border-2 border-dashed border-muted-foreground/30 bg-muted/20 p-6 text-center text-sm text-muted-foreground"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFile(e.dataTransfer.files?.[0] ?? null);
          }}
        >
          Drop a .zip file here, or
          <label className="ml-1 cursor-pointer underline">
            choose a file
            <input
              id="zip-input"
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
              disabled={isRunning}
            />
          </label>
        </div>
        {file && (
          <p className="text-xs text-muted-foreground">
            <span className="font-medium text-foreground">{file.name}</span> · {formatSize(file.size)}
          </p>
        )}
      </div>

      {error && (
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <Button
        type="button"
        onClick={handleStart}
        disabled={!file || isRunning}
        className="w-full"
      >
        {phase === 'uploading' && `Uploading… ${uploadPercent}%`}
        {phase === 'scanning' && 'Scanning…'}
        {phase === 'completing' && 'Loading results…'}
        {phase === 'idle' && 'Start Scan'}
      </Button>

      {(phase === 'scanning' || phase === 'completing') && (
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
            totalFiles={totalFiles}
            elapsedSeconds={elapsedSeconds}
            currentFile={currentFile || '—'}
          />
        </div>
      )}
    </div>
  );
}
