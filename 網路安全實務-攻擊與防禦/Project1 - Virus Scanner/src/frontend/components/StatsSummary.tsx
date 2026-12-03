'use client';

import { ScanSummary, ScanMetadata } from '@/types';

interface StatsSummaryProps {
  summary: ScanSummary;
  metadata: ScanMetadata;
}

export default function StatsSummary({ summary, metadata }: StatsSummaryProps) {
  const scanTime = new Date(metadata.scan_time).toLocaleString();
  const threatsFound = summary.high_count + summary.suspicious_count;
  const threatPercentage = metadata.total_files_scanned > 0
    ? (threatsFound / metadata.total_files_scanned * 100).toFixed(1)
    : '0.0';

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-6">
      <div className="bg-gray-50 p-4 rounded-lg">
        <h3 className="font-semibold text-gray-900">Scan Information</h3>
        <div className="mt-2 space-y-1 text-sm">
          <p><span className="text-gray-600">Directory:</span> {metadata.directory_scanned}</p>
          <p><span className="text-gray-600">Time:</span> {scanTime}</p>
          <p><span className="text-gray-600">Files Scanned:</span> {metadata.total_files_scanned}</p>
          <p><span className="text-gray-600">Duration:</span> {metadata.scan_duration_seconds.toFixed(2)}s</p>
        </div>
      </div>

      <div className="bg-gray-50 p-4 rounded-lg">
        <h3 className="font-semibold text-gray-900">Threat Summary</h3>
        <div className="mt-2 space-y-1 text-sm">
          <p><span className="text-red-600 font-semibold">{summary.high_count}</span> High</p>
          <p><span className="text-yellow-600 font-semibold">{summary.suspicious_count}</span> Suspicious</p>
          <p><span className="text-gray-500 font-semibold">{summary.clean_count}</span> Clean</p>
          <p className="pt-2 font-semibold">
            Total: {threatsFound} threats ({threatPercentage}%)
          </p>
        </div>
      </div>
    </div>
  );
}
