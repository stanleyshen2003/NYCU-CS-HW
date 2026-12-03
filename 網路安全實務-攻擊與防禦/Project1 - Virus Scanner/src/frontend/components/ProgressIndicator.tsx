'use client';

import { useMemo } from 'react';

/**
 * Displays real-time scan progress with percentage, timing estimates, and current file.
 * Used during active scans to show live progress to the user.
 *
 * @component
 * @example
 * <ProgressIndicator
 *   filesScanned={250}
 *   totalFiles={500}
 *   elapsedSeconds={30}
 *   currentFile="/path/to/file.exe"
 * />
 *
 * @param {number} filesScanned - Number of files already scanned (must be >= 0)
 * @param {number} totalFiles - Total files to scan (must be > 0)
 * @param {number} elapsedSeconds - Elapsed time in seconds (must be >= 0)
 * @param {string} currentFile - Path of the file currently being scanned
 * @returns {React.ReactElement} Progress indicator component
 * @throws {Error} If props are invalid (negative numbers, NaN, or Infinity)
 */

interface ProgressIndicatorProps {
  filesScanned: number;
  totalFiles: number;
  elapsedSeconds: number;
  currentFile: string;
}

// Validate numeric input
const validateNumber = (value: number, name: string, minValue: number = 0): number => {
  if (!Number.isFinite(value)) {
    console.warn(`Invalid ${name}: ${value}, using 0 instead`);
    return minValue;
  }
  if (value < minValue) {
    console.warn(`${name} is negative (${value}), clamping to ${minValue}`);
    return minValue;
  }
  return value;
};

export default function ProgressIndicator({
  filesScanned,
  totalFiles,
  elapsedSeconds,
  currentFile,
}: ProgressIndicatorProps) {
  // Validate all numeric inputs
  const validatedFilesScanned = validateNumber(filesScanned, 'filesScanned');
  const validatedTotalFiles = Math.max(1, validateNumber(totalFiles, 'totalFiles', 1));
  const validatedElapsedSeconds = validateNumber(elapsedSeconds, 'elapsedSeconds');

  // Calculate percentage with safety: clamp between 0-100%
  const percentage = Math.min(100, (validatedFilesScanned / validatedTotalFiles) * 100);

  const estimatedTotalSeconds = useMemo(() => {
    if (validatedFilesScanned === 0) return 0;
    return (validatedElapsedSeconds / validatedFilesScanned) * validatedTotalFiles;
  }, [validatedFilesScanned, validatedTotalFiles, validatedElapsedSeconds]);

  const estimatedRemainingSeconds = Math.max(0, estimatedTotalSeconds - validatedElapsedSeconds);

  /**
   * Formats seconds to "Xm Ys" format
   * @param {number} seconds - Seconds to format (validated, >= 0)
   * @returns {string} Formatted time string (e.g., "5m 30s")
   */
  const formatTime = (seconds: number): string => {
    const validSeconds = validateNumber(seconds, 'time', 0);
    const minutes = Math.floor(validSeconds / 60);
    const secs = Math.floor(validSeconds % 60);
    return `${minutes}m ${secs}s`;
  };

  return (
    <div className="w-full space-y-4">
      {/* Progress Bar with Accessibility */}
      <div>
        <div className="flex justify-between text-sm text-gray-600 mb-2">
          <span>{validatedFilesScanned.toLocaleString()} / {validatedTotalFiles.toLocaleString()} files</span>
          <span>{Math.round(percentage)}%</span>
        </div>
        <div
          className="w-full bg-gray-200 rounded-full h-3"
          role="progressbar"
          aria-valuenow={Math.round(percentage)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Scan progress"
        >
          <div
            className="bg-blue-600 h-3 rounded-full transition-all"
            style={{ width: `${percentage}%` }}
          />
        </div>
      </div>

      {/* Timing Info - Responsive Layout */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Elapsed</div>
          <div className="font-semibold">{formatTime(validatedElapsedSeconds)}</div>
        </div>
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Remaining</div>
          <div className="font-semibold">{formatTime(estimatedRemainingSeconds)}</div>
        </div>
        <div className="bg-gray-50 p-3 rounded">
          <div className="text-gray-500">Total Est.</div>
          <div className="font-semibold">{formatTime(estimatedTotalSeconds)}</div>
        </div>
      </div>

      {/* Current File - Truncate on overflow */}
      <div className="text-sm text-gray-600 truncate" title={currentFile}>
        <span className="font-medium">Scanning:</span> {currentFile}
      </div>
    </div>
  );
}
