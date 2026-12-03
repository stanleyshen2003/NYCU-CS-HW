import { render, screen } from '@testing-library/react';
import ResultsTable from '../ResultsTable';
import { ThreatResult } from '@/types';

const mockThreats: ThreatResult[] = [
  {
    file_path: '/path/to/malware.exe',
    tier: 'high',
    evidence: [
      {
        kind: 'identity',
        detector: 'signature_db',
        reason: 'SHA256 match: Malware.A',
        payload: { sha256: 'a'.repeat(64), source: 'malwarebazaar' },
      },
    ],
    skipped_reason: null,
    file_size_bytes: 1024000,
    detected_timestamp: '2026-05-27T10:00:00.000Z',
  },
  {
    file_path: '/path/to/script.ps1',
    tier: 'high',
    evidence: [
      {
        kind: 'content',
        detector: 'yara',
        reason: 'YARA match: SUSP_PowerShell',
        payload: { rule: 'SUSP_PowerShell', tags: ['ps'], namespace: 'core', meta: {} },
      },
      {
        kind: 'anomaly',
        detector: 'entropy',
        reason: 'high entropy (7.50 bits/byte)',
        payload: { entropy: 7.5 },
      },
    ],
    skipped_reason: null,
    file_size_bytes: 512000,
    detected_timestamp: '2026-05-27T10:00:01.000Z',
  },
  {
    file_path: '/path/to/document.txt',
    tier: 'suspicious',
    evidence: [
      {
        kind: 'anomaly',
        detector: 'entropy',
        reason: 'high entropy (7.25 bits/byte)',
        payload: { entropy: 7.25 },
      },
    ],
    skipped_reason: null,
    file_size_bytes: 256000,
    detected_timestamp: '2026-05-27T10:00:02.000Z',
  },
  {
    file_path: '/path/to/huge.iso',
    tier: 'clean',
    evidence: [],
    skipped_reason: 'too_large',
    size_limit_bytes: 268435456,
    file_size_bytes: 600_000_000,
    detected_timestamp: '2026-05-27T10:00:03.000Z',
  },
];

test('displays no threats message when threats array is empty', () => {
  render(<ResultsTable threats={[]} />);
  expect(screen.getByText('No threats detected.')).toBeInTheDocument();
});

test('displays all threats when no filters are applied', () => {
  render(<ResultsTable threats={mockThreats} />);
  expect(screen.getByText('/path/to/malware.exe')).toBeInTheDocument();
  expect(screen.getByText('/path/to/script.ps1')).toBeInTheDocument();
  expect(screen.getByText('/path/to/document.txt')).toBeInTheDocument();
  expect(screen.getByText('/path/to/huge.iso')).toBeInTheDocument();
});

test('filters threats by tier=high', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'high', fileExtension: '', filePathSearch: '' }}
    />
  );
  expect(screen.getByText('/path/to/malware.exe')).toBeInTheDocument();
  expect(screen.getByText('/path/to/script.ps1')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/document.txt')).not.toBeInTheDocument();
  expect(screen.queryByText('/path/to/huge.iso')).not.toBeInTheDocument();
});

test('filters threats by tier=suspicious', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'suspicious', fileExtension: '', filePathSearch: '' }}
    />
  );
  expect(screen.getByText('/path/to/document.txt')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/malware.exe')).not.toBeInTheDocument();
});

test('filters threats by tier=clean (skipped files)', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'clean', fileExtension: '', filePathSearch: '' }}
    />
  );
  expect(screen.getByText('/path/to/huge.iso')).toBeInTheDocument();
  expect(screen.getAllByText(/Skipped: too_large/)).toHaveLength(1);
});

test('filters threats by file extension', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'all', fileExtension: '.exe', filePathSearch: '' }}
    />
  );
  expect(screen.getByText('/path/to/malware.exe')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/script.ps1')).not.toBeInTheDocument();
});

test('filters threats by file path search', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'all', fileExtension: '', filePathSearch: 'script' }}
    />
  );
  expect(screen.getByText('/path/to/script.ps1')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/malware.exe')).not.toBeInTheDocument();
});

test('combines multiple filter criteria', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'high', fileExtension: '.ps1', filePathSearch: 'script' }}
    />
  );
  expect(screen.getByText('/path/to/script.ps1')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/malware.exe')).not.toBeInTheDocument();
  expect(screen.queryByText('/path/to/document.txt')).not.toBeInTheDocument();
});

test('displays filter no match message when no threats match filters', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'all', fileExtension: '.nonexistent', filePathSearch: '' }}
    />
  );
  expect(
    screen.getByText('No threats match the current filters.')
  ).toBeInTheDocument();
});

test('ignores empty filter values', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'all', fileExtension: '', filePathSearch: '' }}
    />
  );
  expect(screen.getByText('/path/to/malware.exe')).toBeInTheDocument();
  expect(screen.getByText('/path/to/script.ps1')).toBeInTheDocument();
});

test('filters are case-insensitive', () => {
  render(
    <ResultsTable
      threats={mockThreats}
      filters={{ tier: 'all', fileExtension: '.EXE', filePathSearch: 'MALWARE' }}
    />
  );
  expect(screen.getByText('/path/to/malware.exe')).toBeInTheDocument();
  expect(screen.queryByText('/path/to/script.ps1')).not.toBeInTheDocument();
});

test('renders detector badges alongside evidence reasons', () => {
  render(<ResultsTable threats={[mockThreats[1]]} />);
  // The two-detector threat should show both detector names as small badges.
  expect(screen.getByText('yara')).toBeInTheDocument();
  expect(screen.getByText('entropy')).toBeInTheDocument();
});
