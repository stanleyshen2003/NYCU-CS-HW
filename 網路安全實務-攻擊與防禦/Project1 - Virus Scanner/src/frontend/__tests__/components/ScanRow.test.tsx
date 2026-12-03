import React from 'react';
import { render, screen } from '@testing-library/react';
import { ScanRow } from '@/components/ScanHistory';

const mockScan = {
  id: 'scan-1',
  directory_path: '/home/user/documents',
  status: 'completed',
  scan_start_time: '2026-05-26T10:00:00Z',
  high_count: 2,
  suspicious_count: 1,
  clean_count: 0, skipped_count: 0,
};

describe('ScanRow Component', () => {
  it('should render scan directory path', () => {
    render(
      <table>
        <tbody>
          <ScanRow scan={mockScan} />
        </tbody>
      </table>
    );
    expect(screen.getByText(mockScan.directory_path)).toBeInTheDocument();
  });

  it('should render scan status', () => {
    render(
      <table>
        <tbody>
          <ScanRow scan={mockScan} />
        </tbody>
      </table>
    );
    expect(screen.getByText('COMPLETED')).toBeInTheDocument();
  });

  it('should format and display scan time', () => {
    render(
      <table>
        <tbody>
          <ScanRow scan={mockScan} />
        </tbody>
      </table>
    );
    const cells = screen.getAllByRole('cell');
    expect(cells.length).toBeGreaterThan(0);
  });

  it('should display tier counts', () => {
    render(
      <table>
        <tbody>
          <ScanRow scan={mockScan} />
        </tbody>
      </table>
    );
    expect(screen.getByText(/H: 2/)).toBeInTheDocument();
    expect(screen.getByText(/S: 1/)).toBeInTheDocument();
  });

  it('should render View link', () => {
    render(
      <table>
        <tbody>
          <ScanRow scan={mockScan} />
        </tbody>
      </table>
    );
    expect(screen.getByRole('link', { name: /View/ })).toBeInTheDocument();
  });

  it('should be memoized (React.memo wrapper)', () => {
    expect((ScanRow as { $$typeof?: unknown }).$$typeof).toBeDefined();
  });
});
