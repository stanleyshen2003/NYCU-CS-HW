import { render, screen } from '@testing-library/react';
import { Table, TableBody } from '@/components/ui/table';
import { ScanRow } from '@/components/ScanHistory';

const baseScan = {
  id: 'scan-1',
  status: 'completed',
  scan_start_time: '2026-05-27T12:00:00Z',
  total_files_scanned: 5,
  threats_found: 0,
};

describe('ScanRow ZIP badge', () => {
  it('renders bare filename and ZIP badge when directory_path starts with zip://', () => {
    render(
      <Table>
        <TableBody>
          <ScanRow scan={{ ...baseScan, directory_path: 'zip://demo.zip' }} />
        </TableBody>
      </Table>
    );
    expect(screen.getByText('demo.zip')).toBeInTheDocument();
    expect(screen.getByText('ZIP')).toBeInTheDocument();
  });

  it('renders the literal path (no ZIP badge) for non-upload scans', () => {
    render(
      <Table>
        <TableBody>
          <ScanRow scan={{ ...baseScan, directory_path: '/var/scan' }} />
        </TableBody>
      </Table>
    );
    expect(screen.getByText('/var/scan')).toBeInTheDocument();
    expect(screen.queryByText('ZIP')).not.toBeInTheDocument();
  });
});
