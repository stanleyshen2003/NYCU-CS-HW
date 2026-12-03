import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import ScanHistory from '../ScanHistory';

// Mock fetch
global.fetch = jest.fn();

beforeEach(() => {
  (global.fetch as jest.Mock).mockReset();
});

test('renders scan history table on success', async () => {
  (global.fetch as jest.Mock).mockResolvedValueOnce({
    ok: true,
    json: async () => ({
      scans: [
        {
          id: 'test-1',
          directory_path: '/test',
          status: 'completed',
          scan_start_time: '2026-05-26T10:00:00Z',
          threats_found: 2,
          high_count: 2,
          suspicious_count: 0,
          clean_count: 0, skipped_count: 0,
        },
      ],
    }),
  });

  render(<ScanHistory />);
  await waitFor(() => {
    expect(screen.getByText('/test')).toBeInTheDocument();
    expect(screen.getByText('COMPLETED')).toBeInTheDocument();
  });
});

test('handles fetch error gracefully', async () => {
  (global.fetch as jest.Mock).mockRejectedValueOnce(new Error('Network error'));

  render(<ScanHistory />);
  await waitFor(() => {
    expect(screen.getByText(/Failed to load scan history/)).toBeInTheDocument();
    expect(screen.getByText(/Network error/)).toBeInTheDocument();
  });
});

test('retry button calls fetchScans again', async () => {
  (global.fetch as jest.Mock).mockRejectedValueOnce(new Error('Network error'));

  render(<ScanHistory />);
  await waitFor(() => {
    expect(screen.getByText('Retry')).toBeInTheDocument();
  });

  (global.fetch as jest.Mock).mockResolvedValueOnce({
    ok: true,
    json: async () => ({ scans: [] }),
  });

  fireEvent.click(screen.getByText('Retry'));
  await waitFor(() => {
    expect(global.fetch).toHaveBeenCalledTimes(2);
  });
});

test('displays all three tiers', async () => {
  (global.fetch as jest.Mock).mockResolvedValueOnce({
    ok: true,
    json: async () => ({
      scans: [
        {
          id: 'test-1',
          directory_path: '/test',
          status: 'completed',
          scan_start_time: '2026-05-26T10:00:00Z',
          high_count: 1,
          suspicious_count: 2,
          clean_count: 3, skipped_count: 0,
        },
      ],
    }),
  });

  render(<ScanHistory />);
  await waitFor(() => {
    expect(screen.getByText('H: 1')).toBeInTheDocument();
    expect(screen.getByText('S: 2')).toBeInTheDocument();
    expect(screen.getByText('C: 3')).toBeInTheDocument();
  });
});
