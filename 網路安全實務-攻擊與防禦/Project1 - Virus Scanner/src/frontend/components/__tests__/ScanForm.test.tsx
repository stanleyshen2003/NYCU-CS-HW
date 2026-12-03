import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import ScanForm from '../ScanForm';
import { useRouter } from 'next/navigation';

// Mock next/navigation
jest.mock('next/navigation', () => ({
  useRouter: jest.fn(),
}));

// Mock fetch
global.fetch = jest.fn();

beforeEach(() => {
  (global.fetch as jest.Mock).mockReset();
  (useRouter as jest.Mock).mockReset();
});

test('renders form with directory input and submit button', () => {
  (useRouter as jest.Mock).mockReturnValue({
    push: jest.fn(),
  });

  render(<ScanForm />);

  expect(screen.getByLabelText(/Directory Path/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /Start Scan/ })).toBeInTheDocument();
});

test('shows error when directory path is empty', async () => {
  (useRouter as jest.Mock).mockReturnValue({
    push: jest.fn(),
  });

  render(<ScanForm />);

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(screen.getByText(/Please enter a directory path/)).toBeInTheDocument();
  });
});

test('submits to /scan endpoint with directory path', async () => {
  const mockPush = jest.fn();
  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock)
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({ id: 'scan-123' }),
    })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        scans: [
          {
            id: 'scan-123',
            directory_path: '/test/path',
            status: 'running',
            scan_start_time: '2026-05-26T10:00:00Z',
          },
        ],
      }),
    });

  render(<ScanForm />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/scan'),
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory_path: '/test/path' }),
      })
    );
  });
});

test('fetches scans to get latest scan id', async () => {
  const mockPush = jest.fn();
  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock)
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        scans: [
          {
            id: 'scan-999',
            directory_path: '/test/path',
            status: 'running',
            scan_start_time: '2026-05-26T10:00:00Z',
          },
        ],
      }),
    });

  render(<ScanForm />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(global.fetch).toHaveBeenCalledTimes(2);
    expect(global.fetch).toHaveBeenLastCalledWith(
      expect.stringContaining('/scans')
    );
  });
});

test('redirects to /scan/[id] after starting scan', async () => {
  const mockPush = jest.fn();
  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock)
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        scans: [
          {
            id: 'scan-456',
            directory_path: '/test/path',
            status: 'running',
            scan_start_time: '2026-05-26T10:00:00Z',
          },
        ],
      }),
    });

  render(<ScanForm />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(mockPush).toHaveBeenCalledWith('/scan/scan-456');
  });
});

test('calls onScanStart callback with scan id', async () => {
  const mockPush = jest.fn();
  const mockOnScanStart = jest.fn();

  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock)
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        scans: [
          {
            id: 'scan-789',
            directory_path: '/test/path',
            status: 'running',
            scan_start_time: '2026-05-26T10:00:00Z',
          },
        ],
      }),
    });

  render(<ScanForm onScanStart={mockOnScanStart} />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(mockOnScanStart).toHaveBeenCalledWith('scan-789');
  });
});

test('shows loading state while submitting', async () => {
  const mockPush = jest.fn();
  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock)
    .mockImplementationOnce(
      () => new Promise(resolve => setTimeout(() => resolve({ ok: true }), 100))
    )
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        scans: [
          {
            id: 'scan-123',
            directory_path: '/test/path',
            status: 'running',
            scan_start_time: '2026-05-26T10:00:00Z',
          },
        ],
      }),
    });

  render(<ScanForm />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  expect(screen.getByRole('button', { name: /Starting Scan/ })).toBeInTheDocument();
});

test('handles API error gracefully', async () => {
  const mockPush = jest.fn();
  (useRouter as jest.Mock).mockReturnValue({
    push: mockPush,
  });

  (global.fetch as jest.Mock).mockRejectedValueOnce(new Error('Network error'));

  render(<ScanForm />);

  const input = screen.getByPlaceholderText(/\/path\/to\/scan/);
  fireEvent.change(input, { target: { value: '/test/path' } });

  const submitButton = screen.getByRole('button', { name: /Start Scan/ });
  fireEvent.click(submitButton);

  await waitFor(() => {
    expect(screen.getByText(/Failed to start scan/)).toBeInTheDocument();
  });
});
