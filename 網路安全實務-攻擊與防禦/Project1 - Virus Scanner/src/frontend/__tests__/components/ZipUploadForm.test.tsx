import { render, screen, fireEvent } from '@testing-library/react';
import ZipUploadForm from '@/components/ZipUploadForm';

// Mock next/navigation
jest.mock('next/navigation', () => ({
  useRouter: jest.fn(() => ({ push: jest.fn() })),
}));

describe('ZipUploadForm', () => {
  it('renders the drop zone and disabled Start Scan button initially', () => {
    render(<ZipUploadForm />);
    expect(screen.getByText(/drop a \.zip/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeDisabled();
  });

  it('enables Start Scan once a file is selected', () => {
    render(<ZipUploadForm />);
    const input = screen.getByLabelText(/zip file/i) as HTMLInputElement;
    const file = new File(['dummy'], 'demo.zip', { type: 'application/zip' });
    fireEvent.change(input, { target: { files: [file] } });
    expect(screen.getByText('demo.zip')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeEnabled();
  });

  it('rejects oversized files client-side before any request fires', () => {
    render(<ZipUploadForm />);
    const input = screen.getByLabelText(/zip file/i) as HTMLInputElement;
    const oversize = new File(
      [new ArrayBuffer(101 * 1024 * 1024)],
      'huge.zip',
      { type: 'application/zip' }
    );
    fireEvent.change(input, { target: { files: [oversize] } });
    expect(screen.getByText(/exceeds 100 MB/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeDisabled();
  });
});
