import { render, screen } from '@testing-library/react';
import ProgressIndicator from '../ProgressIndicator';

describe('ProgressIndicator', () => {
  test('renders progress bar with percentage', () => {
    render(
      <ProgressIndicator
        filesScanned={250}
        totalFiles={500}
        elapsedSeconds={10}
        currentFile="/test/file.txt"
      />
    );
    expect(screen.getByText('250 / 500 files')).toBeInTheDocument();
    expect(screen.getByText('50%')).toBeInTheDocument();
  });

  test('renders current file being scanned', () => {
    render(
      <ProgressIndicator
        filesScanned={100}
        totalFiles={500}
        elapsedSeconds={5}
        currentFile="/path/to/current.exe"
      />
    );
    expect(screen.getByText(/\/path\/to\/current.exe/)).toBeInTheDocument();
  });

  // Edge case: filesScanned exceeds totalFiles (clamp percentage)
  test('clamps percentage to max 100% when filesScanned > totalFiles', () => {
    render(
      <ProgressIndicator
        filesScanned={600}
        totalFiles={500}
        elapsedSeconds={10}
        currentFile="/test/file.txt"
      />
    );
    expect(screen.getByText('100%')).toBeInTheDocument();
  });

  // Edge case: Zero files
  test('handles zero files gracefully', () => {
    render(
      <ProgressIndicator
        filesScanned={0}
        totalFiles={0}
        elapsedSeconds={0}
        currentFile=""
      />
    );
    // totalFiles is clamped to 1 to avoid division by zero
    expect(screen.getByText('0 / 1 files')).toBeInTheDocument();
    expect(screen.getByText('0%')).toBeInTheDocument();
  });

  // Edge case: Negative values
  test('handles negative filesScanned by clamping to 0', () => {
    const consoleSpy = jest.spyOn(console, 'warn').mockImplementation();
    render(
      <ProgressIndicator
        filesScanned={-50}
        totalFiles={500}
        elapsedSeconds={10}
        currentFile="/test/file.txt"
      />
    );
    expect(screen.getByText('0 / 500 files')).toBeInTheDocument();
    expect(screen.getByText('0%')).toBeInTheDocument();
    consoleSpy.mockRestore();
  });

  // Test accessibility attributes
  test('has proper accessibility attributes on progress bar', () => {
    render(
      <ProgressIndicator
        filesScanned={250}
        totalFiles={500}
        elapsedSeconds={10}
        currentFile="/test/file.txt"
      />
    );
    const progressBar = screen.getByRole('progressbar');
    expect(progressBar).toHaveAttribute('aria-valuenow', '50');
    expect(progressBar).toHaveAttribute('aria-valuemin', '0');
    expect(progressBar).toHaveAttribute('aria-valuemax', '100');
    expect(progressBar).toHaveAttribute('aria-label', 'Scan progress');
  });

  // Test time formatting
  test('formats time correctly (minutes and seconds)', () => {
    render(
      <ProgressIndicator
        filesScanned={100}
        totalFiles={500}
        elapsedSeconds={125}
        currentFile="/test/file.txt"
      />
    );
    expect(screen.getByText('2m 5s')).toBeInTheDocument(); // 125 seconds = 2m 5s
  });
});
