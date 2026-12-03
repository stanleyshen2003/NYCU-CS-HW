import { render, screen, fireEvent } from '@testing-library/react';
import FilterBar from '../FilterBar';

test('calls onFilterChange when tier changes', () => {
  const mockChange = jest.fn();
  render(<FilterBar onFilterChange={mockChange} />);

  fireEvent.click(screen.getByText('High'));
  expect(mockChange).toHaveBeenCalledWith(
    expect.objectContaining({ tier: 'high' })
  );
});

test('calls onFilterChange when extension is entered', () => {
  const mockChange = jest.fn();
  render(<FilterBar onFilterChange={mockChange} />);

  const input = screen.getByPlaceholderText('.exe, .dll, .txt');
  fireEvent.change(input, { target: { value: '.exe' } });
  expect(mockChange).toHaveBeenCalledWith(
    expect.objectContaining({ fileExtension: '.exe' })
  );
});
