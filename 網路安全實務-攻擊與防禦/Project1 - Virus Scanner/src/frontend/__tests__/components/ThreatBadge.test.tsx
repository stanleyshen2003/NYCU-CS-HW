import React from 'react';
import { render, screen } from '@testing-library/react';
import { TierBadge } from '@/components/ScanHistory';

describe('TierBadge Component', () => {
  it('should render badge with count', () => {
    render(<TierBadge tier="high" count={5} />);
    expect(screen.getByText(/H: 5/)).toBeInTheDocument();
  });

  it('should return null when count is 0', () => {
    const { container } = render(<TierBadge tier="high" count={0} />);
    expect(container.firstChild).toBeNull();
  });

  it('should return null when count is undefined', () => {
    const { container } = render(<TierBadge tier="suspicious" />);
    expect(container.firstChild).toBeNull();
  });

  it('should display correct abbreviation for each tier', () => {
    const { rerender } = render(<TierBadge tier="high" count={1} />);
    expect(screen.getByText(/H: 1/)).toBeInTheDocument();

    rerender(<TierBadge tier="suspicious" count={1} />);
    expect(screen.getByText(/S: 1/)).toBeInTheDocument();

    rerender(<TierBadge tier="clean" count={1} />);
    expect(screen.getByText(/C: 1/)).toBeInTheDocument();
  });

  it('should have memoization (React.memo wrapper)', () => {
    expect((TierBadge as { $$typeof?: unknown }).$$typeof).toBeDefined();
  });
});
