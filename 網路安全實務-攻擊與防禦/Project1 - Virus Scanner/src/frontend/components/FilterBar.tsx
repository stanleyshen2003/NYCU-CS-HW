'use client';

import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';

export interface FilterCriteria {
  tier: 'all' | 'skipped' | 'high' | 'suspicious' | 'clean';
  fileExtension: string;
  filePathSearch: string;
}

interface FilterBarProps {
  onFilterChange: (filters: FilterCriteria) => void;
}

export default function FilterBar({ onFilterChange }: FilterBarProps) {
  const [tier, setTier] = useState<FilterCriteria['tier']>('all');
  const [fileExtension, setFileExtension] = useState('');
  const [filePathSearch, setFilePathSearch] = useState('');

  const handleTierChange = (value: FilterCriteria['tier']) => {
    setTier(value);
    onFilterChange({ tier: value, fileExtension, filePathSearch });
  };

  const handleExtensionChange = (ext: string) => {
    setFileExtension(ext);
    onFilterChange({ tier, fileExtension: ext, filePathSearch });
  };

  const handlePathSearchChange = (search: string) => {
    setFilePathSearch(search);
    onFilterChange({ tier, fileExtension, filePathSearch: search });
  };

  const tiers: FilterCriteria['tier'][] = ['all', 'skipped', 'high', 'suspicious', 'clean'];

  return (
    <div className="bg-muted/40 p-4 rounded-lg space-y-4">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="space-y-2">
          <Label>Tier</Label>
          <div className="flex flex-wrap gap-2">
            {tiers.map((value) => (
              <Button
                key={value}
                size="sm"
                variant={tier === value ? 'default' : 'outline'}
                onClick={() => handleTierChange(value)}
              >
                {value.charAt(0).toUpperCase() + value.slice(1)}
              </Button>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <Label htmlFor="filter-extension">File Extension</Label>
          <Input
            id="filter-extension"
            type="text"
            placeholder=".exe, .dll, .txt"
            value={fileExtension}
            onChange={(e) => handleExtensionChange(e.target.value)}
          />
        </div>

        <div className="space-y-2">
          <Label htmlFor="filter-path">File Path Search</Label>
          <Input
            id="filter-path"
            type="text"
            placeholder="Search path..."
            value={filePathSearch}
            onChange={(e) => handlePathSearchChange(e.target.value)}
          />
        </div>
      </div>
    </div>
  );
}
