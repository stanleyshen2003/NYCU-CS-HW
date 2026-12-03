import { api } from '@/lib/api';

// Mock fetch
global.fetch = jest.fn();

describe('API Client', () => {
  beforeEach(() => {
    (global.fetch as jest.Mock).mockClear();
  });

  it('should make GET request', async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({
      ok: true,
      json: async () => ({ data: 'test' })
    });

    const result = await api.get('/test');

    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/test')
    );
    expect(result).toEqual({ data: 'test' });
  });

  it('should make POST request', async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({
      ok: true,
      json: async () => ({ id: '123' })
    });

    const result = await api.post('/scan', { directory_path: '/tmp' });

    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/scan'),
      expect.objectContaining({ method: 'POST' })
    );
    expect(result).toEqual({ id: '123' });
  });

  it('should handle response errors', async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({
      ok: false,
      status: 400,
      json: async () => ({ error: 'Bad request' })
    });

    await expect(api.get('/invalid')).rejects.toThrow();
  });

  it('should support query parameters', async () => {
    (global.fetch as jest.Mock).mockResolvedValueOnce({
      ok: true,
      json: async () => ({ scans: [] })
    });

    await api.get('/scans', { limit: 10, offset: 0 });

    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('limit=10')
    );
  });
});
