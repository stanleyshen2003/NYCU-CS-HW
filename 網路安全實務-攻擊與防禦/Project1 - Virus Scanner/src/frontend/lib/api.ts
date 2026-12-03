/**
 * Centralized API client for Sentinel Scanner.
 * Handles all HTTP requests with consistent error handling and base URL management.
 */

/**
 * Resolve the API base URL at call time from window.location, so the API URL
 * matches whatever host the user reached the frontend on (localhost, LAN IP, etc.).
 * Falls back to localhost during SSR/build.
 */
export function getApiBaseUrl(): string {
  if (typeof window !== 'undefined') {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return 'http://localhost:8000';
}

class ApiClient {
  async post<T>(path: string, body: unknown): Promise<T> {
    const res = await fetch(`${getApiBaseUrl()}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(errorData.error ?? `Request failed: ${res.status}`);
    }

    return res.json();
  }

  async get<T>(path: string, params?: Record<string, any>): Promise<T> {
    const url = new URL(`${getApiBaseUrl()}${path}`);
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          url.searchParams.append(key, String(value));
        }
      });
    }

    const res = await fetch(url.toString());

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(errorData.error ?? `Request failed: ${res.status}`);
    }

    return res.json();
  }
}

export const api = new ApiClient();
