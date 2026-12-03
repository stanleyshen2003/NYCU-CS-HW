import { test, expect, Page } from '@playwright/test';

const HOME_URL = 'http://localhost:3000';
const LONG_TIMEOUT = 30_000;

async function stubScansList(page: Page, scans: Record<string, unknown>[]) {
  await page.route(/\/scans(\?.*)?$/, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ scans }),
    });
  });
}

async function stubScanDetail(page: Page, scanId: string) {
  await page.route(new RegExp(`/scan/${scanId}$`), async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        status: 'success',
        scan_metadata: {
          scan_id: scanId,
          directory_path: '/test',
          scan_start_time: '2026-05-26T00:00:00Z',
          scan_end_time: '2026-05-26T00:00:01Z',
          total_files_scanned: 0,
          scan_duration_seconds: 1,
        },
        summary: { high_count: 0, suspicious_count: 0, clean_count: 0, skipped_count: 0 },
        threats: [],
      }),
    });
  });
}

test.describe('Scan Flow E2E', () => {
  test('should load ScanHistory component', async ({ page }) => {
    await stubScansList(page, []);
    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });
    await expect(page.getByText('Scan History', { exact: true })).toBeVisible({
      timeout: LONG_TIMEOUT,
    });
  });

  test('should display empty state when no scans', async ({ page }) => {
    await stubScansList(page, []);
    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });
    await expect(page.getByText(/No scans yet/i)).toBeVisible({
      timeout: LONG_TIMEOUT,
    });
  });

  test('should display scans in table', async ({ page }) => {
    await stubScansList(page, [
      {
        id: 'scan-1',
        directory_path: '/test/path',
        status: 'completed',
        scan_start_time: '2026-05-26T00:00:00Z',
        high_count: 1,
        suspicious_count: 0,
        clean_count: 0, skipped_count: 0,
      },
    ]);

    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });

    await expect(page.locator('table')).toBeVisible({ timeout: LONG_TIMEOUT });
    await expect(page.getByText('/test/path')).toBeVisible();
  });

  test('should navigate to scan detail on View click', async ({ page }) => {
    await stubScansList(page, [
      {
        id: 'scan-123',
        directory_path: '/test',
        status: 'completed',
        scan_start_time: '2026-05-26T00:00:00Z',
        high_count: 0,
        suspicious_count: 0,
        clean_count: 0, skipped_count: 0,
      },
    ]);
    await stubScanDetail(page, 'scan-123');

    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });

    const viewLink = page.locator('a[aria-label^="View scan results"]').first();
    await expect(viewLink).toBeVisible({ timeout: LONG_TIMEOUT });
    await viewLink.click();

    await expect(page).toHaveURL(/\/scan\/scan-123/);
  });

  test('zip upload tab uploads file and routes to scan detail', async ({ page }) => {
    // Stub the upload endpoint with an NDJSON stream that mimics a real scan.
    await page.route('**/scan/upload', async (route) => {
      const body = [
        '{"type":"start","scan_id":"upload-1"}',
        '{"type":"progress","files_scanned":1,"total_files":1,"current_file":"demo.zip/eicar.com"}',
        '{"type":"threat","file_path":"demo.zip/eicar.com","file_size_bytes":68,"tier":"high","evidence":[],"skipped_reason":null,"detected_timestamp":"2026-05-27T00:00:00Z"}',
        '{"type":"complete","scan_metadata":{"scan_id":"upload-1","directory_path":"zip://demo.zip","scan_start_time":"2026-05-27T00:00:00Z","scan_end_time":"2026-05-27T00:00:01Z","total_files_scanned":1,"scan_duration_seconds":1},"summary":{"high_count":1,"suspicious_count":0,"clean_count":0,"skipped_count":0},"threats":[]}',
        '',
      ].join('\n');
      await route.fulfill({
        status: 200,
        contentType: 'application/x-ndjson',
        body,
      });
    });

    // Stub the scan-detail page the router will navigate to.
    await stubScanDetail(page, 'upload-1');
    await stubScansList(page, []);

    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });

    // Switch to the Upload zip tab.
    await page.getByRole('tab', { name: /upload zip/i }).click();

    // Drop a tiny in-memory file into the hidden <input type="file">.
    const fileChooserInput = page.locator('input[type="file"]');
    await fileChooserInput.setInputFiles({
      name: 'demo.zip',
      mimeType: 'application/zip',
      buffer: Buffer.from([0x50, 0x4b, 0x05, 0x06, ...Array(18).fill(0)]), // empty-zip EOCD
    });

    // Filename + size hint should appear.
    await expect(page.getByText('demo.zip')).toBeVisible({ timeout: LONG_TIMEOUT });

    // Start Scan.
    await page.getByRole('button', { name: /start scan/i }).click();

    // After the stubbed complete event, the router pushes /scan/upload-1.
    await expect(page).toHaveURL(/\/scan\/upload-1/, { timeout: LONG_TIMEOUT });
  });
});
