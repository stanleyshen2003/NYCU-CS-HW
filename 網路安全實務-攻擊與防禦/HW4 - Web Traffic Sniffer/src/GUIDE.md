# Network Sniffer Chrome Extension — Step-by-Step Guide

## Overview

This is a Chrome extension (Manifest V3) that intercepts outgoing HTTP POST requests from `dictionary.cambridge.org` to known advertising/RTB networks and logs their decoded request bodies to the DevTools console.

---

## Step 1: Understand the Project Structure

```
homework-network-sniffer/
├── manifest.json   ← Extension config (permissions, entry point)
├── background.js   ← Service worker that intercepts network requests
└── REPORT.md       ← Homework analysis report
```

---

## Step 2: Load the Extension into Chrome

1. Open Chrome and navigate to `chrome://extensions/`
2. Enable **Developer mode** (toggle in the top-right corner)
3. Click **Load unpacked**
4. Select the `homework-network-sniffer/` folder
5. Confirm "Network Sniffer" appears in the extensions list

---

## Step 3: Open the Service Worker DevTools

1. On the `chrome://extensions/` page, find "Network Sniffer"
2. Click the **"service worker"** link under the extension entry
3. A DevTools window opens — navigate to the **Console** tab
4. You should see: `>>> Network Sniffer Loaded`

---

## Step 4: Trigger Ad Network Traffic

1. In a **separate** Chrome window/tab, navigate to:
   ```
   https://dictionary.cambridge.org/dictionary/english/privacy
   ```
2. Wait for the page to fully load (ads take a moment to auction)
3. Switch back to the service worker DevTools Console

---

## Step 5: Observe the Captured Requests

In the Console, look for grouped log entries like:

```
📦 [Request] https://ib.adnxs.com/ut/v3/prebid
  ✅ Parsed JSON: { tags: [...], eids: [...], ... }

📦 [Request] https://rtb.openx.net/openrtbb/prebidjs
  ✅ Parsed JSON: { site: {...}, device: {...}, user: {...}, ... }
```

For gzip-compressed payloads (e.g., Criteo), you'll see:
```
🔸 Original Raw String: <binary/encoded data>
```

---

## Step 6: Understand the Filtering Logic (`background.js`)

The listener applies **two filters** before logging:

| Filter | Field checked | Condition |
|--------|---------------|-----------|
| 1 — Initiator | `details.initiator` | Must include `dictionary.cambridge.org` |
| 2 — Ad domain | `url.hostname` | Must end with one of the 20 known RTB domains |

Only requests that pass **both** filters AND carry a `requestBody.raw` payload are logged.

---

## Step 7: Decode the Payload

The decoding pipeline for each intercepted request:

```
ArrayBuffer (raw bytes)
  → Uint8Array        (wrap for TextDecoder)
  → UTF-8 string      (TextDecoder)
  → JSON.parse()      (attempt structured parse)
  → console.log()     (print result or fallback raw string)
```

---

## Step 8: Customize (Optional)

- **Change the target site:** Edit `TARGET_SITE` in `background.js:25`
- **Add ad domains:** Append to the `AD_DOMAINS` array in `background.js:2–23`
- **After any edit:** Go to `chrome://extensions/` and click the **reload** icon on the extension before retesting

---

## Step 9: Package for Submission

Per the homework spec, organize files as:

```
HW6_{student_ID}/
├── Extension/
│   ├── manifest.json
│   └── background.js
└── {student_ID}_report.pdf
```

Export `REPORT.md` to PDF and rename accordingly.

---

## Key Concepts Covered

| Topic | Where it appears |
|-------|-----------------|
| `chrome.webRequest` API | `background.js:27` |
| Manifest V3 service workers | `manifest.json:11` |
| OpenRTB / Real-Time Bidding | Q2 in REPORT.md |
| HTTPS vs. extension privilege | Q4 in REPORT.md |
| CSP bypass by extensions | Q5 in REPORT.md |
| Cookie theft attack vector | Q6 in REPORT.md |
