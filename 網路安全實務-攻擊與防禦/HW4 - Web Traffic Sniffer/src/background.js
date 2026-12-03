const TARGET_SITE = "dictionary.cambridge.org";

chrome.webRequest.onBeforeRequest.addListener(
  async (details) => {
    if (!details.initiator || !details.initiator.includes(TARGET_SITE)) {
      return;
    }

    // Only process requests that carry a raw body payload
    if (details.requestBody && details.requestBody.raw) {
      console.group(`📦 [Request] ${details.url}`);

      const rawBytes = new Uint8Array(details.requestBody.raw[0].bytes);
      const rawString = new TextDecoder("utf-8").decode(rawBytes);

      try {
        const json = JSON.parse(rawString);
        console.log("✅ Parsed JSON:\n" + JSON.stringify(json, null, 2));
      } catch (e) {
        console.log("🔸 Original Raw String:", rawString);
      }

      console.groupEnd();
    }
  },
  { urls: ["<all_urls>"] },
  ["requestBody"]
);

console.log(">>> Network Sniffer Loaded");
