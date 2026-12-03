import type { EvidenceRecord, ScanMetadata, ScanSummary, ThreatResult, Tier } from "@/types";

/**
 * Minimal subset of XMLHttpRequest needed by the NDJSON-from-XHR parser.
 * Concrete XHRs satisfy this interface; tests can pass an EventTarget-like stub.
 */
export interface XhrLike {
  responseText: string;
  addEventListener(name: 'progress' | 'loadend' | 'error', fn: (evt: unknown) => void): void;
  removeEventListener(name: 'progress' | 'loadend' | 'error', fn: (evt: unknown) => void): void;
}

/**
 * Represents a streaming event from the NDJSON stream
 * Events come from the /scan endpoint and indicate progress, threats, or completion.
 */
export type StreamEvent =
  | { type: "start"; scan_id: string }
  | { type: "progress"; files_scanned: number; total_files: number; current_file: string }
  | {
      type: "threat";
      file_path: string;
      file_size_bytes: number;
      tier: Tier;
      evidence: EvidenceRecord[];
      skipped_reason: string | null;
      size_limit_bytes?: number | null;
      detected_timestamp?: string;
    }
  | {
      type: "complete";
      scan_metadata: ScanMetadata;
      summary: ScanSummary;
      threats: ThreatResult[];
    }
  | { type: "error"; error: string };

/**
 * Parses a single NDJSON line and invokes the callback if it's a valid JSON event.
 * Empty/whitespace-only lines are ignored. JSON.parse errors are logged and swallowed
 * so a single malformed line doesn't tear down the whole stream.
 */
export function parseNdjsonLine(
  line: string,
  onEvent: (event: StreamEvent) => void
): void {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const event = JSON.parse(trimmed) as StreamEvent;
    onEvent(event);
  } catch (e) {
    if (e instanceof SyntaxError) {
      console.error('Failed to parse JSON event:', trimmed, e.message);
    } else {
      throw e;
    }
  }
}

/**
 * Parses streaming NDJSON events from a response body and invokes callback for each event.
 * Handles incomplete lines by buffering them, and properly manages UTF-8 multi-byte characters.
 *
 * @param response - The fetch response object with a readable body
 * @param onEvent - Callback function invoked for each successfully parsed event
 * @param signal - Optional AbortSignal to cancel parsing
 * @throws Error if response body is not readable or buffer size exceeds limit
 */
export async function parseStreamEvents(
  response: Response,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  if (!response.body) {
    throw new Error("Response body is not readable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const MAX_BUFFER_SIZE = 1024 * 1024; // 1MB safety limit

  try {
    while (true) {
      // Check for abort signal
      if (signal?.aborted) {
        throw new DOMException("Stream parsing aborted", "AbortError");
      }

      const { done, value } = await reader.read();

      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Safety check: prevent unbounded buffer growth
      if (buffer.length > MAX_BUFFER_SIZE) {
        throw new Error(`NDJSON buffer exceeded maximum size of ${MAX_BUFFER_SIZE} bytes. Possible malformed stream or attack.`);
      }

      const lines = buffer.split("\n");

      // Process all complete lines (all but last, which might be incomplete)
      for (let i = 0; i < lines.length - 1; i++) {
        const line = lines[i].trim();
        if (!line) continue; // Skip empty lines

        parseNdjsonLine(line, onEvent);
      }

      // Keep incomplete line in buffer
      buffer = lines[lines.length - 1];
    }

    // Finalize UTF-8 decoder to handle any remaining multi-byte characters
    const finalData = decoder.decode(new Uint8Array([]), { stream: false });
    if (finalData) {
      buffer += finalData;
    }

    // Process any remaining data in buffer
    parseNdjsonLine(buffer, onEvent);
  } finally {
    reader.releaseLock();
  }
}

/**
 * Subscribe to an XHR's response stream. On each "progress" event, slice the
 * newly-arrived suffix off responseText, split on newlines, and feed each
 * complete line through parseNdjsonLine. The trailing partial line (if any) is
 * held until the next progress tick or the final "loadend" event.
 *
 * Returns a cleanup function that detaches all listeners.
 */
export function parseStreamEventsFromXhr(
  xhr: XhrLike,
  onEvent: (event: StreamEvent) => void
): () => void {
  let consumed = 0;
  let buffer = '';

  const drain = (final: boolean) => {
    const text = xhr.responseText;
    if (text.length > consumed) {
      buffer += text.slice(consumed);
      consumed = text.length;
    }
    const lines = buffer.split('\n');
    const lastIdx = final ? lines.length : lines.length - 1;
    for (let i = 0; i < lastIdx; i++) {
      parseNdjsonLine(lines[i], onEvent);
    }
    buffer = final ? '' : lines[lines.length - 1];
  };

  const onProgress = () => drain(false);
  const onLoadEnd = () => drain(true);

  xhr.addEventListener('progress', onProgress);
  xhr.addEventListener('loadend', onLoadEnd);

  return () => {
    xhr.removeEventListener('progress', onProgress);
    xhr.removeEventListener('loadend', onLoadEnd);
  };
}
