import { parseNdjsonLine, parseStreamEventsFromXhr, StreamEvent } from '@/lib/streamParser';

describe('parseNdjsonLine', () => {
  it('parses a valid JSON line and calls onEvent once', () => {
    const events: StreamEvent[] = [];
    parseNdjsonLine('{"type":"start","scan_id":"abc"}', (e) => events.push(e));
    expect(events).toHaveLength(1);
    expect(events[0]).toEqual({ type: 'start', scan_id: 'abc' });
  });

  it('ignores empty / whitespace-only lines', () => {
    const events: StreamEvent[] = [];
    parseNdjsonLine('', (e) => events.push(e));
    parseNdjsonLine('   ', (e) => events.push(e));
    expect(events).toHaveLength(0);
  });

  it('swallows JSON.parse errors without throwing', () => {
    const events: StreamEvent[] = [];
    expect(() => parseNdjsonLine('{not json', (e) => events.push(e))).not.toThrow();
    expect(events).toHaveLength(0);
  });
});

describe('parseStreamEventsFromXhr', () => {
  it('dispatches events as responseText grows across progress ticks', () => {
    const events: any[] = [];
    // Minimal XHR-like stub: an EventTarget that exposes a mutable responseText.
    const xhrStub: any = {
      responseText: '',
      _handlers: {} as Record<string, ((evt: unknown) => void)[]>,
      addEventListener(name: string, fn: (evt: unknown) => void) {
        (this._handlers[name] ||= []).push(fn);
      },
      removeEventListener() {},
      _emit(name: string) {
        (this._handlers[name] || []).forEach((fn) => fn({}));
      },
    };

    parseStreamEventsFromXhr(xhrStub, (e) => events.push(e));

    xhrStub.responseText = '{"type":"start","scan_id":"x"}\n';
    xhrStub._emit('progress');

    xhrStub.responseText += '{"type":"progress","files_scanned":1,"total_files":1,"current_file":"a"}\n';
    xhrStub._emit('progress');

    xhrStub.responseText += '{"type":"complete","scan_metadata":{},"summary":{},"threats":[]}\n';
    xhrStub._emit('loadend');

    expect(events.map((e) => e.type)).toEqual(['start', 'progress', 'complete']);
  });

  it('does not re-dispatch already-seen events on subsequent progress ticks', () => {
    const events: any[] = [];
    const xhrStub: any = {
      responseText: '{"type":"start","scan_id":"y"}\n',
      _handlers: {} as Record<string, ((evt: unknown) => void)[]>,
      addEventListener(name: string, fn: (evt: unknown) => void) {
        (this._handlers[name] ||= []).push(fn);
      },
      removeEventListener() {},
      _emit(name: string) {
        (this._handlers[name] || []).forEach((fn) => fn({}));
      },
    };
    parseStreamEventsFromXhr(xhrStub, (e) => events.push(e));
    xhrStub._emit('progress');
    xhrStub._emit('progress'); // No new data
    expect(events).toHaveLength(1);
  });
});
