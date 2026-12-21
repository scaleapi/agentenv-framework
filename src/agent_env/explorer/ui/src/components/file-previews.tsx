import { useEffect, useRef, useState } from 'react';
import { ScrollArea } from '@radix-ui/themes';
import { Loader2 } from 'lucide-react';
import { objectContentUrl } from './shared';

export const LARGE_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function ArtifactImagePreview({
  contentUrl,
  fullHeight,
}: {
  contentUrl: string | null;
  fullHeight?: boolean;
}) {
  if (!contentUrl) {
    return (
      <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
        <Loader2 size={12} className="animate-spin" />
        Resolving URL…
      </div>
    );
  }
  return (
    <img
      src={contentUrl}
      alt=""
      className={fullHeight ? 'w-full h-full border-0 bg-white object-contain' : 'max-w-full max-h-[600px] rounded border border-[var(--border)] bg-white object-contain'}
    />
  );
}

export function ArtifactResolving() {
  return (
    <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
      <Loader2 size={12} className="animate-spin" />
      Resolving URL…
    </div>
  );
}

export function ArtifactPdfPreview({ contentUrl, fullHeight }: { contentUrl: string | null; fullHeight?: boolean }) {
  if (!contentUrl) {
    return (
      <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
        <Loader2 size={12} className="animate-spin" />
        Resolving URL…
      </div>
    );
  }
  // Browsers render PDFs natively in an <iframe>. The url is same-origin: the
  // `/api/v1/objects/content` proxy.
  //
  // Sandboxed like the other previews: a PDF is agent-produced bytes rendered in an
  // unauthenticated origin, and while Chrome and Firefox both isolate PDF scripting
  // from the embedder, that is the viewer's choice rather than ours. `allow-popups`
  // keeps the built-in viewer's download and print affordances working.
  return (
    <iframe
      src={contentUrl}
      title="PDF preview"
      sandbox="allow-popups"
      className={fullHeight ? 'w-full h-full border-0 bg-white object-contain' : 'w-full h-[600px] rounded border border-[var(--border)] bg-white'}
    />
  );
}

/**
 * Prepare a sandboxed iframe document for rendering an untrusted file preview.
 *
 * These previews render agent-produced files inside an unauthenticated control-plane
 * origin, and the renderers build DOM straight from the file bytes — docx-preview
 * assigns a raw `w:sym w:char` into `innerHTML`, which needs no click to fire, and the
 * SheetJS HTML writer emits `<a href>` without filtering the `javascript:` scheme.
 *
 * `sandbox="allow-same-origin"` WITHOUT `allow-scripts` means nothing inside the frame
 * executes — no scripts, no `onerror`/`onload`, no `javascript:` navigation. Do not add
 * `allow-scripts`; together with `allow-same-origin` it lets framed content escape the
 * sandbox entirely.
 *
 * READ THIS BEFORE BUMPING docx-preview OR pptx-preview. Neither library renders *into*
 * this frame. `docx-preview` hardcodes `new HtmlRenderer(window.document)` and
 * `pptx-preview` does `document.createElement("span"); s.innerHTML = ...` — both parse
 * attacker-controlled markup in the HOST document and hand us a finished tree. A
 * detached host-document element still fires `onerror`, so what actually saves us is
 * that both append into the frame synchronously, in the same job as the parse, before
 * the host can run the handler. Measured: adopting in the same job does not fire;
 * adopting 300ms later does.
 *
 * So the containment is one dependency bump wide, not one attribute wide. A version
 * that awaits between building and appending re-opens this with no change here and
 * `preview-sandbox.smoke.ts` still green. The structural fix is to render into a fully
 * opaque `sandbox=""` + `srcdoc` frame the way the spreadsheet preview does; until
 * then the versions in package.json are load-bearing.
 *
 * Same-origin is also what lets `fitSandboxFrame` size the frame to its content from
 * out here, so a short document does not sit in a tall empty box — the usual
 * postMessage-from-inside trick would need a script in the frame, which is the one
 * thing we are preventing.
 */
function prepareSandboxDoc(frame: HTMLIFrameElement): HTMLElement | null {
  const doc = frame.contentDocument;
  if (!doc) return null;
  doc.open();
  doc.write(
    '<!doctype html><html><head><meta charset="utf-8">' +
      '<meta http-equiv="Content-Security-Policy" ' +
      "content=\"default-src 'none'; img-src data: blob:; " +
      "style-src 'unsafe-inline'; font-src data:\">" +
      '<style>html,body{margin:0;padding:8px;background:#fff;color:#000;' +
      'font:12px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif}' +
      '</style></head><body></body></html>',
  );
  doc.close();
  return doc.body;
}

const SANDBOX_FRAME_CLASS =
  'w-full rounded border border-[var(--border)] bg-white';

/** Tallest a preview frame grows before it scrolls internally. */
const SANDBOX_FRAME_MAX_HEIGHT = 600;

/**
 * The height a sandboxed preview frame needs for its content, capped at
 * `SANDBOX_FRAME_MAX_HEIGHT` — restoring the `maxHeight` behaviour the previews had
 * before they moved into iframes. Safe because the frame is same-origin; it reads
 * scrollHeight from out here rather than asking the (deliberately scriptless) frame.
 *
 * Returns rather than assigning `style.height`, so the value can live in React state.
 * Assigning it directly loses the race with the `setStatus('ready')` re-render, which
 * rewrites the style prop straight back to its default.
 */
function measureSandboxFrame(frame: HTMLIFrameElement): number {
  const doc = frame.contentDocument;
  if (!doc?.documentElement) return SANDBOX_FRAME_MAX_HEIGHT;
  const content = Math.max(
    doc.documentElement.scrollHeight,
    doc.body?.scrollHeight ?? 0,
  );
  return Math.min(content, SANDBOX_FRAME_MAX_HEIGHT);
}

export function ArtifactDocxPreview({ objectUrl, fullHeight }: { objectUrl: string; fullHeight?: boolean }) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>(
    'loading',
  );
  const [frameHeight, setFrameHeight] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setStatus('loading');
    setError(null);
    void (async () => {
      try {
        // docx isn't browser-native: fetch the bytes (through the backend, same-origin, so the store's CORS doesn't block) and render with docx-preview.
        const res = await fetch(objectContentUrl(objectUrl));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        if (cancelled || !frameRef.current) return;
        const { renderAsync } = await import('docx-preview');
        if (cancelled || !frameRef.current) return;
        const body = prepareSandboxDoc(frameRef.current);
        if (!body) throw new Error('preview frame unavailable');
        await renderAsync(blob, body, undefined, {
          className: 'docx-preview',
          inWrapper: true,
        });
        const fitted = measureSandboxFrame(frameRef.current);
        if (!cancelled) {
          setFrameHeight(fitted);
          setStatus('ready');
        }
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : 'render failed');
          setStatus('error');
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [objectUrl]);

  return (
    <div className={fullHeight ? 'h-full' : undefined}>
      {status === 'loading' && (
        <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
          <Loader2 size={12} className="animate-spin" />
          Rendering document…
        </div>
      )}
      {status === 'error' && (
        <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
          Inline preview unavailable ({error}). Use Download to fetch the file
          directly.
        </p>
      )}
      {/* Always mounted so the ref exists when renderAsync targets it; hidden
          until the render completes. Sandboxed — see prepareSandboxDoc. */}
      <iframe
        ref={frameRef}
        title="Document preview"
        sandbox="allow-same-origin"
        // Height, never `display: none`. Hiding an iframe with display:none and
        // revealing it later makes the browser re-navigate it to about:blank, which
        // throws away everything renderAsync wrote into contentDocument — the preview
        // then renders blank. A div survives being unhidden; an iframe does not.
        style={{ height: status === 'ready' ? (fullHeight ? '100%' : frameHeight) : 0 }}
        className={`${SANDBOX_FRAME_CLASS} ${
          status === 'ready' ? 'border' : 'border-0'
        }`}
      />
    </div>
  );
}

export function ArtifactXlsxPreview({ objectUrl, fullHeight }: { objectUrl: string; fullHeight?: boolean }) {
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>(
    'loading',
  );
  const [error, setError] = useState<string | null>(null);
  const [sheets, setSheets] = useState<{ name: string; html: string }[]>([]);
  const [active, setActive] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setStatus('loading');
    setError(null);
    void (async () => {
      try {
        // Fetch via the backend (same-origin) so the store's CORS doesn't block the
        // read, then parse + render to an HTML table with SheetJS client-side.
        const res = await fetch(objectContentUrl(objectUrl));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        const XLSX = await import('@e965/xlsx');
        const wb = XLSX.read(buf, { type: 'array' });
        // sheet_to_html HTML-escapes cell values, so the output is a static
        // table with no executable content.
        const parsed = wb.SheetNames.flatMap(name => {
          const ws = wb.Sheets[name];
          // header/footer '' omits the full-document <html>/<title> wrapper, so
          // we inject just the <table> (no leaking of the page <title>).
          return ws
            ? [
                {
                  name,
                  html: XLSX.utils.sheet_to_html(ws, {
                    header: '',
                    footer: '',
                  }),
                },
              ]
            : [];
        });
        if (!cancelled) {
          setSheets(parsed);
          setActive(0);
          setStatus('ready');
        }
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : 'render failed');
          setStatus('error');
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [objectUrl]);

  if (status === 'loading') {
    return (
      <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
        <Loader2 size={12} className="animate-spin" />
        Rendering spreadsheet…
      </div>
    );
  }
  if (status === 'error') {
    return (
      <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
        Inline preview unavailable ({error}). Use Download to fetch the file
        directly.
      </p>
    );
  }
  return (
    <div className={`flex flex-col gap-2 ${fullHeight ? 'h-full' : ''}`}>
      {sheets.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {sheets.map((s, i) => (
            <button
              key={s.name}
              type="button"
              onClick={() => setActive(i)}
              className={`px-2 py-0.5 rounded text-xs font-mono ${
                active === i
                  ? 'bg-[var(--accent)] text-[var(--foreground)]'
                  : 'text-[var(--muted-foreground)] hover:bg-[var(--secondary)]'
              }`}
            >
              {s.name}
            </button>
          ))}
        </div>
      )}
      {/* SheetJS escapes cell *values*, but its HTML writer emits `<a href>` from
          `cell.l.Target` without filtering the scheme, so a crafted sheet can ship a
          clickable `javascript:` link. srcdoc + a scriptless sandbox neutralises it:
          no allow-scripts means no execution and no javascript: navigation. */}
      <iframe
        title="Spreadsheet preview"
        sandbox=""
        style={fullHeight ? { flex: 1, minHeight: 0 } : { height: SANDBOX_FRAME_MAX_HEIGHT }}
        className={`${SANDBOX_FRAME_CLASS} overflow-auto`}
        // Unlike the docx/pptx frames this one is fully opaque (sandbox="", not
        // allow-same-origin) because srcdoc needs no parent access to render. That
        // also puts contentDocument out of reach, so it cannot be fitted to content
        // and stays at the cap. Keeping the stronger sandbox is worth a tall box for
        // a small sheet; do not relax it to allow-same-origin just to shrink this.
        srcDoc={
          '<!doctype html><html><head><meta charset="utf-8">' +
          '<meta http-equiv="Content-Security-Policy" ' +
          "content=\"default-src 'none'; style-src 'unsafe-inline'\">" +
          '<style>body{margin:0;padding:8px;background:#fff;color:#000;' +
          'font:12px/1.5 ui-sans-serif,system-ui,sans-serif}' +
          'table{border-collapse:collapse}' +
          'td{border:1px solid #d1d5db;padding:2px 6px;white-space:nowrap}' +
          '</style></head><body>' +
          (sheets[active]?.html ?? '') +
          '</body></html>'
        }
      />
    </div>
  );
}

export function ArtifactPptxPreview({ objectUrl, fullHeight }: { objectUrl: string; fullHeight?: boolean }) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>(
    'loading',
  );
  const [frameHeight, setFrameHeight] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setStatus('loading');
    setError(null);
    void (async () => {
      try {
        // pptx isn't browser-native: fetch the bytes through the backend (same-origin) and render with pptx-preview.
        const res = await fetch(objectContentUrl(objectUrl));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        if (cancelled || !frameRef.current) return;
        const { init } = await import('pptx-preview');
        if (cancelled || !frameRef.current) return;
        const body = prepareSandboxDoc(frameRef.current);
        if (!body) throw new Error('preview frame unavailable');
        const width = frameRef.current.clientWidth || 960;
        const previewer = init(body, {
          width,
          height: Math.round(width * 0.5625), // 16:9
        });
        await previewer.preview(buf);
        const fitted = measureSandboxFrame(frameRef.current);
        if (!cancelled) {
          setFrameHeight(fitted);
          setStatus('ready');
        }
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : 'render failed');
          setStatus('error');
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [objectUrl]);

  return (
    <div className={fullHeight ? 'h-full' : undefined}>
      {status === 'loading' && (
        <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
          <Loader2 size={12} className="animate-spin" />
          Rendering slides…
        </div>
      )}
      {status === 'error' && (
        <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
          Inline preview unavailable ({error}). Use Download to fetch the file
          directly.
        </p>
      )}
      {/* Always mounted so the ref exists when preview() targets it; hidden
          until the render completes. Sandboxed — see prepareSandboxDoc. */}
      <iframe
        ref={frameRef}
        title="Slides preview"
        sandbox="allow-same-origin"
        // Height, never `display: none`. Hiding an iframe with display:none and
        // revealing it later makes the browser re-navigate it to about:blank, which
        // throws away everything preview() wrote into contentDocument — the preview
        // then renders blank. A div survives being unhidden; an iframe does not.
        style={{ height: status === 'ready' ? (fullHeight ? '100%' : frameHeight) : 0 }}
        className={`${SANDBOX_FRAME_CLASS} ${
          status === 'ready' ? 'border' : 'border-0'
        }`}
      />
    </div>
  );
}

export function ArtifactTextPreview({
  loading,
  text,
  error,
  fullHeight,
}: {
  fullHeight?: boolean;
  loading: boolean;
  text: string | null;
  error: string | null;
}) {
  if (loading) {
    return (
      <div className="flex items-center gap-2 text-xs text-[var(--muted-foreground)]">
        <Loader2 size={12} className="animate-spin" />
        Loading preview…
      </div>
    );
  }
  if (error) {
    // Common cause: CORS blocks a cross-origin read. The file still downloads (CORS isn't enforced on navigation / <a download>).
    return (
      <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded p-2">
        Inline preview unavailable ({error}). Use Download to fetch the file
        directly.
      </p>
    );
  }
  if (text === null) return null;
  if (fullHeight) return <pre className="p-4 text-xs leading-5 font-mono whitespace-pre">{text}</pre>;
  return (
    <ScrollArea
      scrollbars="both"
      style={{ maxHeight: 500 }}
      className="rounded border border-[var(--border)] bg-[var(--secondary)]"
    >
      <pre className="p-3 text-xs font-mono whitespace-pre">{text}</pre>
    </ScrollArea>
  );
}
