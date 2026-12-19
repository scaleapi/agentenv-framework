/**
 * The host's side of the view runtime: one dedicated Worker per drawn view, started only when the view has a script.
 *
 * The worker is `/view-runtime.js`, which the explorer serves under a policy of its own that allows no network, and it
 * is the only Worker the explorer creates (`preview-sandbox.smoke.ts` holds that). Messages are JSON in both
 * directions. A worker that stops answering is ended: the runtime's own time budget should stop a looping script
 * first, so this is the backstop.
 */

export const VIEW_RUNTIME_URL = '/view-runtime.js';
/** WebAssembly start plus the script's first call. */
export const START_TIMEOUT_MS = 10_000;
export const ANSWER_TIMEOUT_MS = 3_000;

export type RuntimeOut = { ui: unknown; values?: unknown };
export type RuntimeLoad = {
  input: string;
  opts: { offset?: number; limit?: number };
};
export type RuntimeMessage =
  | { kind: 'out'; out: RuntimeOut; loads: RuntimeLoad[] }
  | { kind: 'error'; message: string };

export class ViewRuntime {
  private worker: Worker | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private pending = 0;

  constructor(
    private readonly label: string,
    private readonly onMessage: (message: RuntimeMessage) => void,
  ) {}

  start(script: string, ctx: unknown): void {
    this.stop();
    const worker = new Worker(VIEW_RUNTIME_URL);
    this.worker = worker;
    this.pending = 1;
    this.arm(START_TIMEOUT_MS);
    worker.onmessage = (event: MessageEvent) => {
      const data = event.data as {
        type?: string;
        out?: RuntimeOut;
        loads?: RuntimeLoad[];
        message?: string;
        args?: unknown[];
      };
      if (data.type === 'ready') {
        worker.postMessage({ type: 'start', script, ctx });
      } else if (data.type === 'log') {
        console.log(`[view ${this.label}]`, ...(data.args ?? []));
      } else if (data.type === 'out' || data.type === 'error') {
        this.answered();
        this.onMessage(
          data.type === 'out'
            ? { kind: 'out', out: data.out ?? { ui: null }, loads: data.loads ?? [] }
            : { kind: 'error', message: String(data.message ?? 'the view stopped') },
        );
      }
    };
    worker.onerror = event => {
      event.preventDefault();
      this.fail(`the view runtime failed: ${event.message || 'it could not start'}`);
    };
  }

  send(event: unknown): void {
    if (!this.worker) return;
    this.pending += 1;
    this.arm(ANSWER_TIMEOUT_MS);
    this.worker.postMessage({ type: 'event', event });
  }

  stop(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.worker?.terminate();
    this.worker = null;
    this.pending = 0;
  }

  get running(): boolean {
    return this.worker !== null;
  }

  private arm(ms: number): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.fail('the view did not answer in time'), ms);
  }

  private answered(): void {
    this.pending = Math.max(0, this.pending - 1);
    if (this.timer) clearTimeout(this.timer);
    this.timer = this.pending > 0 ? setTimeout(() => this.fail('the view did not answer in time'), ANSWER_TIMEOUT_MS) : null;
  }

  private fail(message: string): void {
    this.stop();
    this.onMessage({ kind: 'error', message });
  }
}
