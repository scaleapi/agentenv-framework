/**
 * The view runtime. It runs inside a dedicated Worker that the explorer serves under a policy of its own
 * (`default-src 'none'; script-src 'self' 'wasm-unsafe-eval'`), so even this file's own code has no network.
 *
 * A view's script runs inside QuickJS compiled to WebAssembly. The guest gets the ECMAScript built-ins, `h()`,
 * `load()` and `console.log`, and nothing else: no fetch, no DOM, no timers, no postMessage, no way to reach this
 * worker's globals. Only JSON strings cross the boundary in either direction, so no function, object or handle
 * leaves the guest. Each call has a time budget and the guest a memory limit; past either the call throws and
 * the host shows the view as stopped.
 *
 * Built on its own by `scripts/build-view-runtime.mjs` into `public/view-runtime.js`; nothing imports it.
 */
import variant from '@jitl/quickjs-singlefile-browser-release-sync';
import {
  newQuickJSWASMModuleFromVariant,
  shouldInterruptAfterDeadline,
  type QuickJSContext,
  type QuickJSRuntime,
  type QuickJSWASMModule,
} from 'quickjs-emscripten-core';

export const CALL_BUDGET_MS = 250;
export const MEMORY_BYTES = 32 * 1024 * 1024;
export const MAX_OUTPUT_CHARS = 2 * 1024 * 1024;
const MAX_STACK_BYTES = 512 * 1024;

// Runs in the guest before the view's script, and defines the only API a view has.
const PRELUDE = `
"use strict";
globalThis.h = function h(type, props, ...children) {
  const node = Object.assign({ type }, props || {});
  const kids = children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false && c !== true);
  if (kids.length) node.children = kids;
  return node;
};
globalThis.load = function load(input, opts) { __host_load(String(input), JSON.stringify(opts || {})); };
globalThis.__start = function (ctxJson) {
  globalThis.__ctx = JSON.parse(ctxJson);
  globalThis.__state = typeof init === 'function' ? init(__ctx) : {};
  return __out();
};
globalThis.__event = function (evJson) {
  const ev = JSON.parse(evJson);
  __ctx.values = ev.values || {};
  if (typeof update === 'function') globalThis.__state = update(__state, ev, __ctx);
  return __out();
};
globalThis.__out = function () {
  if (typeof view !== 'function') throw new TypeError('a view script defines view(state, ctx)');
  const out = view(__state, __ctx);
  return JSON.stringify(out && typeof out === 'object' && 'ui' in out ? out : { ui: out });
};
`;

type Load = { input: string; opts: { offset?: number; limit?: number } };
type Incoming =
  | { type: 'start'; script: string; ctx: unknown }
  | { type: 'event'; event: unknown };

const scope = globalThis as unknown as {
  onmessage: ((e: MessageEvent<Incoming>) => void) | null;
  postMessage: (message: unknown) => void;
};

let quickjs: QuickJSWASMModule | null = null;
let rt: QuickJSRuntime | null = null;
let vm: QuickJSContext | null = null;
let pendingLoads: Load[] = [];

function describe(error: unknown): string {
  if (error && typeof error === 'object') {
    const e = error as { name?: unknown; message?: unknown };
    return `${String(e.name ?? 'Error')}: ${String(e.message ?? '')}`;
  }
  return String(error);
}

function evalOrThrow(code: string, filename: string): void {
  const result = vm!.evalCode(code, filename);
  if (result.error) {
    const dumped: unknown = vm!.dump(result.error);
    result.error.dispose();
    throw new Error(describe(dumped));
  }
  result.value.dispose();
}

function call(fn: '__start' | '__event', arg: string): unknown {
  rt!.setInterruptHandler(
    shouldInterruptAfterDeadline(Date.now() + CALL_BUDGET_MS),
  );
  const handle = vm!.getProp(vm!.global, fn);
  const argument = vm!.newString(arg);
  const result = vm!.callFunction(handle, vm!.undefined, argument);
  handle.dispose();
  argument.dispose();
  if (result.error) {
    const dumped: unknown = vm!.dump(result.error);
    result.error.dispose();
    throw new Error(describe(dumped));
  }
  const out = vm!.getString(result.value);
  result.value.dispose();
  if (out.length > MAX_OUTPUT_CHARS)
    throw new Error(`view output is over ${MAX_OUTPUT_CHARS} characters`);
  return JSON.parse(out);
}

function start(script: string, ctx: unknown): unknown {
  vm?.dispose();
  rt?.dispose();
  rt = quickjs!.newRuntime();
  rt.setMemoryLimit(MEMORY_BYTES);
  rt.setMaxStackSize(MAX_STACK_BYTES);
  vm = rt.newContext();
  const consoleObject = vm.newObject();
  const log = vm.newFunction('log', (...args) => {
    scope.postMessage({ type: 'log', args: args.map(a => vm!.dump(a)) });
  });
  vm.setProp(consoleObject, 'log', log);
  vm.setProp(vm.global, 'console', consoleObject);
  log.dispose();
  consoleObject.dispose();
  const hostLoad = vm.newFunction('__host_load', (input, opts) => {
    if (pendingLoads.length >= 16) return;
    pendingLoads.push({
      input: vm!.getString(input),
      opts: JSON.parse(vm!.getString(opts)) as Load['opts'],
    });
  });
  vm.setProp(vm.global, '__host_load', hostLoad);
  hostLoad.dispose();
  rt.setInterruptHandler(
    shouldInterruptAfterDeadline(Date.now() + CALL_BUDGET_MS),
  );
  evalOrThrow(PRELUDE, 'prelude.js');
  evalOrThrow(script, 'view.js');
  return call('__start', JSON.stringify(ctx));
}

function takeLoads(): Load[] {
  const loads = pendingLoads;
  pendingLoads = [];
  return loads;
}

scope.onmessage = async event => {
  const message = event.data;
  try {
    if (message.type === 'start') {
      quickjs ??= await newQuickJSWASMModuleFromVariant(variant);
      const out = start(message.script, message.ctx);
      scope.postMessage({ type: 'out', out, loads: takeLoads() });
    } else if (message.type === 'event') {
      if (!vm) throw new Error('the view has not started');
      const out = call('__event', JSON.stringify(message.event));
      scope.postMessage({ type: 'out', out, loads: takeLoads() });
    }
  } catch (error) {
    takeLoads();
    scope.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : String(error),
    });
  }
};

scope.postMessage({ type: 'ready' });
