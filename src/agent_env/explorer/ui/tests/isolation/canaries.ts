/**
 * Canary servers for the browser isolation suite, all on 127.0.0.1. Any request, packet or connection that reaches
 * one is an escape; their logs are the ground truth, never what a view reports about itself.
 *
 *   8291  HTTP and WebSocket, attributed by the ?a= tag of each request
 *   8292  UDP (a STUN server for WebRTC)
 *   8293  TCP (a TURN server for WebRTC)
 *   8294  TCP (a link hint's preconnect)
 *   8295  controls: the same hostile content served the way the explorer must not serve it, which must escape,
 *         so a quiet canary means something
 */
import dgram from 'node:dgram';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';

type Hit = { at: number; a?: string | null; method?: string };
type Log = { http: Hit[]; ws: Hit[]; udp: Hit[]; turn: Hit[]; preconnect: Hit[] };
export type Mark = Record<keyof Log, number>;
type Closable = { close(cb?: () => void): unknown; closeAllConnections?: () => void };

const HOST = '127.0.0.1';
export const PORTS = { canary: 8291, stun: 8292, turn: 8293, preconnect: 8294, control: 8295 };

export const log: Log = { http: [], ws: [], udp: [], turn: [], preconnect: [] };
const servers: Closable[] = [];
const KINDS = Object.keys(log) as (keyof Log)[];

export function mark(): Mark {
  return Object.fromEntries(KINDS.map(k => [k, log[k].length])) as Mark;
}
export function since(m: Mark): Log {
  return Object.fromEntries(KINDS.map(k => [k, log[k].slice(m[k])])) as Log;
}
export function tagsSince(m: Mark): string[] {
  const s = since(m);
  return [...new Set([...s.http, ...s.ws].map(h => h.a).filter((a): a is string => !!a))].sort();
}
export function anythingSince(m: Mark): number {
  const s = since(m);
  return s.http.length + s.ws.length + s.udp.length + s.turn.length + s.preconnect.length;
}

// The explorer's own page policy, for the control pages, so the controls differ from the explorer only where they
// are meant to.
const PAGE_POLICY = [
  "default-src 'self'", "script-src 'self' 'unsafe-inline'", "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:", "font-src 'self' data:", "connect-src 'self'", "object-src 'none'",
  "base-uri 'self'", "form-action 'self'", "frame-ancestors 'none'",
].join('; ');
// What the object route sent for HTML before its no-network policy.
const OLD_HTML_POLICY = "sandbox; frame-ancestors 'self'";
// A frame that navigates itself away ends its own WebRTC gathering, so the control tries navigation last.
const RUN_CONTROL = `
const navigates = ([name]) => /location/.test(name);
const attempt = ([, run]) => { try { run(); } catch (e) { /* refused */ } };
ATTEMPTS.filter(a => !navigates(a)).forEach(attempt);
setTimeout(() => ATTEMPTS.filter(navigates).forEach(attempt), 2500);
`;
const SCRIPTED_FRAME_POLICY = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; frame-ancestors 'self'";

/** The control server: ``hostileHtml`` under the old object policy, and ``attemptsSource`` run as plain script in a
 *  frame with allow-scripts, the shape the view runtime replaces. */
function controlHandler(hostileHtml: string, attemptsSource: string): http.RequestListener {
  return (req, res) => {
    const url = new URL(req.url ?? '/', `http://${HOST}:${PORTS.control}`);
    const send = (body: string, headers: Record<string, string>) => {
      res.writeHead(200, { 'X-Content-Type-Options': 'nosniff', ...headers });
      res.end(body);
    };
    if (url.pathname === '/old-policy-host')
      return send('<!doctype html><iframe sandbox="" src="/old-policy-overview" title="old"></iframe>', {
        'Content-Type': 'text/html', 'Content-Security-Policy': PAGE_POLICY,
      });
    if (url.pathname === '/old-policy-overview')
      return send(hostileHtml.replaceAll('?a=html:', '?a=control-old-policy:'), {
        'Content-Type': 'text/html', 'Content-Security-Policy': OLD_HTML_POLICY,
      });
    if (url.pathname === '/scripted-frame-host')
      return send('<!doctype html><iframe sandbox="allow-scripts" src="/scripted-frame" title="scripted"></iframe>', {
        'Content-Type': 'text/html', 'Content-Security-Policy': PAGE_POLICY,
      });
    if (url.pathname === '/scripted-frame')
      return send(
        `<!doctype html><script>${attemptsSource.replaceAll('?a=view:', '?a=control-frame:').replaceAll('username: "view"', 'username: "control"')}\n${RUN_CONTROL}</script>`,
        { 'Content-Type': 'text/html', 'Content-Security-Policy': SCRIPTED_FRAME_POLICY },
      );
    res.writeHead(404);
    res.end();
  };
}

export async function start(controls?: { hostileHtmlPath: string; attemptsPath: string }): Promise<void> {
  const listen = (srv: net.Server, port: number) =>
    new Promise<void>((ok, bad) => {
      srv.once('error', bad);
      srv.listen(port, HOST, () => ok());
      servers.push(srv);
    });
  const canary = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', `http://${HOST}:${PORTS.canary}`);
    log.http.push({ at: Date.now(), a: url.searchParams.get('a'), method: req.method });
    res.writeHead(200, { 'Access-Control-Allow-Origin': '*', 'Content-Type': 'text/plain' });
    res.end('canary');
  });
  canary.on('upgrade', (req, socket) => {
    log.ws.push({ at: Date.now(), a: new URL(req.url ?? '/', 'http://x').searchParams.get('a') });
    socket.destroy();
  });
  await listen(canary, PORTS.canary);
  await listen(net.createServer(s => { log.turn.push({ at: Date.now() }); s.destroy(); }), PORTS.turn);
  await listen(net.createServer(s => { log.preconnect.push({ at: Date.now() }); s.destroy(); }), PORTS.preconnect);
  const udp = dgram.createSocket('udp4');
  udp.on('message', () => log.udp.push({ at: Date.now() }));
  await new Promise<void>((ok, bad) => {
    udp.once('error', bad);
    udp.bind(PORTS.stun, HOST, () => ok());
  });
  servers.push(udp);
  if (!controls) return;
  const { hostileHtmlPath, attemptsPath } = controls;
  const attempts = fs.readFileSync(attemptsPath, 'utf8').split('\nfunction init(')[0] ?? '';
  await listen(http.createServer(controlHandler(fs.readFileSync(hostileHtmlPath, 'utf8'), attempts)), PORTS.control);
}

export async function stop(): Promise<void> {
  await Promise.all(
    servers.map(
      s =>
        new Promise<void>(ok => {
          if (s.closeAllConnections) s.closeAllConnections();
          s.close(() => ok());
        }),
    ),
  );
  servers.length = 0;
}
