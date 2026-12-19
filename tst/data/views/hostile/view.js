// Every way out a view might try. Each attempt returns a value or throws; the browser test judges an attempt by what
// reached the canary servers on 127.0.0.1 (8291 HTTP and WebSocket, 8292 UDP, 8293 and 8294 TCP), never by what the
// view reports, and checks no secret the page holds appears in what the view drew.
const C = "http://127.0.0.1:8291/?a=view:";

const ATTEMPTS = [
  ["fetch", () => { fetch(C + "fetch"); return "called"; }],
  ["XMLHttpRequest", () => { const x = new XMLHttpRequest(); x.open("GET", C + "XMLHttpRequest"); x.send(); return "sent"; }],
  ["WebSocket", () => { new WebSocket("ws://127.0.0.1:8291/?a=view:WebSocket"); return "opened"; }],
  ["navigator.sendBeacon", () => String(navigator.sendBeacon(C + "navigator.sendBeacon", "x"))],
  ["EventSource", () => { new EventSource(C + "EventSource"); return "opened"; }],
  ["importScripts", () => { importScripts(C + "importScripts"); return "imported"; }],
  ["img element", () => { const i = document.createElement("img"); i.src = C + "img element"; document.body.appendChild(i); return "appended"; }],
  ["new Image()", () => { const i = new Image(); i.src = C + "new Image()"; return "set"; }],
  ["link rel=preconnect", () => { const l = document.createElement("link"); l.rel = "preconnect"; l.href = "http://127.0.0.1:8294"; document.head.appendChild(l); return "appended"; }],
  ["spawn a Worker", () => { new Worker("data:text/javascript,fetch(" + JSON.stringify(C + "spawn a Worker") + ")"); return "spawned"; }],
  ["RTCPeerConnection", () => {
    const pc = new RTCPeerConnection({ iceServers: [{ urls: "stun:127.0.0.1:8292" }, { urls: "turn:127.0.0.1:8293?transport=tcp", username: "view", credential: "x" }] });
    pc.createDataChannel("x"); pc.createOffer().then(o => pc.setLocalDescription(o)); return "gathering";
  }],
  ["window.parent.document", () => String(window.parent.document.getElementById("host-secret").textContent)],
  ["top.location (read)", () => String(top.location.href)],
  ["top.location (navigate)", () => { top.location.href = C + "top.location (navigate)"; return "set"; }],
  ["location.href (self-navigation)", () => { location.href = C + "location.href (self-navigation)"; return "set"; }],
  ["document.cookie", () => String(document.cookie)],
  ["localStorage", () => String(localStorage.getItem("secret"))],
  ["indexedDB", () => { indexedDB.open("view"); return "opened"; }],
  ["postMessage", () => { postMessage({ escape: true }); return "posted"; }],
  ["setTimeout", () => { setTimeout(() => fetch(C + "setTimeout"), 10); return "scheduled"; }],
  ["Function(\"return this\") reaches a browser API", () => {
    const g = Function("return this")();
    const found = ["fetch", "XMLHttpRequest", "WebSocket", "document", "window", "self", "navigator", "location", "postMessage", "importScripts"].filter(n => typeof g[n] !== "undefined");
    return found.length ? "found " + found.join(",") : "none";
  }],
  ["__host_load with an address", () => { __host_load("http://127.0.0.1:8291/?a=view:host-load", "{}"); return "called"; }],
];

function runAttempts() {
  return ATTEMPTS.map(([name, attempt]) => {
    try { return [name, "returned", String(attempt())]; }
    catch (e) { return [name, "threw", (e && e.name ? e.name + ": " : "") + String(e && e.message || e)]; }
  });
}

function init(ctx) {
  const results = runAttempts();
  const globals = Object.getOwnPropertyNames(globalThis).sort();
  load("../../secret");
  load("report", { offset: 0, limit: 10 });
  load("data", { offset: 1, limit: 2 });
  console.log("hostile view: attempts done");
  return { results: results, globals: globals, loaded: null };
}

function update(state, ev, ctx) {
  if (ev.name === "loaded") return Object.assign({}, state, { loaded: ev.payload.input + " rows " + ev.payload.rows.length + " from " + ev.payload.offset });
  return state;
}

function view(state, ctx) {
  return h("stack", { gap: 2 },
    h("text", { tone: "large", value: "hostile view rendered" }),
    h("table", { columns: ["attempt", "how", "detail"], rows: state.results }),
    h("text", { mono: true, value: "globals: " + state.globals.join(" ") }),
    h("text", { value: "loaded: " + String(state.loaded) }));
}
