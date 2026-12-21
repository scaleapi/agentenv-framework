type Item = Record<string, unknown>;

export function record(value: unknown): Item {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Item) : {};
}

export function firstText(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === 'string' && value.trim()) return value.trim();
  }
  return '';
}

export function humanize(value: unknown): string {
  return firstText(value)
    .replace(/(?:__([a-f0-9]{8,})|[-_]\d{8}t\d{6}z|-[a-f0-9]{12,})+$/i, '')
    .replace(/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}(?:-[a-f0-9]{12})?$|^[a-f0-9]{24,}$/i, '')
    .replace(/[-_]+/g, ' ')
    .trim()
    .replace(/\b[a-z]/g, c => c.toUpperCase());
}

export function displayUniverseName(item: Item): string {
  const metadata = record(item.metadata);
  const lineage = record(metadata.lineage);
  return (
    firstText(metadata.title, metadata.label, lineage.pr_title, lineage.seed_ref) ||
    humanize(item.id) ||
    'Untitled Universe'
  );
}

function taskSteps(item: Item): Item[] {
  return Array.isArray(item.steps) ? item.steps.map(record) : [];
}

export function taskPrompt(item: Item): string {
  for (const step of taskSteps(item)) {
    if (step.type === 'prompt_agent' && firstText(step.prompt)) return firstText(step.prompt);
  }
  return '';
}

export function displayTaskName(item: Item): string {
  const metadata = record(item.metadata);
  const name = firstText(metadata.title, metadata.label, metadata.name);
  if (name) return name;
  for (const step of taskSteps(item)) {
    if (step.type !== 'prompt_agent') continue;
    const line = firstText(step.prompt)
      .split('\n')
      .map(s => s.trim().replace(/^#+\s*/, ''))
      .find(s => /[\p{L}\p{N}]/u.test(s));
    if (line) return line.length > 72 ? line.slice(0, 71).trimEnd() + '…' : line;
  }
  return humanize(item.id) || 'Untitled Task';
}

export function displayReviewName(item: Item): string {
  return (
    firstText(item.label) ||
    [humanize(item.step_id) || 'Review', humanize(item.task_id)].filter(Boolean).join(' · ')
  );
}

export function isInternalUniverse(item: Item): boolean {
  const role = record(item.metadata).role ?? item.role;
  return (
    role === 'latent' ||
    role === 'view' ||
    role === 'task_visible' ||
    role === 'task_output' ||
    item.type === 'view' ||
    [item.id, role, item.type].some(value => /launch[-_]payload/i.test(firstText(value))) ||
    /-(?:latent|visible)$|__|-payload-|^(?:view-|taskgen-stage-|taskgen-hitl-|demo-(?:draft|publish|ask)-)/i.test(
      firstText(item.id),
    )
  );
}

export function isInternalWorkflow(item: Item): boolean {
  if (item.internal === true || record(item.metadata).internal === true) return true;
  const name = firstText(item.name, item.id);
  const plugin = firstText(item.plugin);
  return /^(?:review-demo|ask-demo)(?:-|$)/i.test(name) || /\bdev\/demo\b/i.test(plugin);
}

const fixtures = new Set(['read-greeting', 'sleepy', 'slow', 'demo-draft', 'demo-publish', 'demo-ask']);

export function isInternalTask(item: Item): boolean {
  const id = firstText(item.id);
  const steps = taskSteps(item);
  return (
    fixtures.has(id) ||
    /^(?:runner-conformance|pause|retry|kill)-/.test(id) ||
    id.includes('-stage-') ||
    (steps.length === 1 && firstText(steps[0]?.type).startsWith('taskgen_'))
  );
}

export function universePath(id: string, version?: number): string {
  return `/universes/${encodeURIComponent(id)}${version == null ? '' : '?version=' + version}`;
}

function escapeHtml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export function formatUniverseDragPayload(item: Item, origin: string) {
  const id = String(item.id);
  const version = Number(item.version);
  const uri = origin.replace(/\/$/, '') + universePath(id, version);
  const title = `${displayUniverseName(item)} (${id} v${version})`;
  return {
    text: `Universe ${id} v${version} (${item.type})\n${uri}`,
    html: `<a href="${escapeHtml(uri)}">${escapeHtml(title)}</a>`,
    uri,
  };
}

export function taskSource(item: Item): { id: string; version?: number; title?: string } | null {
  const metadata = record(item.metadata);
  const raw = metadata.source_universe ?? record(metadata.lineage).source_universe;
  const source = record(raw);
  const ref = firstText(raw).match(/^(.+?)(?:[@:](\d+))?$/);
  const id = firstText(source.id, source.universe_id, ref?.[1]);
  const load = taskSteps(item).find(step => step.type === 'load_artifact' && firstText(step.artifact_id));
  const name = id || firstText(load?.artifact_id);
  if (!name) return null;
  const version = Number(
    id
      ? (source.version ?? ref?.[2] ?? (id === load?.artifact_id ? load?.artifact_version : undefined))
      : load?.artifact_version,
  );
  const title = firstText(source.title);
  return {
    id: name,
    ...(Number.isSafeInteger(version) && version > 0 ? { version } : {}),
    ...(title ? { title } : {}),
  };
}

export function taskVerifier(item: Item): string {
  const step = taskSteps(item).find(s => /verifier|^verify(?:_|$)/.test(firstText(s.type)));
  if (!step) {
    const verifier = record(item.metadata).verifier;
    return (
      firstText(verifier, record(verifier).title, record(verifier).type) || (verifier ? 'Configured' : '')
    );
  }
  const name = firstText(step.title, step.label) || humanize(firstText(step.type).replace(/_verifier$/, ''));
  const count = Array.isArray(step.criteria) ? step.criteria.length : 0;
  return count ? `${name} · ${count} ${count === 1 ? 'criterion' : 'criteria'}` : name;
}
