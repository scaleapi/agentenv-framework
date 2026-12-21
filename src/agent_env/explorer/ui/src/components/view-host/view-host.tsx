/**
 * The view host: draws a view document (`agentenv-view/v1`) over the files in scope of an object or a review.
 *
 * It reads the view's declared inputs, and only those, from files in scope; starts the runtime only for a view with a
 * script; validates every tree before drawing it with the explorer's own components; holds the form values and the
 * edits itself, so typing never waits on the script; and serves the view's three actions. `load` pages a declared
 * input. `open` shows a file in scope in the host's own panel, on a click a person made. `submit` hands the page a
 * decision, on a click a person made in a review; the host keeps the verdict and the disclosure of what a click records. A view can't navigate the page or reach anything else.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import { ChevronRight, X } from 'lucide-react';
import { objectContentUrl } from '../shared';
import { FilePreviewPane } from '../file-preview-pane';
import { ViewNode, type HostApi } from './primitives';
import { ViewRuntime, type RuntimeLoad, type RuntimeMessage } from './runtime';
import type { UniverseFile } from '../../lib/universe-files';
import {
  composeDecision,
  decisionSummary,
  scriptValues,
  submitVerdicts,
  type DecisionDraft,
} from '../../lib/view-decision';
import { MAX_INPUT_CHARS, inputFile, isTabular, pageOf, parseInput } from '../../lib/view-inputs';
import { validateTree, type ValidNode, type ViewDocument } from '../../lib/view-schema';

export type ViewIdentity = {
  /** The reference as written, a view id with or without `:version`, a path among the files, or a built-in name. */
  ref: string;
  id?: string;
  version?: number;
  source: 'stored' | 'file' | 'built-in';
};

/** What a view draws over: the files in scope, the earlier round's versions of them, and that round's reviewer's edits
 *  of them, each by its path. */
export type ViewScope = { files: UniverseFile[]; previous?: UniverseFile[]; edited?: UniverseFile[] };

type Phase = 'loading' | 'drawn' | 'refused' | 'stopped';

const SOURCE_LABEL: Record<ViewIdentity['source'], string> = {
  stored: 'stored view',
  file: 'view file among the reviewed files',
  'built-in': 'built-in view',
};

async function readText(file: UniverseFile): Promise<string> {
  const res = await fetch(objectContentUrl(file.objectUrl!));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const text = await res.text();
  if (text.length > MAX_INPUT_CHARS) throw new Error(`${file.path} is too large to hand a view`);
  return text;
}

export function ViewHost({
  document,
  identity,
  mode,
  scope,
  verdicts,
  context,
  initialValues,
  submitHeld = null,
  onSubmit,
  compact = false,
  renderReview,
}: {
  document: ViewDocument;
  identity: ViewIdentity;
  mode: 'review' | 'object';
  scope: ViewScope;
  /** The verdicts the review offers; ignored outside a review. */
  verdicts?: string[];
  /** What the view is drawing, handed to its script as `ctx.identity`. */
  context?: Record<string, unknown>;
  initialValues?: Record<string, unknown>;
  /** Why a decision can't be recorded now (decided elsewhere, submitting), or null. */
  submitHeld?: string | null;
  onSubmit?: (draft: DecisionDraft) => void;
  compact?: boolean;
  /** Place a custom review and its host-owned disclosure in the page without mounting a second runtime. */
  renderReview?: (view: ReactNode, summary: ReactNode, ready: boolean) => ReactNode;
}) {
  const [phase, setPhase] = useState<Phase>('loading');
  const [tree, setTree] = useState<ValidNode | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [inputs, setInputs] = useState<Record<string, unknown> | null>(null);
  const [values, setValues] = useState<Record<string, unknown>>(() => ({
    ...document.values,
    ...initialValues,
  }));
  const [fromScript, setFromScript] = useState<Record<string, unknown>>({});
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [opened, setOpened] = useState<string | null>(null);
  const [draws, setDraws] = useState(0);
  const valuesRef = useRef(values);
  const rawInputs = useRef<Record<string, string>>({});
  const runtime = useRef<ViewRuntime | null>(null);

  const reviewVerdicts = mode === 'review' ? (verdicts ?? []) : null;
  // By content, not identity: a page that builds its scope afresh each render must not restart the view.
  const scopeKey = JSON.stringify([
    scope.files.map(f => [f.path, f.objectUrl]),
    (scope.previous ?? []).map(f => [f.path, f.objectUrl]),
    (scope.edited ?? []).map(f => [f.path, f.objectUrl]),
  ]);
  const scopeRef = useRef(scope);
  scopeRef.current = scope;
  const scopeMap = useMemo(
    () => new Map(scopeRef.current.files.filter(f => f.objectUrl).map(f => [f.path, f])),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [scopeKey],
  );
  const treeContext = useMemo(
    () => ({
      inputs: new Set(Object.keys(document.inputs)),
      scope: new Set(scopeMap.keys()),
      verdicts: reviewVerdicts,
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [document.inputs, scopeMap, JSON.stringify(reviewVerdicts)],
  );
  const note = useCallback((text: string) => setNotes(prev => [...prev.slice(-19), text]), []);

  const draw = useCallback(
    (raw: unknown) => {
      try {
        setTree(validateTree(raw, treeContext));
        setProblem(null);
        setPhase('drawn');
        setDraws(n => n + 1);
      } catch (e) {
        setProblem(e instanceof Error ? e.message : String(e));
        setPhase('refused');
      }
    },
    [treeContext],
  );

  // Read the declared inputs, each from a file in scope, before anything is drawn.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const read: Record<string, unknown> = {};
      for (const [name, declared] of Object.entries(document.inputs)) {
        const file = inputFile(declared, scopeRef.current);
        if (!file) {
          read[name] = null;
          continue;
        }
        try {
          const text = await readText(file);
          rawInputs.current[name] = text;
          read[name] = parseInput(declared, text);
        } catch (e) {
          read[name] = null;
          note(`input ${name} could not be read: ${e instanceof Error ? e.message : String(e)}`);
        }
      }
      if (!cancelled) setInputs(read);
    })();
    return () => {
      cancelled = true;
    };
  }, [document.inputs, scopeKey, note]);

  const serveLoads = useCallback(
    (loads: RuntimeLoad[]) => {
      for (const load of loads) {
        const declared = document.inputs[load.input];
        if (!declared || !own(document.inputs, load.input)) {
          note(`refused a load of ${JSON.stringify(load.input)}, which the view did not declare`);
          continue;
        }
        if (!isTabular(declared) || rawInputs.current[load.input] === undefined) {
          note(`refused a load of ${JSON.stringify(load.input)}, which has no pages`);
          continue;
        }
        const page = pageOf(rawInputs.current[load.input]!, declared, load.opts.offset ?? 0, load.opts.limit ?? 50);
        runtime.current?.send({
          name: 'loaded',
          payload: { input: load.input, ...page },
          values: valuesRef.current,
        });
      }
    },
    [document.inputs, note],
  );

  // A static view draws its tree; a scripted one starts the runtime once its inputs are read.
  useEffect(() => {
    if (inputs === null) return;
    if (document.script === undefined) {
      draw(document.ui);
      return;
    }
    const rt = new ViewRuntime(identity.id ?? identity.ref, (message: RuntimeMessage) => {
      if (message.kind === 'error') {
        setProblem(message.message);
        setPhase('stopped');
        rt.stop();
        return;
      }
      const contributed = scriptValues(message.out.values);
      if (contributed.problem) note(contributed.problem);
      setFromScript(contributed.values);
      draw(message.out.ui);
      serveLoads(message.loads);
    });
    runtime.current = rt;
    rt.start(document.script, {
      mode,
      inputs,
      values: valuesRef.current,
      verdicts: reviewVerdicts,
      identity: context ?? {},
    });
    return () => {
      rt.stop();
      runtime.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inputs, document.script, document.ui]);

  const emit = useCallback((name: string, payload: unknown) => {
    runtime.current?.send({ name, payload, values: valuesRef.current });
  }, []);

  const host: HostApi = {
    mode,
    inputs: inputs ?? {},
    scope: scopeMap,
    scopeFiles: scope.files,
    previous: scope.previous ?? [],
    edited: scope.edited ?? [],
    values,
    setValue: (name, value, on) => {
      const next = { ...valuesRef.current, [name]: value };
      valuesRef.current = next;
      setValues(next);
      if (on) emit(on, { field: name });
    },
    edits,
    setEdit: (ref, text) => setEdits(prev => ({ ...prev, [ref]: text })),
    emit,
    submit: (verdict: string, event: MouseEvent) => {
      // Only a click a person made, in a review, records anything: a script can't click, and an object view decides nothing.
      if (!event.nativeEvent.isTrusted) {
        note(`a click on ${verdict} that no person made was ignored`);
        return;
      }
      if (mode !== 'review' || !onSubmit || submitHeld) {
        note(`${verdict} records nothing here`);
        return;
      }
      onSubmit(composeDecision(verdict, valuesRef.current, fromScript, edits));
    },
    open: (ref: string, event: MouseEvent) => {
      if (!event.nativeEvent.isTrusted) {
        note(`an open of ${ref} that no person made was ignored`);
        return;
      }
      setOpened(ref);
    },
    submitHeld:
      mode !== 'review' ? 'Only a review records a decision' : onSubmit ? submitHeld : 'Nothing records a decision here',
  };

  const draft = composeDecision('', values, fromScript, edits);
  const choices = mode === 'review' ? submitVerdicts(tree) : [];
  const summary = choices.length ? <DecisionSummary draft={draft} verdicts={choices} /> : null;
  const openedFile = opened ? scopeMap.get(opened) : undefined;

  const view = (
    <div
      className="flex flex-col gap-3 min-w-0"
      data-view-host=""
      data-view-state={phase}
      data-view-draws={draws}
    >
      {!compact && <h3 className="text-sm font-medium">{document.title}</h3>}
      <span className="sr-only" data-view-identity="">
        {identity.id ?? identity.ref}{identity.version != null ? ` v${identity.version}` : ''} · {SOURCE_LABEL[identity.source]}
      </span>

      {phase === 'loading' && <p className="text-sm text-[var(--muted-foreground)]">Drawing the view…</p>}
      {phase === 'refused' && (
        <div role="alert" className="rounded border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
          This view drew something the explorer does not allow, so nothing of it is shown: {problem}
        </div>
      )}
      {phase === 'stopped' && (
        <div role="alert" className="rounded border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
          This view stopped: {problem}
        </div>
      )}
      {phase === 'drawn' && tree && (
        <div data-view-root="" className="min-w-0">
          <ViewNode node={tree} host={host} />
        </div>
      )}

      {openedFile && (
        <div className="rounded-lg border border-[var(--border)] p-3 flex flex-col gap-2" data-view-opened={openedFile.path}>
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">Opened</span>
            <button type="button" onClick={() => setOpened(null)} title="Close" className="text-[var(--muted-foreground)] hover:text-[var(--foreground)]">
              <X size={14} />
            </button>
          </div>
          <FilePreviewPane key={openedFile.path} file={openedFile} files={scope.files} />
        </div>
      )}

      {!renderReview && summary}

      {notes.length > 0 && (
        <details className="text-xs text-[var(--muted-foreground)]" data-view-notes="">
          <summary>Notes from the view host ({notes.length})</summary>
          <ul className="list-disc pl-5 mt-1">
            {notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
  return renderReview ? renderReview(view, summary, phase === 'drawn') : view;
}

export function DecisionSummary({ draft, verdicts, showVerdicts = false }: {
  draft: Omit<DecisionDraft, 'verdict'>;
  verdicts: string[];
  showVerdicts?: boolean;
}) {
  const fields = Object.keys(draft.values).length;
  const edits = Object.keys(draft.edits).length;
  return (
    <details data-decision-summary="" className="group min-w-0 text-xs text-[var(--muted-foreground)]">
      <summary className="cursor-pointer flex items-center gap-1 hover:text-[var(--foreground)]">
        <ChevronRight size={13} className="shrink-0 group-open:rotate-90" />
        <span className="truncate">Recording: {showVerdicts && `${verdicts.join(' / ')} · `}{fields} field{fields === 1 ? '' : 's'}
        {edits > 0 && ` · ${edits} edit${edits === 1 ? '' : 's'}`}</span>
      </summary>
      <dl className="mt-2 max-h-[28vh] overflow-auto grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-x-3 gap-y-1 break-words font-mono">
        {decisionSummary(draft, verdicts).map(line => (
          <div key={line.label} className="contents" data-summary-line={line.label}>
            <dt>{line.label}</dt>
            <dd className="whitespace-pre-wrap text-[var(--foreground)]">{line.value}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

function own(o: object, k: string): boolean {
  return Object.prototype.hasOwnProperty.call(o, k);
}
