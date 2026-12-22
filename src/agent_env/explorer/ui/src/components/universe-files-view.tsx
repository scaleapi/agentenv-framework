import { useEffect, useMemo, useState } from 'react';
import { diffLines } from '../lib/text-diff';
import { readObjectText } from '../lib/text-preview';
import { objectContentUrl } from './shared';
import {
  ChevronRight,
  File,
  FileJson,
  FileCode,
  FileDiff,
  PanelLeft,
  FileText,
  Film,
  Folder,
  FolderOpen,
  Image as ImageIcon,
  Music,
  Table,
} from 'lucide-react';
import { preferredFile, previewKindFor, type PreviewKind } from '../lib/file-kinds';
import { initialSelection } from '../lib/recording';
import type { PreviewDraft } from '../lib/preview-bridge';
import {
  buildFileTree,
  type FileTreeNode,
  type UniverseFile,
} from '../lib/universe-files';
import { DiffView, FileComparison } from './file-comparison';
import { FilePreviewPane } from './file-preview-pane';

const ICONS: Partial<Record<PreviewKind, typeof File>> = {
  html: FileCode,
  markdown: FileText,
  diff: FileDiff,
  text: FileText,
  json: FileJson,
  table: Table,
  image: ImageIcon,
  video: Film,
  audio: Music,
  pdf: FileText,
  docx: FileText,
  xlsx: Table,
  pptx: FileText,
};

type Comparison = { key: string; label: string; against: string; beforeTitle: string; before: UniverseFile };

/** With ``previous``, an earlier round's versions of the files: each file that changed or is new is marked, and a
 *  changed one can be compared with its earlier version. With ``edited``, that round's reviewer's edits of them: each
 *  file the reviewer edited is marked, and can be compared with the edit, to see what the run kept of it. */
export function UniverseFilesView({
  files,
  previous,
  edited,
  title = 'Files',
  defaultFile,
  hideInternalViewFiles = true,
  initialTreeOpen = true,
  reviewDraft,
}: {
  files: UniverseFile[];
  previous?: UniverseFile[];
  edited?: UniverseFile[];
  title?: string;
  defaultFile?: string;
  hideInternalViewFiles?: boolean;
  initialTreeOpen?: boolean;
  reviewDraft?: PreviewDraft;
}) {
  const [treeOpen, setTreeOpen] = useState(initialTreeOpen);
  const [showInternal, setShowInternal] = useState(!hideInternalViewFiles);
  const publicFiles = useMemo(() => files.filter(f => !f.path.startsWith('view/')), [files]);
  const hidden = files.length - publicFiles.length;
  const visible = showInternal ? files : publicFiles;
  const tree = useMemo(() => buildFileTree(visible), [visible]);
  const [selected, setSelected] = useState<string | null>(defaultFile ?? null);
  const preferred = preferredFile(visible.filter(f => f.objectUrl).map(f => f.path)) ?? initialSelection(tree);
  const file = visible.find(f => f.path === selected) ?? visible.find(f => f.path === preferred);
  const toggleTree = () => setTreeOpen(open => !open);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [comparing, setComparing] = useState<string | null>(null);
  const before = new Map((previous ?? []).map(f => [f.path, f]));
  const changeOf = (f: UniverseFile): 'new' | 'changed' | null =>
    !previous
      ? null
      : !before.has(f.path)
        ? 'new'
        : before.get(f.path)!.objectUrl !== f.objectUrl
          ? 'changed'
          : null;
  const edits = new Map((edited ?? []).filter(f => f.objectUrl).map(f => [f.path, f]));
  const comparisons: Comparison[] = [];
  if (file && changeOf(file) === 'changed')
    comparisons.push({
      key: 'previous',
      label: 'Changes since the previous round',
      against: 'the previous round',
      beforeTitle: 'Previous round',
      before: before.get(file.path)!,
    });
  if (file && edits.has(file.path) && edits.get(file.path)!.objectUrl !== file.objectUrl)
    comparisons.push({
      key: 'edit',
      label: "Against the reviewer's edit",
      against: "the previous round's reviewer's edit",
      beforeTitle: "The previous round's reviewer's edit",
      before: edits.get(file.path)!,
    });
  const compared = comparisons.find(c => c.key === comparing) ?? null;

  const toggle = (path: string) =>
    setCollapsed(prev => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });

  const renderNodes = (nodes: FileTreeNode[], depth: number) =>
    nodes.map(node => {
      const pad = { paddingLeft: 8 + depth * 14 };
      if (node.kind === 'folder') {
        const open = !collapsed.has(node.path);
        const Icon = open ? FolderOpen : Folder;
        return (
          <div key={`d:${node.path}`}>
            <button
              type="button"
              onClick={() => toggle(node.path)}
              style={pad}
              className="w-full flex items-center gap-1.5 pr-2 py-1.5 text-left text-xs rounded hover:bg-[var(--accent)] transition-colors"
            >
              <ChevronRight
                size={12}
                className={`flex-shrink-0 text-[var(--muted-foreground)] transition-transform ${open ? 'rotate-90' : ''}`}
              />
              <Icon
                size={14}
                className="flex-shrink-0 text-[var(--muted-foreground)]"
              />
              <span className="truncate">{node.name}</span>
            </button>
            {open && renderNodes(node.children, depth + 1)}
          </div>
        );
      }
      const Icon =
        ICONS[previewKindFor(node.name, node.file.contentType)] ?? File;
      const active = node.path === file?.path;
      const missing = node.file.objectUrl === null;
      return (
        <button
          key={`f:${node.path}`}
          type="button"
          aria-current={active ? 'true' : undefined}
          onClick={() => {
            setSelected(node.path);
            setComparing(null);
          }}
          style={{ paddingLeft: 8 + depth * 14 + 18 }}
          title={missing ? `${node.path} is not stored` : node.path}
          className={`w-full flex items-center gap-1.5 pr-2 py-1.5 text-left text-xs rounded transition-colors ${
            active
              ? 'bg-[var(--secondary)] text-[var(--foreground)] font-medium'
              : 'text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]'
          }`}
        >
          <Icon size={14} className="flex-shrink-0" />
          <span
            className={`truncate ${missing ? 'line-through opacity-60' : ''}`}
          >
            {node.name}
          </span>
          {missing && (
            <span className="ml-auto shrink-0 text-[10px] text-amber-700">
              missing
            </span>
          )}
          {!missing && (changeOf(node.file) || edits.has(node.path)) && (
            <span className="ml-auto shrink-0 flex gap-1.5">
              {changeOf(node.file) && (
                <span data-change={changeOf(node.file)!} className="text-[10px] text-sky-700">
                  {changeOf(node.file)}
                </span>
              )}
              {edits.has(node.path) && (
                <span data-edited="" title="The previous round's reviewer edited this file" className="text-[10px] text-violet-700">
                  edited
                </span>
              )}
            </span>
          )}
        </button>
      );
    });

  return (
    <div className="flex flex-1 min-h-0 h-full border-t border-[var(--border-subtle)]">
      {treeOpen && (
        <aside aria-label={title} className="w-60 min-w-[240px] shrink-0 flex flex-col border-r border-[var(--border-subtle)] bg-[var(--background-tertiary)]">
          <div className="flex-1 min-h-0 overflow-auto p-1.5">{renderNodes(tree, 0)}</div>
          {hidden > 0 && (
            <button type="button" onClick={() => setShowInternal(show => !show)}
              className="border-t border-[var(--border-subtle)] px-3 py-2 text-left text-xs text-[var(--muted-foreground)] hover:text-[var(--foreground)]">
              {showInternal ? 'Hide' : 'Show'} view files ({hidden})
            </button>
          )}
        </aside>
      )}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col">
        {comparisons.length > 0 && (
          <div className="flex shrink-0 items-center gap-1 border-b border-[var(--border-subtle)] p-1 text-xs">
            {compared && <button type="button" title="Toggle file tree" className="p-1" onClick={toggleTree}><PanelLeft size={15} /></button>}
            {[{ key: null, label: 'This round' }, ...comparisons].map(({ key, label }) => (
              <button key={String(key)} type="button" aria-pressed={(compared?.key ?? null) === key}
                data-compare={key ?? 'none'} onClick={() => setComparing(key)}
                className="px-2 py-1 rounded text-[var(--muted-foreground)] hover:bg-[var(--accent)] aria-pressed:bg-[var(--secondary)] aria-pressed:text-[var(--foreground)]">
                {label}
              </button>
            ))}
          </div>
        )}
        {file && compared ? (
          <div className="flex-1 min-h-0 overflow-auto p-3">
            <ComparisonPane key={`${compared.key}:${file.path}`} file={file} files={files} comparison={compared} />
          </div>
        ) : file ? (
          <FilePreviewPane key={`${file.path}:${file.objectUrl}`} file={file} files={files} onToggleTree={toggleTree} reviewDraft={reviewDraft} />
        ) : (
          <button type="button" onClick={toggleTree} className="flex gap-2 items-center p-3 text-xs text-[var(--muted-foreground)]">
            <PanelLeft size={15} /> Select a file to preview it.
          </button>
        )}
      </div>
    </div>
  );
}

function ComparisonPane({ file, files, comparison }: { file: UniverseFile; files: UniverseFile[]; comparison: Comparison }) {
  const { before, against, beforeTitle } = comparison;
  const rich = ['html', 'markdown', 'diff'].includes(previewKindFor(file.path, file.contentType));
  const [diff, setDiff] = useState<ReturnType<typeof diffLines> | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!rich || !before.objectUrl || !file.objectUrl) return;
    let cancelled = false;
    Promise.all([before.objectUrl, file.objectUrl].map(url => readObjectText(objectContentUrl(url), 1024 * 1024)))
      .then(([a, b]) => {
        if (cancelled) return;
        if (a!.cutChars || b!.cutChars) setError('These files are too large to compare here.');
        else setDiff(diffLines(a!.text, b!.text));
      })
      .catch(e => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [rich, before.objectUrl, file.objectUrl]);
  if (!rich || !before.objectUrl || !file.objectUrl)
    return <FileComparison file={file} files={files} previous={before} against={against} beforeTitle={beforeTitle} />;
  return diff ? <DiffView diff={diff} label={`${file.path} since ${against}`} /> : <p className="text-xs">{error ?? 'Comparing…'}</p>;
}
