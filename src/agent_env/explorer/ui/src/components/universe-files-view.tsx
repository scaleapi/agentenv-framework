import { useMemo, useState } from 'react';
import { ScrollArea } from '@radix-ui/themes';
import {
  ChevronRight,
  File,
  FileJson,
  FileText,
  Film,
  Folder,
  FolderOpen,
  Image as ImageIcon,
  Music,
  Table,
} from 'lucide-react';
import { previewKindFor, type PreviewKind } from '../lib/file-kinds';
import { initialSelection } from '../lib/recording';
import {
  buildFileTree,
  type FileTreeNode,
  type UniverseFile,
} from '../lib/universe-files';
import { FileComparison } from './file-comparison';
import { FilePreviewPane } from './file-preview-pane';

const ICONS: Partial<Record<PreviewKind, typeof File>> = {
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
}: {
  files: UniverseFile[];
  previous?: UniverseFile[];
  edited?: UniverseFile[];
  title?: string;
}) {
  const tree = useMemo(() => buildFileTree(files), [files]);
  const [selected, setSelected] = useState<string | null>(() =>
    initialSelection(tree),
  );
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [comparing, setComparing] = useState<string | null>(null);
  const file = files.find(f => f.path === selected) ?? null;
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
              className="w-full flex items-center gap-1.5 pr-2 py-1 text-left text-sm rounded hover:bg-[var(--accent)] transition-colors"
            >
              <ChevronRight
                size={12}
                className={`flex-shrink-0 text-[var(--muted-foreground)] transition-transform ${open ? 'rotate-90' : ''}`}
              />
              <Icon
                size={14}
                className="flex-shrink-0 text-[var(--muted-foreground)]"
              />
              <span className="font-mono truncate">{node.name}</span>
            </button>
            {open && renderNodes(node.children, depth + 1)}
          </div>
        );
      }
      const Icon =
        ICONS[previewKindFor(node.name, node.file.contentType)] ?? File;
      const active = node.path === selected;
      const missing = node.file.objectUrl === null;
      return (
        <button
          key={`f:${node.path}`}
          type="button"
          onClick={() => setSelected(node.path)}
          style={{ paddingLeft: 8 + depth * 14 + 18 }}
          title={missing ? `${node.path} is not stored` : node.path}
          className={`w-full flex items-center gap-1.5 pr-2 py-1 text-left text-sm rounded transition-colors ${
            active
              ? 'bg-[var(--secondary)] text-[var(--foreground)] font-medium'
              : 'text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]'
          }`}
        >
          <Icon size={14} className="flex-shrink-0" />
          <span
            className={`font-mono truncate ${missing ? 'line-through opacity-60' : ''}`}
          >
            {node.name}
          </span>
          {missing && (
            <span className="ml-auto shrink-0 text-[10px] uppercase tracking-wider text-amber-700">
              missing
            </span>
          )}
          {!missing && (changeOf(node.file) || edits.has(node.path)) && (
            <span className="ml-auto shrink-0 flex gap-1.5">
              {changeOf(node.file) && (
                <span data-change={changeOf(node.file)!} className="text-[10px] uppercase tracking-wider text-sky-700">
                  {changeOf(node.file)}
                </span>
              )}
              {edits.has(node.path) && (
                <span data-edited="" title="The previous round's reviewer edited this file" className="text-[10px] uppercase tracking-wider text-violet-700">
                  edited
                </span>
              )}
            </span>
          )}
        </button>
      );
    });

  return (
    <div className="mb-6">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)] mb-2">
        {title} ({files.length})
      </h3>
      <div className="flex gap-4 items-start">
        <div className="w-72 flex-shrink-0 rounded-lg border border-[var(--border)]">
          <ScrollArea scrollbars="vertical" style={{ maxHeight: '70vh' }}>
            <div className="p-1.5">{renderNodes(tree, 0)}</div>
          </ScrollArea>
        </div>
        <div className="flex-1 min-w-0">
          {file && comparisons.length > 0 ? (
            <div className="flex flex-col gap-2">
              <div className="flex gap-1" role="tablist">
                {[{ key: null, label: 'This round' }, ...comparisons].map(({ key, label }) => (
                  <button
                    key={String(key)}
                    type="button"
                    role="tab"
                    aria-selected={(compared?.key ?? null) === key}
                    data-compare={key ?? 'none'}
                    onClick={() => setComparing(key)}
                    className={`px-2.5 py-1 rounded text-xs transition-colors ${
                      (compared?.key ?? null) === key
                        ? 'bg-[var(--secondary)] text-[var(--foreground)] font-medium'
                        : 'text-[var(--muted-foreground)] hover:bg-[var(--accent)]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {compared ? (
                <FileComparison
                  key={`cmp:${compared.key}:${file.path}`}
                  file={file}
                  previous={compared.before}
                  files={files}
                  against={compared.against}
                  beforeTitle={compared.beforeTitle}
                />
              ) : (
                <FilePreviewPane key={file.path} file={file} files={files} />
              )}
            </div>
          ) : file ? (
            <FilePreviewPane key={file.path} file={file} files={files} />
          ) : (
            <p className="text-sm text-[var(--muted-foreground)]">
              Select a file to preview it.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
