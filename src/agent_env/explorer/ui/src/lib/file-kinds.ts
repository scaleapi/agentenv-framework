/** Which previewer a file gets, from its name and, failing that, its stored content type. `classifyArtifact` is the
 *  run viewer's choice; `previewKindFor` is the Files view's, which also renders rich files. */

export type ArtifactKind =
  'image' | 'text' | 'pdf' | 'docx' | 'xlsx' | 'pptx' | 'other';

const _IMAGE_EXTS = new Set([
  'png',
  'jpg',
  'jpeg',
  'gif',
  'webp',
  'svg',
  'bmp',
  'ico',
  'avif',
]);

const _TEXT_EXTS = new Set([
  'txt',
  'log',
  'md',
  'markdown',
  'json',
  'jsonl',
  'yaml',
  'yml',
  'py',
  'js',
  'jsx',
  'ts',
  'tsx',
  'sh',
  'bash',
  'zsh',
  'sql',
  'html',
  'css',
  'scss',
  'xml',
  'csv',
  'patch',
  'diff',
  'c',
  'cpp',
  'h',
  'hpp',
  'java',
  'rb',
  'go',
  'rs',
  'conf',
  'ini',
  'toml',
  'env',
  'gitignore',
]);

// Filenames with no extension that we still treat as text. Compared case-
// insensitively against the basename.
const _TEXT_NAMES = new Set([
  'dockerfile',
  'makefile',
  'readme',
  'license',
  'changelog',
]);

export function classifyArtifact(filename: string): ArtifactKind {
  const base = (filename.split('/').pop() ?? filename).toLowerCase();
  const dot = base.lastIndexOf('.');
  if (dot < 0) {
    return _TEXT_NAMES.has(base) ? 'text' : 'other';
  }
  const ext = base.slice(dot + 1);
  if (_IMAGE_EXTS.has(ext)) return 'image';
  if (ext === 'pdf') return 'pdf';
  if (ext === 'docx') return 'docx';
  if (ext === 'xlsx') return 'xlsx';
  if (ext === 'pptx') return 'pptx';
  if (_TEXT_EXTS.has(ext)) return 'text';
  return 'other';
}

export type PreviewKind = ArtifactKind | 'json' | 'table' | 'audio' | 'video' | 'html' | 'markdown' | 'diff';

export type TableFormat = 'csv' | 'tsv' | 'jsonl';

const _TABLE_EXTS = new Map<string, TableFormat>([
  ['csv', 'csv'],
  ['tsv', 'tsv'],
  ['jsonl', 'jsonl'],
  ['ndjson', 'jsonl'],
]);
const _TABLE_TYPES = new Map<string, TableFormat>([
  ['text/csv', 'csv'],
  ['text/tab-separated-values', 'tsv'],
  ['application/x-ndjson', 'jsonl'],
  ['application/jsonl', 'jsonl'],
]);
const _AUDIO_EXTS = new Set([
  'mp3',
  'wav',
  'ogg',
  'oga',
  'm4a',
  'aac',
  'flac',
  'opus',
]);
const _VIDEO_EXTS = new Set(['mp4', 'm4v', 'webm', 'mov', 'ogv']);

export function extensionOf(filename: string): string {
  const base = (filename.split('/').pop() ?? filename).toLowerCase();
  const dot = base.lastIndexOf('.');
  return dot < 0 ? '' : base.slice(dot + 1);
}

const mediaType = (contentType: string | null | undefined): string =>
  (contentType ?? '').split(';')[0]!.trim().toLowerCase();

export function tableFormat(
  filename: string,
  contentType: string | null | undefined,
): TableFormat | null {
  return (
    _TABLE_EXTS.get(extensionOf(filename)) ??
    _TABLE_TYPES.get(mediaType(contentType)) ??
    null
  );
}

export function previewKindFor(
  filename: string,
  contentType: string | null | undefined,
): PreviewKind {
  const ext = extensionOf(filename);
  if (ext === 'html' || ext === 'htm') return 'html';
  if (ext === 'md' || ext === 'markdown') return 'markdown';
  if (ext === 'diff' || ext === 'patch') return 'diff';
  if (_TABLE_EXTS.has(ext)) return 'table';
  if (_AUDIO_EXTS.has(ext)) return 'audio';
  if (_VIDEO_EXTS.has(ext)) return 'video';
  if (ext === 'json') return 'json';
  const kind = classifyArtifact(filename);
  const type = mediaType(contentType);
  if (type === 'text/html') return 'html';
  if (type === 'text/markdown') return 'markdown';
  if (type === 'text/x-diff') return 'diff';
  if (kind !== 'other') return kind;
  if (_TABLE_TYPES.has(type)) return 'table';
  if (type.startsWith('video/')) return 'video';
  if (type.startsWith('audio/')) return 'audio';
  if (type.startsWith('image/')) return 'image';
  if (type === 'application/json') return 'json';
  if (type === 'application/pdf') return 'pdf';
  if (type.startsWith('text/')) return 'text';
  return 'other';
}

export function preferredFile(paths: string[]): string | null {
  for (const pattern of [/^index\.html$/i, /^overview\.html$/i, /^reviewer_overview\.html$/i,
    /^[^/]+\.html?$/i, /^prompt\.md$/i, /^readme\.md$/i]) {
    const match = paths.find(path => pattern.test(path));
    if (match) return match;
  }
  return null;
}
