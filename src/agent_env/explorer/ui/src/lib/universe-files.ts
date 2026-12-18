/** A Universe's files as the Files view shows them: one list from the Artifact route's answer, and a tree of it. A
 *  file universe's files keep their names; an environment universe's sit under their service's name, and its metadata
 *  files under `metadata/<key>/`, the layout the framework uses when it writes a Universe to a folder. */

export type UniverseFile = {
  path: string;
  objectUrl: string | null;
  contentType: string | null;
  artifactId?: string;
  version?: number;
};

export type FileTreeNode =
  | { kind: 'folder'; name: string; path: string; children: FileTreeNode[] }
  | { kind: 'file'; name: string; path: string; file: UniverseFile };

type RawFile = {
  filename?: unknown;
  key?: unknown;
  object_url?: unknown;
  content_type?: unknown;
  artifact_id?: unknown;
  version?: unknown;
};

type RawService = {
  service_name?: unknown;
  artifact_id?: unknown;
  files?: unknown;
};

const list = <T extends object>(value: unknown): T[] =>
  Array.isArray(value)
    ? value.filter((v): v is T => !!v && typeof v === 'object')
    : [];

const str = (value: unknown): string | null =>
  typeof value === 'string' && value ? value : null;

function toFile(raw: RawFile, path: string): UniverseFile {
  return {
    path: splitPath(path).join('/'),
    objectUrl: str(raw.object_url),
    contentType: str(raw.content_type),
    artifactId: str(raw.artifact_id) ?? undefined,
    version: typeof raw.version === 'number' ? raw.version : undefined,
  };
}

export function universeFiles(
  artifact: Record<string, unknown>,
): UniverseFile[] {
  const out: UniverseFile[] = [];
  for (const f of list<RawFile>(artifact.files)) {
    const name = str(f.filename);
    if (name) out.push(toFile(f, name));
  }
  for (const s of list<RawService>(artifact.services)) {
    const service = str(s.service_name) ?? str(s.artifact_id) ?? 'service';
    for (const f of list<RawFile>(s.files)) {
      const name = str(f.filename);
      if (name) out.push(toFile(f, `${service}/${name}`));
    }
  }
  for (const f of list<RawFile>(artifact.metadata_files)) {
    const name = str(f.filename);
    const key = str(f.key);
    if (name && key) out.push(toFile(f, `metadata/${key}/${name}`));
  }
  return out;
}

export function splitPath(path: string): string[] {
  return path.split('/').filter(Boolean);
}

export function buildFileTree(files: UniverseFile[]): FileTreeNode[] {
  const root: FileTreeNode[] = [];
  for (const file of files) {
    const parts = splitPath(file.path);
    if (parts.length === 0) continue;
    let level = root;
    let prefix = '';
    for (const part of parts.slice(0, -1)) {
      prefix = prefix ? `${prefix}/${part}` : part;
      let folder = level.find(
        (n): n is Extract<FileTreeNode, { kind: 'folder' }> =>
          n.kind === 'folder' && n.name === part,
      );
      if (!folder) {
        folder = { kind: 'folder', name: part, path: prefix, children: [] };
        level.push(folder);
      }
      level = folder.children;
    }
    const name = parts[parts.length - 1]!;
    level.push({ kind: 'file', name, path: parts.join('/'), file });
  }
  const sort = (nodes: FileTreeNode[]): FileTreeNode[] => {
    nodes.sort((a, b) =>
      a.kind !== b.kind
        ? a.kind === 'folder'
          ? -1
          : 1
        : a.name.localeCompare(b.name),
    );
    for (const n of nodes) if (n.kind === 'folder') sort(n.children);
    return nodes;
  };
  return sort(root);
}
