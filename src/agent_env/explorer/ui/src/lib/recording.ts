/** A recording manifest (the framework's computer-recording format) and the order its segments play in. A recording
 *  step stores each uploaded segment beside the manifest with its `/` turned into `-`, so either name is looked for. */
import {
  splitPath,
  type FileTreeNode,
  type UniverseFile,
} from './universe-files';

export const RECORDING_MANIFEST = 'manifest.json';
export const RECORDING_MANIFEST_MAX_BYTES = 8 * 1024 * 1024;

export type ManifestSegment = {
  index: number;
  path: string;
  uploaded: boolean;
};
export type RecordingManifest = { segments: ManifestSegment[] };

export type RecordingPlan = {
  segments: { index: number; file: UniverseFile }[];
  total: number;
  missing: number;
};

const isSegment = (v: unknown): v is ManifestSegment => {
  const s = v as Record<string, unknown> | null;
  return (
    !!s &&
    typeof s === 'object' &&
    typeof s.index === 'number' &&
    typeof s.path === 'string' &&
    typeof s.uploaded === 'boolean'
  );
};

export type ManifestRead = {
  manifest: RecordingManifest | null;
  error: string | null;
};

/** A manifest read whole, apart from the text preview's cap, so a long recording still plays. `manifest` is null with
 *  no error for a `manifest.json` that is some other document. */
export async function readRecordingManifest(
  contentUrl: string,
  sizeBytes: number,
): Promise<ManifestRead> {
  if (sizeBytes > RECORDING_MANIFEST_MAX_BYTES)
    return {
      manifest: null,
      error: 'the manifest is larger than the 8 MiB a player reads',
    };
  let body: string;
  try {
    const res = await fetch(contentUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    body = await res.text();
  } catch (e) {
    const why = e instanceof Error ? e.message : String(e);
    return { manifest: null, error: `could not read the manifest (${why})` };
  }
  let doc: unknown;
  try {
    doc = JSON.parse(body);
  } catch {
    return { manifest: null, error: 'the manifest is not valid JSON' };
  }
  const segments = (doc as Record<string, unknown> | null)?.segments;
  if (!Array.isArray(segments) || !segments.every(isSegment))
    return { manifest: null, error: null };
  return {
    manifest: {
      segments: segments.map(s => ({
        index: s.index,
        path: s.path,
        uploaded: s.uploaded,
      })),
    },
    error: null,
  };
}

export function recordingPlan(
  manifest: RecordingManifest,
  manifestPath: string,
  files: UniverseFile[],
): RecordingPlan {
  const folder = splitPath(manifestPath).slice(0, -1);
  const byPath = new Map(files.map(f => [f.path, f]));
  const find = (path: string): UniverseFile | undefined => {
    const parts = splitPath(path);
    return (
      byPath.get([...folder, ...parts].join('/')) ??
      byPath.get([...folder, parts.join('-')].join('/'))
    );
  };
  const segments = [...manifest.segments]
    .sort((a, b) => a.index - b.index)
    .flatMap(s => {
      const file = s.uploaded ? find(s.path) : undefined;
      return file ? [{ index: s.index, file }] : [];
    });
  return {
    segments,
    total: manifest.segments.length,
    missing: manifest.segments.length - segments.length,
  };
}

/** The file the Files view opens on: a recording's manifest at the top of the Universe, else its first file. */
export function initialSelection(tree: FileTreeNode[]): string | null {
  const manifest = tree.find(
    n => n.kind === 'file' && n.name === RECORDING_MANIFEST,
  );
  if (manifest) return manifest.path;
  for (const n of tree) {
    if (n.kind === 'file') return n.path;
    const inner = initialSelection(n.children);
    if (inner) return inner;
  }
  return null;
}
