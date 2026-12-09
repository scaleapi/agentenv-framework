/** A recording manifest (the framework's computer-recording format) and the order its segments play in. A recording
 *  step stores each uploaded segment beside the manifest with its `/` turned into `-`, so either name is looked for. */
import { splitPath, type UniverseFile } from './universe-files';

export type ManifestSegment = { index: number; path: string; uploaded: boolean };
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

export function parseRecordingManifest(text: string): RecordingManifest | null {
  let doc: unknown;
  try {
    doc = JSON.parse(text);
  } catch {
    return null;
  }
  const segments = (doc as Record<string, unknown> | null)?.segments;
  if (!Array.isArray(segments) || !segments.every(isSegment)) return null;
  return {
    segments: segments.map(s => ({ index: s.index, path: s.path, uploaded: s.uploaded })),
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
