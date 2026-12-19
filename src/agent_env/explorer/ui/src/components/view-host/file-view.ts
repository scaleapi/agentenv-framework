/** A view document a run wrote among the files a review shows, named by its path: read from the object route, its
 *  script read from the same folder among those files and inlined, as the views route does for a stored view. */
import { objectContentUrl } from '../shared';
import type { UniverseFile } from '../../lib/universe-files';
import { parseViewDocument, refProblem } from '../../lib/view-schema';
import type { StoredView } from './stored-view';

const MAX_VIEW_FILE_CHARS = 1024 * 1024;

async function read(file: UniverseFile): Promise<string> {
  const res = await fetch(objectContentUrl(file.objectUrl!));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const text = await res.text();
  if (text.length > MAX_VIEW_FILE_CHARS) throw new Error(`${file.path} is too large for a view`);
  return text;
}

export async function fetchFileView(path: string, files: UniverseFile[]): Promise<StoredView> {
  const byPath = new Map(files.filter(f => f.objectUrl).map(f => [f.path, f]));
  const entry = byPath.get(path);
  if (!entry) return { state: 'error', error: `the view ${path} is not among the reviewed files` };
  try {
    const raw = JSON.parse(await read(entry)) as Record<string, unknown>;
    if (typeof raw.script === 'string') {
      const folder = path.includes('/') ? path.slice(0, path.lastIndexOf('/') + 1) : '';
      const scriptPath = `${folder}${raw.script}`;
      const script = refProblem(raw.script) === null ? byPath.get(scriptPath) : undefined;
      if (!script) return { state: 'error', error: `the view's script ${scriptPath} is not among the reviewed files` };
      raw.script = await read(script);
    }
    const parsed = parseViewDocument(raw);
    if (!parsed.ok) return { state: 'error', error: `${path} is not a valid view document: ${parsed.error}` };
    return { state: 'ready', document: parsed.document, identity: { ref: path, source: 'file' } };
  } catch (e) {
    return { state: 'error', error: `the view ${path} could not be read: ${e instanceof Error ? e.message : String(e)}` };
  }
}
