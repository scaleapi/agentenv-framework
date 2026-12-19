/**
 * Bundle the view runtime (`src/view-runtime/worker.ts`, QuickJS with its WebAssembly inlined) into
 * `public/view-runtime.js`, one file the explorer serves at `/view-runtime.js` under the runtime's own policy.
 * The build runs before `next build`, so the file lands in the static export beside the pages.
 *
 * `--print-size` prints the bundle's raw and gzipped size.
 */
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const outfile = path.join(root, 'public', 'view-runtime.js');

await build({
  entryPoints: [path.join(root, 'src', 'view-runtime', 'worker.ts')],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: 'es2022',
  outfile,
  minify: true,
  legalComments: 'none',
  logLevel: 'warning',
});

if (process.argv.includes('--print-size')) {
  const bytes = readFileSync(outfile);
  console.log(
    `view-runtime.js: ${bytes.length} bytes, ${gzipSync(bytes).length} gzipped`,
  );
}
