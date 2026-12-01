import * as esbuild from 'esbuild';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {fileURLToPath} from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const publicDir = path.join(rootDir, 'public');
const distDir = path.join(rootDir, 'dist');

const watch = process.argv.includes('--watch');

async function copyStaticAssets() {
  await fs.mkdir(distDir, {recursive: true});
  const entries = await fs.readdir(publicDir, {withFileTypes: true});
  for (const entry of entries) {
    if (!entry.isFile()) {
      continue;
    }
    const src = path.join(publicDir, entry.name);
    const dst = path.join(distDir, entry.name);
    await fs.copyFile(src, dst);
  }
}

const buildOptions = {
  entryPoints: [path.join(rootDir, 'src', 'main.ts')],
  bundle: true,
  format: 'esm',
  target: ['chrome120', 'safari18'],
  outfile: path.join(distDir, 'main.js'),
  sourcemap: true,
  minify: !watch,
  loader: {
    '.wgsl': 'text',
  },
  logLevel: 'info',
};

await copyStaticAssets();

if (watch) {
  const ctx = await esbuild.context(buildOptions);
  await ctx.watch();
  console.log('Watching for changes...');
} else {
  await esbuild.build(buildOptions);
}
