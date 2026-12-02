import * as esbuild from 'esbuild';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {fileURLToPath} from 'node:url';
import {gzipSync} from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const publicDir = path.join(rootDir, 'public');
const distDir = path.join(rootDir, 'dist');

const watch = process.argv.includes('--watch');

async function copyStaticAssets() {
  await fs.mkdir(distDir, {recursive: true});
  const entries = await fs.readdir(publicDir, {withFileTypes: true});
  const copied = [];
  for (const entry of entries) {
    if (!entry.isFile()) {
      continue;
    }
    const src = path.join(publicDir, entry.name);
    const dst = path.join(distDir, entry.name);
    await fs.copyFile(src, dst);
    copied.push(dst);
  }
  return copied;
}

function formatKiB(bytes) {
  return `${(bytes / 1024).toFixed(2)} KiB`;
}

async function reportRuntimeGzipSizes(staticFiles, metafile) {
  const fileSet = new Set(staticFiles.map(f => path.resolve(f)));
  if (metafile?.outputs) {
    for (const outPath of Object.keys(metafile.outputs)) {
      if (outPath.endsWith('.map')) {
        continue;
      }
      fileSet.add(path.resolve(rootDir, outPath));
    }
  }

  const files = [...fileSet].sort((a, b) => a.localeCompare(b));
  const rows = [];
  let totalRaw = 0;
  let totalGzip = 0;

  for (const absPath of files) {
    const data = await fs.readFile(absPath);
    const rawBytes = data.byteLength;
    const gzipBytes = gzipSync(data, {level: 9}).byteLength;
    totalRaw += rawBytes;
    totalGzip += gzipBytes;
    rows.push({
      label: path.relative(rootDir, absPath),
      raw: formatKiB(rawBytes),
      gzip: formatKiB(gzipBytes),
      gzipExact: `${gzipBytes.toLocaleString('en-US')} B`,
    });
  }

  const nameW = Math.max(
    'Runtime file'.length,
    ...rows.map(r => r.label.length),
  );
  const rawW = Math.max(
    'Raw'.length,
    formatKiB(totalRaw).length,
    ...rows.map(r => r.raw.length),
  );
  const gzW = Math.max(
    'Gzip'.length,
    formatKiB(totalGzip).length,
    ...rows.map(r => r.gzip.length),
  );
  const totalExact = `${totalGzip.toLocaleString('en-US')} B`;
  const exactW = Math.max(
    'Gzip bytes'.length,
    totalExact.length,
    ...rows.map(r => r.gzipExact.length),
  );

  const header = `  ${'Runtime file'.padEnd(nameW)}  ${'Raw'.padStart(rawW)}  ${'Gzip'.padStart(gzW)}  ${'Gzip bytes'.padStart(exactW)}`;
  const sep = `  ${'-'.repeat(header.length - 2)}`;

  console.log('\nRuntime download sizes (excluding source maps):');
  console.log(header);
  console.log(sep);
  for (const r of rows) {
    console.log(
      `  ${r.label.padEnd(nameW)}  ${r.raw.padStart(rawW)}  ${r.gzip.padStart(gzW)}  ${r.gzipExact.padStart(exactW)}`,
    );
  }
  console.log(sep);
  console.log(
    `  ${'Total'.padEnd(nameW)}  ${formatKiB(totalRaw).padStart(rawW)}  ${formatKiB(totalGzip).padStart(gzW)}  ${totalExact.padStart(exactW)}\n`,
  );
}

const staticFiles = await copyStaticAssets();

const runtimeSizeReportPlugin = {
  name: 'runtime-gzip-size-report',
  setup(build) {
    build.onEnd(async result => {
      if (result.errors.length === 0) {
        await reportRuntimeGzipSizes(staticFiles, result.metafile);
      }
    });
  },
};

const buildOptions = {
  entryPoints: [path.join(rootDir, 'src', 'main.ts')],
  bundle: true,
  format: 'esm',
  target: ['chrome120', 'safari18'],
  outfile: path.join(distDir, 'main.js'),
  sourcemap: true,
  metafile: true,
  minify: !watch,
  loader: {
    '.wgsl': 'text',
  },
  plugins: [runtimeSizeReportPlugin],
  logLevel: 'info',
};

if (watch) {
  const ctx = await esbuild.context(buildOptions);
  await ctx.watch();
  console.log('Watching for changes...');
} else {
  await esbuild.build(buildOptions);
}
