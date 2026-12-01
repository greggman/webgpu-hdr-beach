import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {fileURLToPath} from 'node:url';
import puppeteer from 'puppeteer';
import {startServer} from '../scripts/serve.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const outDir = path.join(rootDir, 'test-output', 'judge');

const SHOTS = [
  {name: '01-sunrise', cam: 'sunrise', hours: 6.32, heatmap: false},
  {name: '02-morning', cam: 'hero', hours: 9.5, heatmap: false},
  {name: '03-noon', cam: 'noon', hours: 12.4, heatmap: true},
  {name: '04-golden-hour', cam: 'hero', hours: 16.9, heatmap: false},
  {name: '05-sunset', cam: 'sunset', hours: 17.65, heatmap: true},
  {name: '06-night', cam: 'night', hours: 23.2, heatmap: false},
  {name: '07-flowers-closeup', cam: 'flowers', hours: 10.6, heatmap: false},
  {name: '08-overview', cam: 'overview', hours: 11.2, heatmap: false},
];

async function captureJudgeSuite() {
  await fs.mkdir(outDir, {recursive: true});
  const server = await startServer({port: 0});
  let browser;

  try {
    browser = await puppeteer.launch();
    const page = await browser.newPage();
    await page.setViewport({width: 1440, height: 810, deviceScaleFactor: 1});

    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {
      if (m.type() === 'error') errors.push(m.text());
    });

    await page.goto(`${server.url}/?paused=1&time=12.4&cam=noon&hud=0`, {
      waitUntil: 'networkidle0',
    });
    await page.waitForFunction(() => Boolean(window.__beachApp?.ready), {
      timeout: 30000,
    });

    const report = {
      capturedAt: new Date().toISOString(),
      errors: [],
      shots: {},
    };

    for (const shot of SHOTS) {
      const hdr = await page.evaluate(
        async ({cam, hours, heatmap}) => {
          window.__beachApp.setCameraPreset(cam);
          window.__beachApp.setTimeOfDay(hours);
          await window.__beachApp.renderFrames(4);
          return window.__beachApp.captureHdrFrame(heatmap);
        },
        {cam: shot.cam, hours: shot.hours, heatmap: shot.heatmap}
      );

      await page.screenshot({
        path: path.join(outDir, `${shot.name}.png`),
      });

      if (hdr.heatmapDataUrl) {
        const b64 = hdr.heatmapDataUrl.replace(/^data:image\/png;base64,/, '');
        await fs.writeFile(
          path.join(outDir, `${shot.name}-hdr-heatmap.png`),
          Buffer.from(b64, 'base64')
        );
      }

      report.shots[shot.name] = {
        cam: shot.cam,
        hours: shot.hours,
        minLum: Number(hdr.stats.minLuminance.toFixed(4)),
        p50Lum: Number(hdr.stats.p50Luminance.toFixed(4)),
        p95Lum: Number(hdr.stats.p95Luminance.toFixed(3)),
        p99Lum: Number(hdr.stats.p99Luminance.toFixed(3)),
        maxLum: Number(hdr.stats.maxLuminance.toFixed(2)),
        pctAbove1: Number(hdr.stats.pctAbove1.toFixed(2)),
        pctAbove2: Number(hdr.stats.pctAbove2.toFixed(2)),
        pctAbove5: Number(hdr.stats.pctAbove5.toFixed(2)),
      };
    }

    const gpuErrors = await page.evaluate(() =>
      window.__beachApp.getUncapturedErrors()
    );
    report.errors = [...errors, ...gpuErrors];

    await fs.writeFile(
      path.join(outDir, 'telemetry.json'),
      JSON.stringify(report, null, 2)
    );
    console.log('JUDGE CAPTURE COMPLETE:', JSON.stringify(report, null, 2));
    if (report.errors.length > 0) {
      process.exitCode = 1;
    }
  } finally {
    if (browser) {
      await browser.close();
    }
    await server.close();
  }
}

captureJudgeSuite().catch(err => {
  console.error('JUDGE CAPTURE FAILED:', err);
  process.exit(1);
});
