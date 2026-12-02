import assert from 'node:assert/strict';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {fileURLToPath} from 'node:url';
import puppeteer from 'puppeteer';
import {startServer} from '../scripts/serve.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const outDir = path.join(rootDir, 'test-output');

async function runTests() {
  await fs.mkdir(outDir, {recursive: true});
  const server = await startServer({port: 0});
  let browser;

  try {
    // Per DESIGN.md: launch Puppeteer with no arguments on macOS
    browser = await puppeteer.launch();
    const page = await browser.newPage();
    await page.setViewport({width: 1280, height: 720, deviceScaleFactor: 1});

    const pageErrors = [];
    const consoleErrors = [];
    page.on('pageerror', err => {
      console.error('[PAGEERROR]', err.message);
      pageErrors.push(err.message);
    });
    page.on('console', msg => {
      if (msg.type() === 'error') {
        console.error('[CONSOLE ERROR]', msg.text());
        consoleErrors.push(msg.text());
      }
    });

    await page.goto(`${server.url}/?paused=1&time=17.85&cam=sunset&hud=0`, {
      waitUntil: 'networkidle0',
    });

    await page.waitForFunction(() => Boolean(window.__beachApp?.ready), {
      timeout: 30000,
    });

    // Render steady-state frames so MappedBufferRing completes full remap cycles
    await page.evaluate(() => window.__beachApp.renderFrames(12));

    // 1. Audit WebGPU best practices (labels, zero render-loop allocations, ring remap)
    const audit = await page.evaluate(() => ({
      audit: window.__beachApp.getAuditStats(),
      ring: window.__beachApp.getRingStats(),
      uncaptured: window.__beachApp.getUncapturedErrors(),
      display: window.__beachApp.getDisplayState(),
    }));

    assert.equal(
      audit.uncaptured.length,
      0,
      `Unexpected WebGPU uncaptured errors: ${audit.uncaptured.join('; ')}`
    );
    assert.equal(
      audit.audit.unlabeledCount,
      0,
      `Found unlabeled WebGPU resources: ${audit.audit.unlabeledMethods.join(', ')}`
    );
    assert.equal(
      audit.audit.renderLoopAllocations,
      0,
      `Found GPU allocations inside render loop: ${audit.audit.renderLoopMethods.join(', ')}`
    );
    assert.ok(
      audit.ring.totalCommits > 0 && audit.ring.totalRemaps > 0,
      `Expected MappedBufferRing commits & remaps, got ${JSON.stringify(audit.ring)}`
    );

    // 2. Capture & assert true pre-tonemap HDR luminance values at Sunset (sun in frame)
    const sunsetHdr = await page.evaluate(async () => {
      window.__beachApp.setCameraPreset('sunset');
      window.__beachApp.setTimeOfDay(17.62);
      await window.__beachApp.renderFrames(3);
      return window.__beachApp.captureHdrFrame(false);
    });
    await page.screenshot({path: path.join(outDir, 'test-sunset.png')});
    assert.ok(
      sunsetHdr.stats.maxLuminance > 5.0,
      `Expected HDR sunset max luminance > 5.0, got ${sunsetHdr.stats.maxLuminance}`
    );

    // 3. Verify Sunrise & Noon HDR luminance and capture screenshots
    const sunriseHdr = await page.evaluate(async () => {
      window.__beachApp.setCameraPreset('sunrise');
      window.__beachApp.setTimeOfDay(6.42);
      await window.__beachApp.renderFrames(3);
      return window.__beachApp.captureHdrFrame(false);
    });
    await page.screenshot({path: path.join(outDir, 'test-sunrise.png')});
    assert.ok(
      sunriseHdr.stats.maxLuminance > 5.0,
      `Expected HDR sunrise max luminance > 5.0, got ${sunriseHdr.stats.maxLuminance}`
    );

    await page.evaluate(async () => {
      window.__beachApp.setCameraPreset('noon');
      window.__beachApp.setTimeOfDay(12.4);
      await window.__beachApp.renderFrames(3);
    });
    await page.screenshot({path: path.join(outDir, 'test-noon.png')});

    await page.evaluate(async () => {
      window.__beachApp.setCameraPreset('flowers');
      window.__beachApp.setTimeOfDay(10.8);
      await window.__beachApp.renderFrames(3);
    });
    await page.screenshot({path: path.join(outDir, 'test-flowers.png')});

    // 4. Verify Night stays dark overall while moon/stars retain HDR peaks
    const nightHdr = await page.evaluate(async () => {
      window.__beachApp.setCameraPreset('night');
      window.__beachApp.setTimeOfDay(23.2);
      await window.__beachApp.renderFrames(3);
      return window.__beachApp.captureHdrFrame(false);
    });
    await page.screenshot({path: path.join(outDir, 'test-night.png')});
    assert.ok(
      nightHdr.stats.p50Luminance < 0.25,
      `Expected dark night median luminance < 0.25, got ${nightHdr.stats.p50Luminance}`
    );
    assert.ok(
      nightHdr.stats.maxLuminance > 1.0,
      `Expected HDR moon/star peak > 1.0 at night, got ${nightHdr.stats.maxLuminance}`
    );

    // 5. Verify live HDR <-> SDR monitor switching without render-loop resource allocations
    const switchResult = await page.evaluate(async () => {
      const beforeAllocs = window.__beachApp.getAuditStats().renderLoopAllocations;
      const sdrState = window.__beachApp.simulateDisplayHdrChange(false);
      await window.__beachApp.renderFrames(2);
      const hdrState = window.__beachApp.simulateDisplayHdrChange(true);
      await window.__beachApp.renderFrames(2);
      const backSdr = window.__beachApp.simulateDisplayHdrChange(false);
      await window.__beachApp.renderFrames(2);
      window.__beachApp.simulateDisplayHdrChange(null);
      const afterAllocs = window.__beachApp.getAuditStats().renderLoopAllocations;
      return {
        sdrState,
        hdrState,
        backSdr,
        deltaAllocs: afterAllocs - beforeAllocs,
        uncaptured: window.__beachApp.getUncapturedErrors(),
      };
    });

    assert.equal(switchResult.sdrState.canvasHdrActive, false);
    assert.equal(switchResult.backSdr.canvasHdrActive, false);
    assert.equal(switchResult.deltaAllocs, 0);
    assert.equal(switchResult.uncaptured.length, 0);

    // 6. Verify mobile single-sample WebGPU quality tier (iPhone viewport, zero MSAA/errors/allocs)
    const mobilePage = await browser.newPage();
    await mobilePage.setViewport({
      width: 393,
      height: 852,
      deviceScaleFactor: 3,
      isMobile: true,
      hasTouch: true,
    });
    mobilePage.on('pageerror', err => pageErrors.push(err.message));
    mobilePage.on('console', msg => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    await mobilePage.goto(
      `${server.url}/?paused=1&time=17.62&cam=sunset&hud=0&quality=mobile`,
      {waitUntil: 'networkidle0'}
    );
    await mobilePage.waitForFunction(() => Boolean(window.__beachApp?.ready), {
      timeout: 30000,
    });
    await mobilePage.evaluate(() => window.__beachApp.renderFrames(8));
    const mobileAudit = await mobilePage.evaluate(async () => ({
      profile: window.__beachApp.getQualityProfile(),
      audit: window.__beachApp.getAuditStats(),
      ring: window.__beachApp.getRingStats(),
      uncaptured: window.__beachApp.getUncapturedErrors(),
      hdr: await window.__beachApp.captureHdrFrame(false),
    }));
    await mobilePage.close();

    assert.equal(mobileAudit.profile.tier, 'mobile');
    assert.equal(mobileAudit.profile.sceneSampleCount, 1);
    assert.equal(
      mobileAudit.uncaptured.length,
      0,
      `Mobile WebGPU errors: ${mobileAudit.uncaptured.join('; ')}`
    );
    assert.equal(
      mobileAudit.audit.unlabeledCount,
      0,
      `Mobile unlabeled resources: ${mobileAudit.audit.unlabeledMethods.join(', ')}`
    );
    assert.equal(
      mobileAudit.audit.renderLoopAllocations,
      0,
      `Mobile render-loop allocations: ${mobileAudit.audit.renderLoopMethods.join(', ')}`
    );
    assert.ok(
      mobileAudit.hdr.stats.maxLuminance > 2.5,
      `Expected mobile HDR max luminance > 2.5, got ${mobileAudit.hdr.stats.maxLuminance}`
    );

    // 7. Verify static server path-traversal rejection
    const traversalRes = await fetch(`${server.url}/../package.json`);
    assert.ok(
      traversalRes.status === 400 || traversalRes.status === 404,
      `Expected traversal blocked, got ${traversalRes.status}`
    );
    const badMethodRes = await fetch(`${server.url}/`, {method: 'DELETE'});
    assert.equal(badMethodRes.status, 405);

    assert.equal(pageErrors.length, 0, `Page errors: ${pageErrors.join('; ')}`);
    assert.equal(
      consoleErrors.length,
      0,
      `Console errors: ${consoleErrors.join('; ')}`
    );

    console.log('ALL TESTS PASSED:', {
      labeledResources: audit.audit.totalCreated,
      mobileLabeledResources: mobileAudit.audit.totalCreated,
      ringCommits: audit.ring.totalCommits,
      ringRemaps: audit.ring.totalRemaps,
      sunsetMaxLum: Number(sunsetHdr.stats.maxLuminance.toFixed(2)),
      sunriseMaxLum: Number(sunriseHdr.stats.maxLuminance.toFixed(2)),
      nightP50Lum: Number(nightHdr.stats.p50Luminance.toFixed(4)),
      nightMaxLum: Number(nightHdr.stats.maxLuminance.toFixed(2)),
      mobileSunsetMaxLum: Number(mobileAudit.hdr.stats.maxLuminance.toFixed(2)),
      hdrSwitchAttempted: switchResult.hdrState.canvasHdrActive,
    });
  } finally {
    if (browser) {
      await browser.close();
    }
    await server.close();
  }
}

runTests().catch(err => {
  console.error('TEST FAILED:', err);
  process.exit(1);
});
