import {
  DisplayState,
  GpuContextManager,
  HdrModeOverride,
} from './core/gpu_context';
import {captureHdrTexture, HdrCaptureResult} from './core/hdr_capture';
import {MappedBufferRing} from './core/mapped_buffer_ring';
import {PipelineCache} from './core/pipeline_cache';
import {
  detectQualityProfile,
  QualityOverride,
  QualityProfile,
} from './core/quality';
import {ResourceAuditStats} from './core/resource_utils';
import {BeachCamera, CameraPresetId} from './math/camera';
import {AtmospherePass} from './passes/atmosphere_pass';
import {BloomPass} from './passes/bloom_pass';
import {OceanSimPass} from './passes/ocean_sim_pass';
import {PresentPass} from './passes/present_pass';
import {ShadowMapResources} from './passes/shadow_pass';
import {TerrainPass} from './passes/terrain_pass';
import {VegetationPass} from './passes/vegetation_pass';
import {WaterPass} from './passes/water_pass';
import {ProceduralWorldTextures} from './procedural/textures_gpu';
import {
  FRAME_UNIFORM_BYTES,
  FRAME_UNIFORM_FLOATS,
  packFrameUniforms,
} from './scene/scene_uniforms';
import {CYCLE_DURATION_SECONDS, evaluateTimeOfDay} from './scene/time_of_day';
import {BeachHud, showErrorBanner} from './ui/hud';

export interface BeachAppDebugApi {
  ready: boolean;
  setTimeOfDay: (hours: number) => void;
  setPaused: (paused: boolean) => void;
  setCameraPreset: (preset: CameraPresetId) => void;
  setHdrOverride: (override: HdrModeOverride) => DisplayState;
  simulateDisplayHdrChange: (supportsHdr: boolean | null) => DisplayState;
  setHudVisible: (visible: boolean) => void;
  renderFrames: (count?: number) => Promise<void>;
  captureHdrFrame: (includeHeatmap?: boolean) => Promise<HdrCaptureResult>;
  getDisplayState: () => DisplayState;
  getQualityProfile: () => QualityProfile;
  getUncapturedErrors: () => string[];
  getAuditStats: () => ResourceAuditStats;
  getRingStats: () => {
    ringSize: number;
    readyCount: number;
    totalCommits: number;
    totalRemaps: number;
  };
}

declare global {
  interface Window {
    __beachApp?: BeachAppDebugApi;
  }
}

const VALID_CAM_PRESETS = new Set<CameraPresetId>([
  'cinematic',
  'hero',
  'sunrise',
  'noon',
  'sunset',
  'night',
  'flowers',
  'overview',
]);

function parseUrlParams(): {
  initialHours: number;
  paused: boolean;
  cameraPreset: CameraPresetId;
  hdrOverride: HdrModeOverride;
  qualityOverride: QualityOverride;
  hideHud: boolean;
} {
  const params = new URLSearchParams(window.location.search);

  let initialHours = 12.2;
  const timeRaw = params.get('time');
  if (timeRaw !== null) {
    const parsed = Number(timeRaw);
    if (Number.isFinite(parsed)) {
      initialHours = ((parsed % 24) + 24) % 24;
    }
  }

  const paused =
    params.get('paused') === '1' || params.get('paused') === 'true';

  let cameraPreset: CameraPresetId = 'cinematic';
  const camRaw = params.get('cam') as CameraPresetId | null;
  if (camRaw && VALID_CAM_PRESETS.has(camRaw)) {
    cameraPreset = camRaw;
  }

  let hdrOverride: HdrModeOverride = 'auto';
  const hdrRaw = params.get('hdr');
  if (hdrRaw === 'hdr' || hdrRaw === 'sdr' || hdrRaw === 'auto') {
    hdrOverride = hdrRaw;
  }

  let qualityOverride: QualityOverride = 'auto';
  const qualityRaw = params.get('quality');
  if (
    qualityRaw === 'high' ||
    qualityRaw === 'mobile' ||
    qualityRaw === 'auto'
  ) {
    qualityOverride = qualityRaw;
  }

  const hideHud = params.get('hud') === '0' || params.get('hud') === 'false';

  return {
    initialHours,
    paused,
    cameraPreset,
    hdrOverride,
    qualityOverride,
    hideHud,
  };
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('gpu-canvas');
  const hudRoot = document.getElementById('hud-root');
  const errorBanner = document.getElementById('error-banner');
  if (!(canvas instanceof HTMLCanvasElement) || !hudRoot || !errorBanner) {
    throw new Error('Required DOM elements are missing.');
  }

  const config = parseUrlParams();
  const quality = detectQualityProfile(config.qualityOverride);
  const useMsaa = quality.sceneSampleCount > 1;
  let hours = config.initialHours;
  let paused = config.paused;
  let elapsedSeconds = 0;

  const camera = new BeachCamera();
  camera.setPreset(config.cameraPreset);
  camera.attachPointerControls(canvas);

  let hud: BeachHud | null = null;

  const gpu = await GpuContextManager.create({
    canvas,
    hdrOverride: config.hdrOverride,
    onUncapturedError: msg => {
      showErrorBanner(errorBanner, `WebGPU Error: ${msg}`);
    },
    onDeviceLost: msg => {
      showErrorBanner(errorBanner, msg);
    },
    onDisplayStateChange: state => {
      hud?.updateDisplayState(state);
    },
  });

  const device = gpu.device;
  const pipelineCache = new PipelineCache();

  // GPU-resident global frame uniform buffer (updated via MappedBufferRing)
  const frameUniformBuffer = device.createBuffer({
    label: 'global-frame-uniform-buffer',
    size: FRAME_UNIFORM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const frameUploadRing = new MappedBufferRing(
    device,
    'frame-uniform-upload-ring',
    FRAME_UNIFORM_BYTES,
    4,
  );

  // Kick off async pipeline compilations early
  const presentPass = new PresentPass(
    device,
    pipelineCache,
    frameUniformBuffer,
    gpu.hdrCanvasFormat,
    gpu.preferredSdrFormat,
  );
  const atmospherePass = new AtmospherePass(
    device,
    pipelineCache,
    frameUniformBuffer,
    quality.sceneSampleCount,
    'depth32float',
  );
  const worldTextures = new ProceduralWorldTextures(device, pipelineCache);
  const shadows = new ShadowMapResources(device, quality.shadowMapSize);
  const oceanSim = new OceanSimPass(device, pipelineCache, frameUniformBuffer);
  const terrainPass = new TerrainPass(
    device,
    pipelineCache,
    frameUniformBuffer,
    worldTextures,
    atmospherePass,
    shadows,
    quality.sceneSampleCount,
    quality.terrainGridRes,
    quality.boulderSubdivisions,
  );
  const vegetationPass = new VegetationPass(
    device,
    pipelineCache,
    frameUniformBuffer,
    worldTextures,
    atmospherePass,
    shadows,
    quality.sceneSampleCount,
    terrainPass.boulders.footprints,
    {
      trunkRings: quality.palmTrunkRings,
      trunkSegs: quality.palmTrunkSegs,
      frondSegs: quality.palmFrondSegs,
    },
    quality.tier === 'mobile',
  );
  const waterPass = new WaterPass(
    device,
    pipelineCache,
    frameUniformBuffer,
    worldTextures,
    atmospherePass,
    oceanSim,
    shadows,
    quality.sceneSampleCount,
    quality.oceanGridRes,
    quality.reflScale,
  );
  const bloomPass = new BloomPass(
    device,
    pipelineCache,
    frameUniformBuffer,
    quality.bloomLevels,
  );

  let msaaColorTex: GPUTexture | null = null;
  let msaaColorView: GPUTextureView | null = null;
  let sceneDepthTex: GPUTexture | null = null;
  let sceneDepthView: GPUTextureView | null = null;
  let opaqueColorTex: GPUTexture | null = null;
  let opaqueColorView: GPUTextureView | null = null;
  let sceneHdrTex: GPUTexture | null = null;
  let sceneHdrView: GPUTextureView | null = null;
  let hdrTargetTex: GPUTexture | null = null;
  let hdrTargetView: GPUTextureView | null = null;
  let currentWidth = 0;
  let currentHeight = 0;
  let forceFullRefresh = true;

  const recreateSizeDependentTargets = (width: number, height: number) => {
    gpu.auditor.exitRenderLoop();
    msaaColorTex?.destroy();
    sceneDepthTex?.destroy();
    opaqueColorTex?.destroy();
    sceneHdrTex?.destroy();
    hdrTargetTex?.destroy();
    msaaColorTex = null;
    msaaColorView = null;

    if (useMsaa) {
      msaaColorTex = device.createTexture({
        label: 'scene-msaa-hdr-color',
        size: {width, height, depthOrArrayLayers: 1},
        sampleCount: quality.sceneSampleCount,
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      msaaColorView = msaaColorTex.createView({
        label: 'scene-msaa-hdr-color-view',
      });
    }

    sceneDepthTex = device.createTexture({
      label: useMsaa ? 'scene-msaa-depth' : 'scene-single-depth',
      size: {width, height, depthOrArrayLayers: 1},
      sampleCount: quality.sceneSampleCount,
      format: 'depth32float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    sceneDepthView = sceneDepthTex.createView({
      label: useMsaa ? 'scene-msaa-depth-view' : 'scene-single-depth-view',
    });

    opaqueColorTex = device.createTexture({
      label: 'opaque-resolved-hdr-color',
      size: {width, height, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        (useMsaa ? 0 : GPUTextureUsage.COPY_SRC),
    });
    opaqueColorView = opaqueColorTex.createView({
      label: 'opaque-resolved-hdr-color-view',
    });

    sceneHdrTex = device.createTexture({
      label: 'pre-bloom-scene-hdr-color',
      size: {width, height, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        (useMsaa ? 0 : GPUTextureUsage.COPY_DST),
    });
    sceneHdrView = sceneHdrTex.createView({
      label: 'pre-bloom-scene-hdr-color-view',
    });

    hdrTargetTex = device.createTexture({
      label: 'post-bloom-hdr-render-target',
      size: {width, height, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    hdrTargetView = hdrTargetTex.createView({
      label: 'post-bloom-hdr-render-target-view',
    });

    atmospherePass.recreateSizeDependentTargets(
      width,
      height,
      quality.cloudScale,
    );
    waterPass.recreateSizeDependentTargets(
      width,
      height,
      sceneDepthView,
      opaqueColorView,
    );
    if (waterPass.resolvedDepthView) {
      bloomPass.recreateSizeDependentTargets(
        width,
        height,
        sceneHdrView,
        waterPass.resolvedDepthView,
      );
    }
    presentPass.updateSourceTexture(hdrTargetView);
    currentWidth = width;
    currentHeight = height;
    forceFullRefresh = true;
  };

  const initialSize = gpu.syncCanvasSize(quality.maxDpr, quality.maxPixels);
  recreateSizeDependentTargets(initialSize.width, initialSize.height);

  hud = new BeachHud(
    hudRoot,
    {
      onTogglePause: () => {
        paused = !paused;
        hud?.updateClock(hours, paused);
      },
      onSeekHours: newHours => {
        hours = ((newHours % 24) + 24) % 24;
        forceFullRefresh = true;
        hud?.updateClock(hours, paused);
      },
      onSelectCamera: preset => {
        if (VALID_CAM_PRESETS.has(preset as CameraPresetId)) {
          camera.setPreset(preset as CameraPresetId);
          forceFullRefresh = true;
          hud?.updateCameraPreset(preset);
        }
      },
      onSelectHdrOverride: override => {
        gpu.setHdrOverride(override);
      },
    },
    config.hideHud,
  );
  hud.updateDisplayState(gpu.getDisplayState());
  hud.updateCameraPreset(camera.getPreset());
  hud.updateClock(hours, paused);

  // Wait for all async pipelines to finish compiling before startup bakes
  await pipelineCache.waitAll();

  // Execute one-time startup GPU procedural bakes (cloud 3D noise, Hillaire LUTs,
  // island heightfield, sand/rock/foam/palm PBR textures)
  {
    const bakeEncoder = device.createCommandEncoder({
      label: 'startup-procedural-bake-encoder',
    });
    atmospherePass.encodeStartupBakes(bakeEncoder, pipelineCache);
    worldTextures.encodeStartupBakes(bakeEncoder, pipelineCache);
    oceanSim.encodeStartupBake(bakeEncoder, pipelineCache);
    device.queue.submit([bakeEncoder.finish()]);
  }

  const cpuFrameScratch = new Float32Array(FRAME_UNIFORM_FLOATS);
  let lastTimestamp = performance.now();
  let frameIndex = 0;
  let lastLutHours = -999;
  let lastLutTime = -999;
  let lastOceanTime = -999;
  let lastC0Hours = -999;
  let lastC1Hours = -999;

  const renderSingleFrame = (dtSec: number) => {
    const size = gpu.syncCanvasSize(quality.maxDpr, quality.maxPixels);
    if (size.width !== currentWidth || size.height !== currentHeight) {
      recreateSizeDependentTargets(size.width, size.height);
    }

    if (!paused) {
      hours = (hours + (dtSec / CYCLE_DURATION_SECONDS) * 24) % 24;
      elapsedSeconds += dtSec;
    }

    const displayState = gpu.getDisplayState();
    const tod = evaluateTimeOfDay(hours);
    const cam = camera.update(
      hours,
      elapsedSeconds,
      currentWidth / Math.max(1, currentHeight),
      tod,
    );
    packFrameUniforms(
      cpuFrameScratch,
      cam,
      tod,
      elapsedSeconds,
      currentWidth,
      currentHeight,
      displayState.canvasHdrActive,
      shadows.size,
      quality.tier === 'high',
    );

    gpu.auditor.enterRenderLoop();

    const encoder = device.createCommandEncoder({
      label: 'main-frame-command-encoder',
    });

    const slot = frameUploadRing.acquire();
    if (slot && slot.mappedView) {
      new Float32Array(slot.mappedView, 0, FRAME_UNIFORM_FLOATS).set(
        cpuFrameScratch,
      );
      frameUploadRing.commitCopy(
        slot,
        encoder,
        frameUniformBuffer,
        0,
        FRAME_UNIFORM_BYTES,
      );
    } else {
      device.queue.writeBuffer(frameUniformBuffer, 0, cpuFrameScratch);
    }

    if (
      (useMsaa && !msaaColorView) ||
      !sceneDepthView ||
      !opaqueColorTex ||
      !opaqueColorView ||
      !sceneHdrTex ||
      !sceneHdrView ||
      !hdrTargetView ||
      !waterPass.planarReflColorView ||
      !waterPass.planarReflDepthView
    ) {
      gpu.auditor.exitRenderLoop();
      return;
    }

    // 1. Dynamic Atmosphere LUTs & GPU Spectral Ocean FFT Compute Simulation (dirty-tracked!)
    const needLuts =
      forceFullRefresh ||
      Math.abs(hours - lastLutHours) >= 0.0008 ||
      Math.abs(elapsedSeconds - lastLutTime) >= 0.08;
    if (needLuts) {
      atmospherePass.encodePerFrameLuts(encoder, pipelineCache);
      lastLutHours = hours;
      lastLutTime = elapsedSeconds;
    }
    const needOceanSim =
      forceFullRefresh || Math.abs(elapsedSeconds - lastOceanTime) >= 0.0001;
    if (needOceanSim) {
      oceanSim.encodePerFrame(encoder, pipelineCache);
      lastOceanTime = elapsedSeconds;
    }

    // 2. 2-Cascade Directional Shadow Map passes (Cascade 1 throttled since mountains are static!)
    const needC0 =
      forceFullRefresh ||
      frameIndex % quality.cascade0Stride === 0 ||
      Math.abs(hours - lastC0Hours) >= 0.004;
    const needC1 =
      forceFullRefresh ||
      frameIndex % quality.cascade1Stride === 0 ||
      Math.abs(hours - lastC1Hours) >= 0.015;
    for (let c = 0; c < 2; c++) {
      if ((c === 0 && !needC0) || (c === 1 && !needC1)) {
        continue;
      }
      const shadowPass = encoder.beginRenderPass({
        label: `csm-shadow-cascade-${c}-render-pass`,
        colorAttachments: [],
        depthStencilAttachment: {
          view: shadows.layerViews[c],
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          depthClearValue: 1.0,
        },
      });
      terrainPass.encodeShadowCascade(shadowPass, pipelineCache, c as 0 | 1);
      vegetationPass.encodeShadowCascade(shadowPass, pipelineCache, c as 0 | 1);
      shadowPass.end();
      if (c === 0) {
        lastC0Hours = hours;
      } else {
        lastC1Hours = hours;
      }
    }

    // 3. Low-Resolution Volumetric Clouds + Cirrus Pass (0.5x desktop / 0.35x mobile!)
    atmospherePass.encodeCloudsPass(encoder, pipelineCache);

    // 4. Low-Resolution Planar Reflection Pass (Mountains, Headlands, Boulders, Palms)
    const reflPass = encoder.beginRenderPass({
      label: 'ocean-planar-reflection-render-pass',
      colorAttachments: [
        {
          view: waterPass.planarReflColorView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 0, g: 0, b: 0, a: 0},
        },
      ],
      depthStencilAttachment: {
        view: waterPass.planarReflDepthView,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
        depthClearValue: 1.0,
      },
    });
    terrainPass.encodeMainInPass(reflPass, pipelineCache, true);
    vegetationPass.encodeMainInPass(reflPass, pipelineCache, true);
    reflPass.end();

    // 5. Opaque Scene Pass + Depth Resolve + Tropical Ocean Surface Pass
    if (useMsaa && msaaColorView) {
      const opaquePass = encoder.beginRenderPass({
        label: 'main-opaque-msaa-render-pass',
        colorAttachments: [
          {
            view: msaaColorView,
            resolveTarget: opaqueColorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
        depthStencilAttachment: {
          view: sceneDepthView,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          depthClearValue: 1.0,
        },
      });
      terrainPass.encodeMainInPass(opaquePass, pipelineCache, false);
      vegetationPass.encodeMainInPass(opaquePass, pipelineCache, false);
      atmospherePass.encodeSkyDomeInPass(opaquePass, pipelineCache);
      opaquePass.end();

      waterPass.encodeDepthResolve(encoder, pipelineCache);

      const oceanRenderPass = encoder.beginRenderPass({
        label: 'ocean-surface-msaa-render-pass',
        colorAttachments: [
          {
            view: msaaColorView,
            resolveTarget: sceneHdrView,
            loadOp: 'load',
            storeOp: 'discard',
          },
        ],
        depthStencilAttachment: {
          view: sceneDepthView,
          depthLoadOp: 'load',
          depthStoreOp: 'discard',
        },
      });
      waterPass.encodeOceanInPass(oceanRenderPass, pipelineCache);
      oceanRenderPass.end();
    } else {
      // Single-sample mobile path: ZERO 4x MSAA tile flush / DRAM bandwidth!
      const opaquePass = encoder.beginRenderPass({
        label: 'main-opaque-1x-render-pass',
        colorAttachments: [
          {
            view: opaqueColorView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
        depthStencilAttachment: {
          view: sceneDepthView,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          depthClearValue: 1.0,
        },
      });
      terrainPass.encodeMainInPass(opaquePass, pipelineCache, false);
      vegetationPass.encodeMainInPass(opaquePass, pipelineCache, false);
      atmospherePass.encodeSkyDomeInPass(opaquePass, pipelineCache);
      opaquePass.end();

      encoder.copyTextureToTexture(
        {texture: opaqueColorTex},
        {texture: sceneHdrTex},
        {width: currentWidth, height: currentHeight, depthOrArrayLayers: 1},
      );
      waterPass.encodeDepthResolve(encoder, pipelineCache);

      const oceanRenderPass = encoder.beginRenderPass({
        label: 'ocean-surface-1x-render-pass',
        colorAttachments: [
          {
            view: sceneHdrView,
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: sceneDepthView,
          depthLoadOp: 'load',
          depthStoreOp: 'discard',
        },
      });
      waterPass.encodeOceanInPass(oceanRenderPass, pipelineCache);
      oceanRenderPass.end();
    }

    // 6. Multi-Level Karis-Weighted HDR Bloom + Radial Sun Shafts -> postBloomHdrTex
    bloomPass.encode(encoder, pipelineCache, hdrTargetView);

    const swapchainView = gpu.context.getCurrentTexture().createView({
      label: 'swapchain-texture-view',
    });
    presentPass.encode(
      encoder,
      pipelineCache,
      swapchainView,
      displayState.canvasHdrActive,
    );

    device.queue.submit([encoder.finish()]);
    if (slot) {
      frameUploadRing.scheduleRemap(slot);
    }

    forceFullRefresh = false;
    frameIndex++;

    gpu.auditor.exitRenderLoop();
    hud?.updateClock(hours, paused);
  };

  window.__beachApp = {
    ready: true,
    setTimeOfDay: newHours => {
      hours = ((newHours % 24) + 24) % 24;
      forceFullRefresh = true;
    },
    setPaused: isPaused => {
      paused = isPaused;
    },
    setCameraPreset: preset => {
      if (VALID_CAM_PRESETS.has(preset)) {
        camera.setPreset(preset);
        forceFullRefresh = true;
        hud?.updateCameraPreset(preset);
      }
    },
    setHdrOverride: override => gpu.setHdrOverride(override),
    simulateDisplayHdrChange: supportsHdr =>
      gpu.simulateDisplayHdrChange(supportsHdr),
    setHudVisible: visible => {
      hud?.setVisible(visible);
    },
    renderFrames: async (count = 2) => {
      forceFullRefresh = true;
      for (let i = 0; i < count; i++) {
        renderSingleFrame(1 / 60);
        await device.queue.onSubmittedWorkDone();
      }
    },
    captureHdrFrame: async (includeHeatmap = false) => {
      if (!hdrTargetTex) {
        throw new Error('HDR target texture not ready.');
      }
      await device.queue.onSubmittedWorkDone();
      gpu.auditor.exitRenderLoop();
      return captureHdrTexture(device, hdrTargetTex, includeHeatmap);
    },
    getDisplayState: () => gpu.getDisplayState(),
    getQualityProfile: () => ({...quality}),
    getUncapturedErrors: () => [...gpu.uncapturedErrors],
    getAuditStats: () => gpu.auditor.getStats(),
    getRingStats: () => frameUploadRing.getStats(),
  };

  const loop = (now: number) => {
    const dt = Math.min(0.1, Math.max(0, (now - lastTimestamp) / 1000));
    lastTimestamp = now;
    renderSingleFrame(dt);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

bootstrap().catch((err: unknown) => {
  const banner = document.getElementById('error-banner');
  const msg = err instanceof Error ? err.message : String(err);
  console.error('Initialization failed:', err);
  if (banner) {
    showErrorBanner(banner, `Initialization failed: ${msg}`);
  }
});
