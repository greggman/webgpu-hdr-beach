import {PipelineCache} from '../core/pipeline_cache';
import {createStaticBuffer} from '../core/resource_utils';
import {ProceduralWorldTextures} from '../procedural/textures_gpu';
import oceanWgsl from '../shaders/ocean/ocean.wgsl';
import depthResolveWgsl from '../shaders/post/depth_resolve.wgsl';
import depthResolve1xWgsl from '../shaders/post/depth_resolve_1x.wgsl';
import {AtmospherePass} from './atmosphere_pass';
import {OceanSimPass} from './ocean_sim_pass';
import {ShadowMapResources} from './shadow_pass';

function warpOceanCoord(
  t: number,
  focus: number,
  minVal: number,
  maxVal: number,
  strength: number,
): number {
  const s = t * 2 - 1;
  const w = Math.sinh(s * strength) / Math.sinh(strength);
  if (w >= 0) {
    return focus + w * (maxVal - focus);
  }
  return focus + w * (focus - minVal);
}

/**
 * Manages the adaptive ocean surface mesh (dense near the beach shoreline,
 * seamless out to the 3.4km ocean horizon), half-res planar reflection targets,
 * MSAA depth-resolve pass, and the physically-based tropical ocean render pass.
 */
export class WaterPass {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexCount: number;

  private readonly device: GPUDevice;
  private readonly frameBuffer: GPUBuffer;
  private readonly worldTextures: ProceduralWorldTextures;
  private readonly atmosphere: AtmospherePass;
  private readonly oceanSim: OceanSimPass;
  private readonly shadows: ShadowMapResources;
  private readonly oceanBgl: GPUBindGroupLayout;
  private readonly depthResolveBgl: GPUBindGroupLayout;
  private readonly reflScale: number;

  private oceanBg: GPUBindGroup | null = null;
  private depthResolveBg: GPUBindGroup | null = null;

  planarReflColorTex: GPUTexture | null = null;
  planarReflColorView: GPUTextureView | null = null;
  planarReflDepthTex: GPUTexture | null = null;
  planarReflDepthView: GPUTextureView | null = null;

  resolvedDepthTex: GPUTexture | null = null;
  resolvedDepthView: GPUTextureView | null = null;

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    worldTextures: ProceduralWorldTextures,
    atmosphere: AtmospherePass,
    oceanSim: OceanSimPass,
    shadows: ShadowMapResources,
    sceneSampleCount: number,
    oceanGridRes = 160,
    reflScale = 0.5,
  ) {
    this.device = device;
    this.frameBuffer = frameBuffer;
    this.worldTextures = worldTextures;
    this.atmosphere = atmosphere;
    this.oceanSim = oceanSim;
    this.shadows = shadows;
    this.reflScale = reflScale;

    const isMsaa = sceneSampleCount > 1;

    // 1. Shader modules & layouts -> kick off async pipelines immediately
    const depthResolveMod = device.createShaderModule({
      label: isMsaa
        ? 'depth-resolve-shader-module'
        : 'depth-resolve-1x-shader-module',
      code: isMsaa ? depthResolveWgsl : depthResolve1xWgsl,
    });
    const oceanMod = device.createShaderModule({
      label: 'ocean-surface-shader-module',
      code: oceanWgsl,
    });

    this.depthResolveBgl = device.createBindGroupLayout({
      label: 'depth-resolve-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'depth', multisampled: isMsaa},
        },
      ],
    });
    const depthResolvePl = device.createPipelineLayout({
      label: 'depth-resolve-pl',
      bindGroupLayouts: [this.depthResolveBgl],
    });

    this.oceanBgl = device.createBindGroupLayout({
      label: 'ocean-surface-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {type: 'uniform'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          sampler: {type: 'filtering'},
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          sampler: {type: 'filtering'},
        },
        {
          binding: 3,
          visibility: GPUShaderStage.VERTEX,
          texture: {sampleType: 'float'},
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 5,
          visibility: GPUShaderStage.VERTEX,
          texture: {sampleType: 'float'},
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 8,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 9,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 10,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'unfilterable-float'},
        },
        {
          binding: 11,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 12,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: {type: 'comparison'},
        },
        {
          binding: 13,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'depth', viewDimension: '2d-array'},
        },
      ],
    });
    const oceanPl = device.createPipelineLayout({
      label: 'ocean-surface-pl',
      bindGroupLayouts: [this.oceanBgl],
    });

    cache.addRender('depth-resolve', device, {
      label: 'depth-resolve-render-pipeline',
      layout: depthResolvePl,
      vertex: {module: depthResolveMod, entryPoint: 'vs_resolve'},
      fragment: {
        module: depthResolveMod,
        entryPoint: 'fs_resolve',
        targets: [{format: 'r32float'}],
      },
      primitive: {topology: 'triangle-list'},
    });

    cache.addRender('ocean-surface', device, {
      label: 'ocean-surface-render-pipeline',
      layout: oceanPl,
      vertex: {
        module: oceanMod,
        entryPoint: 'vs_ocean',
        buffers: [
          {
            arrayStride: 8,
            attributes: [{shaderLocation: 0, offset: 0, format: 'float32x2'}],
          },
        ],
      },
      fragment: {
        module: oceanMod,
        entryPoint: 'fs_ocean',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {count: sceneSampleCount},
    });

    // 2. Build dense shoreline-focused ocean surface mesh extending 3.4km to horizon
    const gridRes = oceanGridRes;
    const vertsPerSide = gridRes + 1;
    const positions = new Float32Array(vertsPerSide * vertsPerSide * 2);
    let vi = 0;
    for (let iz = 0; iz < vertsPerSide; iz++) {
      const tz = iz / gridRes;
      // Cover from inland beach edge (+30m, clipped naturally by terrain depth)
      // all the way out to the distant southern ocean horizon (-3400m)
      const wz = warpOceanCoord(tz, -12.0, -3400.0, 32.0, 3.0);
      for (let ix = 0; ix < vertsPerSide; ix++) {
        const tx = ix / gridRes;
        const wx = warpOceanCoord(tx, 0.0, -3400.0, 3400.0, 3.0);
        positions[vi++] = wx;
        positions[vi++] = wz;
      }
    }

    const indexCount = gridRes * gridRes * 6;
    const indices = new Uint32Array(indexCount);
    let ii = 0;
    for (let iz = 0; iz < gridRes; iz++) {
      for (let ix = 0; ix < gridRes; ix++) {
        const a = iz * vertsPerSide + ix;
        const b = a + 1;
        const c = a + vertsPerSide;
        const d = c + 1;
        indices[ii++] = a;
        indices[ii++] = c;
        indices[ii++] = b;
        indices[ii++] = b;
        indices[ii++] = c;
        indices[ii++] = d;
      }
    }

    this.vertexBuffer = createStaticBuffer(
      device,
      'ocean-adaptive-vertex-buffer',
      positions,
      GPUBufferUsage.VERTEX,
    );
    this.indexBuffer = createStaticBuffer(
      device,
      'ocean-adaptive-index-buffer',
      indices,
      GPUBufferUsage.INDEX,
    );
    this.indexCount = indexCount;
  }

  recreateSizeDependentTargets(
    width: number,
    height: number,
    sceneDepthView: GPUTextureView,
    opaqueColorView: GPUTextureView,
  ): void {
    this.planarReflColorTex?.destroy();
    this.planarReflDepthTex?.destroy();
    this.resolvedDepthTex?.destroy();

    const reflW = Math.max(1, Math.round(width * this.reflScale));
    const reflH = Math.max(1, Math.round(height * this.reflScale));

    this.planarReflColorTex = this.device.createTexture({
      label: 'ocean-planar-refl-color',
      size: {width: reflW, height: reflH, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.planarReflColorView = this.planarReflColorTex.createView({
      label: 'ocean-planar-refl-color-view',
    });

    this.planarReflDepthTex = this.device.createTexture({
      label: 'ocean-planar-refl-depth',
      size: {width: reflW, height: reflH, depthOrArrayLayers: 1},
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.planarReflDepthView = this.planarReflDepthTex.createView({
      label: 'ocean-planar-refl-depth-view',
    });

    this.resolvedDepthTex = this.device.createTexture({
      label: 'scene-resolved-depth-r32f',
      size: {width, height, depthOrArrayLayers: 1},
      format: 'r32float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.resolvedDepthView = this.resolvedDepthTex.createView({
      label: 'scene-resolved-depth-r32f-view',
    });

    this.depthResolveBg = this.device.createBindGroup({
      label: 'depth-resolve-bg',
      layout: this.depthResolveBgl,
      entries: [{binding: 0, resource: sceneDepthView}],
    });

    this.oceanBg = this.device.createBindGroup({
      label: 'ocean-surface-bg',
      layout: this.oceanBgl,
      entries: [
        {binding: 0, resource: {buffer: this.frameBuffer}},
        {binding: 1, resource: this.worldTextures.clampSampler},
        {binding: 2, resource: this.worldTextures.repeatSampler},
        {binding: 3, resource: this.oceanSim.displacementView},
        {binding: 4, resource: this.oceanSim.normalFoamView},
        {binding: 5, resource: this.worldTextures.heightfieldView},
        {binding: 6, resource: this.worldTextures.foamView},
        {binding: 7, resource: this.atmosphere.skyViewView},
        {binding: 8, resource: this.atmosphere.skyReflView},
        {binding: 9, resource: opaqueColorView},
        {binding: 10, resource: this.resolvedDepthView},
        {binding: 11, resource: this.planarReflColorView},
        {binding: 12, resource: this.shadows.comparisonSampler},
        {binding: 13, resource: this.shadows.arrayView},
      ],
    });
  }

  encodeDepthResolve(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    if (!this.resolvedDepthView || !this.depthResolveBg) {
      return;
    }
    const pass = encoder.beginRenderPass({
      label: 'msaa-depth-resolve-render-pass',
      colorAttachments: [
        {
          view: this.resolvedDepthView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 1, g: 0, b: 0, a: 1},
        },
      ],
    });
    pass.setPipeline(cache.getRender('depth-resolve'));
    pass.setBindGroup(0, this.depthResolveBg);
    pass.draw(3);
    pass.end();
  }

  encodeOceanInPass(pass: GPURenderPassEncoder, cache: PipelineCache): void {
    if (!this.oceanBg) {
      return;
    }
    pass.setPipeline(cache.getRender('ocean-surface'));
    pass.setBindGroup(0, this.oceanBg);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.setIndexBuffer(this.indexBuffer, 'uint32');
    pass.drawIndexed(this.indexCount);
  }
}
