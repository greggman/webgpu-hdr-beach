import {PipelineCache} from '../core/pipeline_cache';
import worldTexturesWgsl from '../shaders/bake/world_textures.wgsl';

/**
 * Owns all 100% GPU-baked procedural world textures (heightfield, sand PBR,
 * volcanic rock PBR, lacy ocean foam, palm bark, and palm frond leaflet atlas).
 * Uses only 3 storage texture bindings per bind group to remain strictly within
 * baseline WebGPU maxStorageTexturesPerShaderStage (4) on every GPU.
 */
export class ProceduralWorldTextures {
  readonly heightfieldTex: GPUTexture;
  readonly heightfieldView: GPUTextureView;

  readonly sandPbrTex: GPUTexture;
  readonly sandPbrView: GPUTextureView;

  readonly rockPbrTex: GPUTexture;
  readonly rockPbrView: GPUTextureView;

  readonly foamTex: GPUTexture;
  readonly foamView: GPUTextureView;

  readonly palmBarkTex: GPUTexture;
  readonly palmBarkView: GPUTextureView;

  readonly palmFrondAlbedoTex: GPUTexture;
  readonly palmFrondAlbedoView: GPUTextureView;

  readonly palmFrondNormalTex: GPUTexture;
  readonly palmFrondNormalView: GPUTextureView;

  readonly repeatSampler: GPUSampler;
  readonly clampSampler: GPUSampler;

  private readonly bakeBgs: Record<string, GPUBindGroup>;
  private baked = false;

  constructor(device: GPUDevice, cache: PipelineCache) {
    const mod = device.createShaderModule({
      label: 'world-textures-bake-shader-module',
      code: worldTexturesWgsl,
    });

    const bgl = device.createBindGroupLayout({
      label: 'world-textures-bake-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {access: 'write-only', format: 'rgba16float'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {access: 'write-only', format: 'rgba8unorm'},
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {access: 'write-only', format: 'rgba8unorm'},
        },
      ],
    });

    const pl = device.createPipelineLayout({
      label: 'world-textures-bake-pl',
      bindGroupLayouts: [bgl],
    });

    const entries: Array<[string, string]> = [
      ['bake-heightfield', 'cs_bake_heightfield'],
      ['bake-sand-pbr', 'cs_bake_sand_pbr'],
      ['bake-rock-pbr', 'cs_bake_rock_pbr'],
      ['bake-foam', 'cs_bake_foam'],
      ['bake-palm-bark', 'cs_bake_palm_bark'],
      ['bake-palm-frond', 'cs_bake_palm_frond'],
    ];
    for (const [key, entryPoint] of entries) {
      cache.addCompute(key, device, {
        label: `${key}-compute-pipeline`,
        layout: pl,
        compute: {module: mod, entryPoint},
      });
    }

    const storageTexUsage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

    this.heightfieldTex = device.createTexture({
      label: 'island-heightfield-1024',
      size: {width: 1024, height: 1024, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: storageTexUsage,
    });
    this.heightfieldView = this.heightfieldTex.createView({
      label: 'island-heightfield-1024-view',
    });

    this.sandPbrTex = device.createTexture({
      label: 'coral-sand-pbr-512',
      size: {width: 512, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.sandPbrView = this.sandPbrTex.createView({
      label: 'coral-sand-pbr-512-view',
    });

    this.rockPbrTex = device.createTexture({
      label: 'volcanic-rock-pbr-512',
      size: {width: 512, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.rockPbrView = this.rockPbrTex.createView({
      label: 'volcanic-rock-pbr-512-view',
    });

    this.foamTex = device.createTexture({
      label: 'lacy-ocean-foam-512',
      size: {width: 512, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.foamView = this.foamTex.createView({
      label: 'lacy-ocean-foam-512-view',
    });

    this.palmBarkTex = device.createTexture({
      label: 'palm-bark-pbr-512',
      size: {width: 512, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.palmBarkView = this.palmBarkTex.createView({
      label: 'palm-bark-pbr-512-view',
    });

    this.palmFrondAlbedoTex = device.createTexture({
      label: 'palm-frond-albedo-1024x512',
      size: {width: 1024, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.palmFrondAlbedoView = this.palmFrondAlbedoTex.createView({
      label: 'palm-frond-albedo-1024x512-view',
    });

    this.palmFrondNormalTex = device.createTexture({
      label: 'palm-frond-normal-1024x512',
      size: {width: 1024, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: storageTexUsage,
    });
    this.palmFrondNormalView = this.palmFrondNormalTex.createView({
      label: 'palm-frond-normal-1024x512-view',
    });

    const dummyU8 = device.createTexture({
      label: 'world-bake-dummy-u8',
      size: {width: 1, height: 1, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING,
    });
    const dummyU8View = dummyU8.createView({label: 'world-bake-dummy-u8-view'});

    const makeBg = (
      label: string,
      u8A: GPUTextureView,
      u8B: GPUTextureView = dummyU8View,
    ): GPUBindGroup =>
      device.createBindGroup({
        label,
        layout: bgl,
        entries: [
          {binding: 0, resource: this.heightfieldView},
          {binding: 1, resource: u8A},
          {binding: 2, resource: u8B},
        ],
      });

    this.bakeBgs = {
      heightfield: makeBg('bake-heightfield-bg', this.sandPbrView),
      sand: makeBg('bake-sand-bg', this.sandPbrView),
      rock: makeBg('bake-rock-bg', this.rockPbrView),
      foam: makeBg('bake-foam-bg', this.foamView),
      bark: makeBg('bake-bark-bg', this.palmBarkView),
      frond: makeBg(
        'bake-frond-bg',
        this.palmFrondAlbedoView,
        this.palmFrondNormalView,
      ),
    };

    this.repeatSampler = device.createSampler({
      label: 'world-repeat-aniso-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      maxAnisotropy: 8,
    });

    this.clampSampler = device.createSampler({
      label: 'world-clamp-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
  }

  encodeStartupBakes(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    if (this.baked) {
      return;
    }
    this.baked = true;

    const pass = encoder.beginComputePass({
      label: 'world-procedural-textures-bake-pass',
    });

    pass.setPipeline(cache.getCompute('bake-heightfield'));
    pass.setBindGroup(0, this.bakeBgs.heightfield);
    pass.dispatchWorkgroups(1024 / 8, 1024 / 8, 1);

    pass.setPipeline(cache.getCompute('bake-sand-pbr'));
    pass.setBindGroup(0, this.bakeBgs.sand);
    pass.dispatchWorkgroups(512 / 8, 512 / 8, 1);

    pass.setPipeline(cache.getCompute('bake-rock-pbr'));
    pass.setBindGroup(0, this.bakeBgs.rock);
    pass.dispatchWorkgroups(512 / 8, 512 / 8, 1);

    pass.setPipeline(cache.getCompute('bake-foam'));
    pass.setBindGroup(0, this.bakeBgs.foam);
    pass.dispatchWorkgroups(512 / 8, 512 / 8, 1);

    pass.setPipeline(cache.getCompute('bake-palm-bark'));
    pass.setBindGroup(0, this.bakeBgs.bark);
    pass.dispatchWorkgroups(512 / 8, 512 / 8, 1);

    pass.setPipeline(cache.getCompute('bake-palm-frond'));
    pass.setBindGroup(0, this.bakeBgs.frond);
    pass.dispatchWorkgroups(1024 / 8, 512 / 8, 1);

    pass.end();
  }
}
