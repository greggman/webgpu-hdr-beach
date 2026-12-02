import {PipelineCache} from '../core/pipeline_cache';
import atmosphereLutsWgsl from '../shaders/atmosphere/atmosphere_luts.wgsl';
import skyDomeWgsl from '../shaders/atmosphere/sky_dome.wgsl';
import cloudNoiseWgsl from '../shaders/bake/cloud_noise.wgsl';

export class AtmospherePass {
  readonly transmittanceTex: GPUTexture;
  readonly transmittanceView: GPUTextureView;
  readonly multiScatterTex: GPUTexture;
  readonly multiScatterView: GPUTextureView;
  readonly skyViewTex: GPUTexture;
  readonly skyViewView: GPUTextureView;
  readonly skyReflTex: GPUTexture;
  readonly skyReflView: GPUTextureView;

  readonly cloudBaseTex: GPUTexture;
  readonly cloudBaseView: GPUTextureView;
  readonly cloudDetailTex: GPUTexture;
  readonly cloudDetailView: GPUTextureView;
  readonly weatherTex: GPUTexture;
  readonly weatherView: GPUTextureView;

  readonly clampSampler: GPUSampler;
  readonly repeatSampler: GPUSampler;

  private readonly device: GPUDevice;
  private readonly frameBuffer: GPUBuffer;
  private readonly domeBgl: GPUBindGroupLayout;
  private readonly cloudBakeBg: GPUBindGroup;
  private readonly transBg: GPUBindGroup;
  private readonly multiBg: GPUBindGroup;
  private readonly skyViewBg: GPUBindGroup;
  private readonly skyReflBg: GPUBindGroup;
  private readonly cloudBg: GPUBindGroup;
  private skyDomeBg: GPUBindGroup | null = null;
  private cloudTex: GPUTexture | null = null;
  private cloudView: GPUTextureView | null = null;
  private bakedStartup = false;

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    sceneSampleCount: number,
    depthFormat: GPUTextureFormat | null,
  ) {
    this.device = device;
    this.frameBuffer = frameBuffer;
    // 1. Shader modules & layouts first -> kick off async pipelines immediately
    const cloudBakeMod = device.createShaderModule({
      label: 'cloud-noise-bake-shader-module',
      code: cloudNoiseWgsl,
    });
    const lutMod = device.createShaderModule({
      label: 'atmosphere-luts-shader-module',
      code: atmosphereLutsWgsl,
    });
    const domeMod = device.createShaderModule({
      label: 'sky-dome-shader-module',
      code: skyDomeWgsl,
    });

    const cloudBakeBgl = device.createBindGroupLayout({
      label: 'cloud-noise-bake-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba8unorm',
            viewDimension: '3d',
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba8unorm',
            viewDimension: '3d',
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba8unorm',
            viewDimension: '2d',
          },
        },
      ],
    });
    const cloudBakePl = device.createPipelineLayout({
      label: 'cloud-noise-bake-pl',
      bindGroupLayouts: [cloudBakeBgl],
    });

    const lutBgl = device.createBindGroupLayout({
      label: 'atmosphere-lut-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {type: 'uniform'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          sampler: {type: 'filtering'},
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: {sampleType: 'float'},
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: {sampleType: 'float'},
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          texture: {sampleType: 'float'},
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          texture: {sampleType: 'float'},
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba16float',
            viewDimension: '2d',
          },
        },
      ],
    });
    const lutPl = device.createPipelineLayout({
      label: 'atmosphere-lut-pl',
      bindGroupLayouts: [lutBgl],
    });

    const cloudBglEntries: GPUBindGroupLayoutEntry[] = [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: {type: 'uniform'},
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: {type: 'filtering'},
      },
      {
        binding: 2,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: {type: 'filtering'},
      },
      {
        binding: 3,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: 'float'},
      },
      {
        binding: 4,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: 'float'},
      },
      {
        binding: 5,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: 'float', viewDimension: '3d'},
      },
      {
        binding: 6,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: 'float', viewDimension: '3d'},
      },
      {
        binding: 7,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {sampleType: 'float'},
      },
    ];
    const cloudBgl = device.createBindGroupLayout({
      label: 'sky-clouds-lowres-bgl',
      entries: cloudBglEntries,
    });
    const cloudPl = device.createPipelineLayout({
      label: 'sky-clouds-lowres-pl',
      bindGroupLayouts: [cloudBgl],
    });

    this.domeBgl = device.createBindGroupLayout({
      label: 'sky-dome-bgl',
      entries: [
        ...cloudBglEntries,
        {
          binding: 8,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
      ],
    });
    const domePl = device.createPipelineLayout({
      label: 'sky-dome-pl',
      bindGroupLayouts: [this.domeBgl],
    });

    // Kick off all async compute & render pipelines early
    cache.addCompute('bake-cloud-base', device, {
      label: 'bake-cloud-base-pipeline',
      layout: cloudBakePl,
      compute: {module: cloudBakeMod, entryPoint: 'cs_bake_cloud_base'},
    });
    cache.addCompute('bake-cloud-detail', device, {
      label: 'bake-cloud-detail-pipeline',
      layout: cloudBakePl,
      compute: {module: cloudBakeMod, entryPoint: 'cs_bake_cloud_detail'},
    });
    cache.addCompute('bake-weather', device, {
      label: 'bake-weather-pipeline',
      layout: cloudBakePl,
      compute: {module: cloudBakeMod, entryPoint: 'cs_bake_weather'},
    });
    cache.addCompute('atmos-transmittance', device, {
      label: 'atmos-transmittance-pipeline',
      layout: lutPl,
      compute: {module: lutMod, entryPoint: 'cs_transmittance'},
    });
    cache.addCompute('atmos-multiscatter', device, {
      label: 'atmos-multiscatter-pipeline',
      layout: lutPl,
      compute: {module: lutMod, entryPoint: 'cs_multiscatter'},
    });
    cache.addCompute('atmos-sky-view', device, {
      label: 'atmos-sky-view-pipeline',
      layout: lutPl,
      compute: {module: lutMod, entryPoint: 'cs_sky_view'},
    });
    cache.addCompute('atmos-sky-refl', device, {
      label: 'atmos-sky-refl-pipeline',
      layout: lutPl,
      compute: {module: lutMod, entryPoint: 'cs_sky_refl_lut'},
    });

    cache.addRender('clouds-lowres', device, {
      label: 'sky-clouds-lowres-render-pipeline',
      layout: cloudPl,
      vertex: {module: domeMod, entryPoint: 'vs_sky_dome'},
      fragment: {
        module: domeMod,
        entryPoint: 'fs_clouds_lowres',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list'},
      multisample: {count: 1},
    });

    const domeDesc: GPURenderPipelineDescriptor = {
      label: 'sky-dome-render-pipeline',
      layout: domePl,
      vertex: {module: domeMod, entryPoint: 'vs_sky_dome'},
      fragment: {
        module: domeMod,
        entryPoint: 'fs_sky_dome',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list'},
      multisample: {count: sceneSampleCount},
    };
    if (depthFormat) {
      domeDesc.depthStencil = {
        format: depthFormat,
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      };
    }
    cache.addRender('sky-dome', device, domeDesc);

    // 2. Allocate textures, samplers & bind groups while pipelines compile
    this.clampSampler = device.createSampler({
      label: 'atmos-clamp-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.repeatSampler = device.createSampler({
      label: 'atmos-repeat-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });

    const dummyTex = device.createTexture({
      label: 'atmos-dummy-1x1-texture',
      size: {width: 1, height: 1, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    const dummyView = dummyTex.createView({label: 'atmos-dummy-1x1-view'});

    this.transmittanceTex = device.createTexture({
      label: 'atmos-transmittance-lut',
      size: {width: 256, height: 64, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.transmittanceView = this.transmittanceTex.createView({
      label: 'atmos-transmittance-lut-view',
    });

    this.multiScatterTex = device.createTexture({
      label: 'atmos-multiscatter-lut',
      size: {width: 32, height: 32, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.multiScatterView = this.multiScatterTex.createView({
      label: 'atmos-multiscatter-lut-view',
    });

    this.skyViewTex = device.createTexture({
      label: 'atmos-sky-view-lut',
      size: {width: 256, height: 128, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.skyViewView = this.skyViewTex.createView({
      label: 'atmos-sky-view-lut-view',
    });

    this.skyReflTex = device.createTexture({
      label: 'atmos-sky-refl-lut',
      size: {width: 256, height: 128, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.skyReflView = this.skyReflTex.createView({
      label: 'atmos-sky-refl-lut-view',
    });

    this.cloudBaseTex = device.createTexture({
      label: 'cloud-base-3d-noise',
      dimension: '3d',
      size: {width: 128, height: 128, depthOrArrayLayers: 128},
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.cloudBaseView = this.cloudBaseTex.createView({
      label: 'cloud-base-3d-noise-view',
      dimension: '3d',
    });

    this.cloudDetailTex = device.createTexture({
      label: 'cloud-detail-3d-noise',
      dimension: '3d',
      size: {width: 64, height: 64, depthOrArrayLayers: 64},
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.cloudDetailView = this.cloudDetailTex.createView({
      label: 'cloud-detail-3d-noise-view',
      dimension: '3d',
    });

    this.weatherTex = device.createTexture({
      label: 'cloud-weather-2d-map',
      size: {width: 512, height: 512, depthOrArrayLayers: 1},
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.weatherView = this.weatherTex.createView({
      label: 'cloud-weather-2d-map-view',
    });

    this.cloudBakeBg = device.createBindGroup({
      label: 'cloud-noise-bake-bg',
      layout: cloudBakeBgl,
      entries: [
        {binding: 0, resource: this.cloudBaseView},
        {binding: 1, resource: this.cloudDetailView},
        {binding: 2, resource: this.weatherView},
      ],
    });

    this.transBg = device.createBindGroup({
      label: 'atmos-transmittance-bg',
      layout: lutBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: dummyView},
        {binding: 3, resource: dummyView},
        {binding: 4, resource: dummyView},
        {binding: 5, resource: dummyView},
        {binding: 6, resource: this.transmittanceView},
      ],
    });

    this.multiBg = device.createBindGroup({
      label: 'atmos-multiscatter-bg',
      layout: lutBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: this.transmittanceView},
        {binding: 3, resource: dummyView},
        {binding: 4, resource: dummyView},
        {binding: 5, resource: dummyView},
        {binding: 6, resource: this.multiScatterView},
      ],
    });

    this.skyViewBg = device.createBindGroup({
      label: 'atmos-sky-view-bg',
      layout: lutBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: this.transmittanceView},
        {binding: 3, resource: this.multiScatterView},
        {binding: 4, resource: dummyView},
        {binding: 5, resource: dummyView},
        {binding: 6, resource: this.skyViewView},
      ],
    });

    this.skyReflBg = device.createBindGroup({
      label: 'atmos-sky-refl-bg',
      layout: lutBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: this.transmittanceView},
        {binding: 3, resource: this.multiScatterView},
        {binding: 4, resource: this.skyViewView},
        {binding: 5, resource: this.weatherView},
        {binding: 6, resource: this.skyReflView},
      ],
    });

    this.cloudBg = device.createBindGroup({
      label: 'sky-clouds-lowres-bg',
      layout: cloudBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: this.repeatSampler},
        {binding: 3, resource: this.transmittanceView},
        {binding: 4, resource: this.skyViewView},
        {binding: 5, resource: this.cloudBaseView},
        {binding: 6, resource: this.cloudDetailView},
        {binding: 7, resource: this.weatherView},
      ],
    });
  }

  recreateSizeDependentTargets(
    width: number,
    height: number,
    cloudScale = 0.5,
  ): void {
    this.cloudTex?.destroy();
    const cw = Math.max(1, Math.round(width * cloudScale));
    const ch = Math.max(1, Math.round(height * cloudScale));

    this.cloudTex = this.device.createTexture({
      label: 'sky-clouds-lowres-color',
      size: {width: cw, height: ch, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.cloudView = this.cloudTex.createView({
      label: 'sky-clouds-lowres-color-view',
    });

    this.skyDomeBg = this.device.createBindGroup({
      label: 'sky-dome-bg',
      layout: this.domeBgl,
      entries: [
        {binding: 0, resource: {buffer: this.frameBuffer}},
        {binding: 1, resource: this.clampSampler},
        {binding: 2, resource: this.repeatSampler},
        {binding: 3, resource: this.transmittanceView},
        {binding: 4, resource: this.skyViewView},
        {binding: 5, resource: this.cloudBaseView},
        {binding: 6, resource: this.cloudDetailView},
        {binding: 7, resource: this.weatherView},
        {binding: 8, resource: this.cloudView},
      ],
    });
  }

  encodeStartupBakes(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    if (this.bakedStartup) {
      return;
    }
    this.bakedStartup = true;

    const cloudPass = encoder.beginComputePass({
      label: 'bake-cloud-noise-compute-pass',
    });
    cloudPass.setBindGroup(0, this.cloudBakeBg);
    cloudPass.setPipeline(cache.getCompute('bake-cloud-base'));
    cloudPass.dispatchWorkgroups(128 / 4, 128 / 4, 128 / 4);
    cloudPass.setPipeline(cache.getCompute('bake-cloud-detail'));
    cloudPass.dispatchWorkgroups(64 / 4, 64 / 4, 64 / 4);
    cloudPass.setPipeline(cache.getCompute('bake-weather'));
    cloudPass.dispatchWorkgroups(512 / 8, 512 / 8, 1);
    cloudPass.end();

    const transPass = encoder.beginComputePass({
      label: 'atmos-transmittance-compute-pass',
    });
    transPass.setPipeline(cache.getCompute('atmos-transmittance'));
    transPass.setBindGroup(0, this.transBg);
    transPass.dispatchWorkgroups(256 / 8, 64 / 8, 1);
    transPass.end();

    const multiPass = encoder.beginComputePass({
      label: 'atmos-multiscatter-compute-pass',
    });
    multiPass.setPipeline(cache.getCompute('atmos-multiscatter'));
    multiPass.setBindGroup(0, this.multiBg);
    multiPass.dispatchWorkgroups(32 / 8, 32 / 8, 1);
    multiPass.end();
  }

  encodePerFrameLuts(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    const skyViewPass = encoder.beginComputePass({
      label: 'atmos-sky-view-compute-pass',
    });
    skyViewPass.setPipeline(cache.getCompute('atmos-sky-view'));
    skyViewPass.setBindGroup(0, this.skyViewBg);
    skyViewPass.dispatchWorkgroups(256 / 8, 128 / 8, 1);
    skyViewPass.end();

    const reflPass = encoder.beginComputePass({
      label: 'atmos-sky-refl-compute-pass',
    });
    reflPass.setPipeline(cache.getCompute('atmos-sky-refl'));
    reflPass.setBindGroup(0, this.skyReflBg);
    reflPass.dispatchWorkgroups(256 / 8, 128 / 8, 1);
    reflPass.end();
  }

  encodeCloudsPass(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    if (!this.cloudView) {
      return;
    }
    const pass = encoder.beginRenderPass({
      label: 'sky-clouds-lowres-render-pass',
      colorAttachments: [
        {
          view: this.cloudView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 0, g: 0, b: 0, a: 1},
        },
      ],
    });
    pass.setPipeline(cache.getRender('clouds-lowres'));
    pass.setBindGroup(0, this.cloudBg);
    pass.draw(3);
    pass.end();
  }

  encodeSkyDomeInPass(pass: GPURenderPassEncoder, cache: PipelineCache): void {
    if (!this.skyDomeBg) {
      return;
    }
    pass.setPipeline(cache.getRender('sky-dome'));
    pass.setBindGroup(0, this.skyDomeBg);
    pass.draw(3);
  }
}
