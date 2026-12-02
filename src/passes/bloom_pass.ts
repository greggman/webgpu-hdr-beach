import {PipelineCache} from '../core/pipeline_cache';
import bloomWgsl from '../shaders/post/bloom.wgsl';

const DEFAULT_BLOOM_LEVELS = 6;

/**
 * Multi-level Karis-weighted Jimenez (2014) HDR Bloom + Radial Sun Shafts pass.
 * All mip targets are rgba16float and recreated strictly on canvas resize.
 */
export class BloomPass {
  private readonly device: GPUDevice;
  private readonly frameBuffer: GPUBuffer;
  private readonly bgl: GPUBindGroupLayout;
  private readonly linearSampler: GPUSampler;
  private readonly dummyDepthTex: GPUTexture;
  private readonly dummyDepthView: GPUTextureView;
  private readonly bloomLevels: number;

  private mipTextures: GPUTexture[] = [];
  private mipViews: GPUTextureView[] = [];
  private downBgs: GPUBindGroup[] = [];
  private upBgs: GPUBindGroup[] = [];
  private compositeBg: GPUBindGroup | null = null;

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    bloomLevels = DEFAULT_BLOOM_LEVELS,
  ) {
    this.device = device;
    this.frameBuffer = frameBuffer;
    this.bloomLevels = Math.max(2, Math.min(6, bloomLevels));

    const mod = device.createShaderModule({
      label: 'hdr-bloom-shader-module',
      code: bloomWgsl,
    });

    this.bgl = device.createBindGroupLayout({
      label: 'hdr-bloom-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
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
          texture: {sampleType: 'float'},
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'unfilterable-float'},
        },
      ],
    });
    const pl = device.createPipelineLayout({
      label: 'hdr-bloom-pl',
      bindGroupLayouts: [this.bgl],
    });

    cache.addRender('bloom-prefilter', device, {
      label: 'bloom-prefilter-render-pipeline',
      layout: pl,
      vertex: {module: mod, entryPoint: 'vs_bloom'},
      fragment: {
        module: mod,
        entryPoint: 'fs_bloom_prefilter',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list'},
    });

    cache.addRender('bloom-downsample', device, {
      label: 'bloom-downsample-render-pipeline',
      layout: pl,
      vertex: {module: mod, entryPoint: 'vs_bloom'},
      fragment: {
        module: mod,
        entryPoint: 'fs_bloom_downsample',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list'},
    });

    cache.addRender('bloom-upsample', device, {
      label: 'bloom-upsample-render-pipeline',
      layout: pl,
      vertex: {module: mod, entryPoint: 'vs_bloom'},
      fragment: {
        module: mod,
        entryPoint: 'fs_bloom_upsample',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: {
                operation: 'add',
                srcFactor: 'one',
                dstFactor: 'one',
              },
              alpha: {
                operation: 'add',
                srcFactor: 'one',
                dstFactor: 'one',
              },
            },
          },
        ],
      },
      primitive: {topology: 'triangle-list'},
    });

    cache.addRender('bloom-composite', device, {
      label: 'bloom-composite-render-pipeline',
      layout: pl,
      vertex: {module: mod, entryPoint: 'vs_bloom'},
      fragment: {
        module: mod,
        entryPoint: 'fs_bloom_composite',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list'},
    });

    this.linearSampler = device.createSampler({
      label: 'hdr-bloom-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.dummyDepthTex = device.createTexture({
      label: 'hdr-bloom-dummy-r32f',
      size: {width: 1, height: 1, depthOrArrayLayers: 1},
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.dummyDepthView = this.dummyDepthTex.createView({
      label: 'hdr-bloom-dummy-r32f-view',
    });
  }

  recreateSizeDependentTargets(
    width: number,
    height: number,
    sceneHdrView: GPUTextureView,
    resolvedDepthView: GPUTextureView,
  ): void {
    for (const tex of this.mipTextures) {
      tex.destroy();
    }
    this.mipTextures = [];
    this.mipViews = [];
    this.downBgs = [];
    this.upBgs = [];

    let w = width;
    let h = height;
    for (let i = 0; i < this.bloomLevels; i++) {
      w = Math.max(1, Math.floor(w / 2));
      h = Math.max(1, Math.floor(h / 2));
      const tex = this.device.createTexture({
        label: `hdr-bloom-mip-${i}`,
        size: {width: w, height: h, depthOrArrayLayers: 1},
        format: 'rgba16float',
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.mipTextures.push(tex);
      this.mipViews.push(tex.createView({label: `hdr-bloom-mip-${i}-view`}));
    }

    const makeBg = (
      label: string,
      srcView: GPUTextureView,
      bloomView: GPUTextureView,
      depthView: GPUTextureView,
    ): GPUBindGroup =>
      this.device.createBindGroup({
        label,
        layout: this.bgl,
        entries: [
          {binding: 0, resource: {buffer: this.frameBuffer}},
          {binding: 1, resource: this.linearSampler},
          {binding: 2, resource: srcView},
          {binding: 3, resource: bloomView},
          {binding: 4, resource: depthView},
        ],
      });

    // Downsample chain: sceneHdr -> mip[0] -> mip[1] -> ... -> mip[N-1]
    this.downBgs.push(
      makeBg(
        'bloom-down-0-bg',
        sceneHdrView,
        sceneHdrView,
        this.dummyDepthView,
      ),
    );
    for (let i = 1; i < this.bloomLevels; i++) {
      this.downBgs.push(
        makeBg(
          `bloom-down-${i}-bg`,
          this.mipViews[i - 1],
          this.mipViews[i - 1],
          this.dummyDepthView,
        ),
      );
    }

    // Upsample chain: mip[i] -> additively blended onto mip[i-1]
    for (let i = this.bloomLevels - 1; i >= 1; i--) {
      this.upBgs.push(
        makeBg(
          `bloom-up-${i}-bg`,
          this.mipViews[i],
          this.mipViews[i],
          this.dummyDepthView,
        ),
      );
    }

    this.compositeBg = makeBg(
      'bloom-composite-bg',
      sceneHdrView,
      this.mipViews[0],
      resolvedDepthView,
    );
  }

  encode(
    encoder: GPUCommandEncoder,
    cache: PipelineCache,
    postBloomHdrView: GPUTextureView,
  ): void {
    if (!this.compositeBg || this.mipViews.length < this.bloomLevels) {
      return;
    }

    // 1. Prefilter + Karis downsample level 0
    {
      const pass = encoder.beginRenderPass({
        label: 'bloom-prefilter-pass',
        colorAttachments: [
          {
            view: this.mipViews[0],
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
      });
      pass.setPipeline(cache.getRender('bloom-prefilter'));
      pass.setBindGroup(0, this.downBgs[0]);
      pass.draw(3);
      pass.end();
    }

    // 2. Downsample levels 1..N-1
    const downPipe = cache.getRender('bloom-downsample');
    for (let i = 1; i < this.bloomLevels; i++) {
      const pass = encoder.beginRenderPass({
        label: `bloom-downsample-mip-${i}-pass`,
        colorAttachments: [
          {
            view: this.mipViews[i],
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
      });
      pass.setPipeline(downPipe);
      pass.setBindGroup(0, this.downBgs[i]);
      pass.draw(3);
      pass.end();
    }

    // 3. Additive tent upsample back up to level 0
    const upPipe = cache.getRender('bloom-upsample');
    let bgIdx = 0;
    for (let i = this.bloomLevels - 1; i >= 1; i--) {
      const pass = encoder.beginRenderPass({
        label: `bloom-upsample-to-mip-${i - 1}-pass`,
        colorAttachments: [
          {
            view: this.mipViews[i - 1],
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
      });
      pass.setPipeline(upPipe);
      pass.setBindGroup(0, this.upBgs[bgIdx++]);
      pass.draw(3);
      pass.end();
    }

    // 4. Composite Scene + Multi-Scale Bloom + Crepuscular Shafts into postBloomHdrView
    {
      const pass = encoder.beginRenderPass({
        label: 'bloom-composite-render-pass',
        colorAttachments: [
          {
            view: postBloomHdrView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: {r: 0, g: 0, b: 0, a: 1},
          },
        ],
      });
      pass.setPipeline(cache.getRender('bloom-composite'));
      pass.setBindGroup(0, this.compositeBg);
      pass.draw(3);
      pass.end();
    }
  }
}
