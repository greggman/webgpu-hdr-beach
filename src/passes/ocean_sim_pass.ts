import {PipelineCache} from '../core/pipeline_cache';
import oceanFftWgsl from '../shaders/ocean/ocean_fft.wgsl';

const FFT_SIZE = 256;

/**
 * 100% GPU Compute Spectral Ocean Simulation (256x256 Stockham/Cooley-Tukey IFFT).
 * Outputs periodic displacement (height, chopX, chopZ) and slope/Jacobian
 * whitecap folding maps every frame with zero CPU involvement.
 */
export class OceanSimPass {
  readonly displacementTex: GPUTexture;
  readonly displacementView: GPUTextureView;
  readonly normalFoamTex: GPUTexture;
  readonly normalFoamView: GPUTextureView;

  private readonly h0Tex: GPUTexture;
  private readonly h0View: GPUTextureView;
  private readonly specTex: GPUTexture;
  private readonly specView: GPUTextureView;
  private readonly fftMidTex: GPUTexture;
  private readonly fftMidView: GPUTextureView;

  private readonly bgInit: GPUBindGroup;
  private readonly bgTime: GPUBindGroup;
  private readonly bgHoriz: GPUBindGroup;
  private readonly bgVert: GPUBindGroup;
  private readonly bgNorm: GPUBindGroup;
  private initialized = false;

  constructor(device: GPUDevice, cache: PipelineCache, frameBuffer: GPUBuffer) {
    const mod = device.createShaderModule({
      label: 'ocean-fft-compute-shader-module',
      code: oceanFftWgsl,
    });

    const bgl = device.createBindGroupLayout({
      label: 'ocean-fft-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {type: 'uniform'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: {sampleType: 'float'},
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {access: 'write-only', format: 'rgba16float'},
        },
      ],
    });

    const pl = device.createPipelineLayout({
      label: 'ocean-fft-pl',
      bindGroupLayouts: [bgl],
    });

    const stages: Array<[string, string]> = [
      ['ocean-init-h0', 'cs_init_h0'],
      ['ocean-time-spec', 'cs_time_spectrum'],
      ['ocean-fft-horiz', 'cs_fft_horizontal'],
      ['ocean-fft-vert', 'cs_fft_vertical'],
      ['ocean-normals', 'cs_ocean_normals'],
    ];
    for (const [key, entryPoint] of stages) {
      cache.addCompute(key, device, {
        label: `${key}-compute-pipeline`,
        layout: pl,
        compute: {module: mod, entryPoint},
      });
    }

    const texDesc = (label: string): GPUTextureDescriptor => ({
      label,
      size: {width: FFT_SIZE, height: FFT_SIZE, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    this.h0Tex = device.createTexture(texDesc('ocean-h0-spectrum-256'));
    this.h0View = this.h0Tex.createView({label: 'ocean-h0-spectrum-view'});

    this.specTex = device.createTexture(texDesc('ocean-time-spectrum-256'));
    this.specView = this.specTex.createView({
      label: 'ocean-time-spectrum-view',
    });

    this.fftMidTex = device.createTexture(texDesc('ocean-fft-mid-256'));
    this.fftMidView = this.fftMidTex.createView({label: 'ocean-fft-mid-view'});

    this.displacementTex = device.createTexture(
      texDesc('ocean-displacement-256'),
    );
    this.displacementView = this.displacementTex.createView({
      label: 'ocean-displacement-view',
    });

    this.normalFoamTex = device.createTexture(
      texDesc('ocean-normal-jacobian-256'),
    );
    this.normalFoamView = this.normalFoamTex.createView({
      label: 'ocean-normal-jacobian-view',
    });

    const dummyTex = device.createTexture({
      label: 'ocean-fft-dummy-1x1',
      size: {width: 1, height: 1, depthOrArrayLayers: 1},
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    const dummyView = dummyTex.createView({label: 'ocean-fft-dummy-view'});

    const makeBg = (
      label: string,
      inView: GPUTextureView,
      outView: GPUTextureView,
    ): GPUBindGroup =>
      device.createBindGroup({
        label,
        layout: bgl,
        entries: [
          {binding: 0, resource: {buffer: frameBuffer}},
          {binding: 1, resource: inView},
          {binding: 2, resource: outView},
        ],
      });

    this.bgInit = makeBg('ocean-init-h0-bg', dummyView, this.h0View);
    this.bgTime = makeBg('ocean-time-spec-bg', this.h0View, this.specView);
    this.bgHoriz = makeBg('ocean-fft-horiz-bg', this.specView, this.fftMidView);
    this.bgVert = makeBg(
      'ocean-fft-vert-bg',
      this.fftMidView,
      this.displacementView,
    );
    this.bgNorm = makeBg(
      'ocean-normals-bg',
      this.displacementView,
      this.normalFoamView,
    );
  }

  encodeStartupBake(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    if (this.initialized) {
      return;
    }
    this.initialized = true;
    const pass = encoder.beginComputePass({
      label: 'ocean-init-h0-compute-pass',
    });
    pass.setPipeline(cache.getCompute('ocean-init-h0'));
    pass.setBindGroup(0, this.bgInit);
    pass.dispatchWorkgroups(FFT_SIZE / 8, FFT_SIZE / 8, 1);
    pass.end();
  }

  encodePerFrame(encoder: GPUCommandEncoder, cache: PipelineCache): void {
    const p1 = encoder.beginComputePass({label: 'ocean-time-spec-pass'});
    p1.setPipeline(cache.getCompute('ocean-time-spec'));
    p1.setBindGroup(0, this.bgTime);
    p1.dispatchWorkgroups(FFT_SIZE / 8, FFT_SIZE / 8, 1);
    p1.end();

    const p2 = encoder.beginComputePass({label: 'ocean-fft-horiz-pass'});
    p2.setPipeline(cache.getCompute('ocean-fft-horiz'));
    p2.setBindGroup(0, this.bgHoriz);
    p2.dispatchWorkgroups(1, FFT_SIZE, 1);
    p2.end();

    const p3 = encoder.beginComputePass({label: 'ocean-fft-vert-pass'});
    p3.setPipeline(cache.getCompute('ocean-fft-vert'));
    p3.setBindGroup(0, this.bgVert);
    p3.dispatchWorkgroups(FFT_SIZE, 1, 1);
    p3.end();

    const p4 = encoder.beginComputePass({label: 'ocean-normals-pass'});
    p4.setPipeline(cache.getCompute('ocean-normals'));
    p4.setBindGroup(0, this.bgNorm);
    p4.dispatchWorkgroups(FFT_SIZE / 8, FFT_SIZE / 8, 1);
    p4.end();
  }
}
