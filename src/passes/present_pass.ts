import {PipelineCache} from '../core/pipeline_cache';
import presentWgsl from '../shaders/post/present.wgsl';

export class PresentPass {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly sampler: GPUSampler;
  private bindGroup: GPUBindGroup | null = null;
  private readonly device: GPUDevice;
  private readonly frameBuffer: GPUBuffer;

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    hdrFormat: GPUTextureFormat,
    sdrFormat: GPUTextureFormat,
  ) {
    this.device = device;
    this.frameBuffer = frameBuffer;

    const module = device.createShaderModule({
      label: 'present-shader-module',
      code: presentWgsl,
    });

    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'present-bind-group-layout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: {type: 'uniform'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: {type: 'filtering'},
        },
      ],
    });

    const layout = device.createPipelineLayout({
      label: 'present-pipeline-layout',
      bindGroupLayouts: [this.bindGroupLayout],
    });

    this.sampler = device.createSampler({
      label: 'present-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Compile BOTH HDR and SDR present pipelines asynchronously up front so
    // live monitor HDR <-> SDR switching never creates pipelines in the loop.
    cache.addRender('present-hdr', device, {
      label: 'present-hdr-render-pipeline',
      layout,
      vertex: {module, entryPoint: 'vs_fullscreen'},
      fragment: {
        module,
        entryPoint: 'fs_present_hdr',
        targets: [{format: hdrFormat}],
      },
      primitive: {topology: 'triangle-list'},
    });

    cache.addRender('present-sdr', device, {
      label: 'present-sdr-render-pipeline',
      layout,
      vertex: {module, entryPoint: 'vs_fullscreen'},
      fragment: {
        module,
        entryPoint: 'fs_present_sdr',
        targets: [{format: sdrFormat}],
      },
      primitive: {topology: 'triangle-list'},
    });
  }

  updateSourceTexture(hdrView: GPUTextureView): void {
    this.bindGroup = this.device.createBindGroup({
      label: 'present-bind-group',
      layout: this.bindGroupLayout,
      entries: [
        {binding: 0, resource: {buffer: this.frameBuffer}},
        {binding: 1, resource: hdrView},
        {binding: 2, resource: this.sampler},
      ],
    });
  }

  encode(
    encoder: GPUCommandEncoder,
    cache: PipelineCache,
    swapchainView: GPUTextureView,
    hdrActive: boolean,
  ): void {
    if (!this.bindGroup) {
      throw new Error('PresentPass bind group not initialized.');
    }
    const pipeline = cache.getRender(hdrActive ? 'present-hdr' : 'present-sdr');
    const pass = encoder.beginRenderPass({
      label: hdrActive ? 'present-hdr-render-pass' : 'present-sdr-render-pass',
      colorAttachments: [
        {
          view: swapchainView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 0, g: 0, b: 0, a: 1},
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }
}
