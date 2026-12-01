import {createStaticBuffer} from '../core/resource_utils';

export const SHADOW_MAP_SIZE = 4096;

/**
 * Owns the 2-cascade directional shadow map texture array (4096x4096x2 depth32float),
 * per-cascade render target views, comparison sampler, and static cascade-index
 * uniform buffers (zero render-loop allocations).
 */
export class ShadowMapResources {
  readonly texture: GPUTexture;
  readonly arrayView: GPUTextureView;
  readonly layerViews: [GPUTextureView, GPUTextureView];
  readonly comparisonSampler: GPUSampler;
  readonly cascadeUniformBuffers: [GPUBuffer, GPUBuffer];

  constructor(device: GPUDevice) {
    this.texture = device.createTexture({
      label: 'csm-shadow-map-4096x2',
      size: {
        width: SHADOW_MAP_SIZE,
        height: SHADOW_MAP_SIZE,
        depthOrArrayLayers: 2,
      },
      format: 'depth32float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });

    this.arrayView = this.texture.createView({
      label: 'csm-shadow-map-array-view',
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: 2,
    });

    this.layerViews = [
      this.texture.createView({
        label: 'csm-shadow-layer-0-view',
        dimension: '2d',
        baseArrayLayer: 0,
        arrayLayerCount: 1,
      }),
      this.texture.createView({
        label: 'csm-shadow-layer-1-view',
        dimension: '2d',
        baseArrayLayer: 1,
        arrayLayerCount: 1,
      }),
    ];

    this.comparisonSampler = device.createSampler({
      label: 'csm-shadow-comparison-sampler',
      compare: 'less',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.cascadeUniformBuffers = [
      createStaticBuffer(
        device,
        'csm-cascade-0-uniform',
        new Uint32Array([0, 0, 0, 0]),
        GPUBufferUsage.UNIFORM,
      ),
      createStaticBuffer(
        device,
        'csm-cascade-1-uniform',
        new Uint32Array([1, 0, 0, 0]),
        GPUBufferUsage.UNIFORM,
      ),
    ];
  }
}
