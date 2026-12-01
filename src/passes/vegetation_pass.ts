import {PipelineCache} from '../core/pipeline_cache';
import {
  createTropicalFlowersAndFoliage,
  TropicalVegetationGpu,
} from '../procedural/flower_generator';
import {createCoconutPalms, PalmMeshesGpu} from '../procedural/palm_generator';
import {BoulderFootprint} from '../procedural/rock_generator';
import {ProceduralWorldTextures} from '../procedural/textures_gpu';
import flowersWgsl from '../shaders/vegetation/flowers.wgsl';
import palmWgsl from '../shaders/vegetation/palm.wgsl';
import vegShadowWgsl from '../shaders/vegetation/veg_shadow.wgsl';
import {AtmospherePass} from './atmosphere_pass';
import {ShadowMapResources} from './shadow_pass';

export class VegetationPass {
  readonly palms: PalmMeshesGpu;
  readonly flowers: TropicalVegetationGpu;

  private readonly palmBg: GPUBindGroup;
  private readonly flowerBg: GPUBindGroup;
  private readonly shadowBgs: [GPUBindGroup, GPUBindGroup];

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    worldTextures: ProceduralWorldTextures,
    atmosphere: AtmospherePass,
    shadows: ShadowMapResources,
    sceneSampleCount: number,
    boulderFootprints: BoulderFootprint[],
  ) {
    // 1. Shader modules & layouts first -> kick off async pipelines immediately
    const palmMod = device.createShaderModule({
      label: 'palm-shader-module',
      code: palmWgsl,
    });
    const flowerMod = device.createShaderModule({
      label: 'flowers-shader-module',
      code: flowersWgsl,
    });
    const shadowMod = device.createShaderModule({
      label: 'veg-shadow-shader-module',
      code: vegShadowWgsl,
    });

    const palmBgl = device.createBindGroupLayout({
      label: 'palm-main-bgl',
      entries: [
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
          sampler: {type: 'comparison'},
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {sampleType: 'float'},
        },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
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
          texture: {sampleType: 'depth', viewDimension: '2d-array'},
        },
      ],
    });
    const palmPl = device.createPipelineLayout({
      label: 'palm-main-pl',
      bindGroupLayouts: [palmBgl],
    });

    const flowerBgl = device.createBindGroupLayout({
      label: 'flowers-main-bgl',
      entries: [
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
          sampler: {type: 'comparison'},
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
          texture: {sampleType: 'depth', viewDimension: '2d-array'},
        },
      ],
    });
    const flowerPl = device.createPipelineLayout({
      label: 'flowers-main-pl',
      bindGroupLayouts: [flowerBgl],
    });

    const shadowBgl = device.createBindGroupLayout({
      label: 'veg-shadow-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: {type: 'uniform'},
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: {type: 'uniform'},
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
      ],
    });
    const shadowPl = device.createPipelineLayout({
      label: 'veg-shadow-pl',
      bindGroupLayouts: [shadowBgl],
    });

    const palmVbLayout: GPUVertexBufferLayout = {
      arrayStride: 48,
      attributes: [
        {shaderLocation: 0, offset: 0, format: 'float32x3'},
        {shaderLocation: 1, offset: 12, format: 'float32x3'},
        {shaderLocation: 2, offset: 24, format: 'float32x2'},
        {shaderLocation: 3, offset: 32, format: 'float32x4'},
      ],
    };

    const flowerVbLayout: GPUVertexBufferLayout = {
      arrayStride: 64,
      attributes: [
        {shaderLocation: 0, offset: 0, format: 'float32x3'},
        {shaderLocation: 1, offset: 12, format: 'float32x3'},
        {shaderLocation: 2, offset: 24, format: 'float32x4'},
        {shaderLocation: 3, offset: 40, format: 'float32x4'},
        {shaderLocation: 4, offset: 56, format: 'float32x2'},
      ],
    };

    // Main 4x MSAA pipelines
    cache.addRender('palm-wood-main', device, {
      label: 'palm-wood-main-render-pipeline',
      layout: palmPl,
      vertex: {
        module: palmMod,
        entryPoint: 'vs_palm_wood',
        buffers: [palmVbLayout],
      },
      fragment: {
        module: palmMod,
        entryPoint: 'fs_palm_wood',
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

    cache.addRender('palm-frond-main', device, {
      label: 'palm-frond-main-render-pipeline',
      layout: palmPl,
      vertex: {
        module: palmMod,
        entryPoint: 'vs_palm_frond',
        buffers: [palmVbLayout],
      },
      fragment: {
        module: palmMod,
        entryPoint: 'fs_palm_frond',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {
        count: sceneSampleCount,
        alphaToCoverageEnabled: sceneSampleCount > 1,
      },
    });

    cache.addRender('flowers-main', device, {
      label: 'flowers-main-render-pipeline',
      layout: flowerPl,
      vertex: {
        module: flowerMod,
        entryPoint: 'vs_flower',
        buffers: [flowerVbLayout],
      },
      fragment: {
        module: flowerMod,
        entryPoint: 'fs_flower',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {count: sceneSampleCount},
    });

    // Planar reflection 1x pipelines (reflView uses right-handed lookAt -> cullMode: 'back'!)
    cache.addRender('palm-wood-refl', device, {
      label: 'palm-wood-refl-render-pipeline',
      layout: palmPl,
      vertex: {
        module: palmMod,
        entryPoint: 'vs_palm_wood_refl',
        buffers: [palmVbLayout],
      },
      fragment: {
        module: palmMod,
        entryPoint: 'fs_palm_wood',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {count: 1},
    });

    cache.addRender('palm-frond-refl', device, {
      label: 'palm-frond-refl-render-pipeline',
      layout: palmPl,
      vertex: {
        module: palmMod,
        entryPoint: 'vs_palm_frond_refl',
        buffers: [palmVbLayout],
      },
      fragment: {
        module: palmMod,
        entryPoint: 'fs_palm_frond',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {count: 1},
    });

    cache.addRender('flowers-refl', device, {
      label: 'flowers-refl-render-pipeline',
      layout: flowerPl,
      vertex: {
        module: flowerMod,
        entryPoint: 'vs_flower_refl',
        buffers: [flowerVbLayout],
      },
      fragment: {
        module: flowerMod,
        entryPoint: 'fs_flower',
        targets: [{format: 'rgba16float'}],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      multisample: {count: 1},
    });

    // Shadow depth pipelines (with alpha-tested frond shadow cutout!)
    cache.addRender('palm-wood-shadow', device, {
      label: 'palm-wood-shadow-render-pipeline',
      layout: shadowPl,
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_palm_wood_shadow',
        buffers: [palmVbLayout],
      },
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      },
    });

    cache.addRender('palm-frond-shadow', device, {
      label: 'palm-frond-shadow-render-pipeline',
      layout: shadowPl,
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_palm_frond_shadow',
        buffers: [palmVbLayout],
      },
      fragment: {
        module: shadowMod,
        entryPoint: 'fs_palm_frond_shadow',
        targets: [],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      },
    });

    cache.addRender('flowers-shadow', device, {
      label: 'flowers-shadow-render-pipeline',
      layout: shadowPl,
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_flower_shadow',
        buffers: [flowerVbLayout],
      },
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      },
    });

    // 2. While pipelines compile asynchronously, build all palms & grounded tropical flora
    this.palms = createCoconutPalms(device, boulderFootprints);
    this.flowers = createTropicalFlowersAndFoliage(device, boulderFootprints);

    this.palmBg = device.createBindGroup({
      label: 'palm-main-bg',
      layout: palmBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: worldTextures.clampSampler},
        {binding: 2, resource: worldTextures.repeatSampler},
        {binding: 3, resource: shadows.comparisonSampler},
        {binding: 4, resource: worldTextures.palmBarkView},
        {binding: 5, resource: worldTextures.palmFrondAlbedoView},
        {binding: 6, resource: worldTextures.palmFrondNormalView},
        {binding: 7, resource: atmosphere.skyViewView},
        {binding: 8, resource: atmosphere.skyReflView},
        {binding: 9, resource: shadows.arrayView},
      ],
    });

    this.flowerBg = device.createBindGroup({
      label: 'flowers-main-bg',
      layout: flowerBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: worldTextures.clampSampler},
        {binding: 2, resource: shadows.comparisonSampler},
        {binding: 3, resource: atmosphere.skyViewView},
        {binding: 4, resource: atmosphere.skyReflView},
        {binding: 5, resource: shadows.arrayView},
      ],
    });

    this.shadowBgs = [0, 1].map(cascade =>
      device.createBindGroup({
        label: `veg-shadow-c${cascade}-bg`,
        layout: shadowBgl,
        entries: [
          {binding: 0, resource: {buffer: frameBuffer}},
          {
            binding: 1,
            resource: {buffer: shadows.cascadeUniformBuffers[cascade]},
          },
          {binding: 2, resource: worldTextures.clampSampler},
          {binding: 3, resource: worldTextures.palmFrondAlbedoView},
        ],
      }),
    ) as [GPUBindGroup, GPUBindGroup];
  }

  encodeShadowCascade(
    pass: GPURenderPassEncoder,
    cache: PipelineCache,
    cascade: 0 | 1,
  ): void {
    pass.setBindGroup(0, this.shadowBgs[cascade]);

    pass.setPipeline(cache.getRender('palm-wood-shadow'));
    pass.setVertexBuffer(0, this.palms.woodVertexBuffer);
    pass.setIndexBuffer(this.palms.woodIndexBuffer, 'uint32');
    pass.drawIndexed(this.palms.woodIndexCount);

    pass.setPipeline(cache.getRender('palm-frond-shadow'));
    pass.setVertexBuffer(0, this.palms.frondVertexBuffer);
    pass.setIndexBuffer(this.palms.frondIndexBuffer, 'uint32');
    pass.drawIndexed(this.palms.frondIndexCount);

    // Cast crisp shadows from flowers, shrubs AND hillside rainforest canopy trees in both cascades!
    pass.setPipeline(cache.getRender('flowers-shadow'));
    pass.setVertexBuffer(0, this.flowers.vertexBuffer);
    pass.setIndexBuffer(this.flowers.indexBuffer, 'uint32');
    pass.drawIndexed(this.flowers.indexCount);
  }

  encodeMainInPass(
    pass: GPURenderPassEncoder,
    cache: PipelineCache,
    reflection = false,
  ): void {
    pass.setBindGroup(0, this.palmBg);

    pass.setPipeline(
      cache.getRender(reflection ? 'palm-wood-refl' : 'palm-wood-main'),
    );
    pass.setVertexBuffer(0, this.palms.woodVertexBuffer);
    pass.setIndexBuffer(this.palms.woodIndexBuffer, 'uint32');
    pass.drawIndexed(this.palms.woodIndexCount);

    pass.setPipeline(
      cache.getRender(reflection ? 'palm-frond-refl' : 'palm-frond-main'),
    );
    pass.setVertexBuffer(0, this.palms.frondVertexBuffer);
    pass.setIndexBuffer(this.palms.frondIndexBuffer, 'uint32');
    pass.drawIndexed(this.palms.frondIndexCount);

    pass.setBindGroup(0, this.flowerBg);
    pass.setPipeline(
      cache.getRender(reflection ? 'flowers-refl' : 'flowers-main'),
    );
    pass.setVertexBuffer(0, this.flowers.vertexBuffer);
    pass.setIndexBuffer(this.flowers.indexBuffer, 'uint32');
    pass.drawIndexed(this.flowers.indexCount);
  }
}
