import {PipelineCache} from '../core/pipeline_cache';
import {
  BoulderMeshGpu,
  createCoastalBoulders,
} from '../procedural/rock_generator';
import {createTerrainMesh, TerrainMeshGpu} from '../procedural/terrain_mesh';
import {ProceduralWorldTextures} from '../procedural/textures_gpu';
import bouldersWgsl from '../shaders/terrain/boulders.wgsl';
import shadowWgsl from '../shaders/terrain/shadow.wgsl';
import terrainWgsl from '../shaders/terrain/terrain.wgsl';
import {AtmospherePass} from './atmosphere_pass';
import {ShadowMapResources} from './shadow_pass';

export class TerrainPass {
  readonly terrainMesh: TerrainMeshGpu;
  readonly boulders: BoulderMeshGpu;

  private readonly mainBg: GPUBindGroup;
  private readonly shadowBgs: [GPUBindGroup, GPUBindGroup];

  constructor(
    device: GPUDevice,
    cache: PipelineCache,
    frameBuffer: GPUBuffer,
    worldTextures: ProceduralWorldTextures,
    atmosphere: AtmospherePass,
    shadows: ShadowMapResources,
    sceneSampleCount: number,
    terrainGridRes = 256,
    boulderSubdivisions = 3,
  ) {
    // 1. Shader modules & layouts first -> kick off async pipelines immediately
    const terrainMod = device.createShaderModule({
      label: 'terrain-shader-module',
      code: terrainWgsl,
    });
    const boulderMod = device.createShaderModule({
      label: 'boulders-shader-module',
      code: bouldersWgsl,
    });
    const shadowMod = device.createShaderModule({
      label: 'terrain-boulder-shadow-shader-module',
      code: shadowWgsl,
    });

    const mainBgl = device.createBindGroupLayout({
      label: 'terrain-main-bgl',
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
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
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
    const mainPl = device.createPipelineLayout({
      label: 'terrain-main-pl',
      bindGroupLayouts: [mainBgl],
    });

    const terrainShadowBgl = device.createBindGroupLayout({
      label: 'terrain-shadow-bgl',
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
          visibility: GPUShaderStage.VERTEX,
          sampler: {type: 'filtering'},
        },
        {
          binding: 3,
          visibility: GPUShaderStage.VERTEX,
          texture: {sampleType: 'float'},
        },
      ],
    });
    const terrainShadowPl = device.createPipelineLayout({
      label: 'terrain-shadow-pl',
      bindGroupLayouts: [terrainShadowBgl],
    });

    const terrainVbLayout: GPUVertexBufferLayout = {
      arrayStride: 8,
      attributes: [{shaderLocation: 0, offset: 0, format: 'float32x2'}],
    };

    const boulderVbLayouts: GPUVertexBufferLayout[] = [
      {
        arrayStride: 24,
        stepMode: 'vertex',
        attributes: [
          {shaderLocation: 0, offset: 0, format: 'float32x3'},
          {shaderLocation: 1, offset: 12, format: 'float32x3'},
        ],
      },
      {
        arrayStride: 32,
        stepMode: 'instance',
        attributes: [
          {shaderLocation: 2, offset: 0, format: 'float32x4'},
          {shaderLocation: 3, offset: 16, format: 'float32x4'},
        ],
      },
    ];

    // Main 4x MSAA pipelines
    cache.addRender('terrain-main', device, {
      label: 'terrain-main-render-pipeline',
      layout: mainPl,
      vertex: {
        module: terrainMod,
        entryPoint: 'vs_terrain',
        buffers: [terrainVbLayout],
      },
      fragment: {
        module: terrainMod,
        entryPoint: 'fs_terrain',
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

    cache.addRender('boulders-main', device, {
      label: 'boulders-main-render-pipeline',
      layout: mainPl,
      vertex: {
        module: boulderMod,
        entryPoint: 'vs_boulder',
        buffers: boulderVbLayouts,
      },
      fragment: {
        module: boulderMod,
        entryPoint: 'fs_boulder',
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

    // Planar reflection 1x pipelines (reflView uses right-handed lookAt with det=+1 -> cullMode: 'back'!)
    // Uses dedicated lightweight fs_terrain_refl (~15x faster than full fs_terrain!)
    cache.addRender('terrain-refl', device, {
      label: 'terrain-refl-render-pipeline',
      layout: mainPl,
      vertex: {
        module: terrainMod,
        entryPoint: 'vs_terrain_refl',
        buffers: [terrainVbLayout],
      },
      fragment: {
        module: terrainMod,
        entryPoint: 'fs_terrain_refl',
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

    cache.addRender('boulders-refl', device, {
      label: 'boulders-refl-render-pipeline',
      layout: mainPl,
      vertex: {
        module: boulderMod,
        entryPoint: 'vs_boulder_refl',
        buffers: boulderVbLayouts,
      },
      fragment: {
        module: boulderMod,
        entryPoint: 'fs_boulder',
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

    // Shadow depth-only pipelines
    cache.addRender('terrain-shadow', device, {
      label: 'terrain-shadow-render-pipeline',
      layout: terrainShadowPl,
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_terrain_shadow',
        buffers: [terrainVbLayout],
      },
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 4,
        depthBiasSlopeScale: 3.0,
      },
    });

    cache.addRender('boulders-shadow', device, {
      label: 'boulders-shadow-render-pipeline',
      layout: terrainShadowPl,
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_boulder_shadow',
        buffers: boulderVbLayouts,
      },
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 4,
        depthBiasSlopeScale: 3.0,
      },
    });

    // 2. While pipelines compile asynchronously, build procedural terrain & boulders on CPU
    this.terrainMesh = createTerrainMesh(device, terrainGridRes);
    this.boulders = createCoastalBoulders(device, boulderSubdivisions);

    this.mainBg = device.createBindGroup({
      label: 'terrain-main-bg',
      layout: mainBgl,
      entries: [
        {binding: 0, resource: {buffer: frameBuffer}},
        {binding: 1, resource: worldTextures.clampSampler},
        {binding: 2, resource: worldTextures.repeatSampler},
        {binding: 3, resource: shadows.comparisonSampler},
        {binding: 4, resource: worldTextures.heightfieldView},
        {binding: 5, resource: worldTextures.sandPbrView},
        {binding: 6, resource: worldTextures.rockPbrView},
        {binding: 7, resource: atmosphere.skyViewView},
        {binding: 8, resource: atmosphere.skyReflView},
        {binding: 9, resource: shadows.arrayView},
      ],
    });

    this.shadowBgs = [0, 1].map(cascade =>
      device.createBindGroup({
        label: `terrain-shadow-c${cascade}-bg`,
        layout: terrainShadowBgl,
        entries: [
          {binding: 0, resource: {buffer: frameBuffer}},
          {
            binding: 1,
            resource: {buffer: shadows.cascadeUniformBuffers[cascade]},
          },
          {binding: 2, resource: worldTextures.clampSampler},
          {binding: 3, resource: worldTextures.heightfieldView},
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

    pass.setPipeline(cache.getRender('terrain-shadow'));
    pass.setVertexBuffer(0, this.terrainMesh.vertexBuffer);
    pass.setIndexBuffer(this.terrainMesh.indexBuffer, 'uint32');
    pass.drawIndexed(this.terrainMesh.indexCount);

    pass.setPipeline(cache.getRender('boulders-shadow'));
    pass.setVertexBuffer(0, this.boulders.vertexBuffer);
    pass.setVertexBuffer(1, this.boulders.instanceBuffer);
    pass.setIndexBuffer(this.boulders.indexBuffer, 'uint32');
    pass.drawIndexed(this.boulders.indexCount, this.boulders.instanceCount);
  }

  encodeMainInPass(
    pass: GPURenderPassEncoder,
    cache: PipelineCache,
    reflection = false,
  ): void {
    pass.setBindGroup(0, this.mainBg);

    pass.setPipeline(
      cache.getRender(reflection ? 'terrain-refl' : 'terrain-main'),
    );
    pass.setVertexBuffer(0, this.terrainMesh.vertexBuffer);
    pass.setIndexBuffer(this.terrainMesh.indexBuffer, 'uint32');
    pass.drawIndexed(this.terrainMesh.indexCount);

    pass.setPipeline(
      cache.getRender(reflection ? 'boulders-refl' : 'boulders-main'),
    );
    pass.setVertexBuffer(0, this.boulders.vertexBuffer);
    pass.setVertexBuffer(1, this.boulders.instanceBuffer);
    pass.setIndexBuffer(this.boulders.indexBuffer, 'uint32');
    pass.drawIndexed(this.boulders.indexCount, this.boulders.instanceCount);
  }
}
