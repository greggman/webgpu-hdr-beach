/**
 * WebGPU resource-discipline audit & helper utilities.
 *
 * Enforces two core invariants from DESIGN.md:
 * 1. Every WebGPU resource receives an explicit, non-empty label.
 * 2. Zero GPU resources are created inside the steady-state render loop.
 */

export interface ResourceAuditStats {
  totalCreated: number;
  unlabeledCount: number;
  unlabeledMethods: string[];
  renderLoopAllocations: number;
  renderLoopMethods: string[];
}

export class ResourceAuditor {
  private inRenderLoop = false;
  private stats: ResourceAuditStats = {
    totalCreated: 0,
    unlabeledCount: 0,
    unlabeledMethods: [],
    renderLoopAllocations: 0,
    renderLoopMethods: [],
  };

  /**
   * Instruments a GPUDevice's creation methods once at startup so tests can
   * assert 100% labeling and zero render-loop resource creation.
   */
  attach(device: GPUDevice): void {
    const resourceMethods: Array<keyof GPUDevice> = [
      'createBuffer',
      'createTexture',
      'createSampler',
      'createShaderModule',
      'createBindGroupLayout',
      'createPipelineLayout',
      'createBindGroup',
      'createRenderPipeline',
      'createRenderPipelineAsync',
      'createComputePipeline',
      'createComputePipelineAsync',
      'createQuerySet',
    ];

    const record = device as unknown as Record<
      string,
      (...args: unknown[]) => unknown
    >;

    for (const method of resourceMethods) {
      const original = record[method];
      if (typeof original !== 'function') {
        continue;
      }
      record[method] = (...args: unknown[]) => {
        this.stats.totalCreated++;
        const desc = args[0] as {label?: string} | undefined;
        if (
          !desc ||
          typeof desc.label !== 'string' ||
          desc.label.trim() === ''
        ) {
          this.stats.unlabeledCount++;
          if (this.stats.unlabeledMethods.length < 32) {
            this.stats.unlabeledMethods.push(String(method));
          }
        }
        if (this.inRenderLoop) {
          this.stats.renderLoopAllocations++;
          if (this.stats.renderLoopMethods.length < 32) {
            const lbl = desc?.label ?? '(unlabeled)';
            this.stats.renderLoopMethods.push(`${String(method)}:${lbl}`);
          }
        }
        return original.apply(device, args);
      };
    }
  }

  enterRenderLoop(): void {
    this.inRenderLoop = true;
  }

  exitRenderLoop(): void {
    this.inRenderLoop = false;
  }

  getStats(): ResourceAuditStats {
    return {
      ...this.stats,
      unlabeledMethods: [...this.stats.unlabeledMethods],
      renderLoopMethods: [...this.stats.renderLoopMethods],
    };
  }
}

/**
 * Uploads static typed-array data to a GPU buffer using mappedAtCreation
 * (zero extra staging copy, mandatory label).
 */
export function createStaticBuffer(
  device: GPUDevice,
  label: string,
  data: ArrayBufferView,
  usage: GPUBufferUsageFlags,
): GPUBuffer {
  const alignedSize = Math.max(4, (data.byteLength + 3) & ~3);
  const buffer = device.createBuffer({
    label,
    size: alignedSize,
    usage,
    mappedAtCreation: true,
  });
  const dst = new Uint8Array(buffer.getMappedRange());
  dst.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}
