/**
 * Asynchronous pipeline compilation manager.
 *
 * Allows kicking off all createRenderPipelineAsync / createComputePipelineAsync
 * calls as early as possible during initialization, performing CPU procedural
 * generation & GPU resource setup while shaders compile in parallel, and
 * awaiting readiness once before the first frame.
 */

export class PipelineCache {
  private readonly renderPromises = new Map<
    string,
    Promise<GPURenderPipeline>
  >();
  private readonly computePromises = new Map<
    string,
    Promise<GPUComputePipeline>
  >();
  private readonly renderPipelines = new Map<string, GPURenderPipeline>();
  private readonly computePipelines = new Map<string, GPUComputePipeline>();

  addRender(
    key: string,
    device: GPUDevice,
    descriptor: GPURenderPipelineDescriptor,
  ): void {
    if (!descriptor.label) {
      throw new Error(`Render pipeline "${key}" is missing a label.`);
    }
    this.renderPromises.set(key, device.createRenderPipelineAsync(descriptor));
  }

  addCompute(
    key: string,
    device: GPUDevice,
    descriptor: GPUComputePipelineDescriptor,
  ): void {
    if (!descriptor.label) {
      throw new Error(`Compute pipeline "${key}" is missing a label.`);
    }
    this.computePromises.set(
      key,
      device.createComputePipelineAsync(descriptor),
    );
  }

  async waitAll(): Promise<void> {
    const renderEntries = [...this.renderPromises.entries()];
    const computeEntries = [...this.computePromises.entries()];
    const [renders, computes] = await Promise.all([
      Promise.all(renderEntries.map(([, p]) => p)),
      Promise.all(computeEntries.map(([, p]) => p)),
    ]);
    for (let i = 0; i < renderEntries.length; i++) {
      this.renderPipelines.set(renderEntries[i][0], renders[i]);
    }
    for (let i = 0; i < computeEntries.length; i++) {
      this.computePipelines.set(computeEntries[i][0], computes[i]);
    }
    this.renderPromises.clear();
    this.computePromises.clear();
  }

  getRender(key: string): GPURenderPipeline {
    const p = this.renderPipelines.get(key);
    if (!p) {
      throw new Error(`Render pipeline "${key}" is not compiled yet.`);
    }
    return p;
  }

  getCompute(key: string): GPUComputePipeline {
    const p = this.computePipelines.get(key);
    if (!p) {
      throw new Error(`Compute pipeline "${key}" is not compiled yet.`);
    }
    return p;
  }
}
