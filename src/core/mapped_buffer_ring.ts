/**
 * Pre-mapped staging buffer ring for CPU -> GPU transfers.
 *
 * Follows WebGPU best practices from DESIGN.md:
 * - Pre-allocates a small ring of MAP_WRITE | COPY_SRC buffers mapped at creation.
 * - During a frame, writes directly into a mapped slot, unmaps it, and encodes
 *   copyBufferToBuffer into GPU-resident destination buffers.
 * - Immediately after queue.submit(), calls mapAsync(GPUMapMode.WRITE) so the
 *   buffer remaps asynchronously in the background and returns to the ready pool.
 */

export interface StagingSlot {
  readonly index: number;
  readonly buffer: GPUBuffer;
  readonly byteSize: number;
  mappedView: ArrayBuffer | null;
}

export class MappedBufferRing {
  private readonly slots: StagingSlot[] = [];
  private readonly ready: StagingSlot[] = [];
  private readonly label: string;
  private destroyed = false;
  private totalCommits = 0;
  private totalRemaps = 0;

  constructor(
    device: GPUDevice,
    label: string,
    byteSize: number,
    ringSize = 4,
  ) {
    this.label = label;
    const alignedSize = Math.max(256, (byteSize + 255) & ~255);
    for (let i = 0; i < ringSize; i++) {
      const buffer = device.createBuffer({
        label: `${label}-slot-${i}`,
        size: alignedSize,
        usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
        mappedAtCreation: true,
      });
      const slot: StagingSlot = {
        index: i,
        buffer,
        byteSize: alignedSize,
        mappedView: buffer.getMappedRange(),
      };
      this.slots.push(slot);
      this.ready.push(slot);
    }
  }

  /**
   * Acquires a pre-mapped slot ready for CPU writes, or null if all slots are
   * currently in flight on the GPU.
   */
  acquire(): StagingSlot | null {
    return this.ready.pop() ?? null;
  }

  /**
   * Unmaps a written slot and encodes a GPU copy into the destination buffer.
   */
  commitCopy(
    slot: StagingSlot,
    encoder: GPUCommandEncoder,
    dstBuffer: GPUBuffer,
    dstOffset: number,
    copyBytes: number,
  ): void {
    slot.mappedView = null;
    slot.buffer.unmap();
    const alignedCopy = (copyBytes + 3) & ~3;
    encoder.copyBufferToBuffer(
      slot.buffer,
      0,
      dstBuffer,
      dstOffset,
      alignedCopy,
    );
    this.totalCommits++;
  }

  /**
   * Schedules asynchronous remapping immediately after queue.submit().
   */
  scheduleRemap(slot: StagingSlot): void {
    slot.buffer
      .mapAsync(GPUMapMode.WRITE)
      .then(() => {
        if (this.destroyed) {
          slot.buffer.unmap();
          return;
        }
        slot.mappedView = slot.buffer.getMappedRange();
        this.totalRemaps++;
        this.ready.push(slot);
      })
      .catch((err: unknown) => {
        if (!this.destroyed) {
          console.error(`Failed to remap staging buffer ${this.label}:`, err);
        }
      });
  }

  getStats(): {
    ringSize: number;
    readyCount: number;
    totalCommits: number;
    totalRemaps: number;
  } {
    return {
      ringSize: this.slots.length,
      readyCount: this.ready.length,
      totalCommits: this.totalCommits,
      totalRemaps: this.totalRemaps,
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const slot of this.slots) {
      slot.mappedView = null;
      slot.buffer.destroy();
    }
    this.slots.length = 0;
    this.ready.length = 0;
  }
}
