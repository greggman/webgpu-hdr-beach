/**
 * Pre-tonemap rgba16float HDR texture readback & telemetry module.
 *
 * Because HTMLCanvasElement.toDataURL / toBlob cannot capture HDR pixels, we
 * always render into an offscreen rgba16float HDR texture with COPY_SRC usage
 * and read back raw IEEE-754 half-float pixels directly from the GPU on demand
 * for automated HDR testing and false-color headroom visualization.
 */

export interface HdrFrameStats {
  width: number;
  height: number;
  minLuminance: number;
  p50Luminance: number;
  p95Luminance: number;
  p99Luminance: number;
  maxLuminance: number;
  pctAbove1: number;
  pctAbove2: number;
  pctAbove5: number;
  pctAbove10: number;
  peakRgb: [number, number, number];
  meanRgb: [number, number, number];
}

export interface HdrCaptureResult {
  stats: HdrFrameStats;
  heatmapDataUrl?: string;
}

/**
 * Decodes an IEEE-754 binary16 half-float stored in uint16 to a JS number.
 */
export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? Number.NaN : s ? -Infinity : Infinity;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function align256(n: number): number {
  return (n + 255) & ~255;
}

function falseColorForLuminance(lum: number): [number, number, number] {
  if (lum <= 1.0) {
    const g = Math.max(
      0,
      Math.min(255, Math.round(Math.pow(lum, 1 / 2.2) * 185)),
    );
    return [g, g, g];
  }
  if (lum <= 2.0) {
    const t = lum - 1.0;
    return [
      Math.round(30 * (1 - t)),
      Math.round(180 + 75 * t),
      Math.round(230 + 25 * t),
    ];
  }
  if (lum <= 5.0) {
    const t = (lum - 2.0) / 3.0;
    return [
      Math.round(220 + 35 * t),
      Math.round(235 - 55 * t),
      Math.round(40 * (1 - t)),
    ];
  }
  if (lum <= 15.0) {
    const t = (lum - 5.0) / 10.0;
    return [255, Math.round(140 * (1 - t)), Math.round(40 * t)];
  }
  const t = Math.min(1, Math.log2(lum / 15.0) / 4.0);
  return [255, Math.round(60 * t), Math.round(210 + 45 * t)];
}

export async function captureHdrTexture(
  device: GPUDevice,
  hdrTexture: GPUTexture,
  includeHeatmap = false,
): Promise<HdrCaptureResult> {
  const width = hdrTexture.width;
  const height = hdrTexture.height;
  const bytesPerPixel = 8; // rgba16float = 4 * 2 bytes
  const bytesPerRow = align256(width * bytesPerPixel);
  const bufferSize = bytesPerRow * height;

  const readback = device.createBuffer({
    label: 'hdr-capture-readback-buffer',
    size: bufferSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  try {
    const encoder = device.createCommandEncoder({
      label: 'hdr-capture-copy-encoder',
    });
    encoder.copyTextureToBuffer(
      {texture: hdrTexture},
      {buffer: readback, bytesPerRow, rowsPerImage: height},
      {width, height, depthOrArrayLayers: 1},
    );
    device.queue.submit([encoder.finish()]);

    await readback.mapAsync(GPUMapMode.READ);
    const mapped = new Uint16Array(readback.getMappedRange());
    const u16PerRow = bytesPerRow / 2;
    const totalPixels = width * height;

    // Sample a stride if huge so percentile sorting stays snappy, while still
    // scanning every single pixel for exact min/max/above-threshold counts.
    const sampleStep = Math.max(1, Math.floor(totalPixels / 65536));
    const sampledLums: number[] = [];

    let minLum = Infinity;
    let maxLum = 0;
    let above1 = 0;
    let above2 = 0;
    let above5 = 0;
    let above10 = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let peakRgb: [number, number, number] = [0, 0, 0];

    let heatmapPixels: Uint8ClampedArray | null = null;
    if (includeHeatmap) {
      heatmapPixels = new Uint8ClampedArray(width * height * 4);
    }

    let pixelIdx = 0;
    for (let y = 0; y < height; y++) {
      const rowOff = y * u16PerRow;
      for (let x = 0; x < width; x++) {
        const off = rowOff + x * 4;
        const r = float16ToFloat32(mapped[off]);
        const g = float16ToFloat32(mapped[off + 1]);
        const b = float16ToFloat32(mapped[off + 2]);
        const safeR = Number.isFinite(r) ? Math.max(0, r) : 0;
        const safeG = Number.isFinite(g) ? Math.max(0, g) : 0;
        const safeB = Number.isFinite(b) ? Math.max(0, b) : 0;
        const lum = 0.2126 * safeR + 0.7152 * safeG + 0.0722 * safeB;

        if (lum < minLum) {
          minLum = lum;
        }
        if (lum > maxLum) {
          maxLum = lum;
          peakRgb = [safeR, safeG, safeB];
        }
        if (lum > 1.0) above1++;
        if (lum > 2.0) above2++;
        if (lum > 5.0) above5++;
        if (lum > 10.0) above10++;
        sumR += safeR;
        sumG += safeG;
        sumB += safeB;

        if (pixelIdx % sampleStep === 0) {
          sampledLums.push(lum);
        }

        if (heatmapPixels) {
          const [hr, hg, hb] = falseColorForLuminance(lum);
          const hOff = pixelIdx * 4;
          heatmapPixels[hOff] = hr;
          heatmapPixels[hOff + 1] = hg;
          heatmapPixels[hOff + 2] = hb;
          heatmapPixels[hOff + 3] = 255;
        }
        pixelIdx++;
      }
    }

    readback.unmap();

    sampledLums.sort((a, b) => a - b);
    const quantile = (q: number): number => {
      if (sampledLums.length === 0) return 0;
      const idx = Math.min(
        sampledLums.length - 1,
        Math.floor(q * (sampledLums.length - 1)),
      );
      return sampledLums[idx];
    };

    const stats: HdrFrameStats = {
      width,
      height,
      minLuminance: Number.isFinite(minLum) ? minLum : 0,
      p50Luminance: quantile(0.5),
      p95Luminance: quantile(0.95),
      p99Luminance: quantile(0.99),
      maxLuminance: maxLum,
      pctAbove1: (above1 / totalPixels) * 100,
      pctAbove2: (above2 / totalPixels) * 100,
      pctAbove5: (above5 / totalPixels) * 100,
      pctAbove10: (above10 / totalPixels) * 100,
      peakRgb,
      meanRgb: [sumR / totalPixels, sumG / totalPixels, sumB / totalPixels],
    };

    let heatmapDataUrl: string | undefined;
    if (heatmapPixels) {
      const c = document.createElement('canvas');
      c.width = width;
      c.height = height;
      const ctx2d = c.getContext('2d');
      if (ctx2d) {
        const img = ctx2d.createImageData(width, height);
        img.data.set(heatmapPixels);
        ctx2d.putImageData(img, 0, 0);
        heatmapDataUrl = c.toDataURL('image/png');
      }
    }

    return {stats, heatmapDataUrl};
  } finally {
    readback.destroy();
  }
}
