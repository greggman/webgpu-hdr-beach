import {createStaticBuffer} from '../core/resource_utils';
import {
  TERRAIN_MAX_X,
  TERRAIN_MAX_Z,
  TERRAIN_MIN_X,
  TERRAIN_MIN_Z,
} from '../scene/island_geography';

export interface TerrainMeshGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

/**
 * Generates an adaptive-density single-draw terrain & seabed mesh covering
 * [-750..+750] in X and [-1250..+250] in Z.
 *
 * Uses a smooth sinh concentration around the foreground beach cove (x=0, z=0)
 * so the shoreline and beach enjoy crisp sub-meter vertex spacing while
 * seamless expansion reaches the distant volcanic mountain peaks with zero
 * LOD cracks.
 */
function warpCoord(
  t: number,
  focus: number,
  minVal: number,
  maxVal: number,
  strength: number,
): number {
  const s = t * 2 - 1; // [-1, +1]
  const w = Math.sinh(s * strength) / Math.sinh(strength); // [-1, +1], dense near 0
  if (w >= 0) {
    return focus + w * (maxVal - focus);
  }
  return focus + w * (focus - minVal);
}

export function createTerrainMesh(
  device: GPUDevice,
  gridRes = 512,
): TerrainMeshGpu {
  const vertsPerSide = gridRes + 1;
  const vertexCount = vertsPerSide * vertsPerSide;
  // Each vertex stores (worldX, worldZ) — elevation & normals are fetched on GPU
  const positions = new Float32Array(vertexCount * 2);

  let vIdx = 0;
  for (let iz = 0; iz < vertsPerSide; iz++) {
    const tz = iz / gridRes;
    const wz = warpCoord(tz, 0.0, TERRAIN_MIN_Z, TERRAIN_MAX_Z, 1.85);
    for (let ix = 0; ix < vertsPerSide; ix++) {
      const tx = ix / gridRes;
      const wx = warpCoord(tx, 5.0, TERRAIN_MIN_X, TERRAIN_MAX_X, 1.8);
      positions[vIdx++] = wx;
      positions[vIdx++] = wz;
    }
  }

  const indexCount = gridRes * gridRes * 6;
  const indices = new Uint32Array(indexCount);
  let iIdx = 0;
  for (let iz = 0; iz < gridRes; iz++) {
    for (let ix = 0; ix < gridRes; ix++) {
      const a = iz * vertsPerSide + ix;
      const b = a + 1;
      const c = a + vertsPerSide;
      const d = c + 1;
      // Alternating checkerboard diagonals eliminate directional diagonal sawtooth stair-stepping on steep mountain cliffs!
      if (((ix + iz) & 1) === 0) {
        indices[iIdx++] = a;
        indices[iIdx++] = c;
        indices[iIdx++] = b;
        indices[iIdx++] = b;
        indices[iIdx++] = c;
        indices[iIdx++] = d;
      } else {
        indices[iIdx++] = a;
        indices[iIdx++] = c;
        indices[iIdx++] = d;
        indices[iIdx++] = a;
        indices[iIdx++] = d;
        indices[iIdx++] = b;
      }
    }
  }

  const vertexBuffer = createStaticBuffer(
    device,
    'terrain-adaptive-vertex-buffer',
    positions,
    GPUBufferUsage.VERTEX,
  );
  const indexBuffer = createStaticBuffer(
    device,
    'terrain-adaptive-index-buffer',
    indices,
    GPUBufferUsage.INDEX,
  );

  return {vertexBuffer, indexBuffer, indexCount};
}
