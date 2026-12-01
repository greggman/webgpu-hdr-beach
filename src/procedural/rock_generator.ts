import {createStaticBuffer} from '../core/resource_utils';
import {fbm2D, ridgedFbm2D, SeededRng} from '../math/prng';
import {vec3Normalize} from '../math/vec_mat';
import {sampleIslandHeight, shorelineZ} from '../scene/island_geography';

export interface BoulderMeshGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  instanceBuffer: GPUBuffer;
  instanceCount: number;
}

/**
 * Generates an organic weathered volcanic/granite coastal boulder mesh
 * (subdivided icosahedron sculpted with ridged multifractal strata, flattened
 * wave-worn underside, and fluted vertical weathering like Seychelles/Maui rocks).
 */
function buildBoulderGeometry(
  seed: number,
  subdivisions = 3,
): {vertices: Float32Array; indices: Uint32Array} {
  const phi = (1 + Math.sqrt(5)) / 2;
  const rawPos: Array<[number, number, number]> = [
    [-1, phi, 0],
    [1, phi, 0],
    [-1, -phi, 0],
    [1, -phi, 0],
    [0, -1, phi],
    [0, 1, phi],
    [0, -1, -phi],
    [0, 1, -phi],
    [phi, 0, -1],
    [phi, 0, 1],
    [-phi, 0, -1],
    [-phi, 0, 1],
  ].map(p => vec3Normalize(p as [number, number, number]));

  let tris: Array<[number, number, number]> = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
  ];

  const midpointCache = new Map<string, number>();
  const getMid = (a: number, b: number): number => {
    const key = a < b ? `${a}_${b}` : `${b}_${a}`;
    const cached = midpointCache.get(key);
    if (cached !== undefined) return cached;
    const pa = rawPos[a];
    const pb = rawPos[b];
    const mid = vec3Normalize([
      (pa[0] + pb[0]) * 0.5,
      (pa[1] + pb[1]) * 0.5,
      (pa[2] + pb[2]) * 0.5,
    ]);
    const idx = rawPos.length;
    rawPos.push(mid);
    midpointCache.set(key, idx);
    return idx;
  };

  for (let s = 0; s < subdivisions; s++) {
    const next: Array<[number, number, number]> = [];
    for (const [a, b, c] of tris) {
      const ab = getMid(a, b);
      const bc = getMid(b, c);
      const ca = getMid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }

  // Sculpt boulder silhouette with directional planes, vertical flutes & volcanic strata
  const ox = seed * 13.7;
  const oz = seed * 7.3;
  const displaced: Array<[number, number, number]> = rawPos.map(([x, y, z]) => {
    const macro = fbm2D(x * 1.4 + ox, z * 1.4 + y * 1.1 + oz, 4);
    const ridge = ridgedFbm2D(x * 2.1 - ox, y * 2.6 + z * 1.8 + oz, 3);
    const angle = Math.atan2(z, x);
    const flute = Math.sin(angle * 5.0 + macro * 2.4) * 0.08;
    const strata = Math.sin(y * 9.0 + macro * 3.0) * 0.04;
    let r = 0.72 + 0.34 * macro + 0.16 * ridge + flute + strata;
    // Slightly flatten bottom & subtly bevel top for natural grounded look
    let sy = y * 0.78;
    if (sy < -0.35) {
      sy = -0.35 + (sy + 0.35) * 0.45;
      r *= 1.06;
    }
    return [x * r, sy * r, z * r];
  });

  // Compute smooth vertex normals weighted by triangle area
  const normals: Array<[number, number, number]> = displaced.map(() => [
    0, 0, 0,
  ]);
  for (const [a, b, c] of tris) {
    const pa = displaced[a];
    const pb = displaced[b];
    const pc = displaced[c];
    const e1x = pb[0] - pa[0];
    const e1y = pb[1] - pa[1];
    const e1z = pb[2] - pa[2];
    const e2x = pc[0] - pa[0];
    const e2y = pc[1] - pa[1];
    const e2z = pc[2] - pa[2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const idx of [a, b, c]) {
      normals[idx][0] += nx;
      normals[idx][1] += ny;
      normals[idx][2] += nz;
    }
  }

  // Interleaved vertex format: pos.xyz (3) + normal.xyz (3) = 6 floats
  const vertices = new Float32Array(displaced.length * 6);
  for (let i = 0; i < displaced.length; i++) {
    const p = displaced[i];
    const n = vec3Normalize(normals[i]);
    const o = i * 6;
    vertices[o] = p[0];
    vertices[o + 1] = p[1];
    vertices[o + 2] = p[2];
    vertices[o + 3] = n[0];
    vertices[o + 4] = n[1];
    vertices[o + 5] = n[2];
  }

  const indices = new Uint32Array(tris.length * 3);
  for (let i = 0; i < tris.length; i++) {
    indices[i * 3] = tris[i][0];
    indices[i * 3 + 1] = tris[i][1];
    indices[i * 3 + 2] = tris[i][2];
  }
  return {vertices, indices};
}

/**
 * Places hero and scattered coastal boulders organically along the cove flanks,
 * foreground edges (framing the tropical flowers), and shallow turquoise water.
 *
 * Instance layout (8 floats = 32 bytes per boulder):
 *   vec4(posX, posY, posZ, yaw)
 *   vec4(scaleX, scaleY, scaleZ, tintSeed)
 */
export function createCoastalBoulders(device: GPUDevice): BoulderMeshGpu {
  const geom = buildBoulderGeometry(42, 3);
  const rng = new SeededRng(1337);

  const instances: number[] = [];
  const addBoulder = (
    x: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    sinkRatio = 0.32,
  ) => {
    const groundY = sampleIslandHeight(x, z);
    const y = groundY + sy * (0.45 - sinkRatio);
    const yaw = rng.range(0, Math.PI * 2);
    const tint = rng.range(0.0, 1.0);
    instances.push(x, y, z, yaw, sx, sy, sz, tint);
  };

  // 1. Iconic foreground-right beach boulders anchoring the hibiscus & plumeria beds
  addBoulder(11.5, 4.2, 1.85, 1.15, 1.45, 0.36);
  addBoulder(13.2, 5.4, 1.15, 0.78, 1.05, 0.34);
  addBoulder(9.6, 5.8, 0.85, 0.52, 0.75, 0.35);
  addBoulder(26.5, 7.2, 2.5, 1.55, 2.0, 0.38);

  // 2. Dramatic left-cove rocky granite/basalt outcrop jutting into turquoise shallows
  //    (Seychelles Anse Source d'Argent silhouette!)
  const leftOutcrop: Array<[number, number, number, number, number]> = [
    [-21.0, -4.5, 4.6, 3.2, 3.8],
    [-25.5, -8.0, 6.2, 4.4, 5.0],
    [-18.0, -7.2, 2.8, 1.6, 2.5],
    [-15.2, -5.8, 1.7, 0.95, 1.4],
    [-29.0, -13.5, 5.4, 3.8, 4.8],
    [-22.5, -14.2, 3.2, 1.9, 2.9],
    [-34.0, -18.5, 7.8, 5.2, 6.2],
    [-12.8, -11.5, 1.9, 1.05, 1.7], // Half-submerged tidal rock for foam collision!
    [-8.5, -13.8, 1.35, 0.72, 1.2],
  ];
  for (const [x, z, sx, sy, sz] of leftOutcrop) {
    addBoulder(x, z, sx, sy, sz, 0.32);
  }

  // 3. Far-right headland boulders (adds depth & sunrise framing)
  const rightOutcrop: Array<[number, number, number, number, number]> = [
    [35.0, -5.5, 4.8, 3.1, 4.2],
    [40.5, -11.0, 6.5, 4.3, 5.4],
    [31.5, -8.5, 2.4, 1.35, 2.1],
    [47.0, -18.0, 7.2, 4.8, 6.0],
    [28.5, -12.5, 1.65, 0.88, 1.45],
  ];
  for (const [x, z, sx, sy, sz] of rightOutcrop) {
    addBoulder(x, z, sx, sy, sz, 0.34);
  }

  // 4. Natural scatter of smaller weathered beach & shallow-lagoon rocks
  for (let i = 0; i < 38; i++) {
    const clusterLeft = i < 22;
    const x = clusterLeft ? rng.range(-48, -9) : rng.range(10, 56);
    const zBase = shorelineZ(x);
    const z = zBase + rng.range(-10, 14);
    const s = rng.range(0.45, 2.1);
    addBoulder(
      x,
      z,
      s * rng.range(0.85, 1.35),
      s * rng.range(0.55, 0.92),
      s * rng.range(0.85, 1.25),
      0.38,
    );
  }

  const instanceData = new Float32Array(instances);
  const instanceCount = instances.length / 8;

  const vertexBuffer = createStaticBuffer(
    device,
    'coastal-boulders-vertex-buffer',
    geom.vertices,
    GPUBufferUsage.VERTEX,
  );
  const indexBuffer = createStaticBuffer(
    device,
    'coastal-boulders-index-buffer',
    geom.indices,
    GPUBufferUsage.INDEX,
  );
  const instanceBuffer = createStaticBuffer(
    device,
    'coastal-boulders-instance-buffer',
    instanceData,
    GPUBufferUsage.VERTEX,
  );

  return {
    vertexBuffer,
    indexBuffer,
    indexCount: geom.indices.length,
    instanceBuffer,
    instanceCount,
  };
}
