import {createStaticBuffer} from '../core/resource_utils';
import {fbm2D, ridgedFbm2D, SeededRng} from '../math/prng';
import {vec3Dot, vec3Normalize} from '../math/vec_mat';
import {sampleIslandHeight, shorelineZ} from '../scene/island_geography';

export interface BoulderFootprint {
  x: number;
  z: number;
  radius: number;
}

export interface BoulderMeshGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  instanceBuffer: GPUBuffer;
  instanceCount: number;
  footprints: BoulderFootprint[];
}

/**
 * Generates sharp, stratified volcanic basalt / weathered coastal granite
 * boulder geometry (subdivision 4 icosphere sculpted with planar fracture
 * cleavage planes, stepped basalt strata, and ridged crags — eliminating smooth
 * Play-Doh clay silhouettes).
 */
function buildFracturedBoulderGeometry(
  seed: number,
  subdivisions = 4,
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

  // Generate 22 sharp volcanic basalt cleavage planes + stepped horizontal shelf fractures (ZERO clay pillows!)
  const rng = new SeededRng(seed * 997 + 17);
  const planes: Array<{n: [number, number, number]; d: number}> = [];
  for (let i = 0; i < 22; i++) {
    const isShelf = i < 5;
    const n = vec3Normalize(
      isShelf
        ? [rng.range(-0.35, 0.35), rng.range(0.75, 1.0), rng.range(-0.35, 0.35)]
        : [rng.range(-1, 1), rng.range(-0.4, 0.85), rng.range(-1, 1)],
    );
    planes.push({
      n,
      d: isShelf ? rng.range(0.64, 0.86) : rng.range(0.66, 0.92),
    });
  }

  const ox = seed * 13.7;
  const oz = seed * 7.3;
  const displaced: Array<[number, number, number]> = rawPos.map(([x, y, z]) => {
    // 1. Razor-crisp angular planar cleavage facets with tight volcanic edges (k = 0.012!)
    let r = 1.18;
    for (const pl of planes) {
      const proj = vec3Dot([x, y, z], pl.n);
      if (proj > 0.14) {
        const planeR = pl.d / proj;
        const k = 0.012;
        const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (planeR - r)) / k));
        r = planeR * (1 - h) + r * h - k * h * (1 - h);
      }
    }

    // 2. Stepped horizontal volcanic basalt strata ledges + angular fractured ridges
    const strataStep = Math.sin(y * 9.5 + x * 2.1 + oz) * 0.032;
    const macro = fbm2D(x * 2.1 + ox, z * 2.1 + y * 1.6 + oz, 4);
    const crag = ridgedFbm2D(x * 4.2 - ox, y * 3.8 + z * 3.4 + oz, 4);
    const micro = ridgedFbm2D(x * 8.4 + oz, z * 8.4 - y * 6.5 + ox, 3);
    r =
      r *
      (0.8 + 0.25 * crag + 0.09 * micro + 0.08 * (macro - 0.5) + strataStep);

    // 3. Smooth C-infinity flared grounding skirt (ZERO discontinuous step / ZERO folded normals!)
    const baseT = Math.max(0, Math.min(1, (-y - 0.15) / 0.85));
    const smoothBase = baseT * baseT * (3 - 2 * baseT);
    const radialFlare = 1.0 + 0.16 * smoothBase;
    const sy = y * (0.74 - 0.16 * smoothBase);

    return [x * r * radialFlare, sy * r, z * r * radialFlare];
  });

  // Compute crisp area-weighted vertex normals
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
 * Places hero and scattered fractured coastal basalt/granite boulders and
 * returns their exact 2D footprints so botanical placement never clips a rock.
 */
export function createCoastalBoulders(device: GPUDevice): BoulderMeshGpu {
  const geom = buildFracturedBoulderGeometry(42, 4);
  const rng = new SeededRng(1337);

  const instances: number[] = [];
  const footprints: BoulderFootprint[] = [];

  const addBoulder = (
    x: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    sinkRatio = 0.34,
  ) => {
    const groundY = sampleIslandHeight(x, z);
    const y = groundY + sy * (0.42 - sinkRatio);
    const yaw = rng.range(0, Math.PI * 2);
    const tint = rng.range(0.0, 1.0);
    instances.push(x, y, z, yaw, sx, sy, sz, tint);
    footprints.push({x, z, radius: Math.max(sx, sz) * 1.15});
  };

  // 1. Foreground-right fractured basalt boulders + deeply embedded coastal cobbles framing the botanical bed
  //    (Shifted slightly left so bright turquoise lagoon opens cleanly behind hero Bird-of-Paradise in 02 & 04!)
  addBoulder(9.2, 4.4, 1.72, 1.05, 1.38, 0.52);
  addBoulder(11.1, 5.4, 0.92, 0.52, 0.84, 0.58);
  addBoulder(8.2, 5.4, 0.78, 0.44, 0.7, 0.66);
  addBoulder(26.8, 7.6, 2.45, 1.52, 1.95, 0.56);
  // Natural deeply buried basalt cobbles anchoring hero boulders smoothly into coral sand (ZERO pasted cutout rocks!)
  const cobbles: Array<[number, number, number]> = [
    [9.4, 5.1, 0.34],
    [11.3, 4.9, 0.28],
    [11.6, 5.5, 0.22],
    [12.8, 6.2, 0.32],
    [13.1, 5.5, 0.19],
    [9.6, 5.3, 0.24],
    [10.9, 3.7, 0.26],
    [12.5, 5.4, 0.25],
    [-16.2, -4.6, 0.48],
    [-14.5, -5.2, 0.36],
    [-17.4, -5.4, 0.42],
    // Natural volcanic basalt scree & weathered beach cobbles transitioning left headland boulders into coral sand (03-noon!)
    [-18.8, -3.6, 0.54],
    [-21.2, -2.2, 0.46],
    [-17.0, -3.9, 0.34],
    [-15.4, -4.1, 0.3],
    [-13.8, -5.9, 0.38],
    [-19.6, -4.8, 0.32],
    [-23.5, -3.2, 0.44],
    [-16.6, -6.5, 0.28],
    // Hero botanical close-up deeply buried rounded volcanic basalt stones tucked beside fern clump (80% buried — ZERO pasted shards!)
    [15.46, 10.64, 0.22],
    [15.78, 10.42, 0.13],
  ];
  for (const [cx, cz, cr] of cobbles) {
    addBoulder(
      cx,
      cz,
      cr * rng.range(1.0, 1.35),
      cr * rng.range(0.28, 0.42),
      cr * rng.range(0.92, 1.26),
      0.8,
    );
  }

  // 2. Dramatic left-cove rocky headland boulders + cleanly emerging wet dark tide-pool basalt stacks
  //    + rocky coastal ledges dressing the left headland slope behind palms (ZERO bare green hill behind rocks!)
  const leftOutcrop: Array<[number, number, number, number, number, number]> = [
    [-21.0, -4.5, 4.6, 3.2, 3.8, 0.34],
    [-25.5, -8.0, 6.2, 4.4, 5.0, 0.34],
    [-18.0, -7.2, 2.8, 1.75, 2.5, 0.32],
    [-15.2, -5.8, 1.7, 1.15, 1.4, 0.32],
    [-29.0, -13.5, 5.4, 3.8, 4.8, 0.34],
    [-22.5, -14.2, 3.2, 2.1, 2.9, 0.3],
    [-34.0, -18.5, 7.8, 5.2, 6.2, 0.34],
    [-12.8, -11.5, 2.25, 1.72, 1.95, 0.14],
    [-8.5, -13.8, 1.65, 1.42, 1.45, 0.12],
    // Left coastal hill rocky basalt ledges breaking up exposed green slope behind left palms!
    [-33.5, 0.5, 5.2, 2.8, 4.0, 0.42],
    [-42.0, -2.5, 6.8, 3.6, 5.2, 0.42],
    [-51.0, -6.5, 8.0, 4.2, 6.0, 0.42],
    // Low grounded basalt reef shelves on the distant offshore bay islet (ZERO hooked spike silhouette in 01-sunrise!)
    [114.0, -242.0, 9.5, 4.4, 8.2, 0.52],
    [125.0, -247.0, 8.0, 3.8, 7.2, 0.54],
    [106.0, -251.0, 7.2, 3.2, 6.4, 0.56],
  ];
  for (const [x, z, sx, sy, sz, sink] of leftOutcrop) {
    addBoulder(x, z, sx, sy, sz, sink);
  }

  // 3. Far-right headland boulders (sunrise vista framing & rocky headland crest!)
  const rightOutcrop: Array<[number, number, number, number, number]> = [
    [35.0, -5.5, 4.8, 3.1, 4.2],
    [40.5, -11.0, 6.5, 4.3, 5.4],
    [31.5, -8.5, 2.4, 1.35, 2.1],
    [47.0, -18.0, 7.2, 4.8, 6.0],
    [28.5, -12.5, 1.65, 0.88, 1.45],
    [62.0, -24.0, 8.2, 5.4, 6.8],
    [82.0, -32.0, 9.6, 6.2, 7.8],
    [104.0, -38.0, 10.5, 6.8, 8.4],
  ];
  for (const [x, z, sx, sy, sz] of rightOutcrop) {
    addBoulder(x, z, sx, sy, sz, 0.35);
  }

  // 4. Natural scatter of weathered coastal rocks along cove edges
  for (let i = 0; i < 36; i++) {
    const clusterLeft = i < 20;
    const x = clusterLeft ? rng.range(-48, -11) : rng.range(16, 56);
    const zBase = shorelineZ(x);
    const z = zBase + rng.range(-9, 12);
    // Keep camera positions, hero flower bed, sunset lower-left wet sand & right-edge crop cleanly clear
    if (Math.hypot(x - 14.2, z - 8.5) < 4.5) continue;
    if (Math.hypot(x - 19.0, z - 11.5) < 4.2) continue;
    if (Math.hypot(x - 21.0, z - 7.0) < 4.8) continue;
    if (Math.hypot(x - 15.2, z - 2.6) < 4.5) continue;
    if (Math.hypot(x + 8.5, z - 7.2) < 3.8) continue;
    if (x >= 13.0 && x <= 26.0 && z >= -18.0 && z <= 6.5) continue;
    const s = rng.range(0.45, 2.0);
    addBoulder(
      x,
      z,
      s * rng.range(0.85, 1.35),
      s * rng.range(0.55, 0.92),
      s * rng.range(0.85, 1.25),
      0.52,
    );
  }

  const instanceData = new Float32Array(instances);
  const instanceCount = instances.length / 8;

  return {
    vertexBuffer: createStaticBuffer(
      device,
      'coastal-boulders-vertex-buffer',
      geom.vertices,
      GPUBufferUsage.VERTEX,
    ),
    indexBuffer: createStaticBuffer(
      device,
      'coastal-boulders-index-buffer',
      geom.indices,
      GPUBufferUsage.INDEX,
    ),
    indexCount: geom.indices.length,
    instanceBuffer: createStaticBuffer(
      device,
      'coastal-boulders-instance-buffer',
      instanceData,
      GPUBufferUsage.VERTEX,
    ),
    instanceCount,
    footprints,
  };
}
