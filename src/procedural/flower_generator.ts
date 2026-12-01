import {createStaticBuffer} from '../core/resource_utils';
import {SeededRng} from '../math/prng';
import {lerp, Vec3, vec3Normalize} from '../math/vec_mat';
import {sampleIslandHeight, shorelineZ} from '../scene/island_geography';

export interface TropicalVegetationGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

/**
 * Generates 100% procedural 3D tropical flowers & lush coastal ground cover:
 *  - Hibiscus shrubs with glossy curved leaves & 5-petal ruffled blossoms
 *    (coral-red, vibrant magenta-pink, golden sunset-yellow) + stamen columns
 *  - Plumeria / Frangipani clusters (waxy 5-petal white/gold blossoms) +
 *    scattered fallen blossoms resting on the dry coral sand
 *  - Bird-of-Paradise (Strelitzia) sculptural orange & cobalt-blue blooms
 *  - Tropical coastal sword ferns & wind-swept beach dune grass anchoring
 *    palm trunks and coastal boulders organically into the sand
 *
 * Vertex layout (14 floats = 56 bytes):
 *   pos.xyz (3), normal.xyz (3), colorSss.rgba (4), meta.xyzw (4)
 *   colorSss.rgb = linear albedo, colorSss.a = subsurface translucency strength
 *   meta: x = roughness, y = windWeight, z = windPhase, w = sheen/specularHint
 */
export function createTropicalFlowersAndFoliage(
  device: GPUDevice,
): TropicalVegetationGpu {
  const rng = new SeededRng(9001);
  const verts: number[] = [];
  const indices: number[] = [];

  const pushVert = (
    p: Vec3,
    n: Vec3,
    col: Vec3,
    sss: number,
    rough: number,
    windW: number,
    windPhase: number,
    sheen: number,
  ): number => {
    const idx = verts.length / 14;
    verts.push(
      p[0],
      p[1],
      p[2],
      n[0],
      n[1],
      n[2],
      col[0],
      col[1],
      col[2],
      sss,
      rough,
      windW,
      windPhase,
      sheen,
    );
    return idx;
  };

  // Helper: adds a curved 3D botanical leaf/petal blade
  const addBlade = (
    origin: Vec3,
    yaw: number,
    pitch: number,
    length: number,
    width: number,
    arch: number,
    baseCol: Vec3,
    tipCol: Vec3,
    sss: number,
    rough: number,
    windBase: number,
    windTip: number,
    phase: number,
    sheen: number,
    segs = 4,
    ruffle = 0,
  ) => {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const rx = -sy;
    const rz = cy;
    const baseIdx = verts.length / 14;

    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const horiz = t * length * Math.cos(pitch);
      const lift = t * length * Math.sin(pitch) - arch * t * t * length;
      const cx = origin[0] + cy * horiz;
      const cz = origin[2] + sy * horiz;
      const cyPos = origin[1] + lift;

      // Petal/leaf silhouette profile (rounded ovate/lanceolate)
      const wFactor = Math.sin(Math.pow(t, 0.72) * Math.PI);
      const hw = width * 0.5 * Math.max(0.02, wFactor);
      const cup = hw * 0.22;
      const ruff = ruffle * Math.sin(t * Math.PI * 5.0 + phase) * width * 0.14;

      const col: Vec3 = [
        lerp(baseCol[0], tipCol[0], t),
        lerp(baseCol[1], tipCol[1], t),
        lerp(baseCol[2], tipCol[2], t),
      ];
      const wW = lerp(windBase, windTip, t * t);

      // Estimate tangent along blade for realistic upward surface normal
      const slopeY = Math.sin(pitch) - 2 * arch * t;
      const nUp = vec3Normalize([
        -cy * slopeY,
        Math.cos(pitch) + 0.35,
        -sy * slopeY,
      ]);

      pushVert(
        [cx - rx * hw, cyPos + cup + ruff, cz - rz * hw],
        vec3Normalize([nUp[0] - rx * 0.28, nUp[1], nUp[2] - rz * 0.28]),
        col,
        sss,
        rough,
        wW,
        phase,
        sheen,
      );
      pushVert([cx, cyPos, cz], nUp, col, sss, rough, wW, phase, sheen);
      pushVert(
        [cx + rx * hw, cyPos + cup - ruff, cz + rz * hw],
        vec3Normalize([nUp[0] + rx * 0.28, nUp[1], nUp[2] + rz * 0.28]),
        col,
        sss,
        rough,
        wW,
        phase,
        sheen,
      );
    }

    for (let i = 0; i < segs; i++) {
      const r = baseIdx + i * 3;
      const n = r + 3;
      indices.push(r, n, r + 1, r + 1, n, n + 1);
      indices.push(r + 1, n + 1, r + 2, r + 2, n + 1, n + 2);
    }
  };

  // --- 1. 3D 5-Petal Ruffled Hibiscus Flower + Protruding Golden Stamen ---
  const addHibiscusBloom = (
    center: Vec3,
    faceYaw: number,
    tiltPitch: number,
    scale: number,
    variant: number,
    phase: number,
  ) => {
    // 3 iconic tropical hibiscus colorways (linear RGB!)
    const palettes: Array<[Vec3, Vec3]> = [
      // Coral-crimson hibiscus (deep ruby throat -> vibrant scarlet-coral rim)
      [
        [0.24, 0.008, 0.015],
        [0.88, 0.065, 0.085],
      ],
      // Tropical hot-magenta hibiscus
      [
        [0.28, 0.012, 0.06],
        [0.85, 0.09, 0.38],
      ],
      // Golden sunset-peach hibiscus
      [
        [0.45, 0.035, 0.02],
        [0.95, 0.56, 0.04],
      ],
    ];
    const [throatCol, rimCol] = palettes[variant % palettes.length];

    // 5 wide overlapping ruffled petals arranged radially around bloom cup
    for (let p = 0; p < 5; p++) {
      const a = faceYaw + (p / 5) * Math.PI * 2 + rng.range(-0.08, 0.08);
      addBlade(
        center,
        a,
        tiltPitch + 0.32,
        0.15 * scale,
        0.135 * scale,
        0.24,
        throatCol,
        rimCol,
        0.85,
        0.38,
        0.08,
        0.18,
        phase + p * 0.6,
        0.45,
        4,
        0.85,
      );
    }

    // Protruding central staminal column with bright golden pollen tip
    const stDir = vec3Normalize([
      Math.cos(faceYaw) * 0.25,
      1.0,
      Math.sin(faceYaw) * 0.25,
    ]);
    const stLen = 0.14 * scale;
    const stTip: Vec3 = [
      center[0] + stDir[0] * stLen,
      center[1] + stDir[1] * stLen,
      center[2] + stDir[2] * stLen,
    ];
    addBlade(
      center,
      faceYaw,
      1.25,
      stLen,
      0.018 * scale,
      -0.08,
      rimCol,
      [0.98, 0.78, 0.06],
      0.6,
      0.45,
      0.08,
      0.16,
      phase,
      0.2,
      2,
      0,
    );
    // Tiny pollen starburst crown at tip
    for (let k = 0; k < 4; k++) {
      addBlade(
        stTip,
        faceYaw + k * 1.57,
        0.2,
        0.026 * scale,
        0.022 * scale,
        0.1,
        [0.96, 0.72, 0.04],
        [1.0, 0.86, 0.12],
        0.7,
        0.5,
        0.14,
        0.18,
        phase,
        0.2,
        1,
        0,
      );
    }
  };

  // --- 2. 3D Waxy 5-Petal Plumeria / Frangipani Blossom ---
  const addPlumeriaBloom = (
    center: Vec3,
    yaw: number,
    scale: number,
    phase: number,
    onGround: boolean,
  ) => {
    const goldCenter: Vec3 = [0.98, 0.72, 0.06];
    const creamyWhite: Vec3 = [0.95, 0.93, 0.87];
    const wind = onGround ? 0.0 : 0.12;
    for (let p = 0; p < 5; p++) {
      const a = yaw + (p / 5) * Math.PI * 2;
      addBlade(
        center,
        a,
        onGround ? 0.14 : 0.28,
        0.095 * scale,
        0.062 * scale,
        0.12,
        goldCenter,
        creamyWhite,
        0.82,
        0.26,
        wind * 0.5,
        wind,
        phase + p * 0.4,
        0.55,
        3,
        0.12,
      );
    }
  };

  // --- 3. Sculptural Bird-of-Paradise (Strelitzia) Clump ---
  const addBirdOfParadiseClump = (cx: number, cz: number, scale: number) => {
    const gy = sampleIslandHeight(cx, cz);
    const phase = rng.range(0, 50);
    // Broad glossy banana-like paddle leaves radiating outward
    const leafCount = 11;
    for (let i = 0; i < leafCount; i++) {
      const a = (i / leafCount) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const len = rng.range(0.85, 1.35) * scale;
      addBlade(
        [cx, gy - 0.05, cz],
        a,
        rng.range(0.58, 1.05),
        len,
        0.24 * scale,
        0.28,
        [0.032, 0.115, 0.024],
        [0.085, 0.23, 0.042],
        0.65,
        0.28,
        0.0,
        0.24,
        phase + i * 0.5,
        0.55,
        5,
        0.08,
      );
    }
    // 4-6 vibrant orange & royal-blue crane-like flower crests rising above leaves
    const blooms = 5;
    for (let b = 0; b < blooms; b++) {
      const ba = rng.range(0, Math.PI * 2);
      const dist = rng.range(0.12, 0.42) * scale;
      const stemH = rng.range(0.75, 1.15) * scale;
      const bx = cx + Math.cos(ba) * dist;
      const bz = cz + Math.sin(ba) * dist;
      const top: Vec3 = [bx, gy + stemH, bz];

      // Stem
      addBlade(
        [bx, gy - 0.05, bz],
        ba,
        1.42,
        stemH + 0.05,
        0.035 * scale,
        0.04,
        [0.04, 0.13, 0.025],
        [0.08, 0.18, 0.035],
        0.3,
        0.45,
        0.0,
        0.16,
        phase + b,
        0.2,
        2,
        0,
      );
      // Boat-shaped green-crimson spathe
      addBlade(
        top,
        ba,
        0.18,
        0.22 * scale,
        0.06 * scale,
        0.05,
        [0.09, 0.18, 0.05],
        [0.45, 0.12, 0.08],
        0.45,
        0.35,
        0.14,
        0.18,
        phase + b,
        0.3,
        2,
        0,
      );
      // 3 fiery orange upward sepals
      for (let s = 0; s < 3; s++) {
        addBlade(
          [
            top[0] + Math.cos(ba) * 0.04,
            top[1] + 0.02,
            top[2] + Math.sin(ba) * 0.04,
          ],
          ba + (s - 1) * 0.22,
          0.78 + s * 0.16,
          0.19 * scale,
          0.05 * scale,
          0.12,
          [0.95, 0.24, 0.015],
          [1.0, 0.48, 0.02],
          0.85,
          0.32,
          0.15,
          0.22,
          phase + b + s,
          0.4,
          3,
          0,
        );
      }
      // Vivid electric cobalt-blue inner tongue petal!
      addBlade(
        [
          top[0] + Math.cos(ba) * 0.08,
          top[1] + 0.02,
          top[2] + Math.sin(ba) * 0.08,
        ],
        ba,
        0.45,
        0.14 * scale,
        0.042 * scale,
        0.06,
        [0.04, 0.12, 0.85],
        [0.1, 0.26, 0.96],
        0.75,
        0.28,
        0.16,
        0.22,
        phase + b,
        0.5,
        2,
        0,
      );
    }
  };

  // --- 4. Lush Tropical Hibiscus & Plumeria Flowering Bush ---
  const addFloweringShrub = (
    cx: number,
    cz: number,
    radius: number,
    height: number,
    primaryVariant: number,
    includePlumeria: boolean,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    const phase = rng.range(0, 60);

    // Dense dome of curved glossy tropical leaves
    const leafCount = Math.round(34 + radius * 16);
    for (let i = 0; i < leafCount; i++) {
      const a = rng.range(0, Math.PI * 2);
      const r = Math.sqrt(rng.next()) * radius;
      const lx = cx + Math.cos(a) * r;
      const lz = cz + Math.sin(a) * r;
      const lh = (1 - (r / radius) * 0.55) * height * rng.range(0.35, 0.92);
      const leafOrigin: Vec3 = [lx, gy + lh * 0.55 - 0.05, lz];
      const shade = rng.range(0.75, 1.2);
      addBlade(
        leafOrigin,
        a + rng.range(-0.6, 0.6),
        rng.range(0.15, 0.85),
        rng.range(0.28, 0.48),
        rng.range(0.16, 0.26),
        0.32,
        [0.022 * shade, 0.095 * shade, 0.018 * shade],
        [0.065 * shade, 0.205 * shade, 0.035 * shade],
        0.62,
        0.26,
        0.03,
        0.16,
        phase + i * 0.35,
        0.62,
        3,
        0.12,
      );
    }

    // Generous dotted vibrant hibiscus blooms facing outward & sunward
    const bloomCount = Math.round(7 + radius * 5);
    for (let b = 0; b < bloomCount; b++) {
      const a = (b / bloomCount) * Math.PI * 2 + rng.range(-0.3, 0.3);
      const r = radius * rng.range(0.35, 0.98);
      const bx = cx + Math.cos(a) * r;
      const bz = cz + Math.sin(a) * r;
      const by =
        gy + height * rng.range(0.45, 1.02) * (1 - (r / radius) * 0.35);
      const variant =
        rng.next() < 0.78 ? primaryVariant : (primaryVariant + 1) % 3;
      addHibiscusBloom(
        [bx, by, bz],
        a,
        rng.range(0.05, 0.45),
        rng.range(0.95, 1.38),
        variant,
        phase + b * 1.1,
      );
    }

    if (includePlumeria) {
      const pCount = 8;
      for (let p = 0; p < pCount; p++) {
        const a = rng.range(0, Math.PI * 2);
        const r = radius * rng.range(0.25, 0.95);
        const bx = cx + Math.cos(a) * r;
        const bz = cz + Math.sin(a) * r;
        const by = gy + height * rng.range(0.55, 1.05);
        addPlumeriaBloom(
          [bx, by, bz],
          a,
          rng.range(1.05, 1.45),
          phase + p,
          false,
        );
      }
    }
  };

  // --- 5. Tropical Coastal Sword Fern & Beach Dune Grass Clumps ---
  const addFernOrGrass = (
    cx: number,
    cz: number,
    isFern: boolean,
    scale: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    const phase = rng.range(0, 80);
    const blades = isFern ? 14 : 18;
    for (let i = 0; i < blades; i++) {
      const a = (i / blades) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const len =
        (isFern ? rng.range(0.65, 1.15) : rng.range(0.48, 0.92)) * scale;
      const width = (isFern ? 0.16 : 0.042) * scale;
      const baseC: Vec3 = isFern ? [0.025, 0.11, 0.02] : [0.06, 0.15, 0.03];
      const tipC: Vec3 = isFern ? [0.11, 0.28, 0.048] : [0.24, 0.3, 0.08];
      addBlade(
        [cx + rng.range(-0.12, 0.12), gy - 0.04, cz + rng.range(-0.12, 0.12)],
        a,
        isFern ? rng.range(0.32, 0.85) : rng.range(0.55, 1.18),
        len,
        width,
        isFern ? 0.44 : 0.52,
        baseC,
        tipC,
        0.72,
        0.38,
        0.0,
        0.35,
        phase + i * 0.4,
        0.3,
        4,
        isFern ? 0.25 : 0.0,
      );
    }
  };

  // =========================================================================
  // Strategic Art-Directed Placement Around Foreground Boulders, Palms & Dunes
  // =========================================================================

  // 1. Hero Right Foreground Botanical Bed (visible in hero, noon, sunset & flowers close-up!)
  addFloweringShrub(10.8, 5.2, 1.25, 0.95, 0, true); // Crimson-coral hibiscus + plumeria right beside foreground boulder
  addFloweringShrub(13.6, 6.4, 1.45, 1.15, 1, true); // Magenta hibiscus & plumeria behind boulder
  addFloweringShrub(8.2, 7.6, 1.1, 0.85, 2, true); // Sunset-yellow hibiscus + plumeria
  addBirdOfParadiseClump(12.6, 3.8, 1.15); // Sculptural orange-blue bird-of-paradise beside boulder!
  addBirdOfParadiseClump(15.2, 8.2, 1.25);
  addFloweringShrub(16.8, 6.0, 1.3, 1.05, 0, false);
  addFloweringShrub(22.2, 7.2, 1.6, 1.25, 0, true); // Anchors hero right palm base
  addFloweringShrub(24.5, 5.4, 1.35, 1.05, 2, true);
  addBirdOfParadiseClump(20.6, 6.2, 1.05);

  // 2. Hero Left-Cove Tropical Flower Beds Framing the Left Boulders & Leaning Palms
  addFloweringShrub(-15.5, 5.8, 1.55, 1.2, 0, true);
  addFloweringShrub(-18.8, 3.8, 1.45, 1.1, 1, true);
  addBirdOfParadiseClump(-14.2, 4.6, 1.15);
  addFloweringShrub(-11.2, 9.8, 1.4, 1.05, 2, true);
  addFloweringShrub(-22.8, 5.5, 1.7, 1.3, 0, true);

  // 3. Sunrise-Side Botanical Beds (visible in sunrise preset looking ESE!)
  addFloweringShrub(-8.5, 8.2, 1.25, 0.95, 0, true);
  addBirdOfParadiseClump(-6.4, 7.0, 1.1);
  addFloweringShrub(-2.5, 9.5, 1.4, 1.1, 1, true);
  addFloweringShrub(3.5, 10.5, 1.5, 1.15, 0, true);

  // 4. Scattered Fallen Creamy-White & Gold Plumeria Blossoms on Dry Coral Sand!
  for (let i = 0; i < 36; i++) {
    const px = rng.range(6.0, 18.5);
    const pz = rng.range(3.2, 10.5);
    const py = sampleIslandHeight(px, pz);
    if (py > 0.72 && py < 3.2) {
      addPlumeriaBloom(
        [px, py + 0.025, pz],
        rng.range(0, 6.28),
        rng.range(0.95, 1.35),
        i,
        true,
      );
    }
  }

  // 5. Coastal Sword Ferns & Wind-Swept Beach Dune Grass Anchoring the Vegetation Line
  for (let i = 0; i < 95; i++) {
    const x = rng.range(-48, 46);
    const zBase = shorelineZ(x);
    const z = zBase + rng.range(5.2, 18.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 0.72 || gy > 6.5) {
      continue;
    }
    // Keep immediate camera feet unobstructed
    if (Math.hypot(x - 18.5, z - 11.0) < 2.8) {
      continue;
    }
    const isFern = rng.next() < 0.45;
    addFernOrGrass(x, z, isFern, rng.range(0.75, 1.35));
  }

  // Extra hibiscus & plumeria clusters along the mid-distance beach edge
  for (let i = 0; i < 16; i++) {
    const x = rng.range(-42, 42);
    const z = shorelineZ(x) + rng.range(7.5, 16.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.0 || gy > 5.5) continue;
    if (Math.hypot(x - 18.5, z - 11.0) < 4.0) continue;
    addFloweringShrub(
      x,
      z,
      rng.range(1.0, 1.65),
      rng.range(0.85, 1.3),
      i % 3,
      i % 2 === 0,
    );
  }

  return {
    vertexBuffer: createStaticBuffer(
      device,
      'tropical-flowers-foliage-vertex-buffer',
      new Float32Array(verts),
      GPUBufferUsage.VERTEX,
    ),
    indexBuffer: createStaticBuffer(
      device,
      'tropical-flowers-foliage-index-buffer',
      new Uint32Array(indices),
      GPUBufferUsage.INDEX,
    ),
    indexCount: indices.length,
  };
}
