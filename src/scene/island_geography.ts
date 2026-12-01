import {fbm2D, ridgedFbm2D} from '../math/prng';
import {clamp, smoothstep} from '../math/vec_mat';

/**
 * Shared tropical island cove geography.
 *
 * World extents for the baked heightfield texture:
 *   X in [-750, +750] meters (width 1500m)
 *   Z in [-1250, +250] meters (depth 1500m)
 *
 * Mirrored identically in src/shaders/bake/world_textures.wgsl so every palm
 * trunk, grounded shrub, driftwood log, coastal boulder, and camera sits with
 * exact ground contact.
 */
export const TERRAIN_MIN_X = -750;
export const TERRAIN_MAX_X = 750;
export const TERRAIN_MIN_Z = -1250;
export const TERRAIN_MAX_Z = 250;
export const TERRAIN_SIZE = 1500;

/**
 * Z position of the crescent bay shoreline (sea level y = 0) for a given X.
 */
export function shorelineZ(x: number): number {
  const bayCurve = -0.004 * x * x;
  const gentleWave =
    2.4 * Math.sin(x * 0.036 + 0.4) + 1.1 * Math.cos(x * 0.082 - 0.3);
  return clamp(bayCurve + gentleWave, -110, 20);
}

/**
 * Evaluates macro tropical island elevation (meters relative to sea level 0).
 */
export function sampleIslandHeight(x: number, z: number): number {
  const zShore = shorelineZ(x);
  const dInland = z - zShore;

  // 1. Base white-sand beach & shallow turquoise lagoon bathymetry
  let h = 0;
  if (dInland >= 0) {
    const foreshore = Math.min(dInland, 22) * 0.115;
    const backshore =
      Math.max(0, dInland - 22) * 0.08 + smoothstep(20, 105, dInland) * 12.0;
    const duneUndulation =
      (fbm2D(x * 0.018 + 3.1, z * 0.018 - 1.7, 4) - 0.45) *
      2.2 *
      smoothstep(5, 28, dInland);
    h = foreshore + backshore + duneUndulation;
  } else {
    const seaDist = -dInland;
    const shallow = -Math.min(seaDist, 55) * 0.056;
    const dropOff = -Math.max(0, seaDist - 55) * 0.18;
    const sandBar =
      0.34 *
      Math.sin(seaDist * 0.11 + x * 0.04) *
      smoothstep(4, 24, seaDist) *
      (1 - smoothstep(28, 65, seaDist));
    h = Math.max(-42, shallow + dropOff + sandBar);
  }

  // 2. Gentle rocky headlands framing far sides of the cove (kept low enough
  //    that sunrise & sunset shine cleanly over the water horizon)
  const leftHeadland =
    Math.exp(-((x + 112) * (x + 112)) / 2400 - ((z + 24) * (z + 24)) / 1800) *
    9.2;
  const rightHeadland =
    Math.exp(-((x - 122) * (x - 122)) / 2600 - ((z + 40) * (z + 40)) / 2000) *
    8.5;
  const headlandTotal = leftHeadland + rightHeadland;
  if (headlandTotal > 0.001) {
    const rockyNoise = 0.72 + 0.48 * ridgedFbm2D(x * 0.045, z * 0.045, 4);
    h += headlandTotal * rockyNoise;
  }

  // 3. Scenic offshore volcanic sea-stack islet in the right-mid distance
  const stackDx = (x - 118) / 28;
  const stackDz = (z + 245) / 24;
  const stackR2 = stackDx * stackDx + stackDz * stackDz;
  if (stackR2 < 5.0) {
    const stackEnv = Math.exp(-stackR2 * 1.45) * smoothstep(5.0, 2.5, stackR2);
    const stackCrag = 0.65 + 0.55 * ridgedFbm2D(x * 0.06, z * 0.06, 4);
    h += 38.0 * stackEnv * stackCrag;
  }

  // 4. Dramatic eroded volcanic peaks across the bay (Na Pali / Bora Bora arêtes)
  const coveMask = smoothstep(95, 230, Math.hypot(x, z));
  const p1 = volcanoPeak(x, z, -330, -565, 220, 195, 340);
  const p2 = volcanoPeak(x, z, -595, -505, 235, 205, 250);
  const p3 = volcanoPeak(x, z, -95, -790, 210, 175, 220);
  const p4 = volcanoPeak(x, z, 455, -830, 240, 195, 195);
  const p5 = volcanoPeak(x, z, -240, 225, 180, 90, 76);

  const peaks = Math.max(p1, p2, p3, p4, p5) * coveMask;
  h += peaks;

  return h;
}

function volcanoPeak(
  x: number,
  z: number,
  cx: number,
  cz: number,
  rx: number,
  rz: number,
  maxHeight: number,
): number {
  const dx = (x - cx) / rx;
  const dz = (z - cz) / rz;
  // Asymmetric domain warp breaks smooth mathematical cone symmetry into jagged Bora Bora / Na Pali buttresses!
  const asymX =
    dx + (fbm2D(x * 0.0042 + 1.1, z * 0.0042 - 2.2, 3) - 0.5) * 0.36;
  const asymZ =
    dz + (fbm2D(x * 0.0042 - 3.3, z * 0.0042 + 1.9, 3) - 0.5) * 0.36;
  const r2 = asymX * asymX + asymZ * asymZ;
  if (r2 > 7.5) {
    return 0;
  }
  const envelope = Math.exp(-r2 * 1.06) * smoothstep(7.5, 4.4, r2);
  const angle = Math.atan2(asymZ, asymX);
  const r = Math.sqrt(r2);

  // Deeply carved radial Na Pali / Mount Otemanu basalt buttress arêtes & jagged craggy ridges!
  const warp = (fbm2D(x * 0.0062 + 2.1, z * 0.0062 - 1.4, 3) - 0.5) * 0.72;
  const primaryArete = Math.abs(Math.sin((angle + warp) * 3.0 + cx * 0.013));
  const secondaryRills = Math.abs(
    Math.sin((angle + warp * 1.3) * 8.0 + cx * 0.023),
  );
  const tertiaryRills = Math.abs(
    Math.sin((angle + warp * 1.55) * 14.0 - r * 0.38),
  );
  const gullies =
    0.6 +
    0.25 * Math.pow(primaryArete, 0.68) * smoothstep(0.1, 0.48, r) +
    0.13 * Math.pow(secondaryRills, 0.72) * smoothstep(0.14, 0.54, r) +
    0.07 * Math.pow(tertiaryRills, 0.78) * smoothstep(0.2, 0.68, r);

  const ridgeMacro = ridgedFbm2D(x * 0.006 + 1.7, z * 0.006 - 2.3, 5);
  const ridgeDetail = ridgedFbm2D(x * 0.0175 - 4.1, z * 0.0175 + 3.7, 3);
  // Jagged craggy Mount Otemanu volcanic cathedral shoulders (neither smooth domes NOR pinched needles!)
  const rawProfile = Math.pow(envelope, 0.82);
  const craggyCrown = rawProfile / (1.0 + 0.42 * rawProfile * rawProfile);
  const summitCarve =
    1.0 -
    0.16 *
      smoothstep(0.55, 0.9, rawProfile) *
      (0.35 + 0.65 * Math.sin(angle * 2.0 + warp * 2.0));
  const baseH =
    maxHeight *
    1.08 *
    craggyCrown *
    summitCarve *
    gullies *
    (0.46 + 0.46 * ridgeMacro + 0.2 * ridgeDetail);
  return Math.max(0, baseH);
}

export function sampleIslandNormal(
  x: number,
  z: number,
  eps = 0.5,
): [number, number, number] {
  const hL = sampleIslandHeight(x - eps, z);
  const hR = sampleIslandHeight(x + eps, z);
  const hD = sampleIslandHeight(x, z - eps);
  const hU = sampleIslandHeight(x, z + eps);
  const nx = hL - hR;
  const ny = 2 * eps;
  const nz = hD - hU;
  const len = Math.hypot(nx, ny, nz) || 1;
  return [nx / len, ny / len, nz / len];
}
