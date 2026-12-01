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

  // 3. Scenic craggy cleft volcanic sea-stack islet in the right-mid distance (sunrise vista!)
  const stackDx = (x - 118) / 30;
  const stackDz = (z + 245) / 24;
  const stackR2 = stackDx * stackDx + stackDz * stackDz;
  if (stackR2 < 5.5) {
    const stackEnv = Math.exp(-stackR2 * 1.35) * smoothstep(5.5, 2.4, stackR2);
    // Asymmetric twin-crag basalt sea-stack cleft instead of a smooth single hump!
    const cleft = 0.72 + 0.42 * Math.abs(Math.sin(stackDx * 2.4 + 0.55));
    const stackCrag = 0.55 + 0.65 * ridgedFbm2D(x * 0.055, z * 0.055, 4);
    h += 44.0 * stackEnv * stackCrag * cleft;
  }

  // 4. Iconic Mount Otemanu / Moorea / Na Pali Volcanic Caldera Massif across the bay
  //    (Continuous serrated ridge spine + sheer stepped monolith crown + rocky coastal foothills — ZERO smooth cones!)
  const coveMask = smoothstep(95, 225, Math.hypot(x, z));
  // Broad serrated volcanic caldera wall linking the entire bay skyline organically
  const ridgeDistZ = (z + 640 - Math.sin(x * 0.0042) * 115) / 210;
  const ridgeSpanX = Math.max(0, Math.abs(x + 165) - 480) / 260;
  const ridgeEnv = Math.exp(
    -(ridgeDistZ * ridgeDistZ * 1.15 + ridgeSpanX * ridgeSpanX * 1.35),
  );
  let calderaSpine = 0;
  if (ridgeEnv > 0.002) {
    const spineWarp = fbm2D(x * 0.0045 + 1.2, z * 0.0045 - 2.1, 3);
    const spineCrag = ridgedFbm2D(
      x * 0.0068 + spineWarp * 0.4,
      z * 0.0068 - spineWarp * 0.3,
      5,
    );
    const amphitheater =
      0.56 + 0.44 * Math.abs(Math.sin(x * 0.017 + spineWarp * 2.8));
    calderaSpine = 152 * ridgeEnv * (0.42 + 0.62 * spineCrag) * amphitheater;
  }

  const p1 = volcanoMassif(x, z, -315, -575, 235, 190, 320, true); // Central Mount Otemanu stepped monolith
  const p2 = volcanoMassif(x, z, -595, -515, 230, 195, 235, false); // Western jagged Na Pali cathedral ridge
  const p3 = volcanoMassif(x, z, -55, -755, 225, 180, 238, true); // Eastern stepped volcanic bastion
  const p4 = volcanoMassif(x, z, 375, -790, 235, 190, 195, false); // Far-right sunrise massif
  const p5 = volcanoMassif(x, z, -240, 225, 185, 92, 76, false); // Rear inland ridge

  // Smooth max-blend merges monoliths & continuous caldera ridge seamlessly with rocky foothill aprons!
  const peaks = Math.max(calderaSpine, p1, p2, p3, p4, p5) * coveMask;
  h += peaks;

  return h;
}

function volcanoMassif(
  x: number,
  z: number,
  cx: number,
  cz: number,
  rx: number,
  rz: number,
  maxHeight: number,
  isMonolith: boolean,
): number {
  const dx = (x - cx) / rx;
  const dz = (z - cz) / rz;
  // Strong geological domain warp breaks ALL radial cone symmetry into dramatic jagged buttresses!
  const asymX =
    dx + (fbm2D(x * 0.0048 + 1.1, z * 0.0048 - 2.2, 3) - 0.5) * 0.52;
  const asymZ =
    dz + (fbm2D(x * 0.0048 - 3.3, z * 0.0048 + 1.9, 3) - 0.5) * 0.52;
  const r2 = asymX * asymX + asymZ * asymZ;
  if (r2 > 7.5) {
    return 0;
  }
  const envelope = Math.exp(-r2 * 0.98) * smoothstep(7.5, 4.2, r2);
  const angle = Math.atan2(asymZ, asymX);
  const r = Math.sqrt(r2);

  // Deeply carved radial Na Pali amphitheater gullies & sharp knife-edge volcanic buttresses!
  const warp = (fbm2D(x * 0.0068 + 2.1, z * 0.0068 - 1.4, 3) - 0.5) * 0.82;
  const primaryButtress = Math.abs(Math.sin((angle + warp) * 3.0 + cx * 0.013));
  const secondaryFlute = Math.abs(
    Math.sin((angle + warp * 1.35) * 7.0 + cx * 0.023),
  );
  const fineRill = Math.abs(Math.sin((angle + warp * 1.65) * 13.0 - r * 0.42));
  const gullies =
    0.54 +
    0.29 * Math.pow(primaryButtress, 0.62) * smoothstep(0.08, 0.44, r) +
    0.15 * Math.pow(secondaryFlute, 0.68) * smoothstep(0.12, 0.52, r) +
    0.08 * Math.pow(fineRill, 0.75) * smoothstep(0.18, 0.64, r);

  const ridgeMacro = ridgedFbm2D(x * 0.0065 + 1.7, z * 0.0065 - 2.3, 5);
  const ridgeDetail = ridgedFbm2D(x * 0.017 - 4.1, z * 0.017 + 3.7, 3);
  const rawProfile = Math.pow(envelope, 0.72);
  // Broad stepped basalt shoulder profile: Mount Otemanu monoliths feature sheer upper cliff walls + notched summit table!
  const shoulderStep = isMonolith
    ? rawProfile * (0.86 + 0.38 * smoothstep(0.38, 0.62, rawProfile))
    : rawProfile;
  const craggyCrown = shoulderStep / (1.0 + 0.52 * shoulderStep * shoulderStep);
  // Asymmetric summit cleft / stepped basalt notch (kills smooth pyramid/triangle tip!)
  const notch =
    1.0 -
    (isMonolith ? 0.24 : 0.14) *
      smoothstep(0.52, 0.88, rawProfile) *
      (0.35 +
        0.65 * Math.pow(Math.sin(angle * 2.0 + warp * 2.2) * 0.5 + 0.5, 1.4));
  const baseH =
    maxHeight *
    1.16 *
    craggyCrown *
    notch *
    gullies *
    (0.42 + 0.48 * ridgeMacro + 0.18 * ridgeDetail);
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
