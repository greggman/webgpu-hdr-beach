import {fbm2D, ridgedFbm2D} from '../math/prng';
import {clamp, smoothstep} from '../math/vec_mat';

/**
 * Shared tropical island cove geography.
 *
 * World extents for the baked heightfield texture:
 *   X in [-750, +750] meters (width 1500m)
 *   Z in [-1250, +250] meters (depth 1500m)
 *
 * The analytic shoreline curve, gentle white-sand beach, shallow turquoise
 * lagoon, rocky headlands, and towering volcanic peaks are mirrored between
 * CPU placement and the GPU heightfield compute baker so every palm trunk,
 * flower clump, coastal boulder, and camera sits with exact ground contact.
 */
export const TERRAIN_MIN_X = -750;
export const TERRAIN_MAX_X = 750;
export const TERRAIN_MIN_Z = -1250;
export const TERRAIN_MAX_Z = 250;
export const TERRAIN_SIZE = 1500;

/**
 * Z position of the crescent bay shoreline (sea level y = 0) for a given X.
 * At X = 0 the shoreline is near Z = 0; toward +/-X it curves gracefully out
 * toward the sea (-Z), creating an intimate crescent tropical cove.
 */
export function shorelineZ(x: number): number {
  const bayCurve = -0.0042 * x * x;
  const gentleWave =
    2.4 * Math.sin(x * 0.036 + 0.4) + 1.1 * Math.cos(x * 0.082 - 0.3);
  return clamp(bayCurve + gentleWave, -110, 20);
}

/**
 * Evaluates macro tropical island elevation (meters relative to sea level 0).
 * Negative values are underwater seabed; positive values are beach/dunes/peaks.
 */
export function sampleIslandHeight(x: number, z: number): number {
  const zShore = shorelineZ(x);
  // Signed distance inland (+ = land, - = sea)
  const dInland = z - zShore;

  // 1. Base beach & shallow turquoise lagoon bathymetry
  let h = 0;
  if (dInland >= 0) {
    // Gentle coral beach foreshore slope (0 -> ~2.6m over 22m), then rolling dunes
    const foreshore = Math.min(dInland, 22) * 0.115;
    const backshore =
      Math.max(0, dInland - 22) * 0.085 + smoothstep(18, 95, dInland) * 14.0;
    const duneUndulation =
      (fbm2D(x * 0.018 + 3.1, z * 0.018 - 1.7, 4) - 0.45) *
      2.6 *
      smoothstep(5, 28, dInland);
    h = foreshore + backshore + duneUndulation;
  } else {
    // Shallow sandy lagoon near shore (crystal-clear turquoise zone 0..60m out),
    // dropping smoothly to deeper offshore ocean floor.
    const seaDist = -dInland;
    const shallow = -Math.min(seaDist, 55) * 0.055;
    const dropOff = -Math.max(0, seaDist - 55) * 0.18;
    const sandBar =
      0.38 *
      Math.sin(seaDist * 0.11 + x * 0.04) *
      smoothstep(4, 24, seaDist) *
      (1 - smoothstep(28, 65, seaDist));
    h = Math.max(-42, shallow + dropOff + sandBar);
  }

  // 2. Framing rocky headlands on left (-X) and far right (+X) sides of cove
  //    (smoothly blended with zero hard threshold discontinuities)
  const leftHeadland =
    Math.exp(-((x + 92) * (x + 92)) / 2200 - ((z + 18) * (z + 18)) / 1800) *
    11.5;
  const rightHeadland =
    Math.exp(-((x - 108) * (x - 108)) / 2600 - ((z + 36) * (z + 36)) / 2000) *
    10.0;
  const headlandTotal = leftHeadland + rightHeadland;
  if (headlandTotal > 0.001) {
    const rockyNoise = 0.72 + 0.48 * ridgedFbm2D(x * 0.045, z * 0.045, 4);
    h += headlandTotal * rockyNoise;
  }

  // 3. Dramatic background volcanic peaks across the bay (Bora Bora / Kauai feel)
  //    Smoothly masked away from the foreground beach cove (r < 120m) so the
  //    white coral sand beach stays cleanly sculpted.
  const coveMask = smoothstep(95, 220, Math.hypot(x, z));
  const p1 = volcanoPeak(x, z, -340, -560, 215, 195, 345);
  const p2 = volcanoPeak(x, z, -595, -490, 235, 205, 255);
  const p3 = volcanoPeak(x, z, -110, -790, 205, 175, 215);
  const p4 = volcanoPeak(x, z, 445, -830, 240, 195, 200);
  const p5 = volcanoPeak(x, z, -240, 220, 180, 90, 82);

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
  const r2 = dx * dx + dz * dz;
  if (r2 > 7.5) {
    return 0;
  }
  const envelope = Math.exp(-r2 * 1.12) * smoothstep(7.5, 4.5, r2);
  // Radial volcanic fluted ridges (Na Pali / Bora Bora eroded buttresses)
  const angle = Math.atan2(dz, dx);
  const r = Math.sqrt(r2);
  const flute =
    0.76 +
    0.24 *
      Math.sin(angle * 7.0 + r * 3.8 + cx * 0.01) *
      smoothstep(0.08, 0.55, r);
  const ridge = ridgedFbm2D(x * 0.0058 + 1.7, z * 0.0058 - 2.3, 5);
  const sharpProfile = Math.pow(envelope, 0.85);
  return maxHeight * sharpProfile * flute * (0.58 + 0.62 * ridge);
}

/**
 * Estimates surface normal by central finite differences on sampleIslandHeight.
 */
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
