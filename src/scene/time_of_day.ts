import {clamp, lerp, smoothstep, Vec3, vec3Normalize} from '../math/vec_mat';

/** Full 24-hour cycle completes in 180 seconds (3 minutes) per DESIGN.md. */
export const CYCLE_DURATION_SECONDS = 180;

export interface TimeOfDayState {
  /** Simulated time in hours [0, 24). */
  hours: number;
  /** Normalized direction toward the sun (world space, +Y up, -Z South/ocean). */
  sunDir: Vec3;
  /** Sun elevation angle in radians. */
  sunElevation: number;
  /** Direct sun linear radiance RGB (normalized color tint). */
  sunColor: Vec3;
  /** Direct sun illuminance scalar for PBR surface shading. */
  sunIntensity: number;
  /** Normalized direction toward the moon. */
  moonDir: Vec3;
  /** Moon elevation angle in radians. */
  moonElevation: number;
  /** Direct moon linear radiance RGB. */
  moonColor: Vec3;
  /** Direct moon illuminance scalar. */
  moonIntensity: number;
  /** Dominant shadow-casting light direction (sun by day, moon by night). */
  shadowLightDir: Vec3;
  /** Night factor in [0, 1] (0 = full day, 1 = deep night). */
  nightFactor: number;
  /** Twilight / golden-hour factor in [0, 1]. */
  goldenFactor: number;
  /** Physical camera exposure multiplier (auto-exposure curve). */
  exposure: number;
  /** Starfield rotation angle in radians (sidereal drift). */
  starAngle: number;
}

/**
 * Computes physically grounded tropical (~18°N, South-facing coastline) solar
 * and lunar ephemerides across a 24-hour cycle.
 *
 * Coordinate convention:
 *   +X = East (sunrise side over open eastern sea/headland)
 *   -X = West (sunset side beside the iconic western volcanic peaks)
 *   +Y = Up
 *   -Z = South (open turquoise lagoon & ocean horizon)
 *   +Z = North (inland white coral beach & palm dunes)
 */
export function evaluateTimeOfDay(rawHours: number): TimeOfDayState {
  const hours = ((rawHours % 24) + 24) % 24;

  // Solar hour angle: 0 at 06:00 (sunrise), pi/2 at 12:00 (noon), pi at 18:00 (sunset)
  const theta = ((hours - 6) / 24) * Math.PI * 2;

  // True spherical solar circle tilted southward for ~18°N latitude,
  // slight winter declination (-14°) so sunrise rises ESE (+X, -Z),
  // noon reaches ~58° high tropical altitude over the turquoise sea,
  // and sunset descends WSW (-X, -Z) right beside the volcanic peaks.
  const latTilt = 0.56; // cos/sin tilt toward -Z ocean
  const declBias = -0.24; // shifts sunrise/sunset slightly oceanward (-Z)
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const sunDir = vec3Normalize([
    cosT,
    sinT * Math.cos(latTilt),
    -sinT * Math.sin(latTilt) + declBias,
  ]);
  const sunElevation = Math.asin(clamp(sunDir[1], -1, 1));

  // Moon follows an aesthetic nighttime arc over the southern ocean bay
  // peaking at ~24 deg elevation so both moon disc and ocean reflection path
  // compose naturally inside the shoreline frame.
  const moonTheta = theta + Math.PI + 0.45;
  const moonRaw: Vec3 = [
    Math.cos(moonTheta) * 0.75 - 0.18,
    Math.sin(moonTheta) * 0.44,
    -Math.abs(Math.sin(moonTheta)) * 0.35 - 0.68,
  ];
  const moonDir = vec3Normalize(moonRaw);
  const moonElevation = Math.asin(clamp(moonDir[1], -1, 1));

  const dayFactor = smoothstep(-0.035, 0.11, sunDir[1]);
  const nightFactor = 1 - smoothstep(-0.14, 0.03, sunDir[1]);
  const goldenFactor =
    smoothstep(-0.07, 0.04, sunDir[1]) *
    (1 - smoothstep(0.11, 0.36, sunDir[1]));

  // Atmospheric extinction of direct sun color near the horizon
  const airMass = smoothstep(-0.015, 0.36, sunDir[1]);
  const sunColor: Vec3 = [
    1.0,
    lerp(0.36, 0.96, Math.pow(airMass, 0.62)),
    lerp(0.11, 0.9, Math.pow(airMass, 1.08)),
  ];

  // Physical direct sun illuminance (high HDR noon -> warm softer sunset)
  const sunIntensity =
    dayFactor * lerp(3.4, 9.2, smoothstep(0.015, 0.45, sunDir[1]));

  // Silvery cool moonlight
  const moonUp = smoothstep(-0.02, 0.12, moonDir[1]);
  const moonColor: Vec3 = [0.66, 0.79, 1.0];
  const moonIntensity = nightFactor * moonUp * 0.48;

  const useMoonShadow = sunDir[1] < 0.02 && moonDir[1] > 0.04;
  const shadowLightDir = useMoonShadow ? moonDir : sunDir;

  // Smooth physical exposure adaptation across 24 hours
  let exposure = 0.85;
  if (sunDir[1] > 0.28) {
    exposure = 0.85;
  } else if (sunDir[1] > 0.02) {
    const t = smoothstep(0.02, 0.28, sunDir[1]);
    exposure = lerp(1.18, 0.85, t);
  } else if (sunDir[1] > -0.1) {
    const t = smoothstep(-0.1, 0.02, sunDir[1]);
    exposure = lerp(1.65, 1.18, t);
  } else {
    const t = smoothstep(-0.26, -0.1, sunDir[1]);
    exposure = lerp(2.05, 1.65, t);
  }

  const starAngle = (hours / 24) * Math.PI * 2 * 0.5;

  return {
    hours,
    sunDir,
    sunElevation,
    sunColor,
    sunIntensity,
    moonDir,
    moonElevation,
    moonColor,
    moonIntensity,
    shadowLightDir,
    nightFactor,
    goldenFactor,
    exposure,
    starAngle,
  };
}

export function formatClockHours(rawHours: number): string {
  const h = ((rawHours % 24) + 24) % 24;
  const hh = Math.floor(h);
  const mm = Math.floor((h - hh) * 60);
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}
