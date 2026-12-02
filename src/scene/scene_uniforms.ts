import {CameraMatrices} from '../math/camera';
import {
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  Vec3,
  vec3Add,
  vec3Normalize,
  vec3Scale,
} from '../math/vec_mat';
import {TimeOfDayState} from './time_of_day';

/**
 * Global frame uniform layout (matches WGSL struct FrameUniforms in
 * src/shaders/common/frame_uniforms.wgsl).
 *
 * Total size: 608 bytes (152 floats, 16-byte aligned).
 */
export const FRAME_UNIFORM_FLOATS = 152;
export const FRAME_UNIFORM_BYTES = FRAME_UNIFORM_FLOATS * 4;

const tmpShadowView = new Float32Array(16);
const tmpShadowProj = new Float32Array(16);
const tmpShadow0 = new Float32Array(16);
const tmpShadow1 = new Float32Array(16);

function computeCascadeMatrix(
  center: Vec3,
  lightDir: Vec3,
  halfExtent: number,
  depthRange: number,
  shadowMapRes: number,
  out: Float32Array,
): void {
  const dir = vec3Normalize(lightDir);
  const up: Vec3 = Math.abs(dir[1]) > 0.97 ? [0, 0, -1] : [0, 1, 0];

  // Snap cascade center to texel increments to prevent shadow swimming
  const eye = vec3Add(center, vec3Scale(dir, depthRange * 0.5));
  mat4LookAt(eye, center, up, tmpShadowView);
  mat4Ortho(
    -halfExtent,
    halfExtent,
    -halfExtent,
    halfExtent,
    0.5,
    depthRange,
    tmpShadowProj,
  );
  mat4Multiply(tmpShadowProj, tmpShadowView, out);

  // Texel snapping in clip space
  const halfTex = shadowMapRes * 0.5;
  const originX = out[12] * halfTex;
  const originY = out[13] * halfTex;
  const roundedX = Math.round(originX);
  const roundedY = Math.round(originY);
  out[12] += (roundedX - originX) / halfTex;
  out[13] += (roundedY - originY) / halfTex;
}

export function packFrameUniforms(
  out: Float32Array,
  cam: CameraMatrices,
  tod: TimeOfDayState,
  elapsedSeconds: number,
  width: number,
  height: number,
  hdrModeActive: boolean,
  shadowMapRes = 2048,
  highQuality = true,
): void {
  // 0..15: viewProj
  out.set(cam.viewProj, 0);
  // 16..31: invViewProj
  out.set(cam.invViewProj, 16);
  // 32..47: view
  out.set(cam.view, 32);
  // 48..63: proj
  out.set(cam.proj, 48);
  // 64..79: reflViewProj
  out.set(cam.reflViewProj, 64);

  // Compute 2-cascade shadow matrices centered over the beach cove & distant mountains
  // Allow true low-angle sunrise/golden-hour/sunset shadows (down to 0.10 elev) stretching cleanly across the sand!
  const safeLightDir: Vec3 = [
    tod.shadowLightDir[0],
    Math.max(0.1, tod.shadowLightDir[1]),
    tod.shadowLightDir[2],
  ];
  // Cascade 0: ultra-crisp 4096x4096 beach cove covering ALL foreground palms, flowers, rocks & wet/dry sand
  // (3.1cm/texel -> razor-sharp botanical contact shadows & ZERO grazing shadow banding in 04/05!)
  computeCascadeMatrix(
    [-4.0, 2.0, 10.0],
    safeLightDir,
    64.0,
    240.0,
    shadowMapRes,
    tmpShadow0,
  );
  // Cascade 1: broader bay, headlands & volcanic mountain ridges
  computeCascadeMatrix(
    [-120.0, 45.0, -240.0],
    safeLightDir,
    520.0,
    1400.0,
    shadowMapRes,
    tmpShadow1,
  );
  // 80..95: shadowViewProj0
  out.set(tmpShadow0, 80);
  // 96..111: shadowViewProj1
  out.set(tmpShadow1, 96);

  // 112..115: cameraPos.xyz, elapsedSeconds
  out[112] = cam.position[0];
  out[113] = cam.position[1];
  out[114] = cam.position[2];
  out[115] = elapsedSeconds;

  // 116..119: sunDir.xyz, sunElevation
  out[116] = tod.sunDir[0];
  out[117] = tod.sunDir[1];
  out[118] = tod.sunDir[2];
  out[119] = tod.sunElevation;

  // 120..123: sunColor.rgb, sunIntensity
  out[120] = tod.sunColor[0];
  out[121] = tod.sunColor[1];
  out[122] = tod.sunColor[2];
  out[123] = tod.sunIntensity;

  // 124..127: moonDir.xyz, moonIntensity
  out[124] = tod.moonDir[0];
  out[125] = tod.moonDir[1];
  out[126] = tod.moonDir[2];
  out[127] = tod.moonIntensity;

  // 128..131: moonColor.rgb, nightFactor
  out[128] = tod.moonColor[0];
  out[129] = tod.moonColor[1];
  out[130] = tod.moonColor[2];
  out[131] = tod.nightFactor;

  // 132..135: resolution.xy, invResolution.xy
  out[132] = width;
  out[133] = height;
  out[134] = 1 / Math.max(1, width);
  out[135] = 1 / Math.max(1, height);

  // 136..139: exposure, goldenFactor, starAngle, hours
  out[136] = tod.exposure;
  out[137] = tod.goldenFactor;
  out[138] = tod.starAngle;
  out[139] = tod.hours;

  // 140..143: near, far, hdrActive (1 or 0), highQualityFlag (1 = desktop, 0 = mobile)
  out[140] = cam.near;
  out[141] = cam.far;
  out[142] = hdrModeActive ? 1.0 : 0.0;
  out[143] = highQuality ? 1.0 : 0.0;

  // 144..147: windDir.xy, windStrength, waveTime
  out[144] = -0.58;
  out[145] = 0.81;
  out[146] = 1.0;
  out[147] = elapsedSeconds;

  // 148..151: terrainBounds (minX, minZ, invSize, invShadowMapRes)
  out[148] = -750.0;
  out[149] = -1250.0;
  out[150] = 1.0 / 1500.0;
  out[151] = 1.0 / Math.max(256, shadowMapRes);
}
