import {
  clamp,
  lerp,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  smoothstep,
  Vec3,
  vec3Lerp,
  vec3Normalize,
} from './vec_mat';
import {sampleIslandHeight} from '../scene/island_geography';
import {evaluateTimeOfDay, TimeOfDayState} from '../scene/time_of_day';

export type CameraPresetId =
  | 'cinematic'
  | 'hero'
  | 'sunrise'
  | 'noon'
  | 'sunset'
  | 'night'
  | 'flowers'
  | 'overview';

export interface CameraMatrices {
  position: Vec3;
  target: Vec3;
  view: Float32Array;
  proj: Float32Array;
  viewProj: Float32Array;
  invViewProj: Float32Array;
  reflViewProj: Float32Array;
  fovYRad: number;
  near: number;
  far: number;
}

interface CameraPose {
  eye: Vec3;
  target: Vec3;
  fovDeg: number;
}

const STATIC_PRESETS: Record<
  Exclude<CameraPresetId, 'cinematic'>,
  CameraPose
> = {
  // Iconic postcard cove: curving wet/white sand, grounded right hibiscus &
  // driftwood, leaning palms framing both flanks, turquoise lagoon & volcanic peaks
  hero: {
    eye: [19.2, 2.55, 11.4],
    target: [-15.5, 5.0, -34.0],
    fovDeg: 48,
  },
  // Clean unobstructed sunrise vista looking ESE across the glowing calm cove
  // (stepped cleanly oceanward so ZERO overhead frond tip clips top-center border!)
  sunrise: {
    eye: [-5.2, 2.35, 3.8],
    target: [38.0, 5.4, -20.0],
    fovDeg: 48,
  },
  // Distinct midday turquoise-lagoon vista: stepped cleanly past the foreground boulder
  // to showcase dark wet coral swash, crystal shallow caustics, lacy surf & Mount Otemanu volcanic peaks
  noon: {
    eye: [14.6, 4.25, 8.6],
    target: [-19.5, 3.6, -34.0],
    fovDeg: 49,
  },
  // Sunset vista framing the blazing HDR sun disk cleanly beside the backlit palm crowns,
  // streaming golden glitter across the rippling bay & scalloped wet sand!
  sunset: {
    eye: [22.4, 2.75, 7.2],
    target: [-23.5, 6.2, -32.0],
    fovDeg: 49,
  },
  // Night sky vista framing the glowing cratered moon, Milky Way, starry sky,
  // palm silhouettes, volcanic peaks, and shimmering moonlit + bioluminescent surf
  night: {
    eye: [18.2, 2.4, 11.5],
    target: [-14.0, 9.8, -32.0],
    fovDeg: 54,
  },
  // Intimate low-angle botanical hero framing grounded woody hibiscus shrubs,
  // bird-of-paradise, plumerias, weathered driftwood & fractured basalt boulder
  // with turquoise surf and volcanic peaks rising behind
  flowers: {
    eye: [17.2, 2.25, 13.4],
    target: [11.2, 1.45, 6.2],
    fovDeg: 45,
  },
  // High unobstructed panoramic overlook with full volcanic summit headroom, palms framing only the outer
  // bottom-left edge, and the entire sweeping crescent white beach, rocky point & turquoise lagoon open!
  overview: {
    eye: [46.5, 40.5, 27.5],
    target: [-26.0, 10.5, -56.0],
    fovDeg: 52,
  },
};

export class BeachCamera {
  private preset: CameraPresetId = 'cinematic';
  private userYawOffset = 0;
  private userPitchOffset = 0;
  private userDistanceScale = 1;
  private isDragging = false;
  private lastX = 0;
  private lastY = 0;

  private readonly view = new Float32Array(16);
  private readonly proj = new Float32Array(16);
  private readonly viewProj = new Float32Array(16);
  private readonly invViewProj = new Float32Array(16);
  private readonly reflView = new Float32Array(16);
  private readonly reflViewProj = new Float32Array(16);

  setPreset(preset: CameraPresetId): void {
    this.preset = preset;
    this.userYawOffset = 0;
    this.userPitchOffset = 0;
    this.userDistanceScale = 1;
  }

  getPreset(): CameraPresetId {
    return this.preset;
  }

  attachPointerControls(canvas: HTMLCanvasElement): void {
    canvas.addEventListener('pointerdown', e => {
      this.isDragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.userYawOffset -= dx * 0.0045;
      this.userPitchOffset = clamp(
        this.userPitchOffset - dy * 0.0035,
        -0.45,
        0.55,
      );
    });
    const endDrag = (e: PointerEvent) => {
      if (!this.isDragging) return;
      this.isDragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener(
      'wheel',
      e => {
        this.userDistanceScale = clamp(
          this.userDistanceScale * (1 + e.deltaY * 0.0008),
          0.7,
          1.45,
        );
      },
      {passive: true},
    );
  }

  private evaluateTrackedDirection(tod: TimeOfDayState): Vec3 {
    const h = tod.hours;
    // Track the Sun from pre-dawn (05:15) through post-sunset (18:30),
    // smoothly panning across the southern ocean bay to track the Moon at night.
    let moonWeight = 0;
    if (h >= 18.5 || h < 4.5) {
      moonWeight = h >= 18.5 ? smoothstep(18.5, 19.25, h) : 1;
    } else if (h < 5.25) {
      moonWeight = 1 - smoothstep(4.5, 5.25, h);
    }
    if (moonWeight <= 0.0001) {
      return tod.sunDir;
    }
    if (moonWeight >= 0.9999) {
      return tod.moonDir;
    }
    return vec3Normalize(vec3Lerp(tod.sunDir, tod.moonDir, moonWeight));
  }

  private evaluatePose(hours: number, elapsedSec: number): CameraPose {
    if (this.preset !== 'cinematic') {
      return STATIC_PRESETS[this.preset];
    }

    const h = ((hours % 24) + 24) % 24;
    let eye: Vec3;
    let target: Vec3;
    let fovDeg: number;

    if (h < 5.0) {
      const t = smoothstep(3.5, 5.0, h);
      eye = vec3Lerp(STATIC_PRESETS.night.eye, STATIC_PRESETS.sunrise.eye, t);
      target = vec3Lerp(
        STATIC_PRESETS.night.target,
        STATIC_PRESETS.sunrise.target,
        t,
      );
      fovDeg = lerp(
        STATIC_PRESETS.night.fovDeg,
        STATIC_PRESETS.sunrise.fovDeg,
        t,
      );
    } else if (h < 9.5) {
      const t = smoothstep(6.8, 9.5, h);
      eye = vec3Lerp(STATIC_PRESETS.sunrise.eye, STATIC_PRESETS.noon.eye, t);
      target = vec3Lerp(
        STATIC_PRESETS.sunrise.target,
        STATIC_PRESETS.noon.target,
        t,
      );
      fovDeg = lerp(
        STATIC_PRESETS.sunrise.fovDeg,
        STATIC_PRESETS.noon.fovDeg,
        t,
      );
    } else if (h < 16.0) {
      const t = smoothstep(13.5, 16.0, h);
      eye = vec3Lerp(STATIC_PRESETS.noon.eye, STATIC_PRESETS.sunset.eye, t);
      target = vec3Lerp(
        STATIC_PRESETS.noon.target,
        STATIC_PRESETS.sunset.target,
        t,
      );
      fovDeg = lerp(
        STATIC_PRESETS.noon.fovDeg,
        STATIC_PRESETS.sunset.fovDeg,
        t,
      );
    } else if (h < 19.5) {
      const t = smoothstep(18.5, 19.5, h);
      eye = vec3Lerp(STATIC_PRESETS.sunset.eye, STATIC_PRESETS.night.eye, t);
      target = vec3Lerp(
        STATIC_PRESETS.sunset.target,
        STATIC_PRESETS.night.target,
        t,
      );
      fovDeg = lerp(
        STATIC_PRESETS.sunset.fovDeg,
        STATIC_PRESETS.night.fovDeg,
        t,
      );
    } else {
      eye = [...STATIC_PRESETS.night.eye];
      target = [...STATIC_PRESETS.night.target];
      fovDeg = STATIC_PRESETS.night.fovDeg;
    }

    const sway = Math.sin(elapsedSec * 0.14) * 0.45;
    const bob = Math.cos(elapsedSec * 0.21) * 0.08;
    const finalEye: Vec3 = [eye[0] + sway, eye[1] + bob, eye[2]];
    return {eye: finalEye, target, fovDeg};
  }

  update(
    hours: number,
    elapsedSec: number,
    aspect: number,
    tod?: TimeOfDayState,
  ): CameraMatrices {
    const pose = this.evaluatePose(hours, elapsedSec);
    const safeAspect = Math.max(0.1, aspect);

    const groundY = sampleIslandHeight(pose.eye[0], pose.eye[2]);
    const position: Vec3 = [
      pose.eye[0],
      Math.max(pose.eye[1], groundY + 1.15),
      pose.eye[2],
    ];

    const dx = pose.target[0] - position[0];
    const dy = pose.target[1] - position[1];
    const dz = pose.target[2] - position[2];
    const horiz = Math.hypot(dx, dz) || 1;

    let baseYaw = Math.atan2(dx, dz);
    let basePitch = Math.atan2(dy, horiz);
    let fovDeg = pose.fovDeg;
    let fovYRad = (fovDeg * Math.PI) / 180;

    if (this.preset === 'cinematic') {
      const todState = tod ?? evaluateTimeOfDay(hours);
      const trackedDir = this.evaluateTrackedDirection(todState);
      const trackedElev = Math.asin(clamp(trackedDir[1], -1, 1));

      // Gently widen vertical FOV near midday so the high noon sun stays inside
      // the upper sky while preserving the volcanic peaks and turquoise bay below.
      fovDeg = lerp(50, 58, smoothstep(0.45, 0.78, trackedElev));
      fovYRad = (fovDeg * Math.PI) / 180;

      // Smoothly tilt pitch up only as needed to keep the tracked sun/moon
      // comfortably inside the top edge of the viewport.
      const minPitch = 0.115;
      const neededPitch = trackedElev - (fovYRad * 0.5 - 0.095);
      const smoothMaxPitch =
        0.5 *
        (minPitch + neededPitch + Math.hypot(minPitch - neededPitch, 0.06));
      basePitch = clamp(smoothMaxPitch, 0.06, 0.36);

      // Exact closed-form yaw solution placing trackedDir at horizontal u = 2/3
      // (ndc.x = +1/3) across any viewport aspect ratio and camera pitch:
      //   v_x = k * (L . f),  k = (1/3) * aspect * tan(fovY / 2)
      const targetNdcX = 1 / 3;
      const k = targetNdcX * safeAspect * Math.tan(fovYRad * 0.5);
      const r = Math.max(0.05, Math.hypot(trackedDir[0], trackedDir[2]));
      const alpha = Math.atan2(trackedDir[0], trackedDir[2]);
      const kCosPitch = k * Math.cos(basePitch);
      const phi = Math.atan2(kCosPitch, 1);
      const sinArg = clamp(
        (k * trackedDir[1] * Math.sin(basePitch)) /
          (r * Math.hypot(1, kCosPitch)),
        -0.98,
        0.98,
      );
      baseYaw = alpha + phi + Math.asin(sinArg);
    }

    const yaw = baseYaw + this.userYawOffset;
    const pitch = clamp(basePitch + this.userPitchOffset, -0.75, 0.85);
    const dist = Math.hypot(dx, dy, dz) * this.userDistanceScale;

    const target: Vec3 = [
      position[0] + Math.sin(yaw) * Math.cos(pitch) * dist,
      position[1] + Math.sin(pitch) * dist,
      position[2] + Math.cos(yaw) * Math.cos(pitch) * dist,
    ];

    const near = 0.2;
    const far = 4500.0;

    mat4LookAt(position, target, [0, 1, 0], this.view);
    mat4Perspective(fovYRad, safeAspect, near, far, this.proj);
    mat4Multiply(this.proj, this.view, this.viewProj);
    mat4Invert(this.viewProj, this.invViewProj);

    const reflEye: Vec3 = [position[0], -position[1], position[2]];
    const reflTarget: Vec3 = [target[0], -target[1], target[2]];
    mat4LookAt(reflEye, reflTarget, [0, 1, 0], this.reflView);
    mat4Multiply(this.proj, this.reflView, this.reflViewProj);

    return {
      position,
      target,
      view: this.view,
      proj: this.proj,
      viewProj: this.viewProj,
      invViewProj: this.invViewProj,
      reflViewProj: this.reflViewProj,
      fovYRad,
      near,
      far,
    };
  }
}
