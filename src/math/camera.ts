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
} from './vec_mat';
import {sampleIslandHeight} from '../scene/island_geography';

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
  // Iconic postcard view: curved white/wet beach foreground, palms framing
  // left & right, hibiscus/plumeria cluster lower-right, turquoise bay, and
  // volcanic peaks on left-center third with open ocean on right.
  hero: {
    eye: [19.5, 2.55, 11.2],
    target: [-16.0, 5.2, -34.0],
    fovDeg: 48,
  },
  // Morning view catching the rising eastern sun over the glowing calm bay
  sunrise: {
    eye: [-14.0, 2.45, 11.5],
    target: [28.0, 4.8, -22.0],
    fovDeg: 50,
  },
  // Midday bright turquoise lagoon, dappled palm shadows & towering peaks
  noon: {
    eye: [16.5, 2.85, 12.2],
    target: [-14.0, 4.2, -34.0],
    fovDeg: 50,
  },
  // Sunset view aligning the blazing descending sun beside the hero volcanic peak
  sunset: {
    eye: [21.0, 2.35, 10.5],
    target: [-24.0, 5.8, -30.0],
    fovDeg: 48,
  },
  // Night sky view elevating gaze slightly for moon, stars & Milky Way + surf
  night: {
    eye: [18.0, 2.35, 11.8],
    target: [-14.0, 10.2, -32.0],
    fovDeg: 54,
  },
  // Close-up of foreground tropical flowers, coastal boulders, wet sand & surf
  flowers: {
    eye: [12.4, 1.55, 8.8],
    target: [4.2, 1.35, -3.5],
    fovDeg: 44,
  },
  // Elevated scenic overview of the entire crescent cove and volcanic island
  overview: {
    eye: [42.0, 22.0, 38.0],
    target: [-25.0, 6.0, -55.0],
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

  /**
   * Computes smooth 24-hour cinematic camera pose so Sunrise, Noon, Sunset,
   * and Night each enjoy an iconic composition while maintaining gentle motion.
   */
  private evaluatePose(hours: number, elapsedSec: number): CameraPose {
    if (this.preset !== 'cinematic') {
      return STATIC_PRESETS[this.preset];
    }

    // Smooth keyframes across the 24-hour cycle
    const h = ((hours % 24) + 24) % 24;
    let eye: Vec3;
    let target: Vec3;
    let fovDeg: number;

    if (h < 5.0) {
      // Deep night -> pre-dawn gentle transition toward sunrise side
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
      // Sunrise -> morning/noon sweep across the beach cove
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
    } else if (h < 16.5) {
      // Midday -> afternoon transition to sunset hero vista
      const t = smoothstep(14.0, 16.5, h);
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
    } else if (h < 20.0) {
      // Sunset -> twilight -> starry night gaze
      const t = smoothstep(18.5, 20.0, h);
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

    // Subtle organic breathing drift
    const sway = Math.sin(elapsedSec * 0.14) * 0.45;
    const bob = Math.cos(elapsedSec * 0.21) * 0.08;
    const finalEye: Vec3 = [eye[0] + sway, eye[1] + bob, eye[2]];

    // Ensure camera always remains comfortably above the sand surface
    const groundY = sampleIslandHeight(finalEye[0], finalEye[2]);
    finalEye[1] = Math.max(finalEye[1], groundY + 1.45);

    return {eye: finalEye, target, fovDeg};
  }

  update(hours: number, elapsedSec: number, aspect: number): CameraMatrices {
    const pose = this.evaluatePose(hours, elapsedSec);

    const groundY = sampleIslandHeight(pose.eye[0], pose.eye[2]);
    const position: Vec3 = [
      pose.eye[0],
      Math.max(pose.eye[1], groundY + 1.35),
      pose.eye[2],
    ];

    // Apply optional interactive user orbit offsets around view direction
    const dx = pose.target[0] - position[0];
    const dy = pose.target[1] - position[1];
    const dz = pose.target[2] - position[2];
    const horiz = Math.hypot(dx, dz) || 1;
    const baseYaw = Math.atan2(dx, dz);
    const basePitch = Math.atan2(dy, horiz);

    const yaw = baseYaw + this.userYawOffset;
    const pitch = clamp(basePitch + this.userPitchOffset, -0.75, 0.85);
    const dist = Math.hypot(dx, dy, dz) * this.userDistanceScale;

    const target: Vec3 = [
      position[0] + Math.sin(yaw) * Math.cos(pitch) * dist,
      position[1] + Math.sin(pitch) * dist,
      position[2] + Math.cos(yaw) * Math.cos(pitch) * dist,
    ];

    const fovYRad = (pose.fovDeg * Math.PI) / 180;
    const near = 0.2;
    const far = 4500.0;

    mat4LookAt(position, target, [0, 1, 0], this.view);
    mat4Perspective(fovYRad, Math.max(0.1, aspect), near, far, this.proj);
    mat4Multiply(this.proj, this.view, this.viewProj);
    mat4Invert(this.viewProj, this.invViewProj);

    // Planar reflection camera mirrored across sea level Y = 0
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
