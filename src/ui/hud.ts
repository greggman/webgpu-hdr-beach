import {DisplayState, HdrModeOverride} from '../core/gpu_context';
import {formatClockHours} from '../scene/time_of_day';

export interface HudCallbacks {
  onTogglePause: () => void;
  onSeekHours: (hours: number) => void;
  onSelectCamera: (preset: string) => void;
  onSelectHdrOverride: (override: HdrModeOverride) => void;
}

const TIME_PRESETS: Array<{label: string; hours: number}> = [
  {label: 'Sunrise', hours: 6.18},
  {label: 'Noon', hours: 12.5},
  {label: 'Sunset', hours: 17.82},
  {label: 'Night', hours: 23.2},
];

const CAMERA_PRESETS: Array<{label: string; id: string}> = [
  {label: 'Cinematic', id: 'cinematic'},
  {label: 'Hero Cove', id: 'hero'},
  {label: 'Shore & Flowers', id: 'flowers'},
  {label: 'Overview', id: 'overview'},
];

/**
 * Minimal, collapsible HUD constructed strictly via safe DOM APIs
 * (document.createElement / textContent — zero innerHTML).
 */
export class BeachHud {
  private readonly root: HTMLElement;
  private readonly clockText: HTMLSpanElement;
  private readonly hdrBadge: HTMLSpanElement;
  private readonly panel: HTMLDivElement;
  private readonly slider: HTMLInputElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly camButtons = new Map<string, HTMLButtonElement>();
  private readonly hdrButtons = new Map<HdrModeOverride, HTMLButtonElement>();
  private expanded = false;

  constructor(root: HTMLElement, callbacks: HudCallbacks, startHidden = false) {
    this.root = root;
    this.root.replaceChildren();
    if (startHidden) {
      this.root.classList.add('hidden');
    }

    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'hud-pill';
    pill.setAttribute('aria-expanded', 'false');

    this.clockText = document.createElement('span');
    this.clockText.textContent = '12:00';

    this.hdrBadge = document.createElement('span');
    this.hdrBadge.className = 'hud-badge hud-badge-sdr';
    this.hdrBadge.textContent = 'SDR';

    pill.appendChild(this.clockText);
    pill.appendChild(this.hdrBadge);

    this.panel = document.createElement('div');
    this.panel.className = 'hud-panel hidden';

    pill.addEventListener('click', () => {
      this.expanded = !this.expanded;
      pill.setAttribute('aria-expanded', String(this.expanded));
      this.panel.classList.toggle('hidden', !this.expanded);
    });

    // Time scrubber row
    const timeRow = document.createElement('div');
    timeRow.className = 'hud-row';
    const timeLabel = document.createElement('span');
    timeLabel.textContent = '24h Cycle (3 min)';
    this.pauseBtn = document.createElement('button');
    this.pauseBtn.type = 'button';
    this.pauseBtn.className = 'hud-btn';
    this.pauseBtn.textContent = 'Pause';
    this.pauseBtn.addEventListener('click', () => callbacks.onTogglePause());
    timeRow.appendChild(timeLabel);
    timeRow.appendChild(this.pauseBtn);

    this.slider = document.createElement('input');
    this.slider.type = 'range';
    this.slider.min = '0';
    this.slider.max = '24';
    this.slider.step = '0.02';
    this.slider.value = '12';
    this.slider.className = 'hud-slider';
    this.slider.setAttribute('aria-label', 'Time of day in hours');
    this.slider.addEventListener('input', () => {
      callbacks.onSeekHours(Number(this.slider.value));
    });

    const timePresetRow = document.createElement('div');
    timePresetRow.className = 'hud-buttons';
    for (const preset of TIME_PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'hud-btn';
      btn.textContent = preset.label;
      btn.addEventListener('click', () => callbacks.onSeekHours(preset.hours));
      timePresetRow.appendChild(btn);
    }

    // Camera presets
    const camLabel = document.createElement('span');
    camLabel.textContent = 'Camera View';
    const camRow = document.createElement('div');
    camRow.className = 'hud-buttons';
    for (const preset of CAMERA_PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'hud-btn';
      btn.textContent = preset.label;
      btn.addEventListener('click', () => callbacks.onSelectCamera(preset.id));
      this.camButtons.set(preset.id, btn);
      camRow.appendChild(btn);
    }

    // HDR output mode selector
    const hdrLabel = document.createElement('span');
    hdrLabel.textContent = 'Output Range';
    const hdrRow = document.createElement('div');
    hdrRow.className = 'hud-buttons';
    const overrides: Array<{id: HdrModeOverride; label: string}> = [
      {id: 'auto', label: 'Auto'},
      {id: 'hdr', label: 'Force HDR'},
      {id: 'sdr', label: 'Force SDR'},
    ];
    for (const item of overrides) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'hud-btn';
      btn.textContent = item.label;
      btn.addEventListener('click', () =>
        callbacks.onSelectHdrOverride(item.id),
      );
      this.hdrButtons.set(item.id, btn);
      hdrRow.appendChild(btn);
    }

    this.panel.appendChild(timeRow);
    this.panel.appendChild(this.slider);
    this.panel.appendChild(timePresetRow);
    this.panel.appendChild(camLabel);
    this.panel.appendChild(camRow);
    this.panel.appendChild(hdrLabel);
    this.panel.appendChild(hdrRow);

    this.root.appendChild(pill);
    this.root.appendChild(this.panel);
  }

  updateClock(hours: number, paused: boolean): void {
    this.clockText.textContent = formatClockHours(hours);
    if (document.activeElement !== this.slider) {
      this.slider.value = hours.toFixed(2);
    }
    this.pauseBtn.textContent = paused ? 'Resume' : 'Pause';
  }

  updateDisplayState(state: DisplayState): void {
    if (state.canvasHdrActive) {
      this.hdrBadge.textContent = 'HDR';
      this.hdrBadge.className = 'hud-badge hud-badge-hdr';
    } else {
      this.hdrBadge.textContent = 'SDR';
      this.hdrBadge.className = 'hud-badge hud-badge-sdr';
    }
    for (const [key, btn] of this.hdrButtons) {
      btn.classList.toggle('hud-btn-active', key === state.override);
    }
  }

  updateCameraPreset(activePreset: string): void {
    for (const [key, btn] of this.camButtons) {
      btn.classList.toggle('hud-btn-active', key === activePreset);
    }
  }

  setVisible(visible: boolean): void {
    this.root.classList.toggle('hidden', !visible);
  }
}

export function showErrorBanner(banner: HTMLElement, message: string): void {
  banner.textContent = message;
  banner.classList.remove('hidden');
}
