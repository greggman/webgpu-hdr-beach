import {DisplayState, HdrModeOverride} from '../core/gpu_context';
import {formatClockHours} from '../scene/time_of_day';

export interface HudCallbacks {
  onTogglePause: () => void;
  onSeekHours: (hours: number) => void;
  onSelectCamera: (preset: string) => void;
  onSelectHdrOverride: (override: HdrModeOverride) => void;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

export const SUNRISE_HOURS = 5.5;
export const NOON_HOURS = 12.5;
export const SUNSET_HOURS = 16.0;
export const NIGHT_HOURS = 23.2;

const TIME_PRESETS: Array<{label: string; hours: number}> = [
  {label: 'Sunrise', hours: SUNRISE_HOURS},
  {label: 'Noon', hours: NOON_HOURS},
  {label: 'Sunset', hours: SUNSET_HOURS},
  {label: 'Night', hours: NIGHT_HOURS},
];

const CAMERA_PRESETS: Array<{label: string; id: string}> = [
  {label: 'Cinematic', id: 'cinematic'},
  {label: 'Hero Cove', id: 'hero'},
  {label: 'Shore & Flowers', id: 'flowers'},
  {label: 'Overview', id: 'overview'},
];

function createSvgIcon(
  kind: 'pause' | 'play' | 'sunrise' | 'sunset' | 'night',
): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '15');
  svg.setAttribute('height', '15');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'hud-icon-svg');

  const addEl = (tag: string, attrs: Record<string, string>) => {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, v);
    }
    svg.appendChild(el);
  };

  if (kind === 'pause') {
    svg.setAttribute('fill', 'currentColor');
    addEl('rect', {x: '6', y: '4', width: '4', height: '16', rx: '1.2'});
    addEl('rect', {x: '14', y: '4', width: '4', height: '16', rx: '1.2'});
    return svg;
  }

  if (kind === 'play') {
    svg.setAttribute('fill', 'currentColor');
    addEl('path', {d: 'M7 4.8L19.5 12L7 19.2Z'});
    return svg;
  }

  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');

  if (kind === 'sunrise') {
    addEl('path', {d: 'M12 3v7'});
    addEl('path', {d: 'M8.5 6.5L12 3l3.5 3.5'});
    addEl('path', {d: 'M4.5 12.5l1.5 1.5'});
    addEl('path', {d: 'M19.5 12.5L18 14'});
    addEl('path', {d: 'M7 18a5 5 0 0 1 10 0'});
    addEl('path', {d: 'M2 18h20'});
    return svg;
  }

  if (kind === 'sunset') {
    addEl('path', {d: 'M12 3v7'});
    addEl('path', {d: 'M8.5 6.5L12 10l3.5-3.5'});
    addEl('path', {d: 'M4.5 12.5l1.5 1.5'});
    addEl('path', {d: 'M19.5 12.5L18 14'});
    addEl('path', {d: 'M7 18a5 5 0 0 1 10 0'});
    addEl('path', {d: 'M2 18h20'});
    return svg;
  }

  // Night (crescent moon)
  addEl('path', {
    d: 'M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a6.6 6.6 0 0 0 11 11z',
  });
  return svg;
}

/**
 * Minimal, collapsible HUD constructed strictly via safe DOM APIs
 * (document.createElement / createElementNS / textContent — zero innerHTML).
 */
export class BeachHud {
  private readonly root: HTMLElement;
  private readonly clockText: HTMLSpanElement;
  private readonly hdrBadge: HTMLSpanElement;
  private readonly panel: HTMLDivElement;
  private readonly slider: HTMLInputElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly quickPauseBtn: HTMLButtonElement;
  private readonly camButtons = new Map<string, HTMLButtonElement>();
  private readonly hdrButtons = new Map<HdrModeOverride, HTMLButtonElement>();
  private expanded = false;
  private lastPaused: boolean | null = null;

  constructor(root: HTMLElement, callbacks: HudCallbacks, startHidden = false) {
    this.root = root;
    this.root.replaceChildren();
    if (startHidden) {
      this.root.classList.add('hidden');
    }

    const pill = document.createElement('div');
    pill.className = 'hud-pill';
    pill.setAttribute('role', 'toolbar');
    pill.setAttribute('aria-label', 'Time and display controls');

    const clockToggle = document.createElement('button');
    clockToggle.type = 'button';
    clockToggle.className = 'hud-clock-toggle';
    clockToggle.setAttribute('aria-expanded', 'false');
    clockToggle.title = 'Toggle controls';

    this.clockText = document.createElement('span');
    this.clockText.className = 'hud-clock-text';
    this.clockText.textContent = '12:00';
    clockToggle.appendChild(this.clockText);

    const dividerLeft = document.createElement('span');
    dividerLeft.className = 'hud-divider';
    dividerLeft.setAttribute('aria-hidden', 'true');

    this.quickPauseBtn = document.createElement('button');
    this.quickPauseBtn.type = 'button';
    this.quickPauseBtn.className = 'hud-icon-btn';
    this.quickPauseBtn.dataset.action = 'pause';
    this.quickPauseBtn.setAttribute('aria-label', 'Pause');
    this.quickPauseBtn.title = 'Pause';
    this.quickPauseBtn.appendChild(createSvgIcon('pause'));
    this.quickPauseBtn.addEventListener('click', () =>
      callbacks.onTogglePause(),
    );

    const sunriseIconBtn = document.createElement('button');
    sunriseIconBtn.type = 'button';
    sunriseIconBtn.className = 'hud-icon-btn';
    sunriseIconBtn.dataset.action = 'sunrise';
    sunriseIconBtn.setAttribute('aria-label', 'Sunrise (05:30)');
    sunriseIconBtn.title = 'Sunrise (05:30)';
    sunriseIconBtn.appendChild(createSvgIcon('sunrise'));
    sunriseIconBtn.addEventListener('click', () =>
      callbacks.onSeekHours(SUNRISE_HOURS),
    );

    const sunsetIconBtn = document.createElement('button');
    sunsetIconBtn.type = 'button';
    sunsetIconBtn.className = 'hud-icon-btn';
    sunsetIconBtn.dataset.action = 'sunset';
    sunsetIconBtn.setAttribute('aria-label', 'Sunset (16:00)');
    sunsetIconBtn.title = 'Sunset (16:00)';
    sunsetIconBtn.appendChild(createSvgIcon('sunset'));
    sunsetIconBtn.addEventListener('click', () =>
      callbacks.onSeekHours(SUNSET_HOURS),
    );

    const nightIconBtn = document.createElement('button');
    nightIconBtn.type = 'button';
    nightIconBtn.className = 'hud-icon-btn';
    nightIconBtn.dataset.action = 'night';
    nightIconBtn.setAttribute('aria-label', 'Night (23:12)');
    nightIconBtn.title = 'Night (23:12)';
    nightIconBtn.appendChild(createSvgIcon('night'));
    nightIconBtn.addEventListener('click', () =>
      callbacks.onSeekHours(NIGHT_HOURS),
    );

    const dividerRight = document.createElement('span');
    dividerRight.className = 'hud-divider';
    dividerRight.setAttribute('aria-hidden', 'true');

    const badgeToggle = document.createElement('button');
    badgeToggle.type = 'button';
    badgeToggle.className = 'hud-badge-toggle';
    badgeToggle.setAttribute('aria-expanded', 'false');
    badgeToggle.title = 'Toggle controls';

    this.hdrBadge = document.createElement('span');
    this.hdrBadge.className = 'hud-badge hud-badge-sdr';
    this.hdrBadge.textContent = 'SDR';
    badgeToggle.appendChild(this.hdrBadge);

    pill.appendChild(clockToggle);
    pill.appendChild(dividerLeft);
    pill.appendChild(this.quickPauseBtn);
    pill.appendChild(sunriseIconBtn);
    pill.appendChild(sunsetIconBtn);
    pill.appendChild(nightIconBtn);
    pill.appendChild(dividerRight);
    pill.appendChild(badgeToggle);

    this.panel = document.createElement('div');
    this.panel.className = 'hud-panel hidden';

    const toggleExpanded = () => {
      this.expanded = !this.expanded;
      clockToggle.setAttribute('aria-expanded', String(this.expanded));
      badgeToggle.setAttribute('aria-expanded', String(this.expanded));
      this.panel.classList.toggle('hidden', !this.expanded);
    };
    clockToggle.addEventListener('click', toggleExpanded);
    badgeToggle.addEventListener('click', toggleExpanded);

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
    if (this.lastPaused !== paused) {
      this.lastPaused = paused;
      this.pauseBtn.textContent = paused ? 'Play' : 'Pause';
      const label = paused ? 'Play' : 'Pause';
      this.quickPauseBtn.setAttribute('aria-label', label);
      this.quickPauseBtn.title = label;
      this.quickPauseBtn.replaceChildren(
        createSvgIcon(paused ? 'play' : 'pause'),
      );
    }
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
