import { ALPHABET, GESTURES, TWO_HANDS, WORD_SIGNS } from './lib/alphabet';
import { classifySign, type SignHit } from './lib/classifier';
import type { Landmark } from './lib/geometry';
import { readHandedness, type Handedness } from './lib/hand';
import { currentForeheadDist, makeMotionSample, readMotion, type MotionSample } from './lib/motion';
import { EMPTY_HOLD, SIGN_HOLD, majorityLabel, stepHold, type HoldState } from './lib/smoothing';
import { modelFeatureVector } from './lib/model-features';
import { predictTwoHands } from './lib/twohand';
import type { CalibrationSample } from './lib/calibration';
import { reduceTranscript, type TranscriptAction } from './lib/transcript';
import { describeCameraError, loadVision, openCamera, type VisionSuite } from './camera/vision';
import { sampleObservation, type SampleClip } from './demo/sample';
import { drawHands, drawVideoMirrored, paintBackdrop } from './ui/draw';

interface Frame {
  hands: { landmarks: Landmark[]; handedness: Handedness }[];
  face: Landmark[] | null;
}

const $ = <T extends HTMLElement>(id: string) => {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing #${id}`);
  return node as T;
};

export function startApp(): void {
  const CALIBRATION_KEY = 'signcam.calibration';
  const video = $<HTMLVideoElement>('video');
  const canvas = $<HTMLCanvasElement>('canvas');
  const viewport = $<HTMLDivElement>('viewport');
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas is unavailable');

  let showLandmarks = true;
  let models: VisionSuite | null = null;
  let modelsReady: Promise<VisionSuite> | null = null;
  let lastStamp = -1;
  let signHold: HoldState = { ...EMPTY_HOLD };
  let transcript = '';
  let motion: MotionSample[] = [];
  let fps = 0;
  let lastFrame = 0;
  let sampleStarted = 0;
  let sampling = false;
  let latestHit: SignHit | null = null;
  let labelHistory: (string | null)[] = [];
  let calibration: CalibrationSample[] = loadCalibration();
  let teaching: string | null = null;

  const liveLabel = $<HTMLParagraphElement>('live-label');
  const confidenceBar = $<HTMLDivElement>('confidence-bar');
  const holdBar = $<HTMLDivElement>('hold-bar');
  const confidenceNum = $<HTMLSpanElement>('confidence-num');
  const holdNum = $<HTMLSpanElement>('hold-num');
  const transcriptEl = $<HTMLParagraphElement>('transcript');
  const statusLine = $<HTMLParagraphElement>('status-line');
  const stageNote = $<HTMLParagraphElement>('stage-note');
  const sampleBadge = $<HTMLParagraphElement>('sample-badge');
  const fpsEl = $<HTMLParagraphElement>('fps');
  const debugList = $<HTMLDListElement>('debug-list');

  renderChart();
  renderGestures();
  renderWords();
  renderTranscript();
  renderTeachLetters();
  renderTeach();

  $<HTMLButtonElement>('start').addEventListener('click', () => void startCamera());
  $<HTMLButtonElement>('sample').addEventListener('click', () => {
    sampling = true;
    sampleStarted = performance.now();
    motion = [];
    sampleBadge.hidden = false;
    stageNote.hidden = true;
  });
  $<HTMLInputElement>('landmarks').addEventListener('change', (event) => {
    showLandmarks = (event.target as HTMLInputElement).checked;
  });
  $<HTMLButtonElement>('btn-space').addEventListener('click', () => commitAction({ type: 'space' }));
  $<HTMLButtonElement>('btn-delete').addEventListener('click', () => commitAction({ type: 'delete' }));
  $<HTMLButtonElement>('btn-clear').addEventListener('click', () => commitAction({ type: 'clear' }));
  $<HTMLButtonElement>('btn-copy').addEventListener('click', () => void copyTranscript());
  $<HTMLButtonElement>('teach-toggle').addEventListener('click', () => {
    const panel = $<HTMLDivElement>('teach-panel');
    panel.hidden = !panel.hidden;
  });
  $<HTMLButtonElement>('teach-record').addEventListener('click', () => {
    const selected = document.querySelector<HTMLElement>('#teach-letters .cell.active');
    teaching = selected?.dataset.letter ?? teaching;
    if (!teaching) return;
    calibration = calibration.filter((sample) => sample.label !== teaching);
    saveCalibration();
  });
  $<HTMLButtonElement>('teach-clear').addEventListener('click', () => {
    calibration = [];
    teaching = null;
    saveCalibration();
  });
  $<HTMLButtonElement>('teach-export').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(calibration)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'signcam-calibration.json';
    link.click();
    URL.revokeObjectURL(link.href);
  });
  $<HTMLButtonElement>('teach-import').addEventListener('click', () => $<HTMLInputElement>('teach-file').click());
  $<HTMLInputElement>('teach-file').addEventListener('change', async (event) => {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as CalibrationSample[];
      if (!Array.isArray(parsed)) return;
      calibration = parsed.filter((row) => row && typeof row.label === 'string' && Array.isArray(row.features));
      teaching = null;
      saveCalibration();
    } catch {
      statusLine.textContent = 'That calibration file could not be read.';
    }
  });
  video.addEventListener('loadedmetadata', fitCanvas);

  requestAnimationFrame(tick);

  async function startCamera(): Promise<void> {
    statusLine.textContent = '';
    stageNote.hidden = false;
    stageNote.textContent = 'Loading the vision models…';
    try {
      models = await ensureModels();
    } catch {
      stageNote.hidden = false;
      stageNote.textContent = 'The vision models could not be downloaded. Check the connection and reload.';
      statusLine.textContent = 'Model download failed.';
      return;
    }
    stageNote.textContent = 'Waiting for camera permission…';
    try {
      await openCamera(video);
      fitCanvas();
      stageNote.hidden = true;
      statusLine.textContent = '';
    } catch (error) {
      const reason = describeCameraError(error);
      const copy: Record<typeof reason, string> = {
        denied: 'Camera permission was blocked. Allow the camera for this site and try again.',
        missing: 'No camera was found.',
        busy: 'The camera is in use by another app.',
        unsupported: 'This browser cannot open a camera here.',
      };
      stageNote.hidden = false;
      stageNote.textContent = copy[reason];
      statusLine.textContent = copy[reason];
    }
  }

  function ensureModels(): Promise<VisionSuite> {
    if (models) return Promise.resolve(models);
    modelsReady ??= loadVision()
      .then((suite) => {
        models = suite;
        return suite;
      })
      .catch((error: unknown) => {
        modelsReady = null;
        throw error;
      });
    return modelsReady;
  }

  function fitCanvas(): void {
    const width = video.videoWidth || 960;
    const height = video.videoHeight || 720;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    viewport.style.aspectRatio = `${width} / ${height}`;
  }

  function stamp(now: number): number {
    lastStamp = now <= lastStamp ? lastStamp + 1 : now;
    return lastStamp;
  }

  function tick(now: number): void {
    requestAnimationFrame(tick);
    if (lastFrame) {
      const instant = 1000 / Math.max(now - lastFrame, 1);
      fps = fps === 0 ? instant : fps * 0.9 + instant * 0.1;
    }
    lastFrame = now;
    fpsEl.textContent = `${Math.round(fps)} fps`;

    const clip: SampleClip | null = sampling ? sampleObservation(now - sampleStarted) : null;
    if (sampling && !clip) {
      sampling = false;
      sampleBadge.hidden = true;
    }
    const seen = clip?.frame ?? detect(now);
    const aspect = clip?.aspect ?? (video.videoWidth > 0 && video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 1);
    const fromCamera = !clip && video.readyState >= 2;
    paint(seen, fromCamera);
    updateSign(seen, now, aspect);
    renderDebug(seen);
  }

  function detect(now: number): Frame {
    if (!models || video.readyState < 2) return { hands: [], face: null };
    const time = stamp(now);
    let hands: Frame['hands'] = [];
    let face: Landmark[] | null = null;
    let missed = false;
    try {
      const handsResult = models.hands.detectForVideo(video, time);
      hands = handsResult.landmarks.map((landmarks, index) => ({
        landmarks: toPoints(landmarks),
        handedness: readHandedness(handsResult.handedness[index]?.[0]?.categoryName),
      }));
    } catch {
      missed = true;
    }
    try {
      const faceResult = models.face.detectForVideo(video, time);
      face = faceResult.faceLandmarks[0] ? toPoints(faceResult.faceLandmarks[0]) : null;
    } catch {
      missed = true;
    }
    statusLine.textContent = missed ? 'The vision models missed a frame.' : '';
    return { hands, face };
  }

  function paint(seen: Frame, fromCamera: boolean): void {
    ctx!.clearRect(0, 0, canvas.width, canvas.height);
    if (fromCamera) drawVideoMirrored(ctx!, video, canvas.width, canvas.height);
    else paintBackdrop(ctx!, canvas.width, canvas.height);
    if (!showLandmarks) return;
    if (seen.hands.length) drawHands(ctx!, seen.hands, canvas.width, canvas.height, fromCamera);
  }

  function updateSign(seen: Frame, now: number, aspect: number): void {
    const hand = seen.hands[0];
    motion = motion.filter((sample) => now - sample.t <= 900);
    let hit: SignHit | null = null;
    if (hand) {
      motion.push(makeMotionSample(hand.landmarks, now, seen.face, aspect));
      const vector = modelFeatureVector(hand.landmarks, aspect);
      if (teaching && vector) {
        calibration.push({ label: teaching, features: vector });
        const mine = calibration.filter((sample) => sample.label === teaching);
        if (mine.length >= 24) {
          teaching = null;
          saveCalibration();
          renderTeach();
        } else {
          renderTeach();
        }
      }
      hit = classifySign(hand.landmarks, hand.handedness, {
        motion: readMotion(motion),
        foreheadDist: currentForeheadDist(motion),
        aspect,
        personal: calibration,
      });
      if (!teaching && seen.hands.length >= 2 && hit && hit.kind !== 'delete') {
        const ordered = [...seen.hands].sort((a, b) => a.landmarks[0].x - b.landmarks[0].x);
        const pair = predictTwoHands(ordered[0].landmarks, ordered[1].landmarks, aspect);
        if (pair) hit = { ...hit, kind: 'word', label: pair.label, confidence: pair.probability };
      }
    }
    latestHit = hit;
    labelHistory.push(hit && hit.kind !== 'none' ? hit.label : null);
    if (labelHistory.length > 12) labelHistory = labelHistory.slice(-12);
    const smoothed = majorityLabel(labelHistory);
    const step = stepHold(
      signHold,
      {
        label: smoothed,
        confidence: hit && smoothed === hit.label ? hit.confidence : hit?.confidence ?? 0,
      },
      now,
      SIGN_HOLD,
    );
    signHold = step.state;
    if (step.commit) commitAction(actionFor(step.commit));
    const shown = step.display;
    liveLabel.textContent = shown ? pretty(shown) : '—';
    liveLabel.classList.toggle('word', Boolean(shown && pretty(shown).length > 1));
    setMeter(confidenceBar, confidenceNum, hit?.confidence ?? 0);
    setMeter(holdBar, holdNum, step.progress);
    highlightSign(shown);
  }

  function commitAction(action: TranscriptAction): void {
    transcript = reduceTranscript(transcript, action);
    renderTranscript();
  }

  function renderTranscript(): void {
    const empty = transcript.length === 0;
    transcriptEl.textContent = empty ? 'Letters you hold will land here.' : transcript;
    transcriptEl.classList.toggle('empty', empty);
  }

  async function copyTranscript(): Promise<void> {
    const button = $<HTMLButtonElement>('btn-copy');
    try {
      await navigator.clipboard.writeText(transcript);
    } catch {
      const area = document.createElement('textarea');
      area.value = transcript;
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      area.remove();
    }
    button.textContent = 'Copied';
    window.setTimeout(() => {
      button.textContent = 'Copy';
    }, 1200);
  }

  function renderDebug(seen: Frame): void {
    const features = latestHit?.features;
    const rows: [string, string][] = [
      ['hand', seen.hands[0]?.handedness ?? '—'],
      ['hands', String(seen.hands.length)],
      ['label', latestHit?.label || '—'],
      ['confidence', latestHit ? latestHit.confidence.toFixed(2) : '—'],
      ['top 3', latestHit?.nearest.map((item) => `${item.label} ${Math.round(item.probability * 100)}%`).join('  ') || '—'],
      ['ext T I M R P', features ? features.extension.map((value) => value.toFixed(2)).join(' ') : '—'],
      ['fingerUp', features ? features.fingerUp.toFixed(2) : '—'],
      ['thumbFold', features ? features.thumbFold.toFixed(2) : '—'],
      ['hook', features ? features.indexHook.toFixed(2) : '—'],
      ['cross', features ? features.indexMiddleCross.toFixed(2) : '—'],
      ['cluster', features ? features.tipCluster.toFixed(2) : '—'],
    ];
    debugList.replaceChildren();
    for (const [label, value] of rows) {
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = label;
      dd.textContent = value;
      debugList.append(dt, dd);
    }
  }

  function renderChart(): void {
    const chart = $<HTMLDivElement>('chart');
    for (const entry of ALPHABET) {
      const cell = document.createElement('div');
      cell.className = 'cell';
      cell.dataset.sign = entry.letter;
      const strong = document.createElement('strong');
      const hint = document.createElement('span');
      strong.textContent = entry.letter;
      hint.textContent = entry.hint;
      cell.append(strong, hint);
      chart.append(cell);
    }
  }

  function renderGestures(): void {
    const chart = $<HTMLDivElement>('gesture-chart');
    chart.classList.add('gestures');
    for (const entry of [...GESTURES, ...TWO_HANDS]) {
      const cell = document.createElement('div');
      cell.className = 'cell';
      cell.dataset.sign = entry.label;
      const strong = document.createElement('strong');
      const hint = document.createElement('span');
      strong.textContent = entry.label;
      hint.textContent = entry.hint;
      cell.append(strong, hint);
      chart.append(cell);
    }
  }

  function renderWords(): void {
    const list = $<HTMLUListElement>('word-list');
    for (const word of WORD_SIGNS) {
      const item = document.createElement('li');
      const name = document.createElement('strong');
      const hint = document.createElement('span');
      name.textContent = word.label;
      hint.textContent = word.hint;
      item.append(name, hint);
      list.append(item);
    }
  }

  function loadCalibration(): CalibrationSample[] {
    try {
      const parsed = JSON.parse(localStorage.getItem(CALIBRATION_KEY) ?? '[]') as CalibrationSample[];
      return Array.isArray(parsed) ? parsed.filter((row) => row && typeof row.label === 'string' && Array.isArray(row.features)) : [];
    } catch {
      return [];
    }
  }

  function saveCalibration(): void {
    localStorage.setItem(CALIBRATION_KEY, JSON.stringify(calibration));
    renderTeach();
  }

  function renderTeach(): void {
    const status = $<HTMLParagraphElement>('teach-status');
    const counts = new Map<string, number>();
    for (const sample of calibration) counts.set(sample.label, (counts.get(sample.label) ?? 0) + 1);
    const recording = teaching ? `Recording ${teaching}: ${counts.get(teaching) ?? 0}/24. Hold still.` : '';
    const saved = [...counts.entries()].map(([letter, count]) => `${letter} ${count}`).join('  ');
    status.textContent = [recording, saved ? `Saved: ${saved}` : 'No personal samples yet.'].filter(Boolean).join(' ');
    document.querySelectorAll<HTMLElement>('#teach-letters .cell').forEach((cell) => {
      cell.classList.toggle('recording', cell.dataset.letter === teaching);
    });
  }

  function renderTeachLetters(): void {
    const box = $<HTMLDivElement>('teach-letters');
    const teachable = [
      ...ALPHABET.filter((entry) => entry.letter !== 'J' && entry.letter !== 'Z').map((entry) => entry.letter),
      ...GESTURES.map((entry) => entry.label),
    ];
    for (const label of teachable) {
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'cell';
      cell.dataset.letter = label;
      cell.textContent = label;
      cell.addEventListener('click', () => {
        teaching = null;
        box.querySelectorAll('.cell').forEach((other) => other.classList.toggle('active', other === cell));
        renderTeach();
      });
      box.append(cell);
    }
  }

}

function toPoints(points: { x: number; y: number; z?: number }[]): Landmark[] {
  return points.map((point) => ({ x: point.x, y: point.y, z: point.z }));
}

function pretty(label: string): string {
  if (label === 'space') return 'space';
  if (label === 'delete') return 'delete';
  return label;
}

function actionFor(label: string): TranscriptAction {
  if (label === 'space') return { type: 'space' };
  if (label === 'delete') return { type: 'delete' };
  if (label.length > 1) return { type: 'word', value: label };
  return { type: 'letter', value: label };
}

function setMeter(bar: HTMLElement, num: HTMLElement, value: number): void {
  const clamped = Math.max(0, Math.min(1, value));
  bar.style.width = `${Math.round(clamped * 100)}%`;
  num.textContent = `${Math.round(clamped * 100)}%`;
}

function highlightSign(label: string | null): void {
  document.querySelectorAll<HTMLElement>('#chart .cell, #gesture-chart .cell').forEach((cell) => {
    cell.classList.toggle('active', Boolean(label) && cell.dataset.sign === label);
  });
}
