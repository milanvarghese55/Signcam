import { ALPHABET, WORD_SIGNS } from './lib/alphabet';
import { classifySign, type SignHit } from './lib/classifier';
import type { Landmark } from './lib/geometry';
import { readHandedness } from './lib/hand';
import { memeById, memeSrc, MEMES } from './lib/memes';
import { currentForeheadDist, makeMotionSample, readMotion, type MotionSample } from './lib/motion';
import { evaluatePoses, type MemeId, type PoseObservation } from './lib/poses';
import { lockSubject, type RawHand } from './lib/subject';
import { EMPTY_HOLD, MEME_HOLD, SIGN_HOLD, majorityLabel, stepHold, type HoldState } from './lib/smoothing';
import { modelFeatureVector } from './lib/model-features';
import type { CalibrationSample } from './lib/calibration';
import { reduceTranscript, type TranscriptAction } from './lib/transcript';
import { describeCameraError, loadVision, openCamera, type VisionSuite } from './camera/vision';
import { sampleObservation, type SampleClip } from './demo/sample';
import { drawHands, drawPose, drawVideoMirrored, paintBackdrop } from './ui/draw';

type Mode = 'sign' | 'meme';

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

  let mode: Mode = 'sign';
  let showLandmarks = true;
  let models: VisionSuite | null = null;
  let modelsReady: Promise<VisionSuite> | null = null;
  let lastStamp = -1;
  let signHold: HoldState = { ...EMPTY_HOLD };
  let memeHold: HoldState = { ...EMPTY_HOLD };
  let transcript = '';
  let motion: MotionSample[] = [];
  let fps = 0;
  let lastFrame = 0;
  let sampleStarted = 0;
  let sampling = false;
  let activeMeme: MemeId | null = null;
  let latestHit: SignHit | null = null;
  let labelHistory: (string | null)[] = [];
  let calibration: CalibrationSample[] = loadCalibration();
  let teaching: string | null = null;
  let subjectAnchor: { x: number; y: number } | null = null;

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
  const memeImage = $<HTMLImageElement>('meme-image');
  const memeCaption = $<HTMLParagraphElement>('meme-caption');
  const memeProgress = $<HTMLParagraphElement>('meme-progress');
  const snapButton = $<HTMLButtonElement>('snap');

  renderChart();
  renderWords();
  renderMemeGrid();
  renderTranscript();
  renderTeachLetters();
  renderTeach();

  $<HTMLButtonElement>('tab-sign').addEventListener('click', () => setMode('sign'));
  $<HTMLButtonElement>('tab-meme').addEventListener('click', () => setMode('meme'));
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
  snapButton.addEventListener('click', () => snap());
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

  function setMode(next: Mode): void {
    mode = next;
    signHold = { ...EMPTY_HOLD };
    memeHold = { ...EMPTY_HOLD };
    motion = [];
    latestHit = null;
    labelHistory = [];
    subjectAnchor = null;
    $<HTMLButtonElement>('tab-sign').classList.toggle('active', next === 'sign');
    $<HTMLButtonElement>('tab-meme').classList.toggle('active', next === 'meme');
    $<HTMLButtonElement>('tab-sign').setAttribute('aria-selected', String(next === 'sign'));
    $<HTMLButtonElement>('tab-meme').setAttribute('aria-selected', String(next === 'meme'));
    $<HTMLDivElement>('sign-panel').hidden = next !== 'sign';
    $<HTMLDivElement>('meme-panel').hidden = next !== 'meme';
    snapButton.hidden = next !== 'meme';
  }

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

    const clip: SampleClip | null = sampling ? sampleObservation(mode, now - sampleStarted) : null;
    if (sampling && !clip) {
      sampling = false;
      sampleBadge.hidden = true;
    }
    const seen = clip?.observation ?? detect(now);
    const aspect = clip?.aspect ?? (video.videoWidth > 0 && video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 1);
    seen.aspect = aspect;
    const fromCamera = !clip && video.readyState >= 2;
    paint(seen, fromCamera);
    if (mode === 'sign') updateSign(seen, now, aspect);
    else updateMeme(seen, now);
    renderDebug(seen);
  }

  function detect(now: number): PoseObservation {
    if (!models || video.readyState < 2) return { hands: [], face: null, pose: null };
    const time = stamp(now);
    const aspect = video.videoWidth > 0 && video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 1;
    let hands: RawHand[] = [];
    let faces: Landmark[][] = [];
    let poses: Landmark[][] = [];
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
      faces = faceResult.faceLandmarks.map((landmarks) => toPoints(landmarks));
    } catch {
      missed = true;
    }
    if (mode === 'meme') {
      try {
        const poseResult = models.pose.detectForVideo(video, time);
        poses = poseResult.landmarks.map((landmarks) => toPoints(landmarks));
      } catch {
        missed = true;
      }
      const locked = lockSubject({ poses, faces, hands, aspect, prefer: subjectAnchor });
      const anchor = locked.pose?.[0] ?? locked.face?.[1] ?? locked.face?.[0];
      if (anchor) subjectAnchor = { x: anchor.x, y: anchor.y };
      statusLine.textContent = missed ? 'The vision models missed a frame.' : '';
      return locked;
    }
    statusLine.textContent = missed ? 'The vision models missed a frame.' : '';
    return { hands, face: faces[0] ?? null, pose: null };
  }

  function paint(seen: PoseObservation, fromCamera: boolean): void {
    ctx!.clearRect(0, 0, canvas.width, canvas.height);
    if (fromCamera) drawVideoMirrored(ctx!, video, canvas.width, canvas.height);
    else paintBackdrop(ctx!, canvas.width, canvas.height);
    if (!showLandmarks) return;
    const mirror = fromCamera;
    if (seen.pose) drawPose(ctx!, seen.pose, canvas.width, canvas.height, mirror);
    if (seen.hands.length) drawHands(ctx!, seen.hands, canvas.width, canvas.height, mirror);
  }

  function updateSign(seen: PoseObservation, now: number, aspect: number): void {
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
    highlightLetter(shown);
  }

  function updateMeme(seen: PoseObservation, now: number): void {
    const evaluation = evaluatePoses(seen);
    const step = stepHold(
      memeHold,
      {
        label: evaluation.best?.id ?? null,
        confidence: evaluation.best?.confidence ?? 0,
      },
      now,
      MEME_HOLD,
    );
    memeHold = step.state;
    if (step.commit) showMeme(step.commit as MemeId);
    const name = step.display ? memeById(step.display as MemeId).title : 'no pose';
    const cooling = step.cooling ? ' · cooling down' : '';
    memeProgress.textContent = `${name}${cooling} · hold ${Math.round(step.progress * 100)}%`;
    document.querySelectorAll<HTMLElement>('.meme-card').forEach((card) => {
      card.classList.toggle('hot', card.dataset.id === (step.display ?? activeMeme));
    });
  }

  function showMeme(id: MemeId): void {
    activeMeme = id;
    const meme = memeById(id);
    memeImage.hidden = false;
    memeImage.src = memeSrc(meme.file);
    memeImage.alt = meme.title;
    memeCaption.textContent = meme.caption;
    memeImage.style.animation = 'none';
    void memeImage.offsetWidth;
    memeImage.style.animation = '';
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

  function snap(): void {
    const meme = activeMeme ? memeById(activeMeme) : null;
    const width = canvas.width;
    const height = canvas.height;
    const out = document.createElement('canvas');
    out.width = width * 2;
    out.height = height;
    const octx = out.getContext('2d');
    if (!octx) return;
    octx.drawImage(canvas, 0, 0);
    octx.fillStyle = '#12161e';
    octx.fillRect(width, 0, width, height);
    const finish = () => {
      const link = document.createElement('a');
      link.href = out.toDataURL('image/png');
      link.download = `signcam-${meme?.id ?? 'frame'}.png`;
      link.click();
    };
    if (!meme || memeImage.hidden || !memeImage.complete) {
      octx.fillStyle = '#e8eef8';
      octx.font = '600 42px Outfit, sans-serif';
      octx.fillText('Strike a pose', width + 48, height / 2);
      finish();
      return;
    }
    const scale = Math.min(width / memeImage.naturalWidth, height / memeImage.naturalHeight);
    const dw = memeImage.naturalWidth * scale;
    const dh = memeImage.naturalHeight * scale;
    octx.drawImage(memeImage, width + (width - dw) / 2, (height - dh) / 2, dw, dh);
    finish();
  }

  function renderDebug(seen: PoseObservation): void {
    const features = latestHit?.features;
    const rows: [string, string][] = [
      ['mode', mode],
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
      ['pose', seen.pose ? String(seen.pose.length) : 'none'],
      ['tracked', seen.pose ? `nose ${seen.pose[0].x.toFixed(2)},${seen.pose[0].y.toFixed(2)} · ${seen.hands.length} hand${seen.hands.length === 1 ? '' : 's'}` : seen.face ? 'face only' : 'none'],
      ['poses', evaluatePoses(seen).scores.slice(0, 3).map((score) => `${score.id} ${score.score.toFixed(2)}`).join('  ') || '—'],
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
      cell.dataset.letter = entry.letter;
      const strong = document.createElement('strong');
      const hint = document.createElement('span');
      strong.textContent = entry.letter;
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
    for (const entry of ALPHABET) {
      if (entry.letter === 'J' || entry.letter === 'Z') continue;
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'cell';
      cell.dataset.letter = entry.letter;
      cell.textContent = entry.letter;
      cell.addEventListener('click', () => {
        teaching = null;
        box.querySelectorAll('.cell').forEach((other) => other.classList.toggle('active', other === cell));
        renderTeach();
      });
      box.append(cell);
    }
  }

  function renderMemeGrid(): void {
    const grid = $<HTMLDivElement>('meme-grid');
    for (const meme of MEMES) {
      const card = document.createElement('article');
      card.className = 'meme-card';
      card.dataset.id = meme.id;
      const image = document.createElement('img');
      image.src = memeSrc(meme.file);
      image.alt = '';
      const text = document.createElement('div');
      const title = document.createElement('strong');
      const how = document.createElement('span');
      title.textContent = meme.title;
      how.textContent = meme.how;
      text.append(title, how);
      card.append(image, text);
      grid.append(card);
    }
  }
}

function toPoints(points: { x: number; y: number; z?: number; visibility?: number }[]): Landmark[] {
  return points.map((point) => ({
    x: point.x,
    y: point.y,
    z: point.z,
    visibility: typeof point.visibility === 'number' ? point.visibility : undefined,
  }));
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

function highlightLetter(label: string | null): void {
  document.querySelectorAll<HTMLElement>('#chart .cell').forEach((cell) => {
    cell.classList.toggle('active', Boolean(label) && cell.dataset.letter === label);
  });
}
