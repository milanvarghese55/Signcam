import { angleBetween, clamp, dist2d, midpoint, sub, type Landmark } from './geometry';
import { extractFeatures, LM, type Handedness } from './hand';
import { faceWidth } from './motion';

export const MEME_IDS = [
  'thinking',
  'drake-nah',
  'drake-yes',
  'facepalm',
  'mind-blown',
  'shrug',
  'pointing',
  'crossed-arms',
  'clasped',
] as const;

export type MemeId = (typeof MEME_IDS)[number];

export interface ObservedHand {
  landmarks: Landmark[];
  handedness: Handedness;
  /** Which of the tracked person's arms this hand is attached to. */
  bodySide?: 'left' | 'right';
}

export interface PoseObservation {
  hands: ObservedHand[];
  face: Landmark[] | null;
  pose: Landmark[] | null;
  /** Image width / height. 1 when the coordinates are already isotropic. */
  aspect?: number;
}

export interface PoseScore {
  id: MemeId;
  score: number;
}

export interface PoseEvaluation {
  best: { id: MemeId; confidence: number } | null;
  scores: PoseScore[];
}

const FACE = {
  nose: 1,
  forehead: 10,
  upperLip: 13,
  chin: 152,
  leftEye: 33,
  rightEye: 263,
  leftCheek: 234,
  rightCheek: 454,
} as const;

const BODY = {
  leftEar: 7,
  rightEar: 8,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
} as const;

function rising(value: number, zeroAt: number, oneAt: number): number {
  if (oneAt === zeroAt) return value >= oneAt ? 1 : 0;
  return clamp((value - zeroAt) / (oneAt - zeroAt), 0, 1);
}

function falling(value: number, oneAt: number, zeroAt: number): number {
  if (zeroAt === oneAt) return value <= oneAt ? 1 : 0;
  return clamp((zeroAt - value) / (zeroAt - oneAt), 0, 1);
}

function faceYaw(face: Landmark[]): number {
  const left = face[FACE.leftEye];
  const right = face[FACE.rightEye];
  const nose = face[FACE.nose];
  const width = Math.abs(right.x - left.x) || 1;
  return (nose.x - (left.x + right.x) / 2) / width;
}

function fingerCues(hand: ObservedHand) {
  const features = extractFeatures(hand.landmarks, hand.handedness);
  const others = Math.max(features.extension[2], features.extension[3], features.extension[4]);
  const four = (features.extension[1] + features.extension[2] + features.extension[3] + features.extension[4]) / 4;
  return { features, others, four, index: features.extension[1] };
}

function scoreThinking(input: PoseObservation, scale: number | null): number {
  if (!input.face || !scale) return 0;
  const face = input.face;
  let best = 0;
  for (const hand of input.hands) {
    const cues = fingerCues(hand);
    const tip = hand.landmarks[LM.INDEX_TIP];
    const gap = Math.min(dist2d(tip, face[FACE.upperLip]), dist2d(tip, face[FACE.chin]));
    const close = falling(gap / scale, 0.28, 0.95);
    const indexUp = rising(cues.index, 0.62, 0.88);
    const othersDown = falling(cues.others, 0.38, 0.62);
    best = Math.max(best, close * indexUp * othersDown);
  }
  return best;
}

function scoreFacepalm(input: PoseObservation, scale: number | null): number {
  if (!input.face || !scale) return 0;
  const nose = input.face[FACE.nose];
  let best = 0;
  for (const hand of input.hands) {
    const tips = [LM.INDEX_TIP, LM.MIDDLE_TIP, LM.RING_TIP, LM.PINKY_TIP];
    const closeTips = tips.filter((index) => dist2d(hand.landmarks[index], nose) < 0.72 * scale).length;
    const palm = midpoint(hand.landmarks[LM.WRIST], hand.landmarks[LM.MIDDLE_MCP]);
    const cover = falling(dist2d(palm, nose) / scale, 0.4, 1.2);
    const many = rising(closeTips, 2, 4);
    const cues = fingerCues(hand);
    const flat = rising((cues.features.extension[1] + cues.features.extension[2] + cues.features.extension[3]) / 3, 0.5, 0.82);
    best = Math.max(best, cover * many * flat);
  }
  return best;
}

function scoreMindBlown(input: PoseObservation, scale: number | null): number {
  if (!input.face || !scale || input.hands.length < 2) return 0;
  const face = input.face;
  const ordered = [...input.hands].sort((a, b) => a.landmarks[LM.WRIST].x - b.landmarks[LM.WRIST].x);
  const left = ordered[0];
  const right = ordered[ordered.length - 1];
  const leftGap = dist2d(left.landmarks[LM.WRIST], face[FACE.leftCheek]) / scale;
  const rightGap = dist2d(right.landmarks[LM.WRIST], face[FACE.rightCheek]) / scale;
  const leftLevel = Math.abs(left.landmarks[LM.WRIST].y - face[FACE.leftEye].y) / scale;
  const rightLevel = Math.abs(right.landmarks[LM.WRIST].y - face[FACE.rightEye].y) / scale;
  const near = falling(leftGap, 0.55, 1.35) * falling(rightGap, 0.55, 1.35);
  const level = falling(leftLevel, 0.45, 1.3) * falling(rightLevel, 0.45, 1.3);
  const open = (fingerCues(left).four + fingerCues(right).four) / 2;
  return near * level * (0.7 + 0.3 * rising(open, 0.35, 0.8));
}

function scoreDrakeNah(input: PoseObservation, scale: number | null): number {
  if (!input.face || !scale) return 0;
  const turned = rising(Math.abs(faceYaw(input.face)), 0.14, 0.3);
  const nose = input.face[FACE.nose];
  let best = 0;
  for (const hand of input.hands) {
    const cues = fingerCues(hand);
    const open = rising(cues.four, 0.62, 0.88) * rising(cues.features.extension[0], 0.45, 0.8);
    const wrist = hand.landmarks[LM.WRIST];
    const beside = rising(Math.abs(wrist.x - nose.x) / scale, 0.4, 0.9);
    const raised = falling((wrist.y - nose.y) / scale, 0.15, 1.5);
    const palm = midpoint(wrist, hand.landmarks[LM.MIDDLE_MCP]);
    const offFace = rising(dist2d(palm, nose) / scale, 0.45, 0.95);
    best = Math.max(best, open * beside * turned * raised * offFace);
  }
  return best;
}

function scoreDrakeYes(input: PoseObservation, scale: number | null): number {
  if (!input.face || !scale) return 0;
  const frontal = falling(Math.abs(faceYaw(input.face)), 0.06, 0.2);
  const nose = input.face[FACE.nose];
  const lip = input.face[FACE.upperLip];
  let best = 0;
  for (const hand of input.hands) {
    const cues = fingerCues(hand);
    const indexUp = rising(cues.index, 0.62, 0.9);
    const othersDown = falling(cues.others, 0.4, 0.65);
    const tip = hand.landmarks[LM.INDEX_TIP];
    const mcp = hand.landmarks[LM.INDEX_MCP];
    const below = rising((tip.y - nose.y) / scale, 0.2, 0.8);
    const offMouth = rising(dist2d(tip, lip) / scale, 0.5, 1);
    const dy = tip.y - mcp.y;
    const dx = Math.abs(tip.x - mcp.x);
    const vertical = rising(dy, 0.015, 0.08) * falling(dx / Math.max(dy, 0.001), 0.7, 1.8);
    best = Math.max(best, indexUp * othersDown * frontal * below * offMouth * vertical);
  }
  return best;
}

const MIN_VISIBILITY = 0.5;

function visible(point: Landmark | undefined): boolean {
  if (!point) return false;
  return point.visibility === undefined || point.visibility >= MIN_VISIBILITY;
}

function armVisible(pose: Landmark[] | null, side: 'left' | 'right'): boolean {
  if (!pose || pose.length < 17) return false;
  const shoulder = pose[side === 'left' ? BODY.leftShoulder : BODY.rightShoulder];
  const elbow = pose[side === 'left' ? BODY.leftElbow : BODY.rightElbow];
  const wrist = pose[side === 'left' ? BODY.leftWrist : BODY.rightWrist];
  return visible(shoulder) && visible(elbow) && visible(wrist);
}

function armStraightness(pose: Landmark[] | null, side: 'left' | 'right'): number | null {
  if (!armVisible(pose, side) || !pose) return null;
  const shoulder = pose[side === 'left' ? BODY.leftShoulder : BODY.rightShoulder];
  const elbow = pose[side === 'left' ? BODY.leftElbow : BODY.rightElbow];
  const wrist = pose[side === 'left' ? BODY.leftWrist : BODY.rightWrist];
  if (dist2d(shoulder, elbow) < 0.02 || dist2d(elbow, wrist) < 0.02) return null;
  const angle = angle2d(sub(shoulder, elbow), sub(wrist, elbow));
  return rising(angle, 2.2, 2.9);
}

function scorePointing(input: PoseObservation, scale: number | null): number {
  const frontal = input.face && scale ? falling(Math.abs(faceYaw(input.face)), 0.08, 0.28) : 0.7;
  let best = 0;
  for (const hand of input.hands) {
    const cues = fingerCues(hand);
    const indexUp = rising(cues.index, 0.62, 0.9);
    const othersDown = falling(cues.others, 0.42, 0.68);
    const tip = hand.landmarks[LM.INDEX_TIP];
    const mcp = hand.landmarks[LM.INDEX_MCP];
    const dx = tip.x - mcp.x;
    const dy = Math.abs(tip.y - mcp.y);
    const horizontal = rising(Math.abs(dx), 0.03, 0.1) * falling(dy / Math.max(Math.abs(dx), 0.001), 0.55, 1.5);
    const up = mcp.y - tip.y;
    const upward = rising(up, 0.02, 0.08) * falling(Math.abs(dx) / Math.max(up, 0.001), 0.55, 1.6);
    const offMouth =
      input.face && scale ? rising(dist2d(tip, input.face[FACE.upperLip]) / scale, 0.55, 1.1) : 1;
    const straight = hand.bodySide
      ? (armStraightness(input.pose, hand.bodySide) ?? 0)
      : Math.max(armStraightness(input.pose, 'left') ?? 0, armStraightness(input.pose, 'right') ?? 0);
    const far =
      input.face && scale ? rising(Math.abs(tip.x - input.face[FACE.nose].x) / scale, 0.7, 1.4) : 0.6;
    const reach = hand.bodySide ? straight : input.pose ? Math.max(straight, far * 0.5) : far;
    const sideways = indexUp * othersDown * horizontal * offMouth * frontal * (0.35 + 0.65 * reach);
    const raised = indexUp * othersDown * upward * offMouth * frontal;
    best = Math.max(best, sideways, raised);
  }
  return best;
}

/**
 * Angle in the image plane. Pose-landmark z is not on the same scale as x and
 * y (a wrist can sit at z = -1.5 while the shoulders span 0.3 in x), so a 3D
 * elbow angle does not match the bend a person can see. Shrug, crossed arms,
 * and a straight pointing arm all failed on a real camera for that reason.
 */
function angle2d(a: Landmark, b: Landmark): number {
  return angleBetween({ x: a.x, y: a.y, z: 0 }, { x: b.x, y: b.y, z: 0 });
}

function elbowBend(pose: Landmark[], side: 'left' | 'right'): number {
  const shoulder = pose[side === 'left' ? BODY.leftShoulder : BODY.rightShoulder];
  const elbow = pose[side === 'left' ? BODY.leftElbow : BODY.rightElbow];
  const wrist = pose[side === 'left' ? BODY.leftWrist : BODY.rightWrist];
  return angle2d(sub(shoulder, elbow), sub(wrist, elbow));
}

function scoreShrug(input: PoseObservation): number {
  const pose = input.pose;
  if (!pose || pose.length < 17) return 0;
  if (!armVisible(pose, 'left') || !armVisible(pose, 'right')) return 0;
  if (!visible(pose[BODY.leftEar]) || !visible(pose[BODY.rightEar])) return 0;
  const leftShoulder = pose[BODY.leftShoulder];
  const rightShoulder = pose[BODY.rightShoulder];
  const width = dist2d(leftShoulder, rightShoulder);
  if (width < 0.04) return 0;
  const drop =
    (leftShoulder.y - pose[BODY.leftEar].y + (rightShoulder.y - pose[BODY.rightEar].y)) / 2;
  const raised = falling(drop / width, 0.32, 0.7);
  const bent =
    falling(elbowBend(pose, 'left'), 1.7, 2.75) * falling(elbowBend(pose, 'right'), 1.7, 2.75);
  const mid = (leftShoulder.x + rightShoulder.x) / 2;
  const leftOut = rising(Math.abs(pose[BODY.leftWrist].x - mid) / width, 0.55, 0.95);
  const rightOut = rising(Math.abs(pose[BODY.rightWrist].x - mid) / width, 0.55, 0.95);
  const crossed = scoreCrossed(input);
  return raised * bent * leftOut * rightOut * (1 - crossed);
}

function scoreCrossed(input: PoseObservation): number {
  const pose = input.pose;
  if (!pose || pose.length < 17) return 0;
  if (!armVisible(pose, 'left') || !armVisible(pose, 'right')) return 0;
  const leftShoulder = pose[BODY.leftShoulder];
  const rightShoulder = pose[BODY.rightShoulder];
  const leftWrist = pose[BODY.leftWrist];
  const rightWrist = pose[BODY.rightWrist];
  const width = dist2d(leftShoulder, rightShoulder);
  if (width < 0.04) return 0;
  const leftCross = dist2d(leftWrist, rightShoulder) + 0.015 < dist2d(leftWrist, leftShoulder);
  const rightCross = dist2d(rightWrist, leftShoulder) + 0.015 < dist2d(rightWrist, rightShoulder);
  const bent =
    falling(elbowBend(pose, 'left'), 1.7, 2.8) * falling(elbowBend(pose, 'right'), 1.7, 2.8);
  const shoulderY = (leftShoulder.y + rightShoulder.y) / 2;
  const wristsY = (leftWrist.y + rightWrist.y) / 2;
  const torso = rising(wristsY - shoulderY, 0.02, 0.12) * falling(wristsY - shoulderY, width * 0.9, width * 1.8);
  return (leftCross && rightCross ? 1 : 0) * bent * torso;
}

/** Both wrists together in front of the chest. Distinct from crossed arms, where the wrists have swapped sides. */
function scoreClasped(input: PoseObservation): number {
  const pose = input.pose;
  if (!pose || pose.length < 17) return 0;
  if (!armVisible(pose, 'left') || !armVisible(pose, 'right')) return 0;
  const leftShoulder = pose[BODY.leftShoulder];
  const rightShoulder = pose[BODY.rightShoulder];
  const leftWrist = pose[BODY.leftWrist];
  const rightWrist = pose[BODY.rightWrist];
  const width = dist2d(leftShoulder, rightShoulder);
  if (width < 0.04) return 0;
  const together = falling(dist2d(leftWrist, rightWrist) / width, 0.22, 0.62);
  const mid = (leftShoulder.x + rightShoulder.x) / 2;
  const centered =
    falling(Math.abs(leftWrist.x - mid) / width, 0.22, 0.55) *
    falling(Math.abs(rightWrist.x - mid) / width, 0.22, 0.55);
  const shoulderY = (leftShoulder.y + rightShoulder.y) / 2;
  const wristsY = (leftWrist.y + rightWrist.y) / 2;
  const atChest =
    rising(wristsY - shoulderY, 0.02, 0.1) * falling(wristsY - shoulderY, width * 0.7, width * 1.7);
  const bent =
    falling(elbowBend(pose, 'left'), 1.7, 2.8) * falling(elbowBend(pose, 'right'), 1.7, 2.8);
  return together * centered * atChest * bent * (1 - scoreCrossed(input));
}

const SCORERS: { id: MemeId; score: (input: PoseObservation, scale: number | null) => number }[] = [
  { id: 'thinking', score: scoreThinking },
  { id: 'drake-nah', score: scoreDrakeNah },
  { id: 'drake-yes', score: scoreDrakeYes },
  { id: 'facepalm', score: scoreFacepalm },
  { id: 'mind-blown', score: scoreMindBlown },
  { id: 'shrug', score: (input) => scoreShrug(input) },
  { id: 'pointing', score: scorePointing },
  { id: 'crossed-arms', score: (input) => scoreCrossed(input) },
  { id: 'clasped', score: (input) => scoreClasped(input) },
];

/**
 * Score every meme pose. `best` is set only when one pose is clearly ahead,
 * so a shrug doesn't also fire as crossed arms.
 */
function withAspect(input: PoseObservation): PoseObservation {
  const aspect = input.aspect && input.aspect > 0.2 ? input.aspect : 1;
  if (aspect === 1) return input;
  const scale = (point: Landmark): Landmark => ({
    ...point,
    x: point.x * aspect,
    z: (point.z ?? 0) * aspect,
  });
  return {
    ...input,
    hands: input.hands.map((hand) => ({ ...hand, landmarks: hand.landmarks.map(scale) })),
    face: input.face?.map(scale) ?? null,
    pose: input.pose?.map(scale) ?? null,
    aspect: 1,
  };
}

export function evaluatePoses(input: PoseObservation): PoseEvaluation {
  const frame = withAspect(input);
  const scale = faceWidth(frame.face);
  const scores = SCORERS.map(({ id, score }) => ({
    id,
    score: clamp(score(frame, scale), 0, 1),
  })).sort((a, b) => b.score - a.score);
  const [first, second] = scores;
  const margin = first.score - (second?.score ?? 0);
  const best = first.score >= 0.62 && margin >= 0.1 ? { id: first.id, confidence: first.score } : null;
  return { best, scores };
}
