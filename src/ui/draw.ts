import { HAND_CONNECTIONS, type Handedness } from '../lib/hand';
import type { Landmark } from '../lib/geometry';

export interface DrawableHand {
  landmarks: Landmark[];
  handedness: Handedness;
}

function xy(point: Landmark, width: number, height: number, mirror: boolean): [number, number] {
  const x = mirror ? 1 - point.x : point.x;
  return [x * width, point.y * height];
}

/** Mirror the webcam so the preview behaves like a mirror. Landmarks use the same flip. */
export function drawVideoMirrored(
  ctx: CanvasRenderingContext2D,
  video: HTMLVideoElement,
  width: number,
  height: number,
): void {
  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, width, height);
  ctx.restore();
}

export function drawHands(
  ctx: CanvasRenderingContext2D,
  hands: DrawableHand[],
  width: number,
  height: number,
  mirror: boolean,
): void {
  ctx.save();
  ctx.lineWidth = Math.max(2, width / 180);
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(94, 224, 181, 0.9)';
  ctx.fillStyle = '#f0b429';
  for (const hand of hands) {
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const [x1, y1] = xy(hand.landmarks[a], width, height, mirror);
      const [x2, y2] = xy(hand.landmarks[b], width, height, mirror);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    ctx.stroke();
    for (const point of hand.landmarks) {
      const [x, y] = xy(point, width, height, mirror);
      ctx.beginPath();
      ctx.arc(x, y, Math.max(2.5, width / 140), 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export function paintBackdrop(ctx: CanvasRenderingContext2D, width: number, height: number): void {
  const gradient = ctx.createLinearGradient(0, 0, width, height);
  gradient.addColorStop(0, '#171c26');
  gradient.addColorStop(1, '#10141b');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);
}
