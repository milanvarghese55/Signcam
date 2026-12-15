import { MEME_IDS, type MemeId } from './poses';

export interface MemeCard {
  id: MemeId;
  title: string;
  /** Path under public/, without a leading slash. */
  file: string;
  how: string;
  caption: string;
}

export const MEMES: readonly MemeCard[] = [
  {
    id: 'thinking',
    title: 'Thinking',
    file: 'memes/thinking.webp',
    how: 'Index finger on your lips or chin',
    caption: 'Let me think.',
  },
  {
    id: 'drake-nah',
    title: 'Nope',
    file: 'memes/nope.webp',
    how: 'Open palm, face turned away',
    caption: 'Nope.',
  },
  {
    id: 'drake-yes',
    title: 'Yes',
    file: 'memes/yes.webp',
    how: 'Point down, face the camera',
    caption: 'That one.',
  },
  {
    id: 'facepalm',
    title: 'Facepalm',
    file: 'memes/facepalm.webp',
    how: 'Open hand over your face',
    caption: 'I can\'t.',
  },
  {
    id: 'mind-blown',
    title: 'Mind blown',
    file: 'memes/mind-blown.webp',
    how: 'Both hands at the sides of your head',
    caption: 'Whoa.',
  },
  {
    id: 'shrug',
    title: 'Shrug',
    file: 'memes/shrug.webp',
    how: 'Shoulders up, elbows bent, hands out',
    caption: 'No idea.',
  },
  {
    id: 'pointing',
    title: "That's me",
    file: 'memes/pointing.webp',
    how: 'Point up, or off to the side',
    caption: 'That\'s me.',
  },
  {
    id: 'crossed-arms',
    title: 'Unimpressed',
    file: 'memes/unimpressed.webp',
    how: 'Fold your arms across your chest',
    caption: 'Unimpressed.',
  },
  {
    id: 'clasped',
    title: 'Smirk',
    file: 'memes/clasped.webp',
    how: 'Clasp your hands in front of your chest',
    caption: 'Heh.',
  },
];

const byId = new Map(MEMES.map((meme) => [meme.id, meme]));

export function memeById(id: MemeId): MemeCard {
  const meme = byId.get(id);
  if (!meme) throw new Error(`Unknown meme ${id}`);
  return meme;
}

export function memeSrc(file: string): string {
  const base = import.meta.env.BASE_URL;
  return `${base}${file}`;
}

export function isMemeId(value: string): value is MemeId {
  return (MEME_IDS as readonly string[]).includes(value);
}
