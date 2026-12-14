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
    file: 'memes/thinking.svg',
    how: 'Index finger on your lips or chin',
    caption: 'Let me think.',
  },
  {
    id: 'drake-nah',
    title: 'Nah',
    file: 'memes/drake-nah.svg',
    how: 'Open palm, face turned away',
    caption: 'Not that one.',
  },
  {
    id: 'drake-yes',
    title: 'Yes',
    file: 'memes/drake-yes.svg',
    how: 'Point down, face the camera',
    caption: 'That one.',
  },
  {
    id: 'facepalm',
    title: 'Facepalm',
    file: 'memes/facepalm.svg',
    how: 'Open hand over your face',
    caption: 'I can\'t.',
  },
  {
    id: 'mind-blown',
    title: 'Mind blown',
    file: 'memes/mind-blown.svg',
    how: 'Both hands at the sides of your head',
    caption: 'Whoa.',
  },
  {
    id: 'shrug',
    title: 'Shrug',
    file: 'memes/shrug.svg',
    how: 'Shoulders up, elbows bent, hands out',
    caption: 'No idea.',
  },
  {
    id: 'pointing',
    title: "That's me",
    file: 'memes/pointing.svg',
    how: 'Point off to the side, arm out',
    caption: 'That\'s me.',
  },
  {
    id: 'crossed-arms',
    title: 'Crossed arms',
    file: 'memes/crossed-arms.svg',
    how: 'Fold your arms across your chest',
    caption: 'Unimpressed.',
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
