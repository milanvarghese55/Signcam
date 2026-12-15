import { describe, expect, it } from 'vitest';
import { MEMES } from '../src/lib/memes';
import { MEME_IDS } from '../src/lib/poses';

describe('monkey meme cards', () => {
  it('keeps one card per pose and points each card at a monkey still', () => {
    expect(MEMES.map((meme) => meme.id)).toEqual([...MEME_IDS]);
    expect(MEMES.map((meme) => [meme.id, meme.title, meme.file])).toEqual([
      ['thinking', 'Thinking', 'memes/thinking.webp'],
      ['drake-nah', 'Nope', 'memes/nope.webp'],
      ['drake-yes', 'Yes', 'memes/yes.webp'],
      ['facepalm', 'Facepalm', 'memes/facepalm.webp'],
      ['mind-blown', 'Mind blown', 'memes/mind-blown.webp'],
      ['shrug', 'Shrug', 'memes/shrug.webp'],
      ['pointing', "That's me", 'memes/pointing.webp'],
      ['crossed-arms', 'Unimpressed', 'memes/unimpressed.webp'],
      ['clasped', 'Smirk', 'memes/clasped.webp'],
    ]);
  });
});
