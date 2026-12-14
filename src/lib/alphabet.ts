export interface AlphabetEntry {
  letter: string;
  hint: string;
}

/** Short cues for the on-screen chart. J and Z are motion, not a still shape. */
export const ALPHABET: readonly AlphabetEntry[] = [
  { letter: 'A', hint: 'Fist, thumb out' },
  { letter: 'B', hint: 'Four up, thumb in' },
  { letter: 'C', hint: 'Open curve' },
  { letter: 'D', hint: 'Index up, pad closed' },
  { letter: 'E', hint: 'Fingers over thumb' },
  { letter: 'F', hint: 'OK, three up' },
  { letter: 'G', hint: 'Index to the side' },
  { letter: 'H', hint: 'Two to the side' },
  { letter: 'I', hint: 'Pinky up' },
  { letter: 'J', hint: 'Pinky draws a J' },
  { letter: 'K', hint: 'Index, middle, thumb' },
  { letter: 'L', hint: 'L shape' },
  { letter: 'M', hint: 'Thumb under three' },
  { letter: 'N', hint: 'Thumb under two' },
  { letter: 'O', hint: 'Tips meet' },
  { letter: 'P', hint: 'K, pointing down' },
  { letter: 'Q', hint: 'G, pointing down' },
  { letter: 'R', hint: 'Fingers crossed' },
  { letter: 'S', hint: 'Fist, thumb across' },
  { letter: 'T', hint: 'Thumb between fingers' },
  { letter: 'U', hint: 'Two together' },
  { letter: 'V', hint: 'Two apart' },
  { letter: 'W', hint: 'Three up' },
  { letter: 'X', hint: 'Index hooked' },
  { letter: 'Y', hint: 'Thumb and pinky' },
  { letter: 'Z', hint: 'Index draws a Z' },
];

export const WORD_SIGNS: readonly { label: string; hint: string }[] = [
  { label: 'hello', hint: 'Wave, or open hand at the forehead' },
  { label: 'thank you', hint: 'Flat hand moves out from the chin' },
  { label: 'yes', hint: 'Fist nods' },
  { label: 'no', hint: 'Thumb, index, and middle together' },
  { label: 'I love you', hint: 'Thumb, index, and pinky' },
];
