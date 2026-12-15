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

/**
 * Everyday gestures trained on HaGRID photos. The label is what the network
 * returns. Hints describe the shape. They are not a claim about ASL grammar.
 * "Inverted" is HaGRID's name for the same fingers with the hand turned over.
 */
export const GESTURES: readonly { label: string; hint: string }[] = [
  { label: 'call me', hint: 'Thumb and pinky out, like a phone' },
  { label: 'thumbs up', hint: 'Fist, thumb pointing up' },
  { label: 'thumbs down', hint: 'Fist, thumb pointing down' },
  { label: 'fist', hint: 'Closed fist' },
  { label: 'point', hint: 'Index finger up' },
  { label: 'two', hint: 'Index and middle up together' },
  { label: 'two inverted', hint: 'Two fingers, hand turned over' },
  { label: 'three', hint: 'Index, middle, and ring' },
  { label: 'three thumb', hint: 'Thumb, index, and middle' },
  { label: 'three spread', hint: 'Index, middle, and pinky' },
  { label: 'four', hint: 'Four fingers up, thumb in' },
  { label: 'open palm', hint: 'Open hand, fingers together' },
  { label: 'stop', hint: 'Palm facing the camera' },
  { label: 'stop inverted', hint: 'Open palm, hand turned over' },
  { label: 'peace', hint: 'Index and middle apart' },
  { label: 'peace inverted', hint: 'Peace sign, hand turned over' },
  { label: 'ok', hint: 'Thumb and index meet, three up' },
  { label: 'rock', hint: 'Index and pinky up' },
  { label: 'pinky', hint: 'Pinky up' },
  { label: 'middle finger', hint: 'Middle finger up' },
  { label: 'gun', hint: 'Index and middle forward, thumb up' },
  { label: 'thumb index', hint: 'Thumb and index out' },
  { label: 'quiet', hint: 'Index up, other fingers in' },
  { label: 'grab', hint: 'Fingers closing, as if taking something' },
  { label: 'grip', hint: 'Fingers curled, as if holding a small object' },
];

/** Two-hand poses. They need both hands in frame; Teach mode does not record them. */
export const TWO_HANDS: readonly { label: string; hint: string }[] = [
  { label: 'heart', hint: 'Both hands form a heart' },
  { label: 'pray', hint: 'Palms pressed together' },
  { label: 'camera', hint: 'Both hands frame a picture' },
  { label: 'double L', hint: 'Both hands make an L' },
  { label: 'timeout', hint: 'Two flat hands make a T' },
  { label: 'x', hint: 'Hands crossed in front of the chest' },
];

export const WORD_SIGNS: readonly { label: string; hint: string }[] = [
  { label: 'hello', hint: 'Wave, or open hand at the forehead' },
  { label: 'thank you', hint: 'Flat hand moves out from the chin' },
  { label: 'yes', hint: 'Fist nods' },
  { label: 'no', hint: 'Thumb, index, and middle together' },
  { label: 'I love you', hint: 'Thumb, index, and pinky' },
];
