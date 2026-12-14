export type TranscriptAction =
  | { type: 'letter'; value: string }
  | { type: 'word'; value: string }
  | { type: 'space' }
  | { type: 'delete' }
  | { type: 'clear' };

export function reduceTranscript(text: string, action: TranscriptAction): string {
  switch (action.type) {
    case 'letter':
      return text + action.value;
    case 'word': {
      if (!action.value) return text;
      const gap = text.length > 0 && !/\s$/.test(text) ? ' ' : '';
      return text + gap + action.value;
    }
    case 'space':
      return text.endsWith(' ') ? text : `${text} `;
    case 'delete':
      return text.slice(0, -1);
    case 'clear':
      return '';
    default: {
      const _exhaustive: never = action;
      return _exhaustive;
    }
  }
}
