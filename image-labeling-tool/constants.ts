export const MIN_SECONDS_PER_IMAGE_FOR_SAVE = 1;
export const BATCH_SIZE = 10;
export const MAX_BATCH_SIZE = 150;

export const TAILWIND_COLORS: { [key: string]: string } = {
  lime: '#84cc16',
  yellow: '#eab308',
  orange: '#f97316',
  purple: '#8b5cf6',
  pink: '#ec4899',
  teal: '#14b8a6',
  indigo: '#6366f1',
  gray: '#6b7280',
  cyan: '#06b6d4',
  magenta: '#d946ef', // using fuchsia-500 for magenta
  red: '#ef4444',
};

export const PREDEFINED_COLOR_NAMES = ['lime', 'yellow', 'orange', 'purple', 'pink', 'teal', 'indigo', 'gray'];

export const hexToRgb = (hex: string): string => {
  const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
  return result
    ? `${parseInt(result[1], 16)}, ${parseInt(result[2], 16)}, ${parseInt(result[3], 16)}`
    : '255, 0, 0'; // default to red
};