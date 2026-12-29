// Which of the built site's files are kept for use without internet: the ones it opens with by themselves, with the coach's words, and the big ones when somebody asks. Used by the build, the page and sw.ts.

/** Paths from the site's own folder. The big ones have their size in bytes, to show how far a download is. */
export interface Files { start: string[]; all: [path: string, size: number][] }
export const START = 'fitform-start', ALL = 'fitform-all';

/** Nobody needs these without internet: the page's own address (sw.ts keeps that), what only shops, search engines and other apps ask for, and the tracker's engine for browsers that can't run it in the background. */
const LEFT = /^(index\.html|sw\.js|files\.|preview\.jpg|manifest\.webmanifest|icons\/)|LICENSE|vision_wasm_internal\./, BIG = /^(pose|hands)[./]|^voice\b.*\.mp3$|\.wasm$/;

export function sort(files: { path: string; size: number }[]): Files {
  const all = files.filter(f => !LEFT.test(f.path)).sort((a, b) => (a.path < b.path ? -1 : 1));
  return { start: all.filter(f => !BIG.test(f.path)).map(f => f.path), all: all.filter(f => BIG.test(f.path)).map(f => [f.path, f.size]) };
}
