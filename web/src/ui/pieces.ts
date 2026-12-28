// Small pieces the screens share.
export type Call = 'good' | 'bad' | undefined;
/** Makes an element. `css` sets its own variables, and `call` its light. */
export const make = <K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<Omit<HTMLElementTagNameMap[K], 'style'>> & { css?: Record<string, number | string>; call?: Call } = {}, ...inside: (Node | string)[]) => {
  const { css, call, ...rest } = props, el = Object.assign(document.createElement(tag), rest); el.append(...inside);
  for (const [k, v] of Object.entries(css ?? {})) el.style.setProperty(k, typeof v === 'number' ? v.toFixed(3) : v); if (call) el.dataset.call = call; return el;
};

/** Marks a box while there's more to scroll to, so its end can fade out. */
export function softEnd(box: HTMLElement, side = false) {
  const see = () => { box.toggleAttribute('data-more', side ? box.scrollWidth - box.scrollLeft - box.clientWidth > 8 : box.scrollHeight - box.scrollTop - box.clientHeight > 8); };
  box.addEventListener('scroll', see, { passive: true }); const o = new ResizeObserver(see); o.observe(box); for (const c of box.children) o.observe(c);
}

/** How somebody asked for something: with the keys, with a button that's somewhere else, or by pointing at it. */
export type By = 'keys' | 'button' | '';
/** Columns next to each other, of which one is chosen, with a click or with the arrow keys. Moving the mouse over another one peeks at it. */
export class Choice {
  at = -1;
  constructor(readonly box: HTMLElement, private cols: HTMLElement[], label: string, pick: (i: number, by: By) => void, peek: (i: number) => void) {
    box.setAttribute('role', 'radiogroup'); box.setAttribute('aria-label', label); softEnd(box, true); box.onpointerleave = () => { if (this.at >= 0) peek(this.at); };
    cols.forEach((b, i) => { b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', 'false'); b.tabIndex = -1; b.onclick = () => pick(i, ''); b.onpointermove = e => { if (e.pointerType === 'mouse') peek(i); }; }); // only once the mouse really moves, not when the page appears under it
    box.onkeydown = e => {
      const n = cols.length, to = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? this.at + 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? this.at - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? n - 1 : null;
      if (to !== null) { e.preventDefault(); pick((to + n) % n, 'keys'); }
    };
  }
  /** Marks one as chosen, and scrolls sideways until it's in view. */
  show(at: number, by: By = '') {
    this.at = at; this.cols.forEach((b, i) => { b.setAttribute('aria-checked', String(i === at)); b.tabIndex = i === at ? 0 : -1; }); const b = this.cols[at], x = b.getBoundingClientRect().left - this.box.getBoundingClientRect().left + this.box.scrollLeft; if (by) b.focus({ preventScroll: by === 'button' });
    this.box.scrollLeft = Math.min(x, Math.max(this.box.scrollLeft, x + b.offsetWidth - this.box.clientWidth));
  }
}
