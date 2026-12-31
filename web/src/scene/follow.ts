// The arena plays the home page's rep. The athlete, the view, the sign and the referees' lights follow the scroll.
import { BANDS, SIGNS, bandAt, type Beat } from '../ui/rep';
import type { Show } from './show';
import type { View } from './stage';

/** The page's words are on the left, and the sign leaves this share of the window to them. Next to the headline only the one on the athlete's right is lit. */
export const quiet = (beat: number) => (beat ? 0.52 : 0.72);

export class Follow {
  private at = -1; private band = -1; private lit = -1; private clock = 0;
  constructor(private show: Show) {}

  /** One moment of the rep: `p` is how far the page has been scrolled, and `seat` where you see it from. */
  tick(p: number, b: Beat, seat: Partial<View>, dt: number) {
    const { show } = this, { stage } = show, moved = this.at < 0 ? 0 : Math.abs(p - this.at), i = bandAt(p), was = this.band; this.at = p; this.clock += dt;
    // Nobody stands perfectly still.
    const sway = show.calm ? 0 : 0.012 * (0.5 - 0.5 * Math.cos(this.clock * 1.4)) * (1 - b.k);
    show.direct({ k: b.k + sway, found: b.found, red: b.red, blue: b.blue });
    stage.glide += (14 - stage.glide) * (1 - Math.exp(-0.9 * dt)); show.follow(seat, 1 - Math.exp(-moved * 36));
    if (i !== was) { this.band = i; stage.sign(SIGNS[i], quiet(i)); if (i !== 2 && was >= 0) stage.react('calm'); /* the opening ends with a cheer, and that goes on */ }
    if (i === 2) stage.react('bad'); // it stays red for as long as he's too high
    if (b.lights !== this.lit) { stage.judge([0, 1, 2].map(n => (n < b.lights ? true : null))); if (b.lights === 3 && this.lit >= 0) stage.react('good', 1); else if (i === BANDS.length - 1) stage.react(b.lights ? 'good' : 'calm'); this.lit = b.lights; }
  }
  /** Hands the stage back. */
  stop() { const { stage } = this.show; this.at = this.band = this.lit = -1; stage.glide = 3.4; this.show.direct(null); stage.judge(null); stage.react('calm'); stage.sign('FitForm', 0); }
}
