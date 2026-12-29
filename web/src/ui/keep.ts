// The window for training without internet: one download, how far it is, and a way to get rid of it again.
import { Keeper, type Kept } from '../keep';
import { app, keepPage, list, wish } from '../offline';
import { make } from './pieces';

const mb = (bytes: number) => Math.round(bytes / 1e6);
/** What the window says, how far the download is, and what its yellow button does. */
export function words({ at, have, all }: Kept): { title: string; text: string; much: string; go: string | null } {
  const size = `${mb(all)} MB`, much = `${mb(have)} of ${size}`, some = mb(have) ? `${much} are on this device already. ` : '';
  switch (at) {
    case 'none': return !all ? { title: 'Train without internet', text: 'One moment.', much: '', go: null } : { title: 'Train without internet', text: `This page already opens without it. The tracker and the coach’s voice are bigger, so they’re only kept if you want them. It’s one download of ${size}.`, much, go: `Download ${size}` };
    case 'part': return { title: 'Part of it is here', text: `${some}It goes on from there.`, much, go: 'Get the rest' };
    case 'going': return { title: 'Downloading', text: 'You can close this and use FitForm. The download carries on.', much, go: 'Stop' };
    case 'whole': return { title: 'Ready without internet', text: `The tracker and the coach’s voice are on this device now. You can train with no signal at all.`, much, go: null };
    case 'failed': return { title: 'The download stopped', text: `${some}Check your connection and try again. It goes on from there.`, much, go: 'Try again' };
    case 'old': return { title: 'There’s a newer FitForm', text: 'Reload the page to get it. Then you can download it here.', much, go: 'Reload' };
    case 'full': return { title: 'There’s no room for it', text: `FitForm needs ${size} here. Make some room on this device and try again.`, much, go: 'Try again' };
  }
}

/** One download for the whole visit, whether the window is open or not. */
let keeper: Keeper | null = null, show: (now: Kept) => void = () => {};
const get = () => (keeper ??= new Keeper(new URL(list(), document.baseURI).href, new URL('./', document.baseURI).href, keepPage, now => show(now)));
/** After an update, gets the files that changed. */
export async function catchUp() { const k = get(); if ((await k.look()).length) await k.get(); }

/** Safari on an iPhone or iPad, and not the app on its Home Screen. */
const inSafari = () => (/iPhone|iPad/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)) && !matchMedia('(display-mode: standalone)').matches;
/** Opens the window. `said` tells somebody who closed it early that the download is done. */
export function open(said: (text: string) => void) {
  if (document.getElementById('keep')) return; const k = get(), from = document.activeElement as HTMLElement | null, button = (id: string, className: string, textContent: string, onclick: () => void) => make('button', { type: 'button', id, className, textContent, onclick });
  const title = make('h2', { id: 'keep-title' }), text = make('p', { id: 'keep-text' }), bar = make('progress', { id: 'keep-done', max: 1 }), much = make('p', { id: 'keep-much' }), close = button('keep-close', 'plain', 'Close', () => box.close());
  let since = 0; const go = button('keep-go', 'go', '', () => {
    if (performance.now() - since < 500) return; // the second half of a double click, on a button that says something else by now
    if (k.now.at === 'going') k.stop(); else if (k.now.at === 'old') location.reload(); else { wish.on = true; void navigator.storage?.persist?.(); /* so the browser won't throw it away when space gets tight */ void k.get(); }
  }), drop = button('keep-drop', 'plain', 'Delete it', () => { wish.on = false; void k.drop(); });
  const install = button('keep-app', 'plain', 'Install it as an app', () => { void app.offer?.prompt(); app.offer = null; install.hidden = true; close.focus(); }), phone = make('p', { className: 'phone', hidden: !inSafari(), textContent: 'On an iPhone or iPad, add FitForm to your Home Screen first, with Share and then Add to Home Screen. Open it there and download it there. Safari deletes it when you haven’t been here for a week.' });
  text.setAttribute('role', 'status'); bar.setAttribute('aria-label', 'Downloaded so far'); install.hidden = !app.offer;
  const box = make('dialog', { id: 'keep' }, title, text, phone, bar, much, make('div', { className: 'go-row' }, go, drop, install, close)); box.setAttribute('aria-labelledby', 'keep-title');
  go.hidden = true; let was = ''; show = now => {
    const w = words(now), had = document.activeElement; bar.value = now.all ? now.have / now.all : 0; much.textContent = w.much; const is = now.all ? now.at : `${now.at}, how big it is isn’t known yet`; if (was === is) return; if (!go.hidden) since = performance.now(); was = is; box.dataset.at = now.all ? now.at : 'looking';
    title.textContent = w.title; text.textContent = w.text; go.textContent = w.go ?? ''; go.hidden = !w.go; go.className = now.at === 'going' ? 'plain' : 'go'; drop.hidden = now.at !== 'whole' && now.at !== 'part'; if (had instanceof HTMLElement && had.hidden) (go.hidden ? close : go).focus();
  };
  box.onclose = () => { let before = k.now.at; show = now => { if (before === 'going' && now.at === 'whole') said('FitForm works without internet now.'); if (before === 'going' && ['failed', 'full', 'old'].includes(now.at)) said(`${words(now).title}. ${words(now).text}`); before = now.at; }; box.remove(); if (from?.isConnected) from.focus({ preventScroll: true }); };
  show(k.now); document.body.append(box); box.showModal(); void k.look().catch(() => { if (k.now.at !== 'going' && k.now.at !== 'old') show({ ...k.now, at: 'failed' }); }).finally(() => { if (box.open) (go.hidden ? close : go).focus(); });
}
