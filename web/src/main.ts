// What runs first. The home page's words and picture come before everything else. The 3D, the coach and the other screens follow once those are up.
import '@fontsource-variable/anybody/standard.css';
import '@fontsource-variable/atkinson-hyperlegible-next/wght.css';
import './ui/ui.css';
import './ui/home.css';
import { hearOffer } from './offline';
import { keepHome } from './private';
import { home } from './ui/home';

keepHome(); hearOffer(); home.start();
const wait = (ms: number) => new Promise(r => setTimeout(r, ms));
await Promise.race([wait(2500), Promise.all([document.querySelector<HTMLImageElement>('#still img')!.decode().catch(() => {}), document.fonts.load('900 40px "Anybody Variable"'), document.fonts.load('400 17px "Atkinson Hyperlegible Next Variable"')])]);
await new Promise(r => requestAnimationFrame(() => setTimeout(r)));
try { await import('./app'); } catch (e) {
  console.error(e); const again = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Reload', onclick: () => location.reload() });
  document.getElementById('alert')!.replaceChildren('The rest of FitForm did not load. Check your connection.', again);
}
