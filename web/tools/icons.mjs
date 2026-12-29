// Draws the app’s icons: the blue plate from the page’s own icon.
//   node tools/icons.mjs     makes public/icons/*.png
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

const out = new URL('../public/icons/', import.meta.url).pathname; mkdirSync(out, { recursive: true });
/** `edge` is how much room there is around the plate. Without one the blue goes all the way to the corners, for phones that cut icons into a shape of their own. */
const plate = (size, edge) => { const c = size / 2, r = edge === null ? size * 0.4 : c - edge * size, ring = (k, wide) => `<circle cx="${c}" cy="${c}" r="${r * k}" fill="none" stroke="#e9edec" stroke-width="${r * wide}"/>`; return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}">${edge === null ? `<rect width="${size}" height="${size}" fill="#1d5fd1"/>` : `<circle cx="${c}" cy="${c}" r="${r}" fill="#1d5fd1"/>`}${ring(0.667, 0.107)}<circle cx="${c}" cy="${c}" r="${r * 0.267}" fill="#e9edec"/></svg>`; };
const b = await chromium.launch(), p = await b.newPage();
for (const [name, size, edge] of [['192', 192, 0.02], ['512', 512, 0.02], ['full', 512, null], ['apple', 180, null]]) { await p.setViewportSize({ width: size, height: size }); await p.setContent(`<body style="margin:0">${plate(size, edge)}`); await p.screenshot({ path: `${out}${name}.png`, omitBackground: true }); console.log(`${name}.png`); }
await b.close();
