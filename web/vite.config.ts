import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { build, defineConfig, type Plugin } from 'vite';
import { sort } from './src/files.ts';

/** What the built page may do: load and talk to its own site, and nothing else. So nothing about you can be sent anywhere, whatever a library tries.
    Workers don't read this, so src/private.ts does the same for them. */
function onlyHere(html: string): string {
  const own = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => `'sha256-${createHash('sha256').update(m[1]).digest('base64')}'`).join(' ');
  const rules = ["default-src 'self'", `script-src 'self' 'wasm-unsafe-eval' ${own}`, "style-src 'self' 'unsafe-inline'", "img-src 'self' blob: data:", "media-src 'self' blob:", "connect-src 'self' blob: data:", "worker-src 'self' blob:", "object-src 'none'", "base-uri 'none'", "form-action 'none'"];
  return html.replace('<meta name="viewport"', `<meta http-equiv="Content-Security-Policy" content="${rules.join('; ')}">\n<meta name="viewport"`);
}

const files = (dir: string) => readdirSync(dir, { recursive: true, withFileTypes: true }).filter(f => f.isFile()).map(f => relative(dir, join(f.parentPath, f.name))).sort();
/** Files from public/ keep their names when they change, so a browser could go on using an old one. In the built site their folders are named after what's in them. */
const named = () => Object.fromEntries(['body', 'hands', 'home', 'pose', 'room', 'voice'].map(name => {
  const dir = join(import.meta.dirname, 'public', name), all = createHash('sha256'); for (const f of files(dir)) all.update(f).update(readFileSync(join(dir, f))); return [name, `${name}.${all.digest('hex').slice(0, 8)}`];
}));

/** For using the site without internet: names the folders, writes down which files there are, and puts sw.js next to them. */
function keep(folders: Record<string, string>): Plugin {
  let out = '';
  return { name: 'keep', apply: 'build', configResolved(c) { out = resolve(c.root, c.build.outDir); }, async closeBundle() {
    for (const [from, to] of Object.entries(folders)) renameSync(join(out, from), join(out, to));
    const page = join(out, 'index.html'), html = readFileSync(page, 'utf8'), all = JSON.stringify(sort(files(out).map(path => ({ path, size: statSync(join(out, path)).size })))), name = `files.${createHash('sha256').update(all).update(html).digest('hex').slice(0, 8)}.json`;
    writeFileSync(join(out, name), all); writeFileSync(page, html.replace('<meta name="files" content="">', `<meta name="files" content="${name}">`));
    await build({ configFile: false, root: import.meta.dirname, publicDir: false, logLevel: 'error', define: { LIST: JSON.stringify(name) }, build: { outDir: out, emptyOutDir: false, target: 'es2022', lib: { entry: 'src/sw.ts', formats: ['es'], fileName: () => 'sw.js' } } });
  } };
}

// A relative base lets the built site run from any folder, such as a GitHub Pages project page.
export default defineConfig(({ command }) => {
  const folders: Record<string, string> = command === 'build' ? named() : {}, moved = (file: string) => file.replace(/^\/?([^/]+)/, (_, top: string) => folders[top] ?? top);
  return {
    base: './', build: { target: 'es2022' }, server: { host: '127.0.0.1' }, define: { FOLDERS: JSON.stringify(folders) },
    experimental: { renderBuiltUrl: (file, { type, hostType }) => (type === 'public' ? `${hostType === 'css' ? '../' : './'}${moved(file)}` : undefined) },
    plugins: [{ name: 'only-here', apply: 'build', transformIndexHtml: { order: 'post', handler: onlyHere } }, keep(folders)],
  };
});
