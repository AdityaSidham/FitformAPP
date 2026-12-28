import { createHash } from 'node:crypto';
import { defineConfig } from 'vite';

/** What the built page may do: load and talk to its own site, and nothing else. So nothing about you can be sent anywhere, whatever a library tries.
    Workers don't read this, so src/private.ts does the same for them. */
function onlyHere(html: string): string {
  const own = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => `'sha256-${createHash('sha256').update(m[1]).digest('base64')}'`).join(' ');
  const rules = ["default-src 'self'", `script-src 'self' 'wasm-unsafe-eval' ${own}`, "style-src 'self' 'unsafe-inline'", "img-src 'self' blob: data:", "media-src 'self' blob:", "connect-src 'self' blob: data:", "worker-src 'self' blob:", "object-src 'none'", "base-uri 'none'", "form-action 'none'"];
  return html.replace('<meta name="viewport"', `<meta http-equiv="Content-Security-Policy" content="${rules.join('; ')}">\n<meta name="viewport"`);
}

// A relative base lets the built site run from any folder, such as a GitHub Pages project page.
export default defineConfig({
  base: './', build: { target: 'es2022' }, server: { host: '127.0.0.1' },
  plugins: [{ name: 'only-here', apply: 'build', transformIndexHtml: { order: 'post', handler: onlyHere } }],
});
