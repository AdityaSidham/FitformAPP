import { Readable } from 'node:stream';
import type { ReadableStream as NodeStream } from 'node:stream/web';
import { defineConfig, loadEnv, type Plugin } from 'vite';

/** Serves /api/coach while developing, with the same code the deployed function runs. */
function localCoach(env: Record<string, string | undefined>): Plugin {
  return {
    name: 'local-coach',
    configureServer(server) {
      server.middlewares.use('/api/coach', async (req, res) => {
        const { coach } = (await server.ssrLoadModule('/server/coach.ts')) as typeof import('./server/coach');
        const gone = new AbortController();
        res.on('close', () => gone.abort());
        const body = req.method === 'POST' ? (Readable.toWeb(req) as unknown as ReadableStream) : undefined;
        const request = new Request('http://localhost/api/coach', { method: req.method, headers: req.headers as Record<string, string>, body, signal: gone.signal, duplex: 'half' } as RequestInit);
        const reply = await coach(request, env);
        res.writeHead(reply.status, Object.fromEntries(reply.headers));
        if (reply.body) Readable.fromWeb(reply.body as unknown as NodeStream).on('error', () => res.destroy()).pipe(res);
        else res.end();
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  // Only this machine can reach the dev server, so it doesn't need a passcode.
  const env = { COACH_OPEN: '1', ...loadEnv(mode, process.cwd(), '') };
  return { plugins: [localCoach(env)], build: { target: 'es2022' }, server: { host: '127.0.0.1', fs: { allow: ['..'] } } };
});
