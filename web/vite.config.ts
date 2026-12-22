import { defineConfig } from 'vite';

// A relative base lets the built site run from any folder, such as a GitHub Pages project page.
export default defineConfig({ base: './', build: { target: 'es2022' }, server: { host: '127.0.0.1' } });
