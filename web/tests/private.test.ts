// Nothing about you leaves the device: not your video, and not the usage numbers Google's tracker library sends home on its own.
import { describe, expect, test } from 'vitest';
import { keepHome } from '../src/private';

/** A page or worker at this address that notes what it was allowed to ask for. */
function place(href = 'https://adityasidham.github.io/FitformAPP/') {
  const asked: string[] = [], scope = { location: new URL(href), fetch: async (to: RequestInfo | URL) => { asked.push(String(to instanceof Request ? to.url : to)); return new Response('ok'); } };
  keepHome(scope as unknown as typeof globalThis); return { asked, scope };
}

describe('requests', () => {
  test('to the site itself go through, whichever way they are written', async () => {
    const { asked, scope } = place();
    for (const to of ['pose/model.task', '/FitformAPP/pose/a.wasm', new URL('https://adityasidham.github.io/x'), new Request('https://adityasidham.github.io/y'), 'blob:https://adityasidham.github.io/1', 'data:text/plain,hi']) expect((await scope.fetch(to)).ok).toBe(true);
    expect(asked.length).toBe(6);
  });
  test('to anywhere else are refused before they leave', async () => {
    const { asked, scope } = place();
    for (const to of ['https://odml.pa.googleapis.com/v1/log', new URL('https://example.com/'), new Request('https://example.com/a'), '//example.com/b', 'http://adityasidham.github.io/no-lock']) await expect(scope.fetch(to)).rejects.toThrow('stays on this device');
    expect(asked).toEqual([]);
  });
});
