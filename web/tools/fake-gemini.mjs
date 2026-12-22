// A stand-in for the Gemini API, for tests. It answers in the documented format and plays tones instead of speech.
// Run it alone with: node tools/fake-gemini.mjs 8787
import { createServer } from 'node:http';

const RATE = 24000;
export function tone(seconds, hz = 220) {
  const b = Buffer.alloc(Math.round(seconds * RATE) * 2);
  for (let i = 0; i < b.length / 2; i++) b.writeInt16LE(Math.round(Math.sin((i / RATE) * 2 * Math.PI * hz) * 9000), i * 2);
  return b;
}
export function wav(pcm) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVEfmt ', 8); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22);
  h.writeUInt32LE(RATE, 24); h.writeUInt32LE(RATE * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([h, pcm]);
}

/** `options` can change while it runs: `line` is what the text model answers, `fail` a status to answer with, `wait` ms before the first sound. */
export function fakeGemini(options = {}) {
  const calls = [];
  const server = createServer(async (req, res) => {
    let raw = '';
    for await (const c of req) raw += c;
    const body = JSON.parse(raw);
    calls.push({ key: req.headers['x-goog-api-key'], body });
    if (options.fail) { res.writeHead(options.fail, { 'content-type': 'application/json' }); return res.end('{"error":{"message":"stand-in failure"}}'); }
    const speech = body.model.includes('tts'), json = steps => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify({ steps })); };
    if (!speech) return json([{ type: 'model_output', content: [{ type: 'text', text: options.line ?? 'Good work. Same again next set.' }] }]);
    const words = body.input[0].content[0].text.replace(/<[^>]+>/g, '');
    const pcm = tone(options.seconds ?? 0.3 + words.length * 0.055); // about as long as speech would take
    if (!body.stream) return json([{ type: 'model_output', content: [{ type: 'audio', mime_type: 'audio/wav', data: wav(pcm).toString('base64') }] }]);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    await new Promise(r => setTimeout(r, options.wait ?? 0));
    let text = 'event: interaction.start\ndata: {"event_type":"interaction.start"}\n\n';
    for (let i = 0; i < pcm.length; i += 9600) text += `event: step.delta\ndata: ${JSON.stringify({ event_type: 'step.delta', index: 0, delta: { type: 'audio', mime_type: 'audio/l16', data: pcm.subarray(i, i + 9600).toString('base64') } })}\n\n`;
    text += 'data: [DONE]\n\n';
    for (let i = 0; i < text.length; i += 5000) { res.write(text.slice(i, i + 5000)); await new Promise(r => setTimeout(r, 1)); } // cut mid-event on purpose
    res.end();
  });
  return new Promise(done => server.listen(options.port ?? 0, '127.0.0.1', () => done({ url: `http://127.0.0.1:${server.address().port}`, calls, options, close: () => server.close() })));
}

if (process.argv[1]?.endsWith('fake-gemini.mjs')) fakeGemini({ port: Number(process.argv[2] ?? 8787) }).then(s => console.log(`Stand-in Gemini on ${s.url}`));
