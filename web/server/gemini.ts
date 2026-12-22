// The two Gemini calls the coach makes: word a line, then speak it.
export interface Env { [name: string]: string | undefined }

const call = (env: Env, body: object, signal: AbortSignal) =>
  fetch(`${env.GEMINI_API_URL || 'https://generativelanguage.googleapis.com'}/v1beta/interactions`, {
    method: 'POST', signal, body: JSON.stringify(body),
    headers: { 'content-type': 'application/json', 'x-goog-api-key': env.GEMINI_API_KEY ?? '' },
  });

interface Step { type: string; content?: { type: string; text?: string }[] }

export async function write(env: Env, system: string, input: string, signal: AbortSignal): Promise<string> {
  const r = await call(env, { model: env.COACH_TEXT_MODEL || 'gemini-3.5-flash-lite', system_instruction: system, input }, signal);
  if (!r.ok) throw new Error(`text model answered ${r.status}`);
  const { steps = [] } = (await r.json()) as { steps?: Step[] };
  return steps.filter(s => s.type === 'model_output').flatMap(s => s.content ?? []).map(c => (c.type === 'text' ? c.text ?? '' : '')).join('').trim();
}

/** Streams the line as raw 24 kHz, 16-bit mono sound, so it can start playing before it is finished. */
export async function speak(env: Env, text: string, signal: AbortSignal): Promise<ReadableStream<Uint8Array>> {
  const style = env.COACH_STYLE ?? 'a warm, upbeat strength coach talking to one person mid-workout';
  const r = await call(env, {
    model: env.COACH_VOICE_MODEL || 'gemini-3.8-flash-lite-tts', stream: true,
    input: [{ type: 'user_input', content: [{ type: 'text', text, ...(style && { annotations: [{ type: 'speech_metadata', style }] }) }] }],
    response_format: { type: 'audio' }, generation_config: { speech_config: [{ voice: env.COACH_VOICE || 'Puck' }] },
  }, signal);
  if (!r.ok || !r.body) throw new Error(`voice model answered ${r.status}`);
  return r.body.pipeThrough(soundOnly());
}

/** Picks the audio out of Gemini's event stream. An event can be split across network chunks. */
export function soundOnly(): TransformStream<Uint8Array, Uint8Array> {
  const decode = new TextDecoder();
  let rest = '';
  const line = (l: string, out: TransformStreamDefaultController<Uint8Array>) => {
    if (!l.startsWith('data:')) return;
    const data = l.slice(5).trim();
    if (!data || data === '[DONE]') return;
    const e = JSON.parse(data) as { event_type?: string; delta?: { type?: string; data?: string }; error?: { message?: string } };
    if (e.event_type === 'error' || e.error) throw new Error(`voice model stopped: ${e.error?.message ?? 'unknown'}`);
    if (e.event_type === 'step.delta' && e.delta?.type === 'audio' && e.delta.data) out.enqueue(Uint8Array.from(atob(e.delta.data), c => c.charCodeAt(0)));
  };
  return new TransformStream({
    transform(chunk, out) {
      const lines = (rest + decode.decode(chunk, { stream: true })).split(/\r?\n/);
      rest = lines.pop()!;
      for (const l of lines) line(l, out);
    },
    flush(out) { if (rest) line(rest, out); },
  });
}
