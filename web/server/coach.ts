// POST /api/coach: takes the facts of a set, answers with one spoken line. The API key never leaves this side.
import { clean, facts, isBadInput, template } from './facts.js';
import { speak, write, type Env } from './gemini.js';
import { FORBIDDEN, unsupported } from './numbers.js';
import type { SetSummary } from '../src/engine/session.js';

const SYSTEM = `You are a strength coach talking to one person who is resting between sets. Say one or two short sentences, at most 35 words, as you would out loud.
- Use only the facts given. Never state a number, cause or result that isn't in them. Write numbers as words.
- Say the most useful thing: the main fix, or what got better. If nothing needs fixing, say so and stop.
- Speak to them as "you". Plain words, no jargon, no lists, no emoji, no markdown.
- Don't mention injury, pain, safety, muscles, health or calories. Don't say you can see or feel anything beyond the facts.
- You may use at most one of these sounds, only where it fits: <breath> <chuckle> <short pause>`;
const TAGS = /^(breath|chuckle|short pause)$/;

let day = '', used = 0;
/** A cap on calls a day. Each server instance keeps its own count, so also set a budget in Google AI Studio. */
function overLimit(env: Env): boolean {
  const today = new Date().toISOString().slice(0, 10);
  if (today !== day) { day = today; used = 0; }
  return ++used > Number(env.COACH_DAILY_LIMIT || 200);
}

function sameText(a: string, b: string): boolean {
  let diff = a.length ^ b.length;
  for (let i = 0; i < b.length; i++) diff |= (a.charCodeAt(i) || 0) ^ b.charCodeAt(i);
  return diff === 0;
}

const no = (status: number, why: string) => Response.json({ error: why }, { status });

/** Words the line, and checks it. Returns why the model's version was dropped, when it was. */
export async function word(env: Env, s: SetSummary, previous: SetSummary | undefined, signal: AbortSignal): Promise<{ text: string; dropped?: string }> {
  const known = facts(s, previous);
  try {
    const text = (await write(env, SYSTEM, known.text, signal)).replace(/\s+/g, ' ').replace(/<([^>]*)>/g, (all, tag: string) => (TAGS.test(tag) ? all : ''));
    const wrong = unsupported(text, known.allowed);
    const dropped = !text ? 'empty' : text.split(' ').length > 50 ? 'too long' : wrong.length ? `numbers not in the facts: ${wrong.join(', ')}` : FORBIDDEN.exec(text)?.[0];
    return dropped ? { text: template(s, previous), dropped } : { text };
  } catch (e) {
    return { text: template(s, previous), dropped: (e as Error).message };
  }
}

export async function coach(request: Request, env: Env): Promise<Response> {
  if (request.method !== 'POST') return no(405, 'Use POST');
  if (!env.GEMINI_API_KEY) return no(503, 'No Gemini key is set up on the server');
  if (env.COACH_PASSCODE ? !sameText(request.headers.get('x-coach-passcode') ?? '', env.COACH_PASSCODE) : !env.COACH_OPEN) return no(401, 'Live coaching needs the passcode');
  let s: SetSummary, previous: SetSummary | undefined;
  try {
    const body = (await request.json()) as { summary: unknown; previous?: unknown };
    s = clean(body.summary);
    previous = body.previous ? clean(body.previous) : undefined;
  } catch (e) {
    return no(400, isBadInput(e) ? (e as Error).message : 'Send a set summary as JSON');
  }
  if (overLimit(env)) return no(429, 'The coach has reached its limit for today');
  try {
    const { text, dropped } = await word(env, s, previous, AbortSignal.any([request.signal, AbortSignal.timeout(6000)]));
    if (dropped) console.warn('coach: used the template line,', dropped);
    const sound = await speak(env, text, AbortSignal.any([request.signal, AbortSignal.timeout(30000)]));
    return new Response(sound, { headers: { 'content-type': 'audio/l16; rate=24000; channels=1', 'cache-control': 'no-store', 'x-coach-text': encodeURIComponent(text.replace(/<[^>]+>\s*/g, '')) } });
  } catch (e) {
    console.error('coach:', (e as Error).message);
    return no(502, 'The voice service did not answer');
  }
}
