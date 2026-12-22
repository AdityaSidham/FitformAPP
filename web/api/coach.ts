// Vercel entry point. Everything happens in server/coach.ts, which the dev server uses too.
import { coach } from '../server/coach.js';

export const maxDuration = 45;
export const POST = (request: Request): Promise<Response> => coach(request, process.env);
