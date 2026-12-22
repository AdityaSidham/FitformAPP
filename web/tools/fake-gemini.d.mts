export interface FakeOptions { port?: number; line?: string; fail?: number; wait?: number; seconds?: number }
export function fakeGemini(options?: FakeOptions): Promise<{ url: string; calls: { key?: string; body: any }[]; options: FakeOptions; close(): void }>;
