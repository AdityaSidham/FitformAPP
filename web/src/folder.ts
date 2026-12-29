// Where the big files from public/ are. The built site names each folder after what's in it (vite.config.ts), so a browser never goes on using an old one.
declare const FOLDERS: Record<string, string> | undefined; // a page that only loads one module, like the one that films the tests, doesn't have it
/** Without a slash at the end. */
export const folder = (name: 'body' | 'hands' | 'pose' | 'room' | 'voice') => `${import.meta.env.BASE_URL}${(typeof FOLDERS === 'undefined' ? null : FOLDERS)?.[name] ?? name}`;
