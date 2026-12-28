// Nothing leaves this device. Google's tracker library never sends pictures, but once a minute it reports how it's used to Google, and it has no
// setting for that. So any request to another address is refused here, before it leaves. In the built site the browser refuses them too (vite.config.ts).

/** From now on, `scope` (the page or a worker) can only ask its own site for things. */
export function keepHome(scope: typeof globalThis = globalThis) {
  const go = scope.fetch.bind(scope), home = new URL(scope.location.href);
  scope.fetch = async (to, how) => {
    const url = new URL(to instanceof Request ? to.url : to, home); // blob: and data: addresses are pictures and files already in memory
    if (url.origin !== home.origin && url.protocol !== 'data:') throw new TypeError(`This stays on this device, so ${url.host} wasn't asked`);
    return go(to, how);
  };
}
