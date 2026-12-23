// One question at a time. The safe answer comes first and gets the focus. Escape means that too.
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export const asking = () => $<HTMLDialogElement>('ask').open;
export function ask(title: string, text: string, no: string, yes: string): Promise<boolean> {
  const box = $<HTMLDialogElement>('ask'), from = document.activeElement as HTMLElement | null; if (box.open) return Promise.resolve(false);
  $('ask-title').textContent = title; $('ask-text').textContent = text; $('ask-no').textContent = no; $('ask-yes').textContent = yes;
  return new Promise(done => {
    let answer = false;
    $('ask-no').onclick = () => box.close(); $('ask-yes').onclick = () => { answer = true; box.close(); };
    box.onclose = () => { if (from?.isConnected) from.focus({ preventScroll: true }); done(answer); };
    box.showModal(); $('ask-no').focus();
  });
}
