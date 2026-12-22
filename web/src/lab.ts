// A page for looking at the stage while building it. Not part of the site.
import { EXERCISES, type ExerciseId, type FaultId, type Rep } from './engine/exercises';
import { Show } from './scene/show';
import { Vector3 } from 'three';
const c = Object.assign(document.createElement('canvas'), { id: 'stage' }); document.body.append(c);
const q = new URLSearchParams(location.search), show = await Show.make(c, q.get('build') === 'woman' ? 'woman' : 'man', false, (q.get('quality') as 'low' | 'high' | null) ?? 'low');
show.resize(innerWidth, innerHeight);
Object.assign(window, { show, EXERCISES, Vector3, run(s: number, step = 0.05) { const draw = show.stage.draw; show.stage.draw = () => {}; for (let t = 0; t < s; t += step) show.tick(step); show.stage.draw = draw; show.stage.draw(1.5); },
  fix: (exercise: ExerciseId, fault: FaultId): { exercise: ExerciseId; fault: FaultId; rep: Rep; usual: number } => ({ exercise, fault, rep: { extreme: 120, start: 0, peak: 1, end: 2 } as Rep, usual: 30 }) });
document.title = 'ready';
