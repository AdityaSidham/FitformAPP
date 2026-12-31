// The athlete and the weight can fill in from the floor up. Over the edge there's nothing yet, and the edge itself glows.
import type { WebGLProgramParametersWithUniforms as Shader } from 'three';

/** How many metres over the floor the edge is, and how bright. Everything is there once it's out of reach. */
export const RISE = { value: 99 }, GLOW = { value: 0 };

/** Teaches a material about the edge. The ones for shadows only leave out what isn't there. */
export function rising(shader: Shader, light = true) {
  Object.assign(shader.uniforms, { uRise: RISE, uGlow: GLOW });
  shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying float vHigh;').replace('#include <project_vertex>', '#include <project_vertex>\nvHigh = (modelMatrix * vec4(transformed, 1.)).y;');
  shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uRise, uGlow; varying float vHigh;').replace('void main() {', 'void main() {\nif (vHigh > uRise) discard;');
  // A thin white line right at the edge, and its shine on what's just under it.
  if (light) shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', 'if (uGlow > 0.) { float under = uRise - vHigh; outgoingLight += vec3(.93, .97, 1.) * uGlow * (2.6 * smoothstep(.022, .006, under) + .5 * exp(-under * 14.)); }\n#include <opaque_fragment>');
}
