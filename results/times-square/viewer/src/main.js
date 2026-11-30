/** Entry point: ?scene=<scene.json url>[&backend=webgl2|webgpu] */
import { App } from './app.js';

const params = new URLSearchParams(location.search);
const sceneUrl = params.get('scene') || '../scene/scene.json';

try {
  const app = new App({
    canvas: document.getElementById('gl'),
    sceneUrl: new URL(sceneUrl, location.href).href,
    backendName: params.get('backend') || 'auto',
  });
  window.__parallaxApp = app;
  await app.start();
} catch (err) {
  const el = document.getElementById('error');
  if (el) { el.hidden = false; el.textContent = 'failed to start: ' + (err && err.message ? err.message : err); }
  console.error(err);
}
