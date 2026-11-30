/** Backend selection: WebGPU when available (probed, wrapped in try/catch),
 *  raw WebGL2 as the fallback. Override with ?backend=webgl2|webgpu.
 */
export async function createBackend(canvas, preferred) {
  const order = preferred === 'webgl2' ? ['webgl2']
    : preferred === 'webgpu' ? ['webgpu', 'webgl2']
    : ['webgpu', 'webgl2'];
  const failures = [];
  for (const name of order) {
    try {
      if (name === 'webgpu') {
        if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
        const { WebGPUBackend } = await import('./webgpu.js');
        return await new WebGPUBackend(canvas).init();
      }
      const { WebGL2Backend } = await import('./webgl2.js');
      return await new WebGL2Backend(canvas).init();
    } catch (err) {
      failures.push(`${name}: ${err && err.message ? err.message : err}`);
    }
  }
  throw new Error('no GPU backend available (' + failures.join('; ') + ')');
}
