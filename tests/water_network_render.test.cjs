// node tests/water_network_render.test.cjs [Chrome 或 Chromium 的可执行文件]
// 使用浏览器的默认 GPU。NVIDIA / D3D11 曾在画完地形三角形后把河网线画成放射状扇面。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const {pathToFileURL} = require('node:url');

function measureCoverage() {
  const xyz = [], triangles = [];
  for (let z = 0; z < 4; z++)
    for (let x = 0; x < 4; x++) xyz.push((x - 1.5) * 100, 0, (z - 1.5) * 100);
  for (let z = 0; z < 3; z++)
    for (let x = 0; x < 3; x++) {
      const i = z * 4 + x;
      triangles.push(i, i + 4, i + 1, i + 1, i + 4, i + 5);
    }
  const coast = [0, 3, 3, 15, 15, 12, 12, 0];
  const network = [1, 5, 5, 9, 9, 13, 2, 6, 6, 10, 10, 14];
  const indices = [...triangles, ...coast, ...network];
  const bytes = new ArrayBuffer(4 * (xyz.length + indices.length));
  new Float32Array(bytes, 0, xyz.length).set(xyz);
  new Uint32Array(bytes, 4 * xyz.length).set(indices);
  const bounds = [[-150, 0, -150], [150, 0, 150]];
  installScene({format: 3, origin: [0, 0, 0], bounds, points: 16, triangles: 18, coast_edges: 4,
    channel_edges: 6, cell_count: 9, pipes: [], water_vertices: 0,
    chunks: [{min: bounds[0], max: bounds[1], land: [0, triangles.length], water: [0, 0]}]}, true);
  gpu = createGPU();
  gpu.land(bytes);
  camera.distance = 600;
  const gl = canvas.getContext('webgl2');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  function pixels(transparency, showNetwork) {
    $('alpha').value = transparency;
    $('show-network').checked = showNetwork;
    gpu.drawModel();
    const rgba = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    return rgba;
  }
  for (const pitch of [Math.PI / 2, .65]) {
    camera.pitch = pitch;
    updateBasis();
    const networkOnly = pixels(100, true);
    for (const transparency of [0, 48, 99, 100]) {
      const terrain = pixels(transparency, false), combined = pixels(transparency, true);
      const center = 4 * (Math.floor(canvas.height / 2) * canvas.width + Math.floor(canvas.width / 2));
      if (Math.abs(terrain[center + 3] - 255 * (1 - transparency / 100)) > 2)
        throw Error('地形中心的实际透明度不符');
      let outside = 0, visible = 0, reference = 0;
      for (let i = 0; i < terrain.length; i += 4) {
        if (networkOnly[i + 3]) reference++;
        // 黄色在红通道上与背景、该样件的地形都有足够色差。
        if (Math.abs(terrain[i] - combined[i]) <= 4) continue;
        if (networkOnly[i + 3]) visible++;
        else outside++;
      }
      if (outside || !reference || visible < reference / 2)
        throw Error(renderer + ' · 透明度 ' + transparency + '% · 线外 ' + outside + ' 像素 · 可见 ' + visible + '/' + reference);
    }
  }
  if (gl.getError() !== gl.NO_ERROR) throw Error('WebGL 绘制失败');
  return renderer;
}

const root = path.join(__dirname, '../skyisle_gen/web/static');
const chrome = process.argv[2] || process.env.CHROME_BIN || (process.platform === 'win32' ?
  path.join(process.env.ProgramFiles, 'Google/Chrome/Application/chrome.exe') : 'chromium');
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'skyisle-water-pixels-'));
try {
  const page = fs.readFileSync(path.join(root, 'water.html'), 'utf8')
    .replace('href="/water.css"', 'href="' + pathToFileURL(path.join(root, 'water.css')).href + '"')
    .replace('<script defer src="/water.js"></script>', '')
    .replace('</body>', '<pre id="pixel-report"></pre><script>window.fetch = () => new Promise(() => {});</script>' +
      '<script src="' + pathToFileURL(path.join(root, 'water.js')).href + '"></script><script>' +
      'try { $("pixel-report").textContent=JSON.stringify({renderer:(' + measureCoverage.toString() + ')()}); }' +
      ' catch (error) { $("pixel-report").textContent=JSON.stringify({error:error.message}); }</script></body>');
  const file = path.join(temp, 'check.html');
  fs.writeFileSync(file, page);
  const run = spawnSync(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking', '--disable-sync',
    '--enable-unsafe-swiftshader', '--user-data-dir=' + path.join(temp, 'profile'), '--window-size=900,700',
    '--dump-dom', pathToFileURL(file).href], {encoding: 'utf8', windowsHide: true, timeout: 45000});
  if (run.error) throw run.error;
  assert.equal(run.status, 0, run.stderr);
  const report = run.stdout.match(/<pre id="pixel-report">([^<]+)<\/pre>/);
  assert.ok(report, '浏览器未完成水系像素检查');
  const result = JSON.parse(report[1]);
  assert.ok(result.renderer, result.error);
  console.log('河网像素覆盖检查通过 · ' + result.renderer);
} finally {
  if (path.dirname(fs.realpathSync(temp)) === fs.realpathSync(os.tmpdir()))
    fs.rmSync(temp, {recursive: true, force: true, maxRetries: 5});
}
