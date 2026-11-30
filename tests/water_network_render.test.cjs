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
  const owners = Array.from({length: 16}, (_, i) => i%4 < 2 ? 1 : 2);
  owners[15]=3;
  const bytes = new ArrayBuffer(4 * (xyz.length + indices.length + owners.length));
  new Float32Array(bytes, 0, xyz.length).set(xyz);
  new Uint32Array(bytes, 4 * xyz.length).set([...indices,...owners]);
  const bounds = [[-150, 0, -150], [150, 0, 150]];
  installScene({format: 8, origin: [0, 0, 0], bounds, points: 16, triangles: 18, coast_edges: 4,
    channel_edges: 6, cell_count: 9, pipes: [], water_vertices: 3, split_shores: 1,
    catchments: [1,2,3].map(id => ({id, number:id===3?0:id, channel_rank:id===3?0:id, flowing_edges:id===3?0:1, major_scale:id===1,
      area_m2:45000, wet_area_m2:id===3?0:1, outlet:bounds[0]})),
    chunks: [{min: bounds[0], max: [150,1,150], land: [0, triangles.length], water: [0, 3]}]}, true);
  gpu = createGPU();
  gpu.land(bytes);
  if ($('catchments').options.length!==3 || !$('catchments').options[1].textContent.includes('1号主河流域') ||
      $('catchments').options[2].textContent!=='其他') throw Error('全岛概览没有分开主河与其他区域');
  $('show-minor').checked=true; populateCatchmentOptions();
  if ($('catchments').options.length!==4 || !$('catchments').options[2].textContent.includes('2号小河集水区'))
    throw Error('展开后小河的名称或层级错误');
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
  // 左右两片流域共用同一块平地。透明度为 100% 时仍能单独高亮一侧的干地。
  camera.yaw=0; camera.pitch=Math.PI/2; updateBasis();
  const left=project([-100,0,-75]), right=project([100,0,-75]);
  if (gpu.probeLand(left[0],left[1]).catchment!==1 || gpu.probeLand(right[0],right[1]).catchment!==2)
    throw Error('点击干地的流域编号不符');
  activeCatchment=1;
  const tinted=pixels(100,false);
  function alphaAt(point) {
    const x=Math.floor(point[0]*canvas.width/width), y=canvas.height-1-Math.floor(point[1]*canvas.height/height);
    return tinted[4*(y*canvas.width+x)+3];
  }
  if (alphaAt(left)<100 || alphaAt(right)!==0) throw Error('高亮范围越过地表分水岭');
  const bytesWet=new ArrayBuffer(48), ids=new Uint32Array(bytesWet), values=new Float32Array(bytesWet);
  ids.set([1,0,0,5,0,25,2,0,0]); values[1]=values[4]=values[7]=1;
  values.set([1e-7,-1e-7,-1e-7],9);
  gpu.water(bytesWet);
  const a=project([-45,1,-145]), b=project([30,1,-143]);
  const lake=gpu.probeSurface(a[0],a[1]);
  if (lake?.catchment!==1 || lake.kind!==2 || gpu.probeSurface(b[0],b[1])) throw Error('跨流域湖口的湿面取样不符');
  activeCatchment=2;
  const river=gpu.probeSurface(b[0],b[1]);
  if (river?.catchment!==2 || river.kind!==1) throw Error('换流域后河道归属或湖口水线错误');
  activeCatchment=0;
  ids[5]=3; ids[8]=0xffffffff;
  values[1]=values[4]=values[7]=.0003;
  gpu.water(bytesWet);
  const thin=pixels(100,false);
  $('solid-classes').checked=true;
  const diagnostic=pixels(100,false);
  $('solid-classes').checked=false;
  ids[5]=2;
  values[1]=values[4]=values[7]=2.;
  gpu.water(bytesWet);
  const lakePixels=pixels(100,false);
  const x=Math.floor(a[0]*canvas.width/width), y=canvas.height-1-Math.floor(a[1]*canvas.height/height);
  const at=4*(y*canvas.width+x)+3;
  if (thin[at]>1 || diagnostic[at]<70 || lakePixels[at]<120) throw Error('薄水、诊断实色与深湖的实际透明度不符');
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
    .replace('<script defer src="/water-catchments.js"></script>', '')
    .replace('<script defer src="/water.js"></script>', '')
    .replace('</body>', '<pre id="pixel-report"></pre><script>window.fetch = () => new Promise(() => {});</script>' +
      '<script src="' + pathToFileURL(path.join(root, 'water-catchments.js')).href + '"></script>' +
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
