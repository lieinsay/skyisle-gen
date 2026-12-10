'use strict';
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const query = new URLSearchParams();
for (const [k, def] of Object.entries({run: 'seed42-body3d', node: '6068', island: '1', year: '0', day: '85', seconds: '27000'})) {
  query.set(k, params.get(k) ?? def);
}

// 顶栏正式服务互跳链接（与岛群调试台、岛屿水系 3D 透视、8666 对照台保持同岛同站位）
$('back').href = '/island.html?' + query;
function syncCrossLinks() {
  const waterPort = location.port === '8668' ? '8667' : location.port;
  const hostBase = ['127.0.0.1', 'localhost'].includes(location.hostname);
  const wPrefix = (hostBase && waterPort) ? `${location.protocol}//${location.hostname}:${waterPort}` : '';
  const wParams = new URLSearchParams(query);
  if (activeStation >= 0) wParams.set('station', String(activeStation + 1));
  $('water-review').href = `${wPrefix}/water.html?${wParams}`;
  if (hostBase && query.get('node') === '6068' && query.get('island') === '1') {
    const cmp = $('compare-review');
    cmp.href = `${location.protocol}//${location.hostname}:8666/body3d.html`;
    cmp.hidden = false;
  }
}

const fmt = (n, d = 2) => new Intl.NumberFormat('zh-CN', {maximumFractionDigits: d}).format(n);
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => Math.hypot(a[0], a[1], a[2]);

function areaText(m2) {
  if (m2 >= 1e6) return fmt(m2 / 1e6, 2) + ' km²';
  if (m2 >= 1e4) return fmt(m2 / 1e4, 2) + ' 公顷';
  return fmt(m2, 0) + ' m²';
}

function hexToRgb01(hex) {
  const v = parseInt(hex.replace('#', ''), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}

let scene = null, sceneToken = null, gpu = null;
let width = 1, height = 1, frameReq = 0, basis = null;
let activeStation = -1, selectedCavity = null, probeMarker = null;
let hotspotCursor = new Array(9).fill(0);
let cavityCycleIdx = 0;

// 三维剖切状态：0 不剖切, 1 南北推拉(切 Z), 2 东西推拉(切 X), 3 两点自选 A-B
const cutState = {
  mode: 0,
  ratio: 0.50,
  flip: 1,
  pickingAB: false,
  ptA: null,
  ptB: null,
  originXZ: [0, 0], // 相对 scene.origin 的平面锚点
  normalXZ: [0, 1], // 指向被切去一侧的水平单位法线
  lineWorld: null,  // [x0, z0, x1, z1]
  timer: 0,
  reqSeq: 0,
};

// MC 式三维实心方块地质探区状态
const voxState = {
  active: false,
  isolate: false,
  digMode: false,
  centerXZ: null,
  span: 256,
  step: 4,
  meta: null,       // {x0, y0, z0, voxel_m, nx, ny, nz, surface_min_y, surface_max_y, eval_ms, mat_counts}
  rgOrig: null,     // 原始 Uint8Array 备份（供一键还原挖掘）
  rgData: null,     // 当前可编辑 Uint8Array [nz * ny * nx * 2]
  maxSliceY: 999,   // 0..ny-1 当前保留最高层
  matMask: 0x0bfef, // 默认启用全部实心岩土、矿脉与暗河水（位 1..9, 11），天然溶洞空气(位 10)默认透明以便直视洞内！
  hoverCell: [-1, -1, -1],
  dugTotal: 0,
  collapsedTotal: 0,
  reqSeq: 0,
};

const camera = {
  target: [0, 0, 0],
  yaw: 0.52,
  pitch: 0.62,
  distance: 18000,
  far: 45000,
  mode: '全岛',
};
const tangent = Math.tan(38 * Math.PI / 360);
const canvas = $('model'), overlay = $('ink'), ink = overlay.getContext('2d');

function updateBasis() {
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const right = [cy, 0, -sy];
  const up = [-sy * sp, cp, -cy * sp];
  const back = [sy * cp, sp, cy * cp];
  basis = {right, up, back, eye: add(camera.target, mul(back, camera.distance)), focal: height / (2 * tangent)};
}

function project(p) {
  const d = sub(p, basis.eye), z = -dot(basis.back, d);
  return [width / 2 + dot(basis.right, d) * basis.focal / z, height / 2 - dot(basis.up, d) * basis.focal / z, z];
}

function visible(chunk) {
  const d = sub(chunk.center, basis.eye), z = -dot(d, basis.back), r = chunk.radius;
  const horiz = tangent * width / height;
  return z + r > 0 &&
      Math.abs(dot(d, basis.right)) <= z * horiz + r * Math.hypot(1, horiz) &&
      Math.abs(dot(d, basis.up)) <= z * tangent + r * Math.hypot(1, tangent);
}

function redraw() {
  if (!frameReq) frameReq = requestAnimationFrame(draw);
}

function fitBounds(bounds, pitch = 0.60, yaw = 0.50) {
  camera.yaw = yaw;
  camera.pitch = pitch;
  camera.target = mul(add(bounds[0], bounds[1]), 0.5);
  updateBasis();
  let dist = 40;
  for (const x of [bounds[0][0], bounds[1][0]])
    for (const y of [bounds[0][1], bounds[1][1]])
      for (const z of [bounds[0][2], bounds[1][2]]) {
        const d = sub([x, y, z], camera.target);
        const margin = Math.max(Math.abs(dot(d, basis.right)) * height / width, Math.abs(dot(d, basis.up)));
        dist = Math.max(dist, dot(d, basis.back) + 1.10 * margin / tangent);
      }
  camera.distance = dist;
}

function fitWholeIsland() {
  if (!scene) return;
  camera.mode = '全岛';
  const b = $('show-bottom').checked ? scene.full_bounds : scene.surface_bounds;
  fitBounds(b, 0.56, 0.50);
}

function landformMask() {
  if (!scene) return 0x1ff;
  let m = 0;
  for (let i = 0; i < 9; i++) {
    const cb = $('lf-cb-' + i);
    if (!cb || cb.checked) m |= (1 << i);
  }
  return m;
}

function cavityMask() {
  let m = 0;
  for (let k = 0; k < 3; k++) if ($('show-cav-' + k).checked) m |= (1 << k);
  return m;
}

function updateCutGeometry(fetchWall = true) {
  if (!scene) return;
  const mode = Number($('cut-mode').value);
  cutState.mode = mode;
  $('cut-controls').hidden = mode === 0;
  $('cut-slider-wrap').hidden = mode === 3;
  $('cut-pick-ab').hidden = mode !== 3;
  $('cutaway-badge').hidden = mode === 0;

  if (mode === 0) {
    gpu?.clearCutWall();
    redraw();
    return;
  }

  const [lo, hi] = scene.surface_bounds;
  const pad = 120;
  if (mode === 1) {
    // 南北推拉：沿 Z 轴移动东西向切面
    const wz = lo[2] + cutState.ratio * (hi[2] - lo[2]);
    cutState.originXZ = [0, wz - scene.origin[2]];
    cutState.normalXZ = [0, 1 * cutState.flip];
    cutState.lineWorld = [lo[0] - pad, wz, hi[0] + pad, wz];
    $('cut-status').textContent = `Z = ${fmt(wz, 0)} m 东西剖面`;
  } else if (mode === 2) {
    // 东西推拉：沿 X 轴移动南北向切面
    const wx = lo[0] + cutState.ratio * (hi[0] - lo[0]);
    cutState.originXZ = [wx - scene.origin[0], 0];
    cutState.normalXZ = [1 * cutState.flip, 0];
    cutState.lineWorld = [wx, lo[2] - pad, wx, hi[2] + pad];
    $('cut-status').textContent = `X = ${fmt(wx, 0)} m 南北剖面`;
  } else if (mode === 3) {
    if (!cutState.ptA || !cutState.ptB) {
      // 默认先给一条穿过主河深谷与山脊的代表性斜剖线，同时允许用户随时重新点选 A、B
      const cx = 0.5 * (lo[0] + hi[0]), cz = 0.5 * (lo[2] + hi[2]);
      cutState.ptA = [cx - 4800, cz - 3200];
      cutState.ptB = [cx + 4800, cz + 3200];
    }
    const [ax, az] = cutState.ptA, [bx, bz] = cutState.ptB;
    const dx = bx - ax, dz = bz - az, len = Math.max(1, Math.hypot(dx, dz));
    const nx = (-dz / len) * cutState.flip, nz = (dx / len) * cutState.flip;
    cutState.originXZ = [0.5 * (ax + bx) - scene.origin[0], 0.5 * (az + bz) - scene.origin[2]];
    cutState.normalXZ = [nx, nz];
    cutState.lineWorld = [ax, az, bx, bz];
    $('cut-status').textContent = cutState.pickingAB ? '请在岛上依次单击 A、B 两点…' : `A–B 剖面长 ${fmt(len, 0)} m`;
  }

  redraw();
  if (fetchWall && cutState.lineWorld) {
    clearTimeout(cutState.timer);
    cutState.timer = setTimeout(fetchSectionWall, 90);
  }
}

async function fetchSectionWall() {
  if (!scene || cutState.mode === 0 || !cutState.lineWorld) return;
  const seq = ++cutState.reqSeq;
  const [x0, z0, x1, z1] = cutState.lineWorld;
  const q = new URLSearchParams({
    view: sceneToken,
    run: query.get('run'),
    node: query.get('node'),
    island: query.get('island'),
    day: query.get('day'),
    x0: x0.toFixed(2), z0: z0.toFixed(2),
    x1: x1.toFixed(2), z1: z1.toFixed(2),
    nx: '512', ny: '260',
  });
  try {
    const res = await fetch('/api/island/terrain3d/section?' + q);
    if (!res.ok || seq !== cutState.reqSeq || cutState.mode === 0) return;
    const sec = await res.json();
    if (seq !== cutState.reqSeq || cutState.mode === 0) return;
    gpu?.uploadCutWall(sec);
    draw2DSectionPreview(sec);
    redraw();
  } catch (e) {
    console.warn('剖面采样失败', e);
  }
}

function decodeRLE(rle, total) {
  const out = new Uint8Array(total);
  let p = 0;
  for (let i = 0; i + 1 < rle.length && p < total; i += 2) {
    const val = rle[i], cnt = rle[i + 1];
    out.fill(val, p, Math.min(total, p + cnt));
    p += cnt;
  }
  return out;
}

function draw2DSectionPreview(sec) {
  const cv = $('section-preview');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.fillStyle = '#0d181b';
  ctx.fillRect(0, 0, W, H);
  const nx = sec.nx, ny = sec.ny;
  const mats = decodeRLE(sec.mat_rle, nx * ny);
  const sats = decodeRLE(sec.sat_rle, nx * ny);

  const pal = scene.materials.map(m => hexToRgb01(m.color).map(c => Math.round(c * 255)));
  const off = document.createElement('canvas');
  off.width = nx; off.height = ny;
  const octx = off.getContext('2d');
  const img = octx.createImageData(nx, ny);
  const px = img.data;
  for (let i = 0; i < nx * ny; i++) {
    const m = mats[i];
    if (m === 0) { px[i * 4 + 3] = 0; continue; }
    const rgb = pal[m] || [150, 150, 150];
    const sat = sats[i] && m !== 10 && m !== 11;
    px[i * 4 + 0] = sat ? Math.round(rgb[0] * 0.78 + 18) : rgb[0];
    px[i * 4 + 1] = sat ? Math.round(rgb[1] * 0.86 + 30) : rgb[1];
    px[i * 4 + 2] = sat ? Math.round(rgb[2] * 0.92 + 42) : rgb[2];
    px[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  const padL = 36, padR = 8, padT = 12, padB = 18;
  ctx.drawImage(off, padL, padT, W - padL - padR, H - padT - padB);

  // 潜水面青色虚线
  ctx.strokeStyle = '#5ef2e8';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  for (let i = 0; i < nx; i++) {
    const wy = sec.water_table_y[i];
    const sx = padL + (i / Math.max(1, nx - 1)) * (W - padL - padR);
    const sy = padT + (1 - (wy - sec.y_min) / Math.max(1, sec.y_max - sec.y_min)) * (H - padT - padB);
    i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#b9cac8';
  ctx.font = '10.5px "Microsoft YaHei", sans-serif';
  ctx.fillText(`${Math.round(sec.y_max)}m`, 3, padT + 8);
  ctx.fillText(`${Math.round(sec.y_min)}m`, 3, H - padB);
  ctx.fillText(`水平长 ${(sec.length_m / 1000).toFixed(2)} km · C++求值 ${sec.eval_ms} ms`, padL, H - 4);
}

function createGPU() {
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: false});
  if (!gl) throw Error('当前浏览器不支持 WebGL 2，无法渲染整岛三维连续地形与地下结构。');

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    return s;
  }
  function link(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    return p;
  }

  const vsSolid = `#version 300 es
  precision highp float;
  precision highp int;
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec2 aSoilWt;
  layout(location=2) in vec3 aNorm;
  layout(location=3) in uint aMeta;
  layout(location=4) in vec4 aBlend;

  uniform vec3 uEye, uRight, uUp, uBack;
  uniform vec2 uLens, uClip;
  uniform float uSoilPeel;
  uniform int uPass;

  out vec3 vPos;
  out vec3 vNorm;
  out float vSoil;
  out float vHardHint;
  out vec4 vBlend;
  flat out uint vMeta;

  void main() {
    vec3 p = aPos;
    if (uPass == 0) {
      p.y -= uSoilPeel * aSoilWt.x;
    }
    vPos = p;
    vNorm = aNorm;
    vSoil = aSoilWt.x * (1.0 - uSoilPeel);
    vHardHint = float((aMeta >> 12u) & 1u);
    vBlend = aBlend;
    vMeta = aMeta;
    vec3 d = p - uEye;
    float z = -dot(uBack, d);
    gl_Position = vec4(dot(uRight, d) * uLens.x, dot(uUp, d) * uLens.y, uClip.x * z + uClip.y, z);
  }`;

  const fsSolid = `#version 300 es
  precision highp float;
  precision highp int;

  in vec3 vPos;
  in vec3 vNorm;
  in float vSoil;
  in float vHardHint;
  in vec4 vBlend;
  flat in uint vMeta;
  out vec4 fragColor;

  uniform int uPass, uTheme, uClassMask, uCavMask, uSolidClasses, uShowContours, uCutActive, uSelectedCav, uVoxMode;
  uniform float uOpacity, uSoilPeel, uOriginY, uContourStep;
  uniform vec2 uElevRange, uCutOrigin, uCutNormal;
  uniform vec4 uVoxClipXZ;
  uniform vec3 uLandformColors[9];
  uniform vec3 uMatColors[12];
  uniform vec3 uEye;

  void main() {
    // 整岛实心剖切：包括地下溶洞、底壳与地表一并沿切面整齐裁切，绝不在切去侧残留悬空管子！
    if (uCutActive == 1) {
      if (dot(vPos.xz - uCutOrigin, uCutNormal) > 0.0) discard;
    }
    // MC 三维方块探区嵌入开挖井口：在探区方形范围内裁开光滑表壳，无缝露出内部 100% 实心三维地质方块！
    if (uVoxMode == 1 && (uPass == 0 || uPass == 1 || uPass == 3)) {
      if (vPos.x >= uVoxClipXZ.x && vPos.x <= uVoxClipXZ.z &&
          vPos.z >= uVoxClipXZ.y && vPos.z <= uVoxClipXZ.w) {
        discard;
      }
    }

    // 线框叠加层（河网线 / 硬岩山崖折线）
    if (uPass == 4) {
      fragColor = vec4(0.32, 0.86, 0.90, 0.78);
      return;
    }
    if (uPass == 5) {
      fragColor = vec4(1.0, 0.56, 0.32, 0.92);
      return;
    }

    // 地下连续潜水面
    if (uPass == 3) {
      vec3 N = normalize(vNorm);
      float fres = 0.32 + 0.55 * pow(1.0 - clamp(abs(dot(normalize(uEye - vPos), N)), 0.0, 1.0), 3.0);
      float cv = (vPos.y + uOriginY) / 25.0;
      float cw = fwidth(cv);
      float iso = 1.0 - smoothstep(0.0, max(cw * 1.2, 0.01), abs(fract(cv + 0.5) - 0.5));
      vec3 col = mix(vec3(0.18, 0.78, 0.82), vec3(0.65, 0.98, 0.96), iso * 0.45);
      fragColor = vec4(col, clamp(fres, 0.28, 0.68));
      return;
    }

    // 天然三维地下空间（溶洞廊道 / 地下暗河 / 倾斜断层热液矿脉 / 浮石巨洞）
    if (uPass == 2) {
      uint cavId = vMeta & 65535u;
      uint cavKind = (vMeta >> 16u) & 15u;
      uint isWater = (vMeta >> 20u) & 1u;
      if ((uint(uCavMask) & (1u << cavKind)) == 0u) discard;

      vec3 N = normalize(vNorm);
      vec3 V = normalize(uEye - vPos);
      float rim = pow(1.0 - clamp(abs(dot(V, N)), 0.0, 1.0), 2.2);
      float lit = 0.45 + 0.55 * abs(dot(N, normalize(vec3(-0.42, 0.80, -0.42))));
      vec3 baseCol = isWater == 1u ? vec3(0.18, 0.76, 0.96) :
                     (cavKind == 0u ? vec3(0.32, 0.85, 0.78) :
                      cavKind == 1u ? vec3(0.94, 0.56, 0.16) : vec3(0.68, 0.56, 0.88));
      vec3 col = baseCol * lit + baseCol * rim * 0.48;
      if (int(cavId) == uSelectedCav) {
        col = mix(col, vec3(1.0, 0.94, 0.62), 0.42) + vec3(0.35, 0.25, 0.08) * rim;
      }
      fragColor = vec4(col, isWater == 1u ? 0.94 : 0.90);
      return;
    }

    // 空岛临空断崖壁与倒锥浮石底壳
    if (uPass == 1) {
      uint matId = clamp(vMeta, 0u, 11u);
      vec3 N = normalize(vNorm);
      vec3 geomN = normalize(cross(dFdx(vPos), dFdy(vPos)));
      N = normalize(mix(N, geomN, 0.45));
      float sun = max(0.0, dot(N, normalize(vec3(-0.48, 0.75, -0.44))));
      float bounce = max(0.0, dot(N, normalize(vec3(0.35, -0.85, 0.38))));
      vec3 albedo = uMatColors[int(matId)];
      float shade = 0.40 + 0.52 * sun + 0.28 * bounce;
      fragColor = vec4(albedo * shade, 1.0);
      return;
    }

    // 主地表三角网：由生成器输出的连续成因过渡场求值亚三角形平滑边界，彻底根除 40m 大三角形狗牙锯齿！
    vec3 geomN = normalize(cross(dFdx(vPos), dFdy(vPos)));
    if (geomN.y < 0.0) geomN = -geomN;
    uint rockMat = (vMeta >> 8u) & 15u;

    float macroSlope = vBlend.x;
    float coastDist = vBlend.y;
    float chanW = vBlend.z;
    float lakeW = max(0.0, vBlend.w);
    float talusW = max(0.0, -vBlend.w);

    bool isHardCliffFace = (geomN.y <= 0.8949 && vSoil < 0.17) || (vHardHint > 0.5 && geomN.y <= 0.912 && vSoil < 0.22);
    vec3 N = isHardCliffFace ? geomN : normalize(mix(normalize(vNorm), geomN, clamp((0.20 - vSoil) * 3.5, 0.0, 0.55)));
    if (N.y < 0.0) N = -N;

    // 亚三角形连续主导地貌判定（即使开启『用实色检查分类』或单独开关某类地貌，分界也是圆顺等值曲线而非三角锯齿）
    int domLf = macroSlope >= 7.5 ? 4 : 5;
    if (vSoil < 0.095) domLf = 2;
    if (talusW >= 0.50) domLf = 3;
    if (chanW >= 0.34) domLf = 6;
    if (coastDist < 40.0) domLf = 0;
    if (isHardCliffFace) domLf = 1;
    if (chanW >= 1.0) domLf = 7;
    if (lakeW >= 1.0) domLf = 8;

    if (uTheme == 0 && (uint(uClassMask) & (1u << uint(domLf))) == 0u) discard;

    vec3 albedo;
    if (uTheme == 0) {
      if (uSolidClasses == 1) {
        albedo = uLandformColors[domLf];
      } else {
        // 生成器连续成因过渡带（缓坡台地 ↔ 覆土山坡 ↔ 裸岩山脊 / 崖脚倒石堆 / 冲积河谷，硬棱岩崖保持锐利折界）
        vec3 c = mix(uLandformColors[5], uLandformColors[4], smoothstep(6.2, 8.8, macroSlope));
        c = mix(c, uLandformColors[2], 1.0 - smoothstep(0.055, 0.135, vSoil));
        c = mix(c, uLandformColors[3], smoothstep(0.32, 0.68, talusW));
        c = mix(c, uLandformColors[6], smoothstep(0.20, 0.50, chanW));
        c = mix(c, uLandformColors[0], 1.0 - smoothstep(26.0, 52.0, coastDist));
        if (isHardCliffFace) c = uLandformColors[1];
        c = mix(c, uLandformColors[7], smoothstep(0.92, 1.08, chanW));
        c = mix(c, uLandformColors[8], smoothstep(0.88, 1.12, lakeW));
        albedo = c;
      }
    } else if (uTheme == 1) {
      vec3 rockCol = uMatColors[int(min(rockMat, 11u))];
      if (uSoilPeel > 0.5) {
        albedo = rockCol;
      } else if (uSolidClasses == 1) {
        uint m = vSoil < 0.06 ? rockMat : (chanW >= 0.34 ? 1u : (talusW >= 0.50 ? 3u : 2u));
        albedo = uMatColors[int(min(m, 11u))];
      } else {
        vec3 soilCol = mix(uMatColors[2], uMatColors[3], smoothstep(0.30, 0.70, talusW));
        soilCol = mix(soilCol, uMatColors[1], smoothstep(0.22, 0.52, chanW));
        albedo = mix(rockCol, soilCol, smoothstep(0.035, 0.125, vSoil));
      }
    } else if (uTheme == 2) {
      float s = clamp(vSoil / 4.2, 0.0, 1.0);
      albedo = vSoil < 0.06 ? vec3(0.52, 0.55, 0.62) :
               (s < 0.35 ? mix(vec3(0.55, 0.74, 0.56), vec3(0.86, 0.78, 0.44), s / 0.35) :
                           mix(vec3(0.86, 0.78, 0.44), vec3(0.72, 0.42, 0.20), (s - 0.35) / 0.65));
    } else if (uTheme == 3) {
      float slopeDeg = acos(clamp(geomN.y, 0.0, 1.0)) * 57.29578;
      if (isHardCliffFace) {
        albedo = vec3(0.95, 0.34, 0.22);
      } else if (slopeDeg < 7.5) {
        albedo = vec3(0.42, 0.72, 0.49);
      } else if (slopeDeg < 20.0) {
        albedo = mix(vec3(0.58, 0.76, 0.46), vec3(0.86, 0.69, 0.38), (slopeDeg - 7.5) / 12.5);
      } else {
        albedo = mix(vec3(0.86, 0.69, 0.38), vec3(0.76, 0.42, 0.36), clamp((slopeDeg - 20.0) / 15.0, 0.0, 1.0));
      }
    } else {
      float h = clamp((vPos.y - uElevRange.x) / max(uElevRange.y - uElevRange.x, 1.0), 0.0, 1.0);
      albedo = mix(vec3(0.54, 0.58, 0.53), vec3(0.87, 0.85, 0.77), h);
    }

    if (uSolidClasses == 1 && (uTheme == 0 || uTheme == 1 || uTheme == 3)) {
      float lightFlat = 0.80 + 0.25 * max(0.0, dot(N, normalize(vec3(-0.48, 0.78, -0.40))));
      fragColor = vec4(albedo * lightFlat, uOpacity);
      return;
    }

    float sun = max(0.0, dot(N, normalize(vec3(-0.50, 0.76, -0.41))));
    float sky = 0.5 + 0.5 * N.y;
    float shade = 0.38 + 0.64 * sun + 0.14 * sky;

    float iso = 0.0;
    if (uShowContours == 1) {
      float v = (vPos.y + uOriginY) / uContourStep;
      float w = fwidth(v);
      float dist = abs(fract(v + 0.5) - 0.5);
      iso = (1.0 - smoothstep(0.0, max(w * 1.15, 0.004), dist)) * (1.0 - smoothstep(0.24, 0.68, w));
    }
    fragColor = vec4(albedo * shade * (1.0 - 0.24 * iso), uOpacity);
  }`;

  const vsWall = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec2 aUV;
  uniform vec3 uEye, uRight, uUp, uBack;
  uniform vec2 uLens, uClip;
  out vec2 vUV;
  void main() {
    vUV = aUV;
    vec3 d = aPos - uEye;
    float z = -dot(uBack, d);
    gl_Position = vec4(dot(uRight, d) * uLens.x, dot(uUp, d) * uLens.y, uClip.x * z + uClip.y, z);
  }`;

  const fsWall = `#version 300 es
  precision highp float;
  in vec2 vUV;
  out vec4 fragColor;
  uniform sampler2D uWallTex;
  void main() {
    vec4 c = texture(uWallTex, vUV);
    if (c.a < 0.1) discard;
    fragColor = vec4(c.rgb, 0.98);
  }`;

  // MC 式三维实心方块地质体素 Amanatides-Woo 精确 DDA 光线步进着色器（60FPS 实时分层削顶、围岩过滤与像素矿石纹理）
  const vsVoxel = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 aUnit;
  uniform vec3 uEye, uRight, uUp, uBack, uVoxMin, uVoxMax;
  uniform vec2 uLens, uClip;
  out vec3 vBoxPos;
  void main() {
    vec3 p = mix(uVoxMin, uVoxMax, aUnit);
    vBoxPos = p;
    vec3 d = p - uEye;
    float z = -dot(uBack, d);
    gl_Position = vec4(dot(uRight, d) * uLens.x, dot(uUp, d) * uLens.y, uClip.x * z + uClip.y, z);
  }`;

  const fsVoxel = `#version 300 es
  precision highp float;
  precision highp int;
  precision highp usampler3D;

  in vec3 vBoxPos;
  out vec4 fragColor;

  uniform usampler3D uVoxTex;
  uniform vec3 uEye, uBack, uVoxMin, uVoxMax;
  uniform vec2 uClip;
  uniform ivec3 uVoxDim, uHoverVox;
  uniform int uVoxMaxY, uVoxMatMask, uCutActive;
  uniform vec2 uCutOrigin, uCutNormal;
  uniform float uVoxStep;
  uniform vec3 uMatColors[12];

  float hash31(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  void main() {
    vec3 rd = normalize(vBoxPos - uEye);
    vec3 safeRd = vec3(
      abs(rd.x) > 1e-7 ? rd.x : (rd.x >= 0.0 ? 1e-7 : -1e-7),
      abs(rd.y) > 1e-7 ? rd.y : (rd.y >= 0.0 ? 1e-7 : -1e-7),
      abs(rd.z) > 1e-7 ? rd.z : (rd.z >= 0.0 ? 1e-7 : -1e-7)
    );
    vec3 invD = 1.0 / safeRd;
    vec3 t0s = (uVoxMin - uEye) * invD;
    vec3 t1s = (uVoxMax - uEye) * invD;
    vec3 tsm = min(t0s, t1s);
    vec3 tbg = max(t0s, t1s);
    float tNear = max(max(tsm.x, tsm.y), max(tsm.z, 0.0));
    float tFar = min(min(tbg.x, tbg.y), tbg.z);
    if (tFar <= tNear) discard;

    vec3 entry = (uEye + rd * (tNear + 1e-4) - uVoxMin) / uVoxStep;
    ivec3 cell = clamp(ivec3(floor(entry)), ivec3(0), uVoxDim - ivec3(1));
    ivec3 stepDir = ivec3(sign(safeRd));
    vec3 tDelta = abs(vec3(uVoxStep) * invD);
    vec3 nextB = uVoxMin + (vec3(cell) + step(vec3(0.0), safeRd)) * uVoxStep;
    vec3 tMax = (nextB - uEye) * invD;

    vec3 hitNorm = vec3(0.0, 1.0, 0.0);
    if (tNear > 1e-4) {
      if (tsm.x >= tsm.y && tsm.x >= tsm.z) hitNorm = vec3(-float(stepDir.x), 0.0, 0.0);
      else if (tsm.y >= tsm.x && tsm.y >= tsm.z) hitNorm = vec3(0.0, -float(stepDir.y), 0.0);
      else hitNorm = vec3(0.0, 0.0, -float(stepDir.z));
    }

    float tCur = tNear;
    bool found = false;
    uint hitMat = 0u, hitFlg = 0u;

    for (int iter = 0; iter < 360; ++iter) {
      if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, uVoxDim))) break;
      if (cell.y <= uVoxMaxY) {
        vec3 cCenter = uVoxMin + (vec3(cell) + vec3(0.5)) * uVoxStep;
        bool cutOut = (uCutActive == 1) && (dot(cCenter.xz - uCutOrigin, uCutNormal) > 0.0);
        if (!cutOut) {
          uvec4 v = texelFetch(uVoxTex, cell, 0);
          uint m = v.r;
          if (m > 0u && m < 12u && (uint(uVoxMatMask) & (1u << m)) != 0u) {
            found = true;
            hitMat = m;
            hitFlg = v.g;
            break;
          }
        }
      }
      if (tMax.x < tMax.y && tMax.x < tMax.z) {
        tCur = tMax.x; tMax.x += tDelta.x; cell.x += stepDir.x; hitNorm = vec3(-float(stepDir.x), 0.0, 0.0);
      } else if (tMax.y < tMax.z) {
        tCur = tMax.y; tMax.y += tDelta.y; cell.y += stepDir.y; hitNorm = vec3(0.0, -float(stepDir.y), 0.0);
      } else {
        tCur = tMax.z; tMax.z += tDelta.z; cell.z += stepDir.z; hitNorm = vec3(0.0, 0.0, -float(stepDir.z));
      }
      if (tCur > tFar) break;
    }

    if (!found) discard;

    vec3 hitPos = uEye + rd * tCur;
    float zCam = -dot(uBack, hitPos - uEye);
    if (zCam <= 0.05) discard;
    gl_FragDepth = 0.5 * ((uClip.x * zCam + uClip.y) / zCam) + 0.5;

    // 计算当前方块面局部像素坐标，绘出清晰的 MC 8×8 矿物纹理颗粒与立方体棱边线
    vec3 local = fract((hitPos - uVoxMin) / uVoxStep - hitNorm * 0.002);
    vec2 fuv = abs(hitNorm.y) > 0.5 ? local.xz : (abs(hitNorm.x) > 0.5 ? local.zy : local.xy);
    vec2 pix = floor(fuv * 8.0);
    float grain = (hash31(vec3(cell) * 1.7 + vec3(pix, float(hitMat))) - 0.5) * 0.15;

    vec3 col = uMatColors[int(hitMat)] * (1.0 + grain);
    // 矿脉亮金斑点 / 冲积砾石颗粒 / 饱水带湿润青蓝光泽
    if (hitMat == 8u && grain > 0.045) col = mix(col, vec3(1.0, 0.92, 0.52), 0.65);
    if ((hitFlg & 1u) != 0u && hitMat != 11u && hitMat != 10u) {
      col = mix(col, vec3(0.20, 0.68, 0.80), 0.24);
    }

    // 经典 MC 六向立方体面明暗对比（顶面最亮、南北次之、东西更深、底面最暗，立体感一目了然）
    float faceLit = hitNorm.y > 0.5 ? 1.02 :
                    (hitNorm.y < -0.5 ? 0.50 :
                     (abs(hitNorm.z) > 0.5 ? 0.82 : 0.68));
    float sun = max(0.0, dot(hitNorm, normalize(vec3(-0.46, 0.78, -0.42))));
    float shade = faceLit * 0.78 + 0.26 * sun;

    float edgeDist = min(min(fuv.x, 1.0 - fuv.x), min(fuv.y, 1.0 - fuv.y));
    float border = smoothstep(0.0, 0.048, edgeDist);
    col = col * shade * (0.76 + 0.24 * border);

    // 鼠标当前指向方块高亮金青描边
    if (all(equal(cell, uHoverVox))) {
      col = mix(col, vec3(1.0, 0.95, 0.60), edgeDist < 0.085 ? 0.88 : 0.24);
    }

    fragColor = vec4(col, 1.0);
  }`;

  const progSolid = link(vsSolid, fsSolid);
  const progWall = link(vsWall, fsWall);
  const progVoxel = link(vsVoxel, fsVoxel);

  const uSolid = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uSoilPeel', 'uPass', 'uTheme',
    'uClassMask', 'uCavMask', 'uSolidClasses', 'uShowContours', 'uCutActive', 'uSelectedCav',
    'uVoxMode', 'uVoxClipXZ',
    'uOpacity', 'uOriginY', 'uContourStep', 'uElevRange', 'uCutOrigin', 'uCutNormal',
    'uLandformColors', 'uMatColors',
  ].map(k => [k, gl.getUniformLocation(progSolid, k)]));

  const uWall = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uWallTex',
  ].map(k => [k, gl.getUniformLocation(progWall, k)]));

  const uVox = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip',
    'uVoxMin', 'uVoxMax', 'uVoxDim', 'uHoverVox', 'uVoxMaxY', 'uVoxMatMask',
    'uCutActive', 'uCutOrigin', 'uCutNormal', 'uVoxStep', 'uVoxTex', 'uMatColors',
  ].map(k => [k, gl.getUniformLocation(progVoxel, k)]));

  const surfaceVA = gl.createVertexArray();
  const channelVA = gl.createVertexArray();
  const bottomVA = gl.createVertexArray();
  const cavityVA = gl.createVertexArray();
  const wtVA = gl.createVertexArray();
  const breaklineVA = gl.createVertexArray();
  const wallVA = gl.createVertexArray();
  const wallVB = gl.createBuffer();
  const wallTex = gl.createTexture();
  const voxVA = gl.createVertexArray();
  const voxTex = gl.createTexture();

  // 单位立方体严格朝外逆时针 12 三角面（配合 gl.cullFace(gl.FRONT) 仅渲染盒背面，相机伸进探坑内也不会裁断！）
  {
    const unitCube = new Float32Array([
      0,0,1, 1,0,1, 1,1,1,  0,0,1, 1,1,1, 0,1,1, // +Z
      1,0,0, 0,0,0, 0,1,0,  1,0,0, 0,1,0, 1,1,0, // -Z
      1,0,1, 1,0,0, 1,1,0,  1,0,1, 1,1,0, 1,1,1, // +X
      0,0,0, 0,0,1, 0,1,1,  0,0,0, 0,1,1, 0,1,0, // -X
      0,1,1, 1,1,1, 1,1,0,  0,1,1, 1,1,0, 0,1,0, // +Y
      0,0,0, 1,0,0, 1,0,1,  0,0,0, 1,0,1, 0,0,1, // -Y
    ]);
    gl.bindVertexArray(voxVA);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, unitCube, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  let surfaceReady = false, subReady = false, wallReady = false, voxReady = false;
  let positions = null, soilWt = null, vertexMeta = null, vertexBlend = null, triangles = null;

  function uploadPalettes() {
    gl.useProgram(progSolid);
    const lfFlat = new Float32Array(27);
    scene.landforms.forEach((lf, i) => lfFlat.set(hexToRgb01(lf.color), i * 3));
    gl.uniform3fv(uSolid.uLandformColors, lfFlat);

    const matFlat = new Float32Array(36);
    scene.materials.forEach((m, i) => matFlat.set(hexToRgb01(m.color), i * 3));
    gl.uniform3fv(uSolid.uMatColors, matFlat);

    gl.useProgram(progVoxel);
    gl.uniform3fv(uVox.uMatColors, matFlat);
    gl.useProgram(progSolid);
  }

  function loadSurface(buffer) {
    const n = scene.points, t = scene.triangles, ec = scene.coast_edges, eh = scene.channel_edges;
    const expected = (12 + 8 + 12 + 4 + 16) * n + 12 * t + 8 * (ec + eh);
    if (buffer.byteLength !== expected) {
      throw Error(`地表网格字节长度不符：实收 ${buffer.byteLength}，预期 ${expected}`);
    }
    let off = 0;
    positions = new Float32Array(buffer, off, 3 * n); off += positions.byteLength;
    soilWt = new Float32Array(buffer, off, 2 * n); off += soilWt.byteLength;
    const normals = new Float32Array(buffer, off, 3 * n); off += normals.byteLength;
    vertexMeta = new Uint32Array(buffer, off, n); off += vertexMeta.byteLength;
    triangles = new Uint32Array(buffer, off, 3 * t); off += triangles.byteLength;
    off += 8 * ec; // 跳过 coast_edges
    const chanEdges = new Uint32Array(buffer, off, 2 * eh); off += chanEdges.byteLength;
    vertexBlend = new Float32Array(buffer, off, 4 * n);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);

    const swBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, swBuf);
    gl.bufferData(gl.ARRAY_BUFFER, soilWt, gl.STATIC_DRAW);

    const nrmBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);

    const metaBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, metaBuf);
    gl.bufferData(gl.ARRAY_BUFFER, vertexMeta, gl.STATIC_DRAW);

    const blendBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, blendBuf);
    gl.bufferData(gl.ARRAY_BUFFER, vertexBlend, gl.STATIC_DRAW);

    gl.bindVertexArray(surfaceVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, swBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, metaBuf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, blendBuf);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 0, 0);

    const triBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);

    // 独立 VAO 绑定河网线段（避免 Windows D3D11 在同一 VAO 切换索引缓冲产生异常面）
    gl.bindVertexArray(channelVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const chBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, chBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, chanEdges, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    uploadPalettes();
    surfaceReady = true;
  }

  function loadSubsurface(buffer) {
    const nb = scene.bottom_vertices, tb = scene.bottom_triangles;
    const nc = scene.cavity_vertices, tc = scene.cavity_triangles;
    const nw = scene.wt_vertices, tw = scene.wt_triangles;
    const eb = scene.breakline_segments;
    let off = 0;

    // 1. 空岛底壳与临空崖壁
    const bPos = new Float32Array(buffer, off, 3 * nb); off += bPos.byteLength;
    const bNrm = new Float32Array(buffer, off, 3 * nb); off += bNrm.byteLength;
    const bMat = new Uint32Array(buffer, off, nb); off += bMat.byteLength;
    const bTri = new Uint32Array(buffer, off, 3 * tb); off += bTri.byteLength;

    gl.bindVertexArray(bottomVA);
    const bpB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bpB); gl.bufferData(gl.ARRAY_BUFFER, bPos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const bnB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bnB); gl.bufferData(gl.ARRAY_BUFFER, bNrm, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    const bmB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bmB); gl.bufferData(gl.ARRAY_BUFFER, bMat, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3); gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 0, 0);
    const btB = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, btB); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, bTri, gl.STATIC_DRAW);

    // 2. 天然三维地下空间（溶洞/暗河/断层矿脉/浮石巨洞）
    const cPos = new Float32Array(buffer, off, 3 * nc); off += cPos.byteLength;
    const cNrm = new Float32Array(buffer, off, 3 * nc); off += cNrm.byteLength;
    const cMeta = new Uint32Array(buffer, off, nc); off += cMeta.byteLength;
    const cTri = new Uint32Array(buffer, off, 3 * tc); off += cTri.byteLength;

    if (nc > 0 && tc > 0) {
      gl.bindVertexArray(cavityVA);
      const cpB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cpB); gl.bufferData(gl.ARRAY_BUFFER, cPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const cnB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cnB); gl.bufferData(gl.ARRAY_BUFFER, cNrm, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
      const cmB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cmB); gl.bufferData(gl.ARRAY_BUFFER, cMeta, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(3); gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 0, 0);
      const ctB = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ctB); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, cTri, gl.STATIC_DRAW);
    }

    // 3. 地下连续潜水面
    const wPos = new Float32Array(buffer, off, 3 * nw); off += wPos.byteLength;
    const wNrm = new Float32Array(buffer, off, 3 * nw); off += wNrm.byteLength;
    const wTri = new Uint32Array(buffer, off, 3 * tw); off += wTri.byteLength;

    if (nw > 0 && tw > 0) {
      gl.bindVertexArray(wtVA);
      const wpB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, wpB); gl.bufferData(gl.ARRAY_BUFFER, wPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const wnB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, wnB); gl.bufferData(gl.ARRAY_BUFFER, wNrm, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
      const wtB = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wtB); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wTri, gl.STATIC_DRAW);
    }

    // 4. 硬岩山崖特征折线
    const brkPos = new Float32Array(buffer, off, 6 * eb);
    if (eb > 0) {
      gl.bindVertexArray(breaklineVA);
      const blB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, blB); gl.bufferData(gl.ARRAY_BUFFER, brkPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    }

    gl.bindVertexArray(null);
    subReady = true;
  }

  function uploadCutWall(sec) {
    const nx = sec.nx, ny = sec.ny;
    const mats = decodeRLE(sec.mat_rle, nx * ny);
    const sats = decodeRLE(sec.sat_rle, nx * ny);
    const pal = scene.materials.map(m => hexToRgb01(m.color).map(c => Math.round(c * 255)));

    const rgba = new Uint8Array(nx * ny * 4);
    const wallLit = 0.86 + 0.16 * (cutState.normalXZ[0] * -0.48 + cutState.normalXZ[1] * -0.42);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const idx = j * nx + i;
        const m = mats[idx];
        if (m === 0) continue;
        const rgb = pal[m] || [160, 160, 160];
        // 实心岩体层理微纹与溶洞内腔深阴影，使切口具有真实三维岩石实体质感
        const grain = 1.0 + (((i * 17 + j * 31) % 11) - 5) * 0.009;
        const lit = m === 10 ? 0.42 : (m === 11 ? 1.06 : wallLit * grain);
        let r = Math.min(255, Math.round(rgb[0] * lit));
        let g = Math.min(255, Math.round(rgb[1] * lit));
        let b = Math.min(255, Math.round(rgb[2] * lit));
        if (j > 0 && mats[idx - nx] !== 0 && mats[idx - nx] !== m) {
          r = Math.round(r * 0.58); g = Math.round(g * 0.58); b = Math.round(b * 0.58);
        } else if (sats[idx] && m !== 10 && m !== 11) {
          r = Math.round(r * 0.78 + 16);
          g = Math.round(g * 0.86 + 28);
          b = Math.min(255, Math.round(b * 0.94 + 44));
        }
        rgba[idx * 4 + 0] = r;
        rgba[idx * 4 + 1] = g;
        rgba[idx * 4 + 2] = b;
        rgba[idx * 4 + 3] = 255;
      }
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, wallTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, nx, ny, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

    const [x0, z0, x1, z1] = sec.line;
    const ox = scene.origin[0], oy = scene.origin[1], oz = scene.origin[2];
    const y0 = sec.y_min - oy, y1 = sec.y_max - oy;
    const p0x = x0 - ox, p0z = z0 - oz, p1x = x1 - ox, p1z = z1 - oz;
    // 两个三角面组成竖直三维地质剖切墙矩形（空气像素由贴图 alpha 精确裁除）
    const quad = new Float32Array([
      p0x, y1, p0z, 0, 0,
      p1x, y1, p1z, 1, 0,
      p1x, y0, p1z, 1, 1,
      p0x, y1, p0z, 0, 0,
      p1x, y0, p1z, 1, 1,
      p0x, y0, p0z, 0, 1,
    ]);
    gl.bindVertexArray(wallVA);
    gl.bindBuffer(gl.ARRAY_BUFFER, wallVB);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.bindVertexArray(null);
    wallReady = true;
  }

  function clearCutWall() {
    wallReady = false;
  }

  function uploadVoxels(meta, rgBytes) {
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_3D, voxTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RG8UI, meta.nx, meta.ny, meta.nz, 0, gl.RG_INTEGER, gl.UNSIGNED_BYTE, rgBytes);
    gl.activeTexture(gl.TEXTURE0);
    voxReady = true;
  }

  function updateVoxelSubData() {
    if (!voxReady || !voxState.meta || !voxState.rgData) return;
    const m = voxState.meta;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_3D, voxTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, m.nx, m.ny, m.nz, gl.RG_INTEGER, gl.UNSIGNED_BYTE, voxState.rgData);
    gl.activeTexture(gl.TEXTURE0);
  }

  function raycastVoxel(px, py) {
    if (!voxState.active || !voxReady || !voxState.meta || !voxState.rgData) return null;
    const m = voxState.meta;
    const eye = sub(basis.eye, scene.origin);
    const rawRay = add(
        mul(basis.back, -1),
        add(mul(basis.right, (px - width / 2) / basis.focal), mul(basis.up, (height / 2 - py) / basis.focal))
    );
    const rlen = Math.max(1e-9, norm(rawRay));
    const rd = [rawRay[0] / rlen, rawRay[1] / rlen, rawRay[2] / rlen];
    const safeRd = rd.map(v => Math.abs(v) > 1e-7 ? v : (v >= 0 ? 1e-7 : -1e-7));
    const invD = safeRd.map(v => 1 / v);

    const vMin = [m.x0 - scene.origin[0], m.y0 - scene.origin[1], m.z0 - scene.origin[2]];
    const vMax = [vMin[0] + m.nx * m.voxel_m, vMin[1] + m.ny * m.voxel_m, vMin[2] + m.nz * m.voxel_m];
    const t0 = [0, 1, 2].map(k => (vMin[k] - eye[k]) * invD[k]);
    const t1 = [0, 1, 2].map(k => (vMax[k] - eye[k]) * invD[k]);
    const tsm = [Math.min(t0[0], t1[0]), Math.min(t0[1], t1[1]), Math.min(t0[2], t1[2])];
    const tbg = [Math.max(t0[0], t1[0]), Math.max(t0[1], t1[1]), Math.max(t0[2], t1[2])];
    const tNear = Math.max(tsm[0], tsm[1], tsm[2], 0);
    const tFar = Math.min(tbg[0], tbg[1], tbg[2]);
    if (tFar <= tNear) return null;

    const stp = m.voxel_m;
    const dim = [m.nx, m.ny, m.nz];
    const cell = [0, 1, 2].map(k => clamp(Math.floor((eye[k] + rd[k] * (tNear + 1e-4) - vMin[k]) / stp), 0, dim[k] - 1));
    const stepDir = safeRd.map(v => v >= 0 ? 1 : -1);
    const tDelta = invD.map(v => Math.abs(stp * v));
    const tMax = [0, 1, 2].map(k => (vMin[k] + (cell[k] + (safeRd[k] >= 0 ? 1 : 0)) * stp - eye[k]) * invD[k]);
    let tCur = tNear;

    for (let iter = 0; iter < 360; iter++) {
      if (cell[0] < 0 || cell[0] >= m.nx || cell[1] < 0 || cell[1] >= m.ny || cell[2] < 0 || cell[2] >= m.nz) break;
      if (cell[1] <= voxState.maxSliceY) {
        const cxRel = vMin[0] + (cell[0] + 0.5) * stp;
        const czRel = vMin[2] + (cell[2] + 0.5) * stp;
        const cutOut = cutState.mode !== 0 &&
            ((cxRel - cutState.originXZ[0]) * cutState.normalXZ[0] + (czRel - cutState.originXZ[1]) * cutState.normalXZ[1] > 0);
        if (!cutOut) {
          const idx2 = ((cell[2] * m.ny + cell[1]) * m.nx + cell[0]) * 2;
          const mat = voxState.rgData[idx2];
          if (mat > 0 && mat < 12 && (voxState.matMask & (1 << mat))) {
            const flg = voxState.rgData[idx2 + 1];
            const wx = m.x0 + (cell[0] + 0.5) * stp;
            const wy = m.y0 + (cell[1] + 0.5) * stp;
            const wz = m.z0 + (cell[2] + 0.5) * stp;
            // 计算同列当前地表顶格以报告真实埋深
            let topY = wy;
            for (let ty = m.ny - 1; ty >= cell[1]; ty--) {
              const tm = voxState.rgOrig ? voxState.rgOrig[((cell[2] * m.ny + ty) * m.nx + cell[0]) * 2] : mat;
              if (tm > 0 && tm !== 10) { topY = m.y0 + (ty + 1.0) * stp; break; }
            }
            return {
              cell: [...cell],
              mat,
              saturated: Boolean(flg & 1),
              inCavity: Boolean(flg & 2),
              world: [wx, wy, wz],
              burial_m: Math.max(0, topY - (wy + 0.5 * stp)),
              dist: tCur,
            };
          }
        }
      }
      if (tMax[0] < tMax[1] && tMax[0] < tMax[2]) {
        tCur = tMax[0]; tMax[0] += tDelta[0]; cell[0] += stepDir[0];
      } else if (tMax[1] < tMax[2]) {
        tCur = tMax[1]; tMax[1] += tDelta[1]; cell[1] += stepDir[1];
      } else {
        tCur = tMax[2]; tMax[2] += tDelta[2]; cell[2] += stepDir[2];
      }
      if (tCur > tFar) break;
    }
    return null;
  }

  function render() {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!surfaceReady) return;

    const near = Math.max(0.4, camera.distance * 0.0012);
    const far = camera.distance + 3.2 * camera.far;
    const clipA = (far + near) / (far - near), clipB = (-2 * far * near) / (far - near);
    const lensX = height / width / tangent, lensY = 1 / tangent;
    const eyeRel = sub(basis.eye, scene.origin);
    const opacity = 1 - Number($('alpha').value) / 100;
    const peel = $('peel-soil').checked ? 1.0 : 0.0;

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const voxMode = (voxState.active && voxReady && voxState.meta) ? (voxState.isolate ? 2 : 1) : 0;
    gl.useProgram(progSolid);
    gl.uniform3fv(uSolid.uEye, eyeRel);
    gl.uniform3fv(uSolid.uRight, basis.right);
    gl.uniform3fv(uSolid.uUp, basis.up);
    gl.uniform3fv(uSolid.uBack, basis.back);
    gl.uniform2f(uSolid.uLens, lensX, lensY);
    gl.uniform2f(uSolid.uClip, clipA, clipB);
    gl.uniform1f(uSolid.uSoilPeel, peel);
    gl.uniform1i(uSolid.uTheme, Number($('theme-mode').value));
    gl.uniform1i(uSolid.uClassMask, landformMask());
    gl.uniform1i(uSolid.uCavMask, cavityMask());
    gl.uniform1i(uSolid.uSolidClasses, $('solid-classes').checked ? 1 : 0);
    gl.uniform1i(uSolid.uShowContours, $('show-contours').checked ? 1 : 0);
    gl.uniform1i(uSolid.uCutActive, cutState.mode !== 0 ? 1 : 0);
    gl.uniform2fv(uSolid.uCutOrigin, cutState.originXZ);
    gl.uniform2fv(uSolid.uCutNormal, cutState.normalXZ);
    gl.uniform1i(uSolid.uSelectedCav, selectedCavity ? selectedCavity.id : -1);
    gl.uniform1i(uSolid.uVoxMode, voxMode);
    if (voxMode !== 0) {
      const vm = voxState.meta;
      gl.uniform4f(uSolid.uVoxClipXZ,
          vm.x0 - scene.origin[0], vm.z0 - scene.origin[2],
          vm.x0 + vm.nx * vm.voxel_m - scene.origin[0],
          vm.z0 + vm.nz * vm.voxel_m - scene.origin[2]);
    } else {
      gl.uniform4f(uSolid.uVoxClipXZ, 0, 0, -1, -1);
    }
    gl.uniform1f(uSolid.uOpacity, opacity);
    gl.uniform1f(uSolid.uOriginY, scene.origin[1]);
    gl.uniform1f(uSolid.uContourStep, camera.distance > 6000 ? 100 : camera.distance > 1400 ? 25 : 5);
    gl.uniform2f(uSolid.uElevRange,
        scene.surface_bounds[0][1] - scene.origin[1],
        scene.surface_bounds[1][1] - scene.origin[1]);

    // 默认填充未绑定属性槽，保证 D3D11 下所有 VAO 切换类型严格安全
    gl.vertexAttrib2f(1, 0, 0);
    gl.vertexAttrib3f(2, 0, 1, 0);
    gl.vertexAttribI4ui(3, 0, 0, 0, 0);
    gl.vertexAttrib4f(4, 0, 1000, 0, 0);

    // 1. 空岛临空断崖与倒锥浮石底壳（开启剖切时自动闭合底壳，封成 100% 实心岩体块！）
    if (voxMode !== 2 && subReady && ($('show-bottom').checked || cutState.mode !== 0) && scene.bottom_triangles > 0) {
      gl.uniform1i(uSolid.uPass, 1);
      gl.bindVertexArray(bottomVA);
      gl.drawElements(gl.TRIANGLES, scene.bottom_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    // 2. 天然三维地下空间（溶洞廊道 / 暗河 / 倾斜断层矿脉 / 浮石巨洞）
    if (voxMode !== 2 && subReady && cavityMask() !== 0 && scene.cavity_triangles > 0) {
      gl.uniform1i(uSolid.uPass, 2);
      gl.bindVertexArray(cavityVA);
      gl.drawElements(gl.TRIANGLES, scene.cavity_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    // 3. 三维地质剖切竖直墙面（在切口平面上直接渲染真实三维褶皱岩层与溶洞剖面）
    if (voxMode !== 2 && cutState.mode !== 0 && wallReady) {
      gl.useProgram(progWall);
      gl.uniform3fv(uWall.uEye, eyeRel);
      gl.uniform3fv(uWall.uRight, basis.right);
      gl.uniform3fv(uWall.uUp, basis.up);
      gl.uniform3fv(uWall.uBack, basis.back);
      gl.uniform2f(uWall.uLens, lensX, lensY);
      gl.uniform2f(uWall.uClip, clipA, clipB);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, wallTex);
      gl.uniform1i(uWall.uWallTex, 0);
      gl.bindVertexArray(wallVA);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.useProgram(progSolid);
    }

    // 3B. MC 式三维实心方块地质探区（Amanatides-Woo 体素 DDA + 精确硬件深度写入，与全岛地形毫米级无缝嵌合！）
    if (voxMode !== 0) {
      const vm = voxState.meta;
      const vMin = [vm.x0 - scene.origin[0], vm.y0 - scene.origin[1], vm.z0 - scene.origin[2]];
      const vMax = [vMin[0] + vm.nx * vm.voxel_m, vMin[1] + vm.ny * vm.voxel_m, vMin[2] + vm.nz * vm.voxel_m];
      gl.useProgram(progVoxel);
      gl.uniform3fv(uVox.uEye, eyeRel);
      gl.uniform3fv(uVox.uRight, basis.right);
      gl.uniform3fv(uVox.uUp, basis.up);
      gl.uniform3fv(uVox.uBack, basis.back);
      gl.uniform2f(uVox.uLens, lensX, lensY);
      gl.uniform2f(uVox.uClip, clipA, clipB);
      gl.uniform3fv(uVox.uVoxMin, vMin);
      gl.uniform3fv(uVox.uVoxMax, vMax);
      gl.uniform3i(uVox.uVoxDim, vm.nx, vm.ny, vm.nz);
      gl.uniform3iv(uVox.uHoverVox, voxState.hoverCell);
      gl.uniform1i(uVox.uVoxMaxY, voxState.maxSliceY);
      gl.uniform1i(uVox.uVoxMatMask, voxState.matMask);
      gl.uniform1i(uVox.uCutActive, cutState.mode !== 0 ? 1 : 0);
      gl.uniform2fv(uVox.uCutOrigin, cutState.originXZ);
      gl.uniform2fv(uVox.uCutNormal, cutState.normalXZ);
      gl.uniform1f(uVox.uVoxStep, vm.voxel_m);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, voxTex);
      gl.uniform1i(uVox.uVoxTex, 1);
      gl.activeTexture(gl.TEXTURE0);

      gl.frontFace(gl.CCW);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.FRONT);
      gl.bindVertexArray(voxVA);
      gl.drawArrays(gl.TRIANGLES, 0, 36);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(progSolid);
    }

    // 4. 地下连续潜水面（半透明混合）
    if (voxMode !== 2 && subReady && $('show-wt').checked && scene.wt_triangles > 0) {
      gl.depthMask(false);
      gl.uniform1i(uSolid.uPass, 3);
      gl.bindVertexArray(wtVA);
      gl.drawElements(gl.TRIANGLES, scene.wt_triangles * 3, gl.UNSIGNED_INT, 0);
      gl.depthMask(true);
    }

    // 5. 地表无缝贴线三角网（不透明时单遍写深度；半透明透视地下时采用双遍深度预写消除自遮挡重影！）
    const visChunks = voxMode === 2 ? [] : scene.chunks.filter(visible);
    if (opacity > 0.01 && visChunks.length) {
      gl.uniform1i(uSolid.uPass, 0);
      gl.bindVertexArray(surfaceVA);
      if (opacity < 0.995) {
        gl.colorMask(false, false, false, false);
        for (const ck of visChunks) gl.drawElements(gl.TRIANGLES, ck.land[1], gl.UNSIGNED_INT, ck.land[0] * 4);
        gl.colorMask(true, true, true, true);
        gl.depthMask(false);
        for (const ck of visChunks) gl.drawElements(gl.TRIANGLES, ck.land[1], gl.UNSIGNED_INT, ck.land[0] * 4);
        gl.depthMask(true);
      } else {
        for (const ck of visChunks) gl.drawElements(gl.TRIANGLES, ck.land[1], gl.UNSIGNED_INT, ck.land[0] * 4);
      }
    }

    // 6. 可选叠加层：地形河网骨架线 & 硬岩山崖特征折线
    if (voxMode !== 2 && $('show-channels').checked && scene.channel_edges > 0) {
      gl.uniform1i(uSolid.uPass, 4);
      gl.bindVertexArray(channelVA);
      gl.drawElements(gl.LINES, scene.channel_edges * 2, gl.UNSIGNED_INT, 0);
    }
    if (voxMode !== 2 && subReady && $('show-breaklines').checked && scene.breakline_segments > 0) {
      gl.uniform1i(uSolid.uPass, 5);
      gl.bindVertexArray(breaklineVA);
      gl.drawArrays(gl.LINES, 0, scene.breakline_segments * 2);
    }

    gl.bindVertexArray(null);
  }

  function raycastSurface(px, py) {
    if (!surfaceReady) return null;
    const eye = sub(basis.eye, scene.origin);
    const ray = add(
        mul(basis.back, -1),
        add(mul(basis.right, (px - width / 2) / basis.focal), mul(basis.up, (height / 2 - py) / basis.focal))
    );
    const [rx, ry, rz] = ray;
    const peel = $('peel-soil').checked ? 1.0 : 0.0;
    const mask = landformMask();
    const theme = Number($('theme-mode').value);
    let nearest = Infinity, hit = null;

    for (const chunk of scene.chunks) {
      let low = 0, high = nearest;
      for (let k = 0; k < 3; k++) {
        if (Math.abs(ray[k]) < 1e-12) {
          if (basis.eye[k] < chunk.min[k] || basis.eye[k] > chunk.max[k]) high = -1;
          continue;
        }
        const l = (chunk.min[k] - basis.eye[k]) / ray[k];
        const h = (chunk.max[k] - basis.eye[k]) / ray[k];
        low = Math.max(low, Math.min(l, h));
        high = Math.min(high, Math.max(l, h));
      }
      if (high < low) continue;

      const [start, count] = chunk.land;
      for (let i = start, end = start + count; i < end; i += 3) {
        const ia = triangles[i], ib = triangles[i + 1], ic = triangles[i + 2];
        const lf = vertexMeta[ic] & 15;
        if (theme === 0 && !(mask & (1 << lf))) continue;

        const a3 = ia * 3, b3 = ib * 3, c3 = ic * 3;
        const ay = positions[a3 + 1] - peel * soilWt[ia * 2];
        const by = positions[b3 + 1] - peel * soilWt[ib * 2];
        const cy = positions[c3 + 1] - peel * soilWt[ic * 2];

        const ax = positions[b3] - positions[a3], ayy = by - ay, az = positions[b3 + 2] - positions[a3 + 2];
        const bx = positions[c3] - positions[a3], byy = cy - ay, bz = positions[c3 + 2] - positions[a3 + 2];
        const hx = ry * bz - rz * byy, hy = rz * bx - rx * bz, hz = rx * byy - ry * bx;
        const det = ax * hx + ayy * hy + az * hz;
        if (Math.abs(det) < 1e-10) continue;
        const sx = eye[0] - positions[a3], sy = eye[1] - ay, sz = eye[2] - positions[a3 + 2];
        const u = (sx * hx + sy * hy + sz * hz) / det;
        if (u < -1e-7 || u > 1 + 1e-7) continue;
        const qx = sy * az - sz * ayy, qy = sz * ax - sx * az, qz = sx * ayy - sy * ax;
        const v = (rx * qx + ry * qy + rz * qz) / det;
        if (v < -1e-7 || u + v > 1 + 1e-7) continue;
        const t = (bx * qx + byy * qy + bz * qz) / det;
        if (t <= 0 || t >= nearest) continue;

        const hitRel = add(eye, mul(ray, t));
        if (cutState.mode !== 0) {
          const dx = hitRel[0] - cutState.originXZ[0], dz = hitRel[2] - cutState.originXZ[1];
          if (dx * cutState.normalXZ[0] + dz * cutState.normalXZ[1] > 0) continue;
        }
        nearest = t;
        hit = {
          world: add(hitRel, scene.origin),
          landform: lf,
          hardFace: Boolean((vertexMeta[ic] >> 12) & 1),
          onCutWall: false,
        };
      }
    }

    // 同时支持直接点击三维竖直地质剖切墙任意地层位置进行钻探取样！
    if (cutState.mode !== 0 && cutState.lineWorld) {
      const [nx, nz] = cutState.normalXZ;
      const denom = rx * nx + rz * nz;
      if (Math.abs(denom) > 1e-8) {
        const tWall = ((cutState.originXZ[0] - eye[0]) * nx + (cutState.originXZ[1] - eye[2]) * nz) / denom;
        if (tWall > 0 && tWall < nearest) {
          const hitRel = add(eye, mul(ray, tWall));
          const worldPt = add(hitRel, scene.origin);
          const [x0, z0, x1, z1] = cutState.lineWorld;
          const ldx = x1 - x0, ldz = z1 - z0, l2 = ldx * ldx + ldz * ldz;
          const uLine = l2 > 1 ? ((worldPt[0] - x0) * ldx + (worldPt[2] - z0) * ldz) / l2 : -1;
          if (uLine >= 0 && uLine <= 1 &&
              worldPt[1] >= scene.full_bounds[0][1] && worldPt[1] <= scene.full_bounds[1][1]) {
            hit = {
              world: worldPt,
              landform: 2,
              hardFace: false,
              onCutWall: true,
            };
          }
        }
      }
    }
    return hit;
  }

  return {
    loadSurface, loadSubsurface, uploadCutWall, clearCutWall,
    uploadVoxels, updateVoxelSubData, raycastVoxel, render, raycastSurface,
  };
}

function drawBadge(p, label, color, above = true) {
  if (p[2] <= 0.1 || p[0] < 0 || p[0] > width || p[1] < 0 || p[1] > height) return;
  const [x, y] = p;
  ink.fillStyle = color;
  ink.strokeStyle = '#142326';
  ink.lineWidth = 2;
  ink.beginPath();
  ink.arc(x, y, 5, 0, Math.PI * 2);
  ink.fill();
  ink.stroke();

  ink.font = '600 12.5px "Microsoft YaHei", sans-serif';
  const w = ink.measureText(label).width + 18;
  const left = clamp(x - w / 2, 4, width - w - 4);
  const top = clamp(y + (above ? -42 : 16), 4, height - 28);
  ink.strokeStyle = color;
  ink.lineWidth = 1;
  ink.beginPath();
  ink.moveTo(x, y);
  ink.lineTo(clamp(x, left + 6, left + w - 6), top + (above ? 24 : 0));
  ink.stroke();

  ink.fillStyle = '#142528f0';
  ink.beginPath();
  ink.roundRect(left, top, w, 24, 4);
  ink.fill();
  ink.stroke();
  ink.fillStyle = color;
  ink.textAlign = 'center';
  ink.fillText(label, left + w / 2, top + 16);
}

function draw() {
  frameReq = 0;
  if (!scene || !gpu) return;
  updateBasis();
  gpu.render();

  const ratio = overlay.width / width;
  ink.setTransform(ratio, 0, 0, ratio, 0, 0);
  ink.clearRect(0, 0, width, height);

  if (selectedCavity) {
    drawBadge(project(selectedCavity.center), `#${selectedCavity.id} ${selectedCavity.kind_name}`, '#ffd17d', true);
    if (selectedCavity.open_inlet) drawBadge(project(selectedCavity.inlet), '落水洞口', '#ff9d78', false);
    if (selectedCavity.open_outlet) drawBadge(project(selectedCavity.outlet), '返泉/天窗出口', '#7cf2e4', false);
  }
  if (probeMarker) {
    drawBadge(project(probeMarker.world), probeMarker.label, '#8ef5ea', true);
  }
  if (voxState.active && voxState.meta) {
    const vm = voxState.meta;
    const topY = Math.min(vm.surface_max_y, vm.y0 + (voxState.maxSliceY + 1) * vm.voxel_m);
    drawBadge(
        project([vm.x0 + 0.5 * vm.nx * vm.voxel_m, topY + 6, vm.z0 + 0.5 * vm.nz * vm.voxel_m]),
        `MC 地质探区 ${Math.round(vm.nx * vm.voxel_m)}×${Math.round(vm.nz * vm.voxel_m)}m（${vm.voxel_m}m 方块）`,
        '#f5bb70', true
    );
  }
  if (cutState.mode === 3 && cutState.ptA) {
    drawBadge(project([cutState.ptA[0], scene.origin[1], cutState.ptA[1]]), '剖面起点 A', '#ffbe6b', true);
    if (cutState.ptB) drawBadge(project([cutState.ptB[0], scene.origin[1], cutState.ptB[1]]), '剖面终点 B', '#ffbe6b', false);
  }

  const metres = 95 * camera.distance / basis.focal;
  const base10 = 10 ** Math.floor(Math.log10(Math.max(1, metres)));
  const unit = ([5, 2, 1].find(x => x * base10 <= metres) ?? 1) * base10;
  $('scale').style.width = (unit * basis.focal / camera.distance) + 'px';
  $('scale').textContent = unit >= 1000 ? fmt(unit / 1000, 1) + ' km' : fmt(unit, 0) + ' m';

  for (const [id, m] of [['fit', '全岛'], ['top', '俯视'], ['side', '侧视'], ['under', '仰视岛底']]) {
    $(id).setAttribute('aria-pressed', camera.mode === m);
  }
  $('vox-btn').setAttribute('aria-pressed', voxState.active);
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(1.65, window.devicePixelRatio || 1);
  width = Math.max(1, rect.width);
  height = Math.max(1, rect.height);
  for (const el of [canvas, overlay]) {
    el.width = Math.round(width * dpr);
    el.height = Math.round(height * dpr);
  }
  redraw();
}
new ResizeObserver(resize).observe($('stage'));

function zoom(mult) {
  if (!scene) return;
  camera.distance = clamp(camera.distance * mult, 15, camera.far * 5.5);
  redraw();
}

function focusStation(idx) {
  const p = scene?.review_points?.[idx];
  if (!p) return;
  activeStation = idx;
  selectedCavity = null;
  $('cavity-detail').hidden = true;
  $('cavity-select').value = '';
  camera.target = [p.x, p.bed_m, p.z];
  camera.distance = Math.max(80, p.span_m / (2 * tangent * Math.min(1, width / height)));
  camera.pitch = 0.62;
  camera.yaw = 0.48;
  camera.mode = '验收点';
  $('review-reading').textContent = `${p.name} · X ${fmt(p.x, 1)}，Z ${fmt(p.z, 1)} · 连续地表高程 ${fmt(p.bed_m, 2)} m`;
  syncCrossLinks();
  redraw();
}

function focusLandformHotspot(lfId) {
  if (!scene) return;
  const list = scene.hotspots.filter(h => h.landform === lfId);
  if (!list.length) return;
  const cb = $('lf-cb-' + lfId);
  if (cb && !cb.checked) { cb.checked = true; updateAllLandformsBtn(); }
  const h = list[hotspotCursor[lfId] % list.length];
  hotspotCursor[lfId] = (hotspotCursor[lfId] + 1) % list.length;
  camera.target = [h.x, h.y, h.z];
  camera.distance = Math.max(110, h.span_m / (2 * tangent * Math.min(1, width / height)));
  camera.pitch = lfId === 1 ? 0.36 : 0.62;
  camera.mode = '地貌定位';
  redraw();
}

function selectCavity(id, fly = true) {
  if (!scene) return;
  selectedCavity = id == null || id === '' ? null : (scene.cavities.find(c => c.id === Number(id)) ?? null);
  $('cavity-select').value = selectedCavity ? String(selectedCavity.id) : '';
  $('cavity-detail').hidden = !selectedCavity;
  if (!selectedCavity) {
    redraw();
    return;
  }
  const cv = selectedCavity;
  $('show-cav-' + cv.kind).checked = true;
  // 自动开启适度地表透明以便在三维里直视地底溶洞或矿脉
  if (Number($('alpha').value) < 45 && cutState.mode === 0) {
    $('alpha').value = '56';
    $('alpha-value').textContent = '56%';
  }
  $('cav-title').textContent = `地下空间 #${cv.id}`;
  $('cav-kind').textContent = cv.kind_name;
  $('cav-len').textContent = fmt(cv.length_m, 0) + ' m';
  $('cav-span').textContent = fmt(cv.max_span_m, 1) + ' m';
  $('cav-burial').textContent = fmt(cv.mean_burial_m, 1) + ' m';
  $('cav-flow').textContent = cv.kind === 0
      ? `${fmt(cv.flow_mean_m3s, 3)} m³/s`
      : (cv.water_volume_m3 > 1 ? `${fmt(cv.water_volume_m3, 0)} m³` : '干腔 / 矿脉');
  const portals = [];
  if (cv.open_inlet) portals.push('上端通地表落水洞');
  if (cv.open_outlet) portals.push('下端出露返泉口/天窗');
  $('cav-note').textContent = `顶底高程 ${fmt(cv.min_y, 1)} ～ ${fmt(cv.max_y, 1)} m` +
      (portals.length ? ` · ${portals.join('，')}` : ' · 全封闭地下深部空间（真三维挖掘可达）');

  if (fly) {
    camera.target = [...cv.center];
    camera.pitch = 0.28;
    camera.distance = Math.max(240, cv.length_m * 1.45);
    camera.mode = '地下空间';
  }
  redraw();
}

async function inspectBorehole(hit) {
  const [wx, wy, wz] = hit.world;
  const lfInfo = scene.landforms[hit.landform] || {name: '地表'};
  probeMarker = {world: hit.world, label: hit.onCutWall ? `剖面钻探 · Y ${fmt(wy, 1)} m` : `${lfInfo.name} · ${fmt(wy, 1)} m`};
  redraw();
  $('probe-summary').textContent = `正在钻探 X ${fmt(wx, 1)}，Z ${fmt(wz, 1)} 的完整三维地层柱…`;

  try {
    const q = new URLSearchParams({
      view: sceneToken,
      run: query.get('run'),
      node: query.get('node'),
      island: query.get('island'),
      x: wx.toFixed(2),
      z: wz.toFixed(2),
    });
    const d = await (await fetch('/api/island/terrain3d/probe?' + q)).json();
    if (!d.land || (hit.onCutWall && (wy > d.ground_y + 15 || wy < d.bottom_y - 15))) {
      probeMarker = null;
      redraw();
      $('probe-summary').textContent = '所点位置位于岛体轮廓之外，请点击岛屿地表或三维地质剖切墙内部。';
      return;
    }
    const hitLayer = hit.onCutWall ? d.layers.find(ly => wy <= ly.top_y + 1 && wy >= ly.bot_y - 1) : null;
    if (hitLayer) {
      probeMarker = {world: [wx, clamp(wy, d.bottom_y, d.ground_y), wz], label: `${hitLayer.name} · Y ${fmt(wy, 1)} m`};
      redraw();
    }
    $('probe-summary').textContent = hitLayer
        ? `剖切墙直击：${hitLayer.name}（Y ${fmt(wy, 1)} m） · X ${fmt(d.x, 1)}，Z ${fmt(d.z, 1)} · 表层 ${d.surface_mat_name}`
        : `${lfInfo.name}${hit.hardFace ? '（硬棱几何崖面）' : ''} · X ${fmt(d.x, 1)}，Z ${fmt(d.z, 1)} · 表层 ${d.surface_mat_name}`;
    $('pm-ground').textContent = `${fmt(d.ground_y, 2)} m / ${fmt(d.slope_deg, 1)}°`;
    $('pm-soil').textContent = d.soil_m >= 0.05
        ? `${fmt(d.soil_m, 2)} m（休止角 ${fmt(d.repose_deg, 0)}°）`
        : `裸露基岩（抗拉 ${fmt(d.tensile_mpa, 1)} MPa）`;
    $('pm-wt').textContent = `${fmt(d.water_table_y, 1)} m（埋深 ${fmt(d.water_table_depth_m, 1)} m）`;
    $('pm-bottom').textContent = `${fmt(d.bottom_y, 1)} m（总厚 ${fmt(d.total_thickness_m, 0)} m）`;
    $('probe-metrics').hidden = false;

    const box = $('borehole-bars');
    box.replaceChildren(...d.layers.map(ly => {
      const row = document.createElement('div');
      row.className = 'bh-layer';
      const bar = document.createElement('i');
      bar.className = 'bh-bar';
      bar.style.background = ly.color;
      const mid = document.createElement('div');
      const strong = document.createElement('strong');
      strong.textContent = ly.name + (ly.cavity_id >= 0 ? ` (#${ly.cavity_id})` : '') + (ly.saturated ? ' · 饱水' : '');
      const subText = document.createElement('div');
      subText.className = 'bh-meta';
      subText.textContent = `${fmt(ly.top_y, 1)} → ${fmt(ly.bot_y, 1)} m · ${ly.mechanics}`;
      mid.append(strong, subText);
      const thick = document.createElement('span');
      thick.className = 'lf-stats';
      thick.textContent = `${fmt(ly.thick_m, 1)} m`;
      row.append(bar, mid, thick);
      return row;
    }));
    box.hidden = false;
  } catch (e) {
    $('probe-summary').textContent = '钻孔点查失败：' + e.message;
  }
}

function updateAllLandformsBtn() {
  $('all-landforms').hidden = landformMask() === 0x1ff;
  redraw();
}

function updateVoxelSliceLabel() {
  if (!voxState.meta) return;
  const vm = voxState.meta;
  const topY = vm.y0 + (voxState.maxSliceY + 1) * vm.voxel_m;
  $('voxel-slice-val').textContent = `≤ ${fmt(topY, 0)} m (${voxState.maxSliceY + 1}/${vm.ny} 层)`;
}

function buildVoxelMatFilterList() {
  if (!voxState.meta || !scene) return;
  const counts = voxState.meta.mat_counts;
  const box = $('voxel-mat-filters');
  const items = scene.materials.filter(m => m.id > 0 && (counts[m.id] > 0 || [1, 2, 4, 5, 6, 8, 9, 11].includes(m.id)));
  box.replaceChildren(...items.map(m => {
    const row = document.createElement('div');
    row.className = 'vox-mat-item';
    row.title = m.mechanics;
    const lbl = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = Boolean(voxState.matMask & (1 << m.id));
    cb.onchange = () => {
      if (cb.checked) voxState.matMask |= (1 << m.id);
      else voxState.matMask &= ~(1 << m.id);
      redraw();
    };
    const sw = document.createElement('i');
    sw.className = 'swatch';
    sw.style.background = m.color;
    const txt = document.createElement('span');
    txt.textContent = m.name.replace(/层$/, '');
    lbl.append(cb, sw, txt);
    const st = document.createElement('span');
    st.className = 'lf-stats';
    st.textContent = fmt(counts[m.id] || 0, 0);
    row.append(lbl, st);
    return row;
  }));
}

function showVoxelHoverInfo(vHit) {
  if (!vHit || !scene) {
    if (voxState.hoverCell[0] !== -1) {
      voxState.hoverCell = [-1, -1, -1];
      redraw();
    }
    return;
  }
  const [ix, iy, iz] = vHit.cell;
  if (voxState.hoverCell[0] !== ix || voxState.hoverCell[1] !== iy || voxState.hoverCell[2] !== iz) {
    voxState.hoverCell = [ix, iy, iz];
    redraw();
  }
  const matInfo = scene.materials[vHit.mat] || {name: '岩土', color: '#999', mechanics: ''};
  $('vc-swatch').style.background = matInfo.color;
  $('vc-name').textContent = matInfo.name;
  const tag = $('vc-tag');
  if (vHit.mat === 11) {
    tag.textContent = '地下暗河水';
    tag.hidden = false;
  } else if (vHit.saturated) {
    tag.textContent = '地下水饱水带';
    tag.hidden = false;
  } else if (vHit.mat === 8) {
    tag.textContent = '富金属矿脉';
    tag.hidden = false;
  } else {
    tag.hidden = true;
  }
  const [wx, wy, wz] = vHit.world;
  $('vc-coords').textContent = `方块 (${fmt(wx, 0)}, ${fmt(wy, 0)}, ${fmt(wz, 0)}) m · 距地表埋深 ${fmt(vHit.burial_m, 1)} m`;
  $('vc-mech').textContent = matInfo.mechanics;
}

function digVoxelAndCollapse(centerCell) {
  if (!voxState.meta || !voxState.rgData) return;
  const m = voxState.meta;
  const {nx, ny, nz} = m;
  const rg = voxState.rgData;
  const idxOf = (x, y, z) => ((z * ny + y) * nx + x) * 2;
  const rad = m.voxel_m <= 2.5 ? 2 : 1;

  let dugNow = 0;
  const [cx, cy, cz] = centerCell;
  for (let dz = -rad; dz <= rad; dz++) {
    for (let dy = -rad; dy <= rad; dy++) {
      for (let dx = -rad; dx <= rad; dx++) {
        if (dx * dx + dy * dy + dz * dz > rad * rad + 1) continue;
        const x = cx + dx, y = cy + dy, z = cz + dz;
        if (x < 0 || x >= nx || y < 1 || y >= ny || z < 0 || z >= nz) continue;
        const p = idxOf(x, y, z);
        if (rg[p] > 0 && rg[p] !== 10) {
          rg[p] = 0;
          rg[p + 1] = 0;
          dugNow++;
        }
      }
    }
  }

  // 松散层（1:冲积砂砾, 2:风化残积松土, 3:崩积碎石）无支护重力下落与超休止角滑塌，硬基岩（4..9）自承悬挑！
  const isLoose = mat => mat === 1 || mat === 2 || mat === 3;
  const isEmpty = mat => mat === 0 || mat === 10;
  let collapsed = 0;
  const xLo = Math.max(1, cx - 10), xHi = Math.min(nx - 2, cx + 10);
  const zLo = Math.max(1, cz - 10), zHi = Math.min(nz - 2, cz + 10);
  const yLo = Math.max(1, cy - 8), yHi = Math.min(ny - 1, cy + 28);

  for (let pass = 0; pass < 16; pass++) {
    let movedAny = false;
    for (let y = yLo; y <= yHi; y++) {
      for (let z = zLo; z <= zHi; z++) {
        for (let x = xLo; x <= xHi; x++) {
          const p = idxOf(x, y, z);
          const mat = rg[p];
          if (!isLoose(mat)) continue;
          const flg = rg[p + 1];
          const pBelow = idxOf(x, y - 1, z);
          if (isEmpty(rg[pBelow])) {
            rg[pBelow] = mat; rg[pBelow + 1] = flg;
            rg[p] = 0; rg[p + 1] = 0;
            collapsed++; movedAny = true;
            continue;
          }
          // 饱水砂砾流沙化（高差 >=1 即侧滑），干松土高差 >=2（超过天然休止角）向邻格低处坍塌
          const dropNeed = (mat === 1 && (flg & 1)) ? 1 : 2;
          if (y - dropNeed < 0) continue;
          const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
          for (const [ddx, ddz] of dirs) {
            const pSide = idxOf(x + ddx, y - 1, z + ddz);
            const pDeep = idxOf(x + ddx, y - dropNeed, z + ddz);
            if (isEmpty(rg[pSide]) && isEmpty(rg[pDeep])) {
              rg[pSide] = mat; rg[pSide + 1] = flg;
              rg[p] = 0; rg[p + 1] = 0;
              collapsed++; movedAny = true;
              break;
            }
          }
        }
      }
    }
    if (!movedAny) break;
  }

  voxState.dugTotal += dugNow;
  voxState.collapsedTotal += collapsed;
  $('voxel-reset-dig').hidden = false;
  gpu?.updateVoxelSubData();
  $('vc-mech').textContent = `累计挖除 ${voxState.dugTotal} 方块 · 触发松散土石休止角坍塌 ${voxState.collapsedTotal} 方块（硬基岩层稳固自承）`;
  redraw();
}

async function loadVoxelQuarryAt(wx, wz, flyCamera = false) {
  if (!scene) return;
  const seq = ++voxState.reqSeq;
  const [spStr, vxStr] = $('voxel-preset').value.split(':');
  voxState.span = Number(spStr);
  voxState.step = Number(vxStr);
  voxState.centerXZ = [wx, wz];
  voxState.active = true;
  $('voxel-panel').hidden = false;
  $('voxel-toggle-text').textContent = '关闭 MC 三维实心方块探区';
  $('vc-name').textContent = `正在从 C++ 连续三维地质场生成实心方块 (${voxState.span}×${voxState.span}m)…`;

  const q = new URLSearchParams({
    view: sceneToken,
    run: query.get('run'),
    node: query.get('node'),
    island: query.get('island'),
    x: wx.toFixed(2),
    z: wz.toFixed(2),
    span: String(voxState.span),
    voxel: String(voxState.step),
    max_ny: '112',
  });

  try {
    const res = await fetch('/api/island/terrain3d/voxels?' + q);
    if (!res.ok || seq !== voxState.reqSeq) return;
    const buf = await res.arrayBuffer();
    if (seq !== voxState.reqSeq) return;
    const dv = new DataView(buf);
    const hlen = dv.getUint32(0, true);
    const headerJson = new TextDecoder('utf-8').decode(new Uint8Array(buf, 4, hlen));
    const meta = JSON.parse(headerJson);
    const rgRaw = new Uint8Array(buf, 4 + hlen);
    if (rgRaw.byteLength !== meta.nx * meta.ny * meta.nz * 2) {
      throw Error('体素数据尺寸不匹配');
    }

    voxState.meta = meta;
    voxState.rgOrig = new Uint8Array(rgRaw);
    voxState.rgData = new Uint8Array(rgRaw);
    voxState.maxSliceY = meta.ny - 1;
    voxState.hoverCell = [-1, -1, -1];
    voxState.dugTotal = 0;
    voxState.collapsedTotal = 0;
    $('voxel-reset-dig').hidden = true;

    const sl = $('voxel-slice');
    sl.max = String(meta.ny);
    sl.value = String(meta.ny);
    updateVoxelSliceLabel();
    buildVoxelMatFilterList();

    gpu?.uploadVoxels(meta, voxState.rgData);
    const totalSolid = meta.mat_counts.slice(1).reduce((a, b) => a + b, 0);
    $('vc-name').textContent = `已生成 ${fmt(totalSolid, 0)} 个实心地质方块（C++ 耗时 ${meta.eval_ms} ms）`;
    $('vc-coords').textContent = `中心 X ${fmt(wx, 0)}，Z ${fmt(wz, 0)} · 高程范围 ${fmt(meta.y0, 0)} ～ ${fmt(meta.surface_max_y, 0)} m`;
    $('vc-mech').textContent = '移动鼠标指方块查地质；拖滑块逐层往下剥开；取消下方岩层勾选可透视矿脉与溶洞。';
    $('vc-tag').hidden = true;

    if (flyCamera) {
      const midY = 0.5 * (meta.surface_min_y + meta.surface_max_y);
      camera.target = [wx, midY, wz];
      camera.distance = Math.max(180, voxState.span * 1.65);
      camera.pitch = Math.min(Math.max(camera.pitch, 0.34), 0.72);
      camera.mode = 'MC探区';
    }
    redraw();
  } catch (err) {
    console.error(err);
    $('vc-name').textContent = '三维方块探区加载失败：' + err.message;
  }
}

function toggleVoxelQuarry() {
  if (!scene) return;
  if (voxState.active) {
    voxState.active = false;
    voxState.hoverCell = [-1, -1, -1];
    $('voxel-panel').hidden = true;
    $('voxel-toggle-text').textContent = '开启 MC 三维实心方块探区';
    redraw();
    return;
  }
  const cx = camera.target[0] + (camera.mode === '全岛' ? scene.origin[0] : 0);
  const cz = camera.target[2] + (camera.mode === '全岛' ? scene.origin[2] : 0);
  // 若在全岛视角，默认落到当前验收站位或第一处带溶洞/河谷的热点中心，开箱即见丰富实心地层！
  let tx = camera.target[0], tz = camera.target[2];
  if (camera.mode === '全岛') {
    const cav = scene.cavities.find(c => c.kind === 0) || scene.cavities[0];
    if (cav) { tx = cav.center[0]; tz = cav.center[2]; }
    else if (scene.review_points?.length) { tx = scene.review_points[0].x; tz = scene.review_points[0].z; }
    else { tx = scene.origin[0]; tz = scene.origin[2]; }
  }
  loadVoxelQuarryAt(tx, tz, true);
}

function buildSidebarLists() {
  // 验收站位
  $('review').hidden = !scene.review_points?.length;
  $('review-stations').replaceChildren(...(scene.review_points || []).map((pt, idx) => {
    const b = document.createElement('button');
    b.textContent = pt.name;
    b.onclick = () => focusStation(idx);
    return b;
  }));

  // 九类成因地貌列表（开关 + 实测面积/占比 + 典型位置一键定位）
  const hasHotspot = new Set(scene.hotspots.map(h => h.landform));
  const lfBox = $('landform-list');
  lfBox.replaceChildren(...scene.landforms.map(lf => {
    const row = document.createElement('div');
    row.className = 'lf-item';
    row.title = lf.desc;
    const lbl = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = true;
    cb.id = 'lf-cb-' + lf.id;
    cb.onchange = updateAllLandformsBtn;
    const sw = document.createElement('i');
    sw.className = 'swatch';
    sw.style.background = lf.color;
    const txt = document.createElement('span');
    txt.textContent = lf.name;
    lbl.append(cb, sw, txt);

    const st = document.createElement('span');
    st.className = 'lf-stats';
    st.textContent = `${areaText(lf.area_m2)} (${lf.ratio_pct.toFixed(1)}%)`;

    const loc = document.createElement('button');
    loc.className = 'mini';
    loc.textContent = '定位';
    loc.disabled = !hasHotspot.has(lf.id);
    loc.onclick = () => focusLandformHotspot(lf.id);

    row.append(lbl, st, loc);
    return row;
  }));

  // 天然地下空间列表
  const c0 = scene.cavities.filter(c => c.kind === 0).length;
  const c1 = scene.cavities.filter(c => c.kind === 1).length;
  const c2 = scene.cavities.filter(c => c.kind === 2).length;
  $('cavity-counts').textContent = `共 ${scene.cavities.length} 处天然三维地下空间：岩溶洞穴/暗河 ${c0} · 断层矿脉 ${c1} · 浮石巨洞 ${c2}`;
  const sel = $('cavity-select');
  sel.replaceChildren(new Option('全岛概览（不锁定单处空腔）', ''));
  for (const cv of scene.cavities) {
    sel.add(new Option(`#${cv.id} ${cv.kind_name} · 长 ${fmt(cv.length_m, 0)}m · 埋深 ${fmt(cv.mean_burial_m, 0)}m`, String(cv.id)));
  }
  sel.disabled = !scene.cavities.length;
  $('find-cavity').disabled = !scene.cavities.length;
  $('find-cavity').onclick = () => {
    if (!scene.cavities.length) return;
    const cv = scene.cavities[cavityCycleIdx % scene.cavities.length];
    cavityCycleIdx = (cavityCycleIdx + 1) % scene.cavities.length;
    selectCavity(cv.id, true);
  };

  // 三维岩土图例
  $('mat-legend').replaceChildren(...scene.materials.filter(m => m.id > 0).map(m => {
    const sp = document.createElement('span');
    sp.title = m.mechanics;
    const sw = document.createElement('i');
    sw.className = 'swatch';
    sw.style.background = m.color;
    sp.append(sw, document.createTextNode(m.name));
    return sp;
  }));

  $('summary-pill').textContent =
      `全岛 ${areaText(scene.total_area_m2)} · 峰高 ${fmt(scene.peak_m, 0)} m · 岸缘 ${fmt(scene.rim_m, 0)} m · 硬棱陡崖 ${areaText(scene.hard_cliff_area_m2)}`;
  $('provenance').textContent =
      `${scene.source} · 地表 ${fmt(scene.triangles, 0)} 三角面 + 空岛底壳 ${fmt(scene.bottom_triangles, 0)} 面 + 地下空间 ${fmt(scene.cavity_triangles, 0)} 面（ZIB1 解码 ${scene.deserialize_ms} ms）`;
}

// 指针与键盘相机交互（与官方 water.js 完全同手感）
const pointers = new Map();
let dragStart = null, moved = false, panDrag = false;
function pan(dx, dy) {
  updateBasis();
  const m = camera.distance / basis.focal;
  camera.target = add(camera.target, add(mul(basis.right, -dx * m), mul(basis.up, dy * m)));
  camera.mode = '自由';
  redraw();
}

canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('pointerdown', e => {
  if (!scene || ![0, 1, 2].includes(e.button) || pointers.size >= 2) return;
  e.preventDefault();
  canvas.focus({preventScroll: true});
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 1) {
    dragStart = [e.clientX, e.clientY];
    panDrag = e.button !== 0 || e.shiftKey;
    moved = false;
  } else {
    moved = true;
  }
});

canvas.addEventListener('pointermove', e => {
  const last = pointers.get(e.pointerId);
  if (!last) {
    // 非拖拽态：若开启了 MC 三维方块探区，实时射线拾取鼠标指向的方块并展示其地质性质！
    if (voxState.active && scene && gpu) {
      const r = canvas.getBoundingClientRect();
      const vHit = gpu.raycastVoxel(e.clientX - r.left, e.clientY - r.top);
      showVoxelHoverInfo(vHit);
    }
    return;
  }
  const p = [e.clientX, e.clientY];
  const prevDist = pointers.size === 2 ? Math.hypot(...sub3From2(...pointers.values())) : 0;
  pointers.set(e.pointerId, p);
  if (pointers.size === 2) {
    const d = Math.hypot(...sub3From2(...pointers.values()));
    pan((p[0] - last[0]) / 2, (p[1] - last[1]) / 2);
    if (d > 0 && prevDist > 0) zoom(prevDist / d);
    return;
  }
  if (Math.hypot(p[0] - dragStart[0], p[1] - dragStart[1]) > 3.5) moved = true;
  if (moved) {
    if (panDrag) {
      pan(p[0] - last[0], p[1] - last[1]);
      return;
    }
    camera.yaw -= (p[0] - last[0]) * 0.007;
    camera.pitch = clamp(camera.pitch + (p[1] - last[1]) * 0.007, -1.55, 1.55);
    camera.mode = '自由';
    redraw();
  }
});

function sub3From2(a, b) { return [a[0] - b[0], a[1] - b[1]]; }

canvas.addEventListener('pointerup', e => {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (!moved && !panDrag && scene && gpu) {
    const r = canvas.getBoundingClientRect();
    const lx = e.clientX - r.left, ly = e.clientY - r.top;
    if (voxState.active) {
      const vHit = gpu.raycastVoxel(lx, ly);
      if (vHit) {
        showVoxelHoverInfo(vHit);
        if (voxState.digMode) {
          digVoxelAndCollapse(vHit.cell);
        } else {
          inspectBorehole({world: vHit.world, landform: 2, hardFace: false, onCutWall: true});
        }
        return;
      }
    }
    const hit = gpu.raycastSurface(lx, ly);
    if (hit) {
      if (cutState.mode === 3 && cutState.pickingAB) {
        if (!cutState.ptA || cutState.ptB) {
          cutState.ptA = [hit.world[0], hit.world[2]];
          cutState.ptB = null;
          $('cut-status').textContent = '已定起点 A，请单击终点 B…';
          redraw();
        } else {
          cutState.ptB = [hit.world[0], hit.world[2]];
          cutState.pickingAB = false;
          updateCutGeometry(true);
        }
        return;
      }
      if (voxState.active && !voxState.isolate) {
        loadVoxelQuarryAt(hit.world[0], hit.world[2], false);
      }
      inspectBorehole(hit);
    }
  }
});
canvas.addEventListener('pointercancel', e => pointers.delete(e.pointerId));
canvas.addEventListener('lostpointercapture', e => pointers.delete(e.pointerId));
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  zoom(Math.exp(clamp(e.deltaY, -250, 250) * 0.0017));
}, {passive: false});

$('fit').onclick = () => { selectedCavity = null; fitWholeIsland(); redraw(); };
$('top').onclick = () => { camera.pitch = Math.PI / 2 - 0.005; camera.mode = '俯视'; redraw(); };
$('side').onclick = () => { camera.pitch = 0.19; camera.mode = '侧视'; redraw(); };
$('under').onclick = () => {
  $('show-bottom').checked = true;
  camera.pitch = -0.52;
  camera.mode = '仰视岛底';
  redraw();
};
$('closer').onclick = () => zoom(0.75);
$('farther').onclick = () => zoom(1.33);

$('theme-mode').onchange = redraw;
$('solid-classes').onchange = redraw;
$('peel-soil').onchange = redraw;
$('show-contours').onchange = redraw;
$('show-breaklines').onchange = redraw;
$('show-channels').onchange = redraw;
$('all-landforms').onclick = () => {
  for (let i = 0; i < 9; i++) { const cb = $('lf-cb-' + i); if (cb) cb.checked = true; }
  updateAllLandformsBtn();
};

$('alpha').oninput = () => {
  $('alpha-value').textContent = $('alpha').value + '%';
  redraw();
};
for (const id of ['show-bottom', 'show-cav-0', 'show-cav-1', 'show-cav-2', 'show-wt']) {
  $(id).onchange = redraw;
}

$('cut-mode').onchange = () => {
  if (Number($('cut-mode').value) === 3) {
    cutState.pickingAB = false;
  }
  updateCutGeometry(true);
};
$('cut-pos').oninput = () => {
  cutState.ratio = Number($('cut-pos').value) / 100;
  $('cut-pos-val').textContent = $('cut-pos').value + '%';
  updateCutGeometry(true);
};
$('cut-flip').onclick = () => {
  cutState.flip *= -1;
  updateCutGeometry(false);
};
$('cut-pick-ab').onclick = () => {
  cutState.pickingAB = true;
  cutState.ptA = null;
  cutState.ptB = null;
  $('cut-status').textContent = '请在三维岛体上依次单击 A、B 两点…';
  redraw();
};
$('cavity-select').onchange = () => selectCavity($('cavity-select').value, true);

$('vox-btn').onclick = toggleVoxelQuarry;
$('voxel-toggle-main').onclick = toggleVoxelQuarry;
$('voxel-preset').onchange = () => {
  if (voxState.active && voxState.centerXZ) {
    loadVoxelQuarryAt(voxState.centerXZ[0], voxState.centerXZ[1], false);
  }
};
$('voxel-isolate').onchange = () => {
  voxState.isolate = $('voxel-isolate').checked;
  redraw();
};
$('voxel-dig-mode').onchange = () => {
  voxState.digMode = $('voxel-dig-mode').checked;
};
$('voxel-slice').oninput = () => {
  voxState.maxSliceY = Math.max(0, Number($('voxel-slice').value) - 1);
  updateVoxelSliceLabel();
  redraw();
};
$('voxel-xray-special').onclick = () => {
  // 隐藏普通大宗基岩围岩（石灰岩4、泥灰岩5、辉长岩6、蛇纹岩7、浮石9），仅保留表层三类松土(1,2,3) + 热液富矿脉(8) + 地下暗河水(11)！
  voxState.matMask = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 8) | (1 << 11);
  buildVoxelMatFilterList();
  redraw();
};
$('voxel-show-all').onclick = () => {
  voxState.matMask = 0x0bfef;
  buildVoxelMatFilterList();
  redraw();
};
$('voxel-reset-dig').onclick = () => {
  if (!voxState.rgOrig || !voxState.rgData) return;
  voxState.rgData.set(voxState.rgOrig);
  voxState.dugTotal = 0;
  voxState.collapsedTotal = 0;
  $('voxel-reset-dig').hidden = true;
  gpu?.updateVoxelSubData();
  $('vc-mech').textContent = '已恢复探区全部原始三维地质方块。';
  redraw();
};

async function request(url) {
  const res = await fetch(url, {signal: AbortSignal.timeout(120000)});
  if (!res.ok) throw Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res;
}

async function start() {
  $('place').textContent = `${query.get('run')}  /  群 ${query.get('node')}  /  岛 ${query.get('island')}`;
  syncCrossLinks();
  gpu = createGPU();

  let res = await request('/api/island/terrain3d?prepare=1&' + query);
  const t0 = performance.now();
  while (res.status === 202) {
    const job = await res.json();
    const sec = Math.floor((performance.now() - t0) / 1000);
    $('load').textContent = `${job.message} · 已用 ${sec} 秒`;
    await new Promise(r => setTimeout(r, 900));
    res = await request('/api/island/terrain3d/status?view=' + encodeURIComponent(job.view));
  }
  sceneToken = res.headers.get('X-Water-View');
  scene = await res.json();
  scene.chunks.forEach(c => {
    c.center = mul(add(c.min, c.max), 0.5);
    c.radius = norm(sub(c.max, c.min)) * 0.5;
  });
  camera.far = Math.max(500, norm(sub(scene.full_bounds[1], scene.full_bounds[0])));
  buildSidebarLists();

  $('load').textContent = '正在上传三维贴线三角网与地下地质实体至 GPU…';
  const [surfBuf, subBuf] = await Promise.all([
    (await request(`/api/island/terrain3d/asset?view=${encodeURIComponent(sceneToken)}&part=surface`)).arrayBuffer(),
    (await request(`/api/island/terrain3d/asset?view=${encodeURIComponent(sceneToken)}&part=subsurface`)).arrayBuffer(),
  ]);
  gpu.loadSurface(surfBuf);
  gpu.loadSubsurface(subBuf);

  $('load').hidden = true;
  resize();
  fitWholeIsland();
  if (params.has('station')) {
    focusStation(Number(params.get('station')) - 1);
  }
  if (params.get('mc') === '1') {
    toggleVoxelQuarry();
  }
  redraw();
}

start().catch(e => {
  console.error(e);
  $('load').hidden = false;
  $('load').classList.add('error');
  $('load').textContent = '无法打开岛屿地形与地下 3D 透视 · ' + e.message;
});
