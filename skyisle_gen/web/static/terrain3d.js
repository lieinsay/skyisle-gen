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
    nx: '380', ny: '200',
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

  uniform vec3 uEye, uRight, uUp, uBack;
  uniform vec2 uLens, uClip;
  uniform float uSoilPeel;
  uniform int uPass;

  out vec3 vPos;
  out vec3 vNorm;
  out float vSoil;
  out float vHardHint;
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
  flat in uint vMeta;
  out vec4 fragColor;

  uniform int uPass, uTheme, uClassMask, uCavMask, uSolidClasses, uShowContours, uCutActive, uSelectedCav;
  uniform float uOpacity, uSoilPeel, uOriginY, uContourStep;
  uniform vec2 uElevRange, uCutOrigin, uCutNormal;
  uniform vec3 uLandformColors[9];
  uniform vec3 uMatColors[12];
  uniform vec3 uEye;

  void main() {
    if (uCutActive == 1 && uPass != 2) {
      if (dot(vPos.xz - uCutOrigin, uCutNormal) > 0.0) discard;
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

    // 主地表三角网：平滑覆土曲面使用 C2 解析法线，>=26.5° 裸露硬岩陡崖使用几何面法线立住真岩石棱角！
    vec3 geomN = normalize(cross(dFdx(vPos), dFdy(vPos)));
    if (geomN.y < 0.0) geomN = -geomN;
    uint lf = vMeta & 15u;
    uint surfMat = (vMeta >> 4u) & 15u;
    uint rockMat = (vMeta >> 8u) & 15u;

    if (uTheme == 0 && (uint(uClassMask) & (1u << lf)) == 0u) discard;

    bool isHardCliffFace = (geomN.y <= 0.8949 && vSoil < 0.17) || (vHardHint > 0.5 && geomN.y <= 0.912 && vSoil < 0.22);
    vec3 N = isHardCliffFace ? geomN : normalize(mix(normalize(vNorm), geomN, clamp((0.20 - vSoil) * 3.5, 0.0, 0.55)));
    if (N.y < 0.0) N = -N;

    vec3 albedo;
    if (uTheme == 0) {
      int idx = int(min(lf, 8u));
      if (isHardCliffFace) idx = 1;
      albedo = uLandformColors[idx];
    } else if (uTheme == 1) {
      uint m = (uSoilPeel > 0.5 || vSoil < 0.06) ? rockMat : surfMat;
      albedo = uMatColors[int(min(m, 11u))];
    } else if (uTheme == 2) {
      // 松散覆土厚度连续色标：0m 裸露紫灰基岩 → 0.5m 浅黄绿 → 2m 赭黄 → 4.5m+ 深厚冲积褐金
      float s = clamp(vSoil / 4.2, 0.0, 1.0);
      albedo = vSoil < 0.06 ? vec3(0.52, 0.55, 0.62) :
               (s < 0.35 ? mix(vec3(0.55, 0.74, 0.56), vec3(0.86, 0.78, 0.44), s / 0.35) :
                           mix(vec3(0.86, 0.78, 0.44), vec3(0.72, 0.42, 0.20), (s - 0.35) / 0.65));
    } else if (uTheme == 3) {
      // 坡度分级 + 硬棱山崖高亮检查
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

  const progSolid = link(vsSolid, fsSolid);
  const progWall = link(vsWall, fsWall);

  const uSolid = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uSoilPeel', 'uPass', 'uTheme',
    'uClassMask', 'uCavMask', 'uSolidClasses', 'uShowContours', 'uCutActive', 'uSelectedCav',
    'uOpacity', 'uOriginY', 'uContourStep', 'uElevRange', 'uCutOrigin', 'uCutNormal',
    'uLandformColors', 'uMatColors',
  ].map(k => [k, gl.getUniformLocation(progSolid, k)]));

  const uWall = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uWallTex',
  ].map(k => [k, gl.getUniformLocation(progWall, k)]));

  const surfaceVA = gl.createVertexArray();
  const channelVA = gl.createVertexArray();
  const bottomVA = gl.createVertexArray();
  const cavityVA = gl.createVertexArray();
  const wtVA = gl.createVertexArray();
  const breaklineVA = gl.createVertexArray();
  const wallVA = gl.createVertexArray();
  const wallVB = gl.createBuffer();
  const wallTex = gl.createTexture();

  let surfaceReady = false, subReady = false, wallReady = false;
  let positions = null, soilWt = null, vertexMeta = null, triangles = null;

  function uploadPalettes() {
    gl.useProgram(progSolid);
    const lfFlat = new Float32Array(27);
    scene.landforms.forEach((lf, i) => lfFlat.set(hexToRgb01(lf.color), i * 3));
    gl.uniform3fv(uSolid.uLandformColors, lfFlat);

    const matFlat = new Float32Array(36);
    scene.materials.forEach((m, i) => matFlat.set(hexToRgb01(m.color), i * 3));
    gl.uniform3fv(uSolid.uMatColors, matFlat);
  }

  function loadSurface(buffer) {
    const n = scene.points, t = scene.triangles, ec = scene.coast_edges, eh = scene.channel_edges;
    const expected = (12 + 8 + 12 + 4) * n + 12 * t + 8 * (ec + eh);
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
    const chanEdges = new Uint32Array(buffer, off, 2 * eh);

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
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const idx = j * nx + i;
        const m = mats[idx];
        if (m === 0) continue;
        const rgb = pal[m] || [160, 160, 160];
        let r = rgb[0], g = rgb[1], b = rgb[2];
        // 层界描线增强可读性
        if (j > 0 && mats[idx - nx] !== 0 && mats[idx - nx] !== m) {
          r = Math.round(r * 0.62); g = Math.round(g * 0.62); b = Math.round(b * 0.62);
        } else if (sats[idx] && m !== 10 && m !== 11) {
          r = Math.round(r * 0.80 + 16);
          g = Math.round(g * 0.88 + 28);
          b = Math.min(255, Math.round(b * 0.94 + 42));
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

    // 1. 空岛临空断崖与倒锥浮石底壳（实心写入深度）
    if (subReady && $('show-bottom').checked && scene.bottom_triangles > 0) {
      gl.uniform1i(uSolid.uPass, 1);
      gl.bindVertexArray(bottomVA);
      gl.drawElements(gl.TRIANGLES, scene.bottom_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    // 2. 天然三维地下空间（溶洞廊道 / 暗河 / 倾斜断层矿脉 / 浮石巨洞）
    if (subReady && cavityMask() !== 0 && scene.cavity_triangles > 0) {
      gl.uniform1i(uSolid.uPass, 2);
      gl.bindVertexArray(cavityVA);
      gl.drawElements(gl.TRIANGLES, scene.cavity_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    // 3. 三维地质剖切竖直墙面（在切口平面上直接渲染真实三维褶皱岩层与溶洞剖面）
    if (cutState.mode !== 0 && wallReady) {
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

    // 4. 地下连续潜水面（半透明混合）
    if (subReady && $('show-wt').checked && scene.wt_triangles > 0) {
      gl.depthMask(false);
      gl.uniform1i(uSolid.uPass, 3);
      gl.bindVertexArray(wtVA);
      gl.drawElements(gl.TRIANGLES, scene.wt_triangles * 3, gl.UNSIGNED_INT, 0);
      gl.depthMask(true);
    }

    // 5. 地表无缝贴线三角网（不透明时单遍写深度；半透明透视地下时采用双遍深度预写消除自遮挡重影！）
    const visChunks = scene.chunks.filter(visible);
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
    if ($('show-channels').checked && scene.channel_edges > 0) {
      gl.uniform1i(uSolid.uPass, 4);
      gl.bindVertexArray(channelVA);
      gl.drawElements(gl.LINES, scene.channel_edges * 2, gl.UNSIGNED_INT, 0);
    }
    if (subReady && $('show-breaklines').checked && scene.breakline_segments > 0) {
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

  return {loadSurface, loadSubsurface, uploadCutWall, clearCutWall, render, raycastSurface};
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
  if (!last) return;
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
    const hit = gpu.raycastSurface(e.clientX - r.left, e.clientY - r.top);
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
  redraw();
}

start().catch(e => {
  console.error(e);
  $('load').hidden = false;
  $('load').classList.add('error');
  $('load').textContent = '无法打开岛屿地形与地下 3D 透视 · ' + e.message;
});
