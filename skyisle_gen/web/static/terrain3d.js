'use strict';
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const query = new URLSearchParams();
for (const [k, def] of Object.entries({run: 'seed42-body3d', node: '6068', island: '1', year: '0', day: '85', seconds: '27000'})) {
  query.set(k, params.get(k) ?? def);
}

function syncCrossLinks() {
  const waterPort = location.port === '8668' ? '8667' : location.port;
  const hostBase = ['127.0.0.1', 'localhost'].includes(location.hostname);
  const wPrefix = (hostBase && waterPort) ? `${location.protocol}//${location.hostname}:${waterPort}` : '';
  const wParams = new URLSearchParams(query);
  if (activeStation >= 0) wParams.set('station', String(activeStation + 1));
  $('water-review').href = `${wPrefix}/water.html?${wParams}`;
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
let portalView=null;
let hotspotCursor = new Array(9).fill(0);
let cavityCycleIdx = 0;

// 整岛五层实心地层剥离与垂直爆炸状态：mode 2=实心, 1=半透玻璃(看层内暗河矿脉), 0=整层剥离
const strataState = {
  explodeGap: 0,
  modes: [2, 2, 2, 2, 2],
  preset: 'intact',
  magnify: false,
  anchors: Array.from({length: 5}, () => []),
  peaks: Array(5).fill(null),
};

function meanThickness(st) {
  return st.mean_thick_m < .1 ? fmt(st.mean_thick_m*1000, 2) + ' mm' : fmt(st.mean_thick_m, 2) + ' m';
}

function layerIsPresent(L) {
  const st = scene?.strata_layers?.[L];
  if (!st) return true;
  return st.max_thick_m > 0 || st.mean_thick_m > 0;
}

function layerShiftMultipliers() {
  const active = [0, 1, 2, 3, 4].filter(layerIsPresent);
  const half = (active.length - 1) * 0.5;
  const mults = [0, 0, 0, 0, 0];
  let rank = 0;
  for (let L = 0; L < 5; L++) {
    if (layerIsPresent(L)) {
      mults[L] = half - rank;
      rank++;
    } else {
      mults[L] = L > 0 ? mults[L - 1] : half;
    }
  }
  return mults;
}

function currentLayerShifts() {
  const g = strataState.explodeGap;
  return layerShiftMultipliers().map(m => m * g);
}

function isStrataModeActive() {
  return strataState.explodeGap > 0.5 || strataState.modes.some(m => m !== 2);
}

// 三维剖切状态：0 不剖切, 1 南北推拉(切 Z), 2 东西推拉(切 X), 3 两点自选 A-B
const cutState = {
  mode: 0,
  ratio: 0.50,
  flip: 1,
  pickingAB: false,
  ptA: null,
  ptB: null,
  originXZ: [0, 0],
  normalXZ: [0, 1],
  lineWorld: null,
  timer: 0,
  reqSeq: 0,
  section: null,
  frameNext: false,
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
  // 以包围盒外的观察点配合变焦，避免从实心围岩内部看底壳背面。
  let range = camera.distance;
  if (selectedCavity && !cutState.mode && scene) {
    const [lo,hi]=scene.full_bounds;
    const toOutside = back.map((v,k) => Math.abs(v)<1e-6 ? Infinity :
      ((v>0 ? hi[k] : lo[k])-camera.target[k])/v);
    range = Math.max(range, Math.min(...toOutside)+80);
  }
  const lens = range / camera.distance;
  // 在相机目标高程附近沿世界 Y 轴作一次缩放。投影、封口、地表、洞体与拾取共享逆变换。
  const factor = cutState.mode && !cutState.pickingAB ? Number($('vertical').value) : 1;
  const scaleY=(v,k)=>[v[0],v[1]*k,v[2]];
  const rayBack=scaleY(back,1/factor), rayUp=scaleY(up,1/factor);
  basis = {right, up:scaleY(up,factor), back:scaleY(back,factor), rayBack, rayUp,
           range, lens, eye:add(camera.target,mul(rayBack,range)), focal:height*lens/(2*tangent)};
}

function project(p) {
  const d = sub(p, basis.eye), z = -dot(basis.back, d);
  return [width / 2 + dot(basis.right, d) * basis.focal / z, height / 2 - dot(basis.up, d) * basis.focal / z, z];
}

function visible(chunk) {
  if (cutState.mode) return true;
  const d = sub(chunk.center, basis.eye), z = -dot(d, basis.back), r = chunk.radius + strataState.explodeGap * 2.2;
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
        dist = Math.max(dist, dot(d, basis.back) + 1.12 * margin / tangent);
      }
  camera.distance = dist;
}

function fitWholeIsland() {
  if (!scene) return;
  camera.mode = '全岛';
  const baseB = ($('show-bottom').checked || isStrataModeActive()) ? scene.full_bounds : scene.surface_bounds;
  const shifts = isStrataModeActive() ? currentLayerShifts() : [0, 0, 0, 0, 0];
  const maxUp = Math.max(0, ...shifts);
  const maxDn = Math.min(0, ...shifts);
  const b = [
    [baseB[0][0], baseB[0][1] + maxDn, baseB[0][2]],
    [baseB[1][0], baseB[1][1] + maxUp, baseB[1][2]],
  ];
  fitBounds(b, strataState.explodeGap > 150 ? .085 : .56, .50);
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
  if (strataState.preset.startsWith('solo-')) return 0;
  let m = 0;
  for (let k=0; k<3; k++) {
    const host = strataState.modes[[1,2,4][k]];
    if ($('show-cav-'+k).checked && (!isStrataModeActive() || host===1)) m |= 1<<k;
  }
  return m;
}

function faceWall() {
  if (!cutState.mode || !cutState.lineWorld || cutState.pickingAB) return;
  const [x,z,u,v]=cutState.lineWorld;
  const [nx,nz]=cutState.normalXZ;
  const section=cutState.section;
  const lo=section?.y_min ?? scene.full_bounds[0][1];
  const hi=section?.y_max ?? scene.full_bounds[1][1];
  const factor=Number($('vertical').value);
  camera.pitch=0;
  camera.yaw=Math.atan2(nx,nz);
  camera.mode='正对剖面';
  if (selectedCavity) {
    camera.target=[...selectedCavity.center];
    const span=Math.max(selectedCavity.max_span_m,selectedCavity.vertical_extent_m||0);
    camera.distance=Math.max(95,3.2*span*factor);
  } else {
    camera.target=[(x+u)*.5,(lo+hi)*.5,(z+v)*.5];
    camera.distance=.565*Math.max(Math.hypot(u-x,v-z)*height/width,(hi-lo)*factor)/tangent;
  }
  redraw();
}

function updateCutGeometry(fetchWall = true) {
  if (!scene) return;
  const mode = Number($('cut-mode').value);
  if (mode!==cutState.mode) cutState.frameNext=!!mode;
  cutState.mode = mode;
  if (fetchWall) {
    clearTimeout(cutState.timer);
    ++cutState.reqSeq;
    cutState.section=null;
    gpu?.clearCutWall();
  }
  if (!mode) {
    $('vertical').value='1';
    cutState.pickingAB=false;
    cutState.lineWorld=null;
  }
  $('scale-mode').textContent = mode ? '剖面 · 垂向 '+$('vertical').value+'×' : '真实厚度 1∶1';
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
    const wz = lo[2] + cutState.ratio * (hi[2] - lo[2]);
    cutState.originXZ = [0, wz - scene.origin[2]];
    cutState.normalXZ = [0, 1 * cutState.flip];
    cutState.lineWorld = [lo[0] - pad, wz, hi[0] + pad, wz];
    $('cut-status').textContent = `Z = ${fmt(wz, 0)} m 东西剖面`;
  } else if (mode === 2) {
    const wx = lo[0] + cutState.ratio * (hi[0] - lo[0]);
    cutState.originXZ = [wx - scene.origin[0], 0];
    cutState.normalXZ = [1 * cutState.flip, 0];
    cutState.lineWorld = [wx, lo[2] - pad, wx, hi[2] + pad];
    $('cut-status').textContent = `X = ${fmt(wx, 0)} m 南北剖面`;
  } else if (mode === 3) {
    if (!cutState.ptA || !cutState.ptB) {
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
    $('cut-status').textContent = (selectedCavity ? '局部高程窗口 · ' : '') + `A–B 剖面长 ${fmt(len, 0)} m`;
  }

  redraw();
  if (fetchWall && cutState.lineWorld) {
    if (cutState.frameNext) faceWall();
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
    year: query.get('year'), day: query.get('day'), seconds: query.get('seconds'),
    x0: x0.toFixed(2), z0: z0.toFixed(2),
    x1: x1.toFixed(2), z1: z1.toFixed(2),
    nx: '1200', ny: '600',
  });
  // 聚焦洞厅时用同样数量的岩柱与采样点解析近景，避免把数千米岩柱的像素直接放大。
  if (selectedCavity) {
    const half=Math.max(60,2*selectedCavity.max_span_m,2*(selectedCavity.vertical_extent_m||0));
    q.set('y_min',selectedCavity.center[1]-half);
    q.set('y_max',selectedCavity.center[1]+half);
  }
  try {
    const res = await fetch('/api/island/terrain3d/section?' + q);
    if (seq!==cutState.reqSeq || !cutState.mode) return;
    if (!res.ok) throw Error(res.statusText);
    const sec = await res.json();
    if (seq !== cutState.reqSeq || cutState.mode === 0) return;
    gpu?.uploadCutWall(sec);
    cutState.section=sec;
    if (cutState.frameNext) faceWall();
    cutState.frameNext=false;
    redraw();
  } catch (e) {
    if (seq===cutState.reqSeq) $('cut-status').textContent='剖面采样失败 · '+e.message;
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

// 同一张按实测材质栅格和地下实体交线绘制的剖面供 3D 封口和预览共用。
function sectionSheet(sec, mesh) {
  const {nx,ny}=sec;
  const mats=decodeRLE(sec.mat_rle,nx*ny);
  const sats=decodeRLE(sec.sat_rle,nx*ny);
  const palette=scene.materials.map(m=>hexToRgb01(m.color).map(v=>Math.round(255*v)));
  palette[4]=[212,211,176];
  palette[5]=[104,135,153];
  palette[6]=[78,97,115];
  palette[7]=[72,138,108];
  palette[8]=[245,137,55];
  palette[9]=[155,137,121];
  palette[10]=[27,32,48];
  palette[11]=[40,163,221];
  const cells=document.createElement('canvas');
  cells.width=nx; cells.height=ny;
  const raster=cells.getContext('2d');
  const img=raster.createImageData(nx,ny);
  for(let i=0;i<mats.length;i++) {
    const m=mats[i];
    if(!m) continue;
    const color=palette[m];
    const edge=i>=nx && mats[i-nx] && mats[i-nx]!==m;
    const lit=edge && m!==8 && m<10 ? .69 : 1.;
    for(let k=0;k<3;k++) img.data[4*i+k]=lit*color[k]+(sats[i] && m<8 ? [-8,1,9][k] : 0);
    img.data[4*i+3]=255;
  }
  raster.putImageData(img,0,0);
  const sheet=document.createElement('canvas');
  const w=sheet.width=2*nx,h=sheet.height=3*ny;
  const ctx=sheet.getContext('2d');
  ctx.drawImage(cells,0,0,w,h);
  const yAt=y=>h*(sec.y_max-y)/(sec.y_max-sec.y_min);
  function profile(values,color,stroke,dash=[]) {
    ctx.strokeStyle=color;
    ctx.lineWidth=stroke;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let active=false;
    for(let i=0;i<nx;i++) {
      if (sec.bottom_y[i]>=sec.ground_y[i] || values[i]===null) { active=false; continue; }
      const x=w*i/(nx-1), y=yAt(values[i]);
      if(active) ctx.lineTo(x,y); else ctx.moveTo(x,y);
      active=true;
    }
    ctx.stroke();
  }
  profile(sec.rock_y,'#f7e2a0',2);
  profile(sec.sed_base_y,'#2b3940',2.5);
  profile(sec.gabbro_base_y,'#202e36',2);
  profile(sec.skel_top_y,'#353336',2.5);
  profile(sec.surface_water_y,'#72caff',4);
  profile(sec.water_table_y,'#153852',6,[15,9]);
  profile(sec.water_table_y,'#55fff5',3.5,[15,9]);
  ctx.setLineDash([]);
  // 局部封口直接描地质点查的空腔边界，支洞交汇处只画并集外沿。
  // 全岛薄脉与洞道可能小于一个采样格，另以三维网格和平面的交线补记。
  const local=!!selectedCavity;
  if(local) {
    const wall=new Path2D(), vein=new Path2D(), pool=new Path2D();
    const mark=(a,b,x,y,u,v)=>{
      if (a===b || !(a===8 || b===8 || a>=10 || b>=10)) return;
      const line=a>=10 && b>=10 ? pool : a>=10 || b>=10 ? wall : vein;
      line.moveTo(x,y); line.lineTo(u,v);
    };
    for(let i=0;i<mats.length;i++) {
      const x=i%nx,y=Math.floor(i/nx);
      if(x && mats[i]!==mats[i-1]) mark(mats[i],mats[i-1],2*x,3*y,2*x,3*(y+1));
      if(y && mats[i]!==mats[i-nx]) mark(mats[i],mats[i-nx],2*x,3*y,2*(x+1),3*y);
    }
    ctx.lineCap='round';
    ctx.lineWidth=2;
    for(const [line,color] of [[wall,'#ffdf86'],[vein,'#ffbd74'],[pool,'#56d4fd']]) {
      ctx.strokeStyle=color; ctx.stroke(line);
    }
  }
  // 记录截面内的网格交线数量，便于核对全岛视图上的细小目标。
  if(mesh) {
    const {p,t,m}=mesh;
    const [x0,z0,x1,z1]=sec.line;
    const dx=(x1-x0)/sec.length_m,dz=(z1-z0)/sec.length_m;
    const distance=new Float64Array(m.length), axis=new Float64Array(m.length);
    for(let i=0;i<m.length;i++) {
      const x=p[i*3]+scene.origin[0]-x0, z=p[i*3+2]+scene.origin[2]-z0;
      distance[i]=dx*z-dz*x;
      axis[i]=(dx*x+dz*z)*w/sec.length_m;
    }
    const lines=[new Path2D(),new Path2D(),new Path2D(),new Path2D()];
    const count=[0,0,0,0];
    for(let i=0;i<t.length;i+=3) {
      const group=(m[t[i]]>>20)&1 ? 3 : (m[t[i]]>>16)&15;
      const line=lines[group];
      let moved=false;
      for(let j=0;j<3;j++) {
        const a=t[i+j],b=t[i+(j+1)%3];
        const da=distance[a],db=distance[b];
        if((da<0)===(db<0)) continue;
        const f=da/(da-db);
        const x=axis[a]+f*(axis[b]-axis[a]),y=yAt(scene.origin[1]+p[3*a+1]*(1-f)+p[3*b+1]*f);
        if(moved) { line.lineTo(x,y); if(x>=0 && x<=w && y>=0 && y<=h) count[group]++; }
        else line.moveTo(x,y);
        moved=true;
      }
    }
    ctx.lineJoin='round';
    ctx.lineCap='round';
    if (!local) for(let i=0;i<lines.length;i++) {
      ctx.strokeStyle=['#ffdf86','#ff933b','#f8d997','#3bbff6'][i];
      ctx.lineWidth=i===3 ? 3.5 : 2.6;
      ctx.stroke(lines[i]);
    }
    sec.intersections=count;
  }
  return sheet;
}

function draw2DSectionPreview(sec, sheet) {
  const cv=$('section-preview'), ctx=cv.getContext('2d');
  const w=cv.width,h=cv.height;
  ctx.fillStyle='#0d181b';
  ctx.fillRect(0,0,w,h);
  ctx.drawImage(sheet,72,18,w-90,h-66);
  ctx.fillStyle='#cfe0de';
  ctx.font='19px "Microsoft YaHei",sans-serif';
  ctx.fillText(Math.round(sec.y_max)+' m',3,30);
  ctx.fillText(Math.round(sec.y_min)+' m',3,h-46);
  ctx.fillText('水平长 '+fmt(sec.length_m/1000,2)+' km　·　原高程　·　'+fmt(sec.eval_ms,0)+' ms',72,h-12);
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
  layout(location=5) in vec4 aBank;
  out vec4 vBank;
  out vec3 vTangent;

  uniform vec3 uEye, uRight, uUp, uBack;
  uniform vec2 uLens, uClip;
  uniform float uSoilPeel;
  uniform float uLayerShiftY[5];
  uniform int uPass;

  out vec3 vPos;
  out float vOrigY;
  out vec3 vNorm;
  out float vSoil;
  out float vHardHint;
  uniform vec3 uMatColors[12];
  out vec4 vWallRock;
  out vec4 vBlend;
  flat out uint vMeta;

  void main() {
    vec3 p = aPos;
    float origY = aPos.y;
    if (uPass == 0) {
      origY -= uSoilPeel * aSoilWt.x;
      p.y = origY + uLayerShiftY[0];
    } else if (uPass == 2) {
      uint cavKind = (aMeta >> 16u) & 15u;
      float sY = cavKind == 0u ? uLayerShiftY[1] : (cavKind == 1u ? uLayerShiftY[2] : uLayerShiftY[4]);
      p.y += sY;
    } else if (uPass == 3) {
      p.y += uLayerShiftY[1];
    } else if (uPass == 4 || uPass == 5) {
      p.y += uLayerShiftY[0];
    }
    vPos = p;
    vOrigY = origY;
    vNorm = aNorm;
    vSoil = aSoilWt.x * (1.0 - uSoilPeel);
    vHardHint = float((aMeta >> 12u) & 1u);
    // 侧壁三个高度环共享顶点，不能用三角形最后一个顶点的岩性覆盖整张面。
    uint lith = uPass == 1 ? aMeta : (aMeta >> 8u) & 15u;
    vWallRock = vec4(uMatColors[int(min(lith,11u))],float(lith==9u));
    vBlend = aBlend;
    vBank = aBank;
    vec2 slope = -aNorm.xz / max(0.35, aNorm.y);
    vTangent = vec3(slope, dot(slope, aPos.xz));
    vMeta = aMeta;
    vec3 d = p - uEye;
    float z = -dot(uBack, d);
    gl_Position = vec4(dot(uRight, d) * uLens.x, dot(uUp, d) * uLens.y, uClip.x * z + uClip.y, z);
  }`;

  const pumice = `
  float pore(vec3 p) {
    // 岩肋方向上的错动和不等径气孔，远景按像素足迹滤去亚像素孔隙。
    p += .24*sin(p.yzx*1.37+p.zxy*.7);
    vec3 h=fract(floor(p)*vec3(.1031,.11369,.13787));
    h+=dot(h,h.yzx+19.19);
    vec3 seed=fract((h.xxy+h.yzz)*h.zyx);
    vec3 q=fract(p)-.5+.54*(seed-.5);
    float r=.07+.14*fract(dot(seed,vec3(11.,7.,3.)));
    float aa=max(.025,.42*length(fwidth(p)));
    return (1.-smoothstep(r*.58,r+aa,length(q)))*(1.-smoothstep(.06,.33,aa));
  }
  float pumiceLight(vec3 p) {
    float fold=p.y+24.*sin(.009*p.x+.004*p.z)+9.*cos(.019*p.z);
    float ribs=sin(.037*fold)*(1.-smoothstep(.7,3.,fwidth(.037*fold)));
    vec3 q=vec3(.8*p.x-.6*p.z,fold,.6*p.x+.8*p.z);
    return 1.+.08*ribs-.18*pore(q/38.)-.20*pore(q/5.5)-.12*pore(q/.95);
  }`;

  const fsSolid = `#version 300 es
  precision highp float;
  precision highp int;

  in vec3 vPos;
  in float vOrigY;
  in vec3 vNorm;
  in float vSoil;
  in float vHardHint;
  in vec4 vWallRock;
  in vec4 vBlend;
  in vec4 vBank;
  in vec3 vTangent;
  flat in uint vMeta;
  out vec4 fragColor;

  uniform int uPass, uTheme, uClassMask, uCavMask, uSolidClasses, uShowContours, uCutActive, uSelectedCav, uExplodedTop;
  uniform float uOpacity, uSoilPeel, uOriginY, uContourStep, uDistance;
  uniform vec2 uElevRange, uCutOrigin, uCutNormal;
  uniform vec3 uLandformColors[9];
  uniform vec2 uWindow;
  uniform vec3 uMouth;
  ${pumice}
  uniform vec3 uMatColors[12];
  uniform vec3 uEye;

  void main() {
    if (uCutActive == 1) {
      if (dot(vPos.xz - uCutOrigin, uCutNormal) > 0.0) discard;
    }

    float windowAlpha = 1.;
    if (uWindow.x>0.) {
      vec2 r=(gl_FragCoord.xy-.5*uWindow)/uWindow;
      windowAlpha=uMouth.z>0. ? mix(.05,1.,smoothstep(.78,1.02,length(vPos.xz-uMouth.xy)/uMouth.z))
                              : mix(.12,1.,smoothstep(.32,.52,length(r)));
    }
    if (uPass==6) {
      float coverage=1.-smoothstep(24.,31.5,length(vPos.xz-uMouth.xy));
      vec3 water=mix(vec3(.32,.83,.83),vec3(.02,.29,.53),1.-exp(-.56*vSoil));
      float edge=smoothstep(.005,.08+fwidth(vSoil),vSoil);
      if (edge<=0.) discard;
      fragColor=vec4(water,edge*coverage*(.36+.46*(1.-exp(-vSoil))));
      return;
    }
    if (uPass == 4) {
      fragColor = vec4(0.32, 0.86, 0.90, 0.78);
      return;
    }
    if (uPass == 5) {
      fragColor = vec4(1.0, 0.56, 0.32, 0.92);
      return;
    }

    if (uPass == 3) {
      vec3 N = normalize(vNorm);
      float fres = 0.32 + 0.55 * pow(1.0 - clamp(abs(dot(normalize(uEye - vPos), N)), 0.0, 1.0), 3.0);
      float cv = (vOrigY + uOriginY) / 25.0;
      float cw = fwidth(cv);
      float iso = 1.0 - smoothstep(0.0, max(cw * 1.2, 0.01), abs(fract(cv + 0.5) - 0.5));
      vec3 col = mix(vec3(0.18, 0.78, 0.82), vec3(0.65, 0.98, 0.96), iso * 0.45);
      fragColor = vec4(col, clamp(fres, 0.28, 0.68));
      return;
    }

    if (uPass == 2) {
      uint cavId = vMeta & 65535u;
      uint cavKind = (vMeta >> 16u) & 15u;
      uint isWater = (vMeta >> 20u) & 1u;
      if ((uint(uCavMask) & (1u << cavKind)) == 0u) discard;
      if (uWindow.x>0. && int(cavId)!=uSelectedCav) discard;

      vec3 N = normalize(vNorm);
      vec3 V = normalize(uEye - vPos);
      // 只在聚焦透视时揭开朝向视点的洞顶，保留背壁、河床和当日水带。
      if (uWindow.x>0. && cavKind==0u && isWater==0u && dot(N,V)>.24) discard;
      float rim = pow(1.0 - clamp(abs(dot(V, N)), 0.0, 1.0), 2.2);
      float lit = 0.45 + 0.55 * abs(dot(N, normalize(vec3(-0.42, 0.80, -0.42))));
      vec3 baseCol = isWater == 1u ? vec3(0.18, 0.76, 0.96) :
                     (cavKind == 0u ? vec3(0.61, 0.72, 0.62) :
                      cavKind == 1u ? vec3(0.94, 0.56, 0.16) : vec3(0.68, 0.56, 0.88));
      if (cavKind==2u) baseCol *= pumiceLight(vPos);
      vec3 col = baseCol * lit + baseCol * rim * 0.36;
      if (isWater==1u) col=vec3(.08,.68,.98);
      if (int(cavId) == uSelectedCav) {
        col += vec3(.08,.065,.04) * rim;
      }
      // 观察窗只让围岩半透，实体背面不能通过前面的矿脉与洞壁叠印出分段条带。
      fragColor = vec4(col, uWindow.x>0. ? 1. : (isWater == 1u ? .94 : .90));
      return;
    }

    if (uPass == 1) {
      vec3 N = normalize(vNorm);

      float sun = max(0.0, dot(N, normalize(vec3(-0.48, 0.75, -0.44))));
      float bounce = max(0.0, dot(N, normalize(vec3(0.35, -0.85, 0.38))));
      vec3 albedo = vWallRock.rgb;
      float shade = 0.40 + 0.52 * sun + 0.28 * bounce;
      albedo *= mix(1.,pumiceLight(vPos),vWallRock.a);
      fragColor = vec4(albedo * shade, windowAlpha);
      return;
    }

    // 爆炸视图下第 ① 层（表土与冲积松散层）在无土裸岩陡崖/山脊处自然尖灭镂空，露出下伏基岩天窗！
    if (uExplodedTop == 1 && vSoil <= 0.0) discard;

    uint rockMat = (vMeta >> 8u) & 15u;

    float macroSlope = vBlend.x;
    float coastRimW = max(0.0, vBlend.y);
    float ridgePromW = max(0.0, -vBlend.y);
    float chanW = vBlend.z;
    float lakeW = max(0.0, vBlend.w);
    float talusW = max(0.0, -vBlend.w);

    vec3 N = normalize(vNorm);
    float slopeDeg = degrees(acos(clamp(N.y, 0.0, 1.0)));
    float exposed = 1.0 - smoothstep(0.055, 0.19, vSoil);
    float cliff = smoothstep(23.0, 36.0, slopeDeg + 2.0 * vHardHint) * exposed;

    int domLf = macroSlope >= 7.5 ? 4 : 5;
    if (vSoil < 0.095 && ridgePromW >= 0.45) domLf = 2;
    if (talusW >= 0.50) domLf = 3;
    if (chanW >= 0.34) domLf = 6;
    if (coastRimW >= 0.46) domLf = 0;
    if (cliff >= 0.5) domLf = 1;
    if (chanW >= 1.0) domLf = 7;
    if (lakeW >= 1.0) domLf = 8;

    bool muted = (uint(uClassMask) & (1u << uint(domLf))) == 0u;

    // 纯色、遮罩与钻孔保留原值；仅连续着色使用一环支撑的岸带权重。
    if (uSolidClasses == 0) {
      chanW = vBank.x;
      lakeW = vBank.y;
    }
    vec3 albedo;
    if (uTheme == 0) {
      if (uSolidClasses == 1) {
        albedo = mix(uLandformColors[domLf == 1 ? 2 : domLf], uLandformColors[1], domLf == 2 || domLf == 1 ? cliff : 0.0);
      } else {
        vec3 c = mix(uLandformColors[5], uLandformColors[4], smoothstep(6.2, 8.8, macroSlope));
        c = mix(c, uLandformColors[2], (1.0 - smoothstep(0.055, 0.135, vSoil)) * ridgePromW);
        c = mix(c, uLandformColors[3], smoothstep(0.32, 0.68, talusW));
        c = mix(c, uLandformColors[6], smoothstep(0.10, 0.64, chanW));
        c = mix(c, uLandformColors[0], coastRimW);
        c = mix(c, uLandformColors[1], cliff);
        c = mix(c, uLandformColors[7], smoothstep(0.65, 1.35, chanW));
        c = mix(c, uLandformColors[8], smoothstep(0.65, 1.35, lakeW));
        albedo = c;
      }
    } else if (uTheme == 1) {
      // 只有显式选择纯色分类时才使用离散岩性，其余视图插值岩性颜色。
      vec3 rockCol = uSolidClasses == 1 ? uMatColors[int(min(rockMat, 11u))] : vWallRock.rgb;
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
      vec3 soil = s < 0.35 ? mix(vec3(0.55, 0.74, 0.56), vec3(0.86, 0.78, 0.44), s / 0.35) :
                             mix(vec3(0.86, 0.78, 0.44), vec3(0.72, 0.42, 0.20), (s - 0.35) / 0.65);
      albedo = mix(vec3(0.52, 0.55, 0.62), soil, smoothstep(0.035, 0.085, vSoil));
    } else if (uTheme == 3) {
      albedo = mix(vec3(0.42,0.72,0.49), vec3(0.86,0.69,0.38), smoothstep(5.0,20.0,slopeDeg));
      albedo = mix(albedo, vec3(0.76,0.42,0.36), smoothstep(20.0,35.0,slopeDeg));
      albedo = mix(albedo, vec3(0.95,0.34,0.22), cliff);
    } else {
      float h = clamp((vOrigY - uElevRange.x) / max(uElevRange.y - uElevRange.x, 1.0), 0.0, 1.0);
      albedo = mix(vec3(0.54, 0.58, 0.53), vec3(0.87, 0.85, 0.77), h);
    }

    if (muted) {
      float gray = dot(albedo, vec3(.213,.715,.072));
      albedo = mix(albedo, vec3(gray * .66), .91);
    }
    if (uSolidClasses == 1 && (uTheme == 0 || uTheme == 1 || uTheme == 3)) {
      float lightFlat = 0.80 + 0.25 * max(0.0, dot(N, normalize(vec3(-0.48, 0.78, -0.40))));
      fragColor = vec4(albedo * lightFlat, uOpacity * windowAlpha);
      return;
    }

    if (uTheme == 0) {
      vec3 bankN = vec3(vBank.z, sqrt(max(0., 1. - dot(vBank.zw,vBank.zw))), vBank.w);
      N = normalize(mix(N, bankN, smoothstep(.1,1.,chanW)));
    }
    float sun = max(0.0, dot(N, normalize(vec3(-0.50, 0.76, -0.41))));
    float sky = 0.5 + 0.5 * N.y;
    float shade = 0.38 + 0.64 * sun + 0.14 * sky;
    // 河床填色避免把沟壁背光误读为第二类地貌，保留真实坡度专题的明暗。
    if (uTheme == 0) shade = mix(shade, 1., .55 * smoothstep(.65, 1.35, chanW));

    float iso = 0.0;
    if (uShowContours == 1) {
      // 三顶点切平面的二次修正消去平面内插的折线。顶点、共边一致，
      // 限幅在一条等高距的 1/20，剥土后不再使用原地表梯度。
      float correction = .5 * (dot(vTangent.xy, vPos.xz) - vTangent.z);
      float limit = uContourStep * .05;
      float y = vOrigY + (1. - uSoilPeel) * (1. - smoothstep(.0,.5,chanW)) * limit * tanh(correction / limit);
      float v = (y + uOriginY) / uContourStep;
      float w = fwidth(v);
      float dist = abs(fract(v + 0.5) - 0.5);
      float scale = smoothstep(300., 1400., uDistance);
      float width = max(w * mix(1.5, 1.15, scale), mix(.0004, .004, scale));
      iso = (1. - smoothstep(0., width, dist)) * (1. - smoothstep(.24, .68, w)) * mix(.26, 1., scale);
    }
    fragColor = vec4(albedo * shade * (1.0 - 0.24 * iso), uOpacity * windowAlpha);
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
    fragColor = vec4(c.rgb, 1.0);
  }`;

  // 整岛五层实心三维地质层体着色器（顶盖 / 底盖 / 外圈断崖封口侧壁统一渲染，支持垂直爆炸与半透明围岩透视）
  const vsStrata = `#version 300 es
  precision highp float;
  precision highp int;
  layout(location=0) in vec2 aXZ;
  layout(location=1) in vec4 aY03;
  layout(location=2) in vec2 aY45;
  layout(location=3) in vec2 aAux;
  layout(location=4) in uint aMat;
  layout(location=5) in float aSideCorner;

  uniform vec3 uEye, uRight, uUp, uBack;
  uniform vec2 uLens, uClip;
  uniform int uLayerIdx, uCapKind;
  uniform float uShiftY, uMinimum;

  out vec3 vPos;
  out float vOrigY;
  out float vThick;
  out vec2 vAux;
  flat out uint vMat;

  void main() {
    float hs[6] = float[6](aY03.x, aY03.y, aY03.z, aY03.w, aY45.x, aY45.y);
    float hTop = hs[uLayerIdx];
    float hBot = hs[uLayerIdx + 1];
    float thick = max(0.0, hTop - hBot);
    // 只放大有实测厚度的柱，零厚度沿原来尖灭边收束。采样和统计始终读原高程。
    float visBot = thick > 0.0 ? hTop - max(thick, uMinimum) : hTop;
    float origY = (uCapKind == 0) ? hTop :
                  (uCapKind == 1) ? visBot :
                  (aSideCorner < 1.5 ? hTop : visBot);
    vec3 p = vec3(aXZ.x, origY + uShiftY, aXZ.y);
    vPos = p;
    vOrigY = origY;
    vThick = thick;
    vAux = aAux;
    vMat = aMat;
    vec3 d = p - uEye;
    float z = -dot(uBack, d);
    gl_Position = vec4(dot(uRight, d) * uLens.x, dot(uUp, d) * uLens.y, uClip.x * z + uClip.y, z);
  }`;

  const fsStrata = `#version 300 es
  precision highp float;
  precision highp int;

  in vec3 vPos;
  in float vOrigY;
  in float vThick;
  in vec2 vAux;
  flat in uint vMat;
  out vec4 fragColor;

  uniform int uLayerIdx, uCapKind, uCutActive, uShowContours;
  uniform vec4 uBeds;
  uniform float uAlpha, uOriginY, uContourStep;
  ${pumice}
  uniform vec2 uCutOrigin, uCutNormal;
  uniform vec3 uMatColors[12];
  uniform vec3 uEye;

  void main() {
    if (uCutActive == 1) {
      if (dot(vPos.xz - uCutOrigin, uCutNormal) > 0.0) discard;
    }
    if (vThick <= 0.0) discard;

    vec3 N = normalize(cross(dFdx(vPos), dFdy(vPos)));
    if (dot(N, uEye - vPos) < 0.0) N = -N;

    vec3 col;
    if (uLayerIdx == 0) {
      uint sm = clamp(vMat & 255u, 1u, 3u);
      col = uMatColors[int(sm)];
    } else if (uLayerIdx == 1) {
      // 海相硬石灰岩与软泥灰岩真实褶皱互层韵律条带（直接还原 strat_top_y 与当前深度的海相旋回）
      float depthFromStrat = vAux.x - vOrigY;
      float period = max(.001,uBeds.y+uBeds.z);
      float bed = mod(depthFromStrat-uBeds.x+uBeds.w,period);
      col = depthFromStrat<uBeds.x || bed<uBeds.y ? uMatColors[4] : uMatColors[5];
      if (vOrigY < vAux.y) {
        col = mix(col, vec3(0.24, 0.68, 0.78), 0.14);
      }
    } else if (uLayerIdx == 2) {
      float joint = 0.94 + 0.06 * sin(vPos.x * 0.008 - vPos.z * 0.007 + vOrigY * 0.03);
      col = uMatColors[6] * joint;
    } else if (uLayerIdx == 3) {
      float fol = 0.93 + 0.07 * sin((vPos.x + vPos.z) * 0.011 + vOrigY * 0.045);
      col = uMatColors[7] * fol;
    } else {
      col = uMatColors[9] * pumiceLight(vPos - vec3(0.,vPos.y-vOrigY,0.));
    }

    float sun = max(0.0, dot(N, normalize(vec3(-0.48, 0.78, -0.40))));
    float bounce = max(0.0, dot(N, normalize(vec3(0.35, -0.82, 0.36))));
    float sky = 0.5 + 0.5 * max(0.0, N.y);
    float wallBoost = (uCapKind == 2) ? 0.90 : (uCapKind == 1 ? 0.80 : 1.0);
    float shade = (0.36 + 0.56 * sun + 0.18 * bounce + 0.10 * sky) * wallBoost;

    if (uCapKind == 0 && uShowContours == 1 && uAlpha > 0.7) {
      float v = (vOrigY + uOriginY) / max(uContourStep, 25.0);
      float w = fwidth(v);
      float dist = abs(fract(v + 0.5) - 0.5);
      float iso = (1.0 - smoothstep(0.0, max(w * 1.15, 0.005), dist)) * (1.0 - smoothstep(0.24, 0.68, w));
      shade *= (1.0 - 0.20 * iso);
    }

    if (uAlpha < 0.95) {
      float rim = pow(1.0 - clamp(abs(dot(normalize(uEye - vPos), N)), 0.0, 1.0), 2.0);
      col = col * shade + col * rim * 0.38;
      fragColor = vec4(col, clamp(uAlpha + 0.22 * rim, 0.18, 0.72));
    } else {
      fragColor = vec4(col * shade, 1.0);
    }
  }`;

  const progSolid = link(vsSolid, fsSolid);
  const progWall = link(vsWall, fsWall);
  const progStrata = link(vsStrata, fsStrata);

  const uSolid = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uSoilPeel', 'uLayerShiftY',
    'uPass', 'uTheme', 'uClassMask', 'uCavMask', 'uSolidClasses', 'uShowContours',
    'uCutActive', 'uSelectedCav', 'uExplodedTop',
    'uOpacity', 'uOriginY', 'uContourStep', 'uDistance', 'uElevRange', 'uCutOrigin', 'uCutNormal',
    'uLandformColors', 'uMatColors', 'uWindow', 'uMouth',
  ].map(k => [k, gl.getUniformLocation(progSolid, k)]));

  const uWall = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip', 'uWallTex',
  ].map(k => [k, gl.getUniformLocation(progWall, k)]));

  const uStrata = Object.fromEntries([
    'uEye', 'uRight', 'uUp', 'uBack', 'uLens', 'uClip',
    'uLayerIdx', 'uCapKind', 'uShiftY', 'uMinimum', 'uBeds', 'uCutActive', 'uShowContours',
    'uAlpha', 'uOriginY', 'uContourStep', 'uCutOrigin', 'uCutNormal', 'uMatColors',
  ].map(k => [k, gl.getUniformLocation(progStrata, k)]));

  const surfaceVA = gl.createVertexArray();
  const channelVA = gl.createVertexArray();
  const bottomVA = gl.createVertexArray();
  const cavityVA = gl.createVertexArray();
  const wtVA = gl.createVertexArray();
  const breaklineVA = gl.createVertexArray();
  const poolVA=gl.createVertexArray(), poolVB=gl.createBuffer(), poolIB=gl.createBuffer();
  let poolCount=0;
  function uploadPortal(data,center) {
    const {steps:n,step_m:step,bed,depths}=data;
    const vertices=new Float32Array(n*n*4),indices=[];
    const [x,,z]=sub(center,scene.origin);
    for(let i=0;i<n*n;i++) {
      const col=i%n,row=Math.floor(i/n);
      const depth=depths[i];
      vertices[4*i]=x+(col-(n-1)*.5)*step;
      vertices[4*i+1]=bed[i]-scene.origin[1]+Math.max(0,depth);
      vertices[4*i+2]=z+(row-(n-1)*.5)*step;
      vertices[4*i+3]=depth;
      if(col && row && Math.max(depth,depths[i-1],depths[i-n],depths[i-n-1])>.005)
        indices.push(i-n-1,i-1,i,i-n-1,i,i-n);
    }
    gl.bindVertexArray(poolVA);
    gl.bindBuffer(gl.ARRAY_BUFFER,poolVB);
    gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,16,0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,1,gl.FLOAT,false,16,12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,poolIB);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(indices),gl.DYNAMIC_DRAW);
    poolCount=indices.length;
    gl.bindVertexArray(null);
  }
  const wallVA = gl.createVertexArray();
  const wallVB = gl.createBuffer();
  const wallTex = gl.createTexture();
  const strataVA = gl.createVertexArray();
  const strataRimVA = gl.createVertexArray();

  let surfaceReady = false, subReady = false, wallReady = false, strataReady = false;
  let undergroundMesh=null;
  function updateStreamEdges(flow) {
    if (!undergroundMesh || !flow?.stream_edges?.length) return;
    const {p,stream,buffer}=undergroundMesh;
    if (2*flow.stream_edges.length!==stream.length) throw Error('当日暗河断面与地下网格数量不一致');
    for (let i=0;i<stream.length;i++) {
      const edge=flow.stream_edges[i>>1];
      for(let j=0;j<3;j++) p[stream[i]*3+j]=edge[(i%2)*3+j]-scene.origin[j];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER,0,p);
    redraw();
  }
  let positions = null, soilWt = null, vertexMeta = null, vertexBlend = null, triangles = null;
  let strataXZ = null, strataY = null, strataTris = null, strataRimVertCount = 0;

  function uploadPalettes() {
    const lfFlat = new Float32Array(27);
    scene.landforms.forEach((lf, i) => lfFlat.set(hexToRgb01(lf.color), i * 3));
    const matFlat = new Float32Array(36);
    scene.materials.forEach((m, i) => matFlat.set(hexToRgb01(m.color), i * 3));

    gl.useProgram(progSolid);
    gl.uniform3fv(uSolid.uLandformColors, lfFlat);
    gl.uniform3fv(uSolid.uMatColors, matFlat);

    gl.useProgram(progStrata);
    gl.uniform3fv(uStrata.uMatColors, matFlat);
    gl.useProgram(progSolid);
  }

  // 只为连续色层重建相邻顶点的显示权重。按水平距离衰减，超过细区上限
  // 的长边没有贡献，避免窄岸带经背景大三角形向外拖出色刺。
  function bankFootprint(normals) {
    const n = vertexMeta.length, out = new Float32Array(4*n);
    const weight = new Float32Array(n);
    for (let i=0; i<n; i++) {
      weight[i] = 1;
      out[4*i] = vertexBlend[4*i+2];
      out[4*i+1] = Math.max(0,vertexBlend[4*i+3]);
      out[4*i+2] = normals[3*i];
      out[4*i+3] = normals[3*i+2];
    }
    // 三角形绕序一致，每条内部有向边仅访问一次。
    for (let t=0; t<triangles.length; t+=3) {
      for (let c=0; c<3; c++) {
        const i=triangles[t+c], j=triangles[t+(c+1)%3];
        const dx=positions[3*i]-positions[3*j], dz=positions[3*i+2]-positions[3*j+2];
        const r2=(dx*dx+dz*dz)/64;
        if (r2>=1 || vertexBlend[4*i+1]>0) continue;
        const w=(1-r2)**2;
        weight[i]+=w;
        out[4*i]+=w*vertexBlend[4*j+2];
        out[4*i+1]+=w*Math.max(0,vertexBlend[4*j+3]);
        out[4*i+2]+=w*normals[3*j];
        out[4*i+3]+=w*normals[3*j+2];
      }
    }
    for (let i=0; i<n; i++) {
      for (let j=0; j<4; j++) out[4*i+j]/=weight[i];
    }
    return out;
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
    off += 8 * ec;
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

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, bankFootprint(normals), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 0, 0);

    const triBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);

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
    const ns = scene.strata_vertices || 0, ts = scene.strata_triangles || 0, er = scene.strata_rim_edges || 0;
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
    const stream=[];
    for(let i=0;i<nc;i++) {
      if(cMeta[i] & (1<<20)) stream.push(i);
      const cv=scene.cavities[cMeta[i]&65535];
      if(scene.subsurface_network && cv?.kind===0 && cv.mouthRadius==null) {
        cv.mouthRadius=Math.hypot(cPos[i*3]+scene.origin[0]-cv.inlet[0],cPos[i*3+2]+scene.origin[2]-cv.inlet[2]);
      }
    }

    if (nc > 0 && tc > 0) {
      gl.bindVertexArray(cavityVA);
      const cpB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cpB); gl.bufferData(gl.ARRAY_BUFFER, cPos, gl.DYNAMIC_DRAW);
      undergroundMesh={p:cPos,t:cTri,m:cMeta,stream,buffer:cpB};
      updateStreamEdges(currentFlow);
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
    const brkPos = new Float32Array(buffer, off, 6 * eb); off += brkPos.byteLength;
    if (eb > 0) {
      gl.bindVertexArray(breaklineVA);
      const blB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, blB); gl.bufferData(gl.ARRAY_BUFFER, brkPos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    }

    // 5. 整岛五层实心三维地质层体（顶底盖 + 外圈断崖封口侧壁）
    if (ns > 0 && ts > 0 && off < buffer.byteLength) {
      strataXZ = new Float32Array(buffer, off, 2 * ns); off += strataXZ.byteLength;
      strataY = new Float32Array(buffer, off, 6 * ns); off += strataY.byteLength;
      const strataAux = new Float32Array(buffer, off, 2 * ns); off += strataAux.byteLength;
      const strataMat = new Uint32Array(buffer, off, ns); off += strataMat.byteLength;
      strataTris = new Uint32Array(buffer, off, 3 * ts); off += strataTris.byteLength;
      const strataRim = new Uint32Array(buffer, off, 2 * er); off += strataRim.byteLength;

      gl.bindVertexArray(strataVA);
      const sxB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, sxB); gl.bufferData(gl.ARRAY_BUFFER, strataXZ, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const syB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, syB); gl.bufferData(gl.ARRAY_BUFFER, strataY, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 24, 16);

      const saB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, saB); gl.bufferData(gl.ARRAY_BUFFER, strataAux, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);

      const smB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, smB); gl.bufferData(gl.ARRAY_BUFFER, strataMat, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(4); gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, 0, 0);

      const stB = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, stB); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, strataTris, gl.STATIC_DRAW);

      // 外圈海岸断崖闭合侧壁（每条外边界边 u->v 展开为 2 个竖直封口三角面）
      if (er > 0) {
        const nvRim = er * 6;
        const rFloat = new Float32Array(nvRim * 11); // xz(2) + y(6) + aux(2) + corner(1)
        const rMat = new Uint32Array(nvRim);
        let p = 0;
        const pushCorner = (vid, cornerVal) => {
          const baseF = p * 11;
          rFloat[baseF + 0] = strataXZ[vid * 2];
          rFloat[baseF + 1] = strataXZ[vid * 2 + 1];
          for (let k = 0; k < 6; k++) rFloat[baseF + 2 + k] = strataY[vid * 6 + k];
          rFloat[baseF + 8] = strataAux[vid * 2];
          rFloat[baseF + 9] = strataAux[vid * 2 + 1];
          rFloat[baseF + 10] = cornerVal;
          rMat[p] = strataMat[vid];
          p++;
        };
        for (let e = 0; e < er; e++) {
          const u = strataRim[e * 2], v = strataRim[e * 2 + 1];
          pushCorner(u, 1.0); pushCorner(v, 1.0); pushCorner(v, 2.0);
          pushCorner(u, 1.0); pushCorner(v, 2.0); pushCorner(u, 2.0);
        }
        strataRimVertCount = nvRim;

        gl.bindVertexArray(strataRimVA);
        const rfB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, rfB); gl.bufferData(gl.ARRAY_BUFFER, rFloat, gl.STATIC_DRAW);
        const stride = 44;
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
        gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 8);
        gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
        gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 32);
        gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 1, gl.FLOAT, false, stride, 40);

        const rmB = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, rmB); gl.bufferData(gl.ARRAY_BUFFER, rMat, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(4); gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, 0, 0);
      }
      // 锚点和单层相机只使用该层实际存在的柱，避免局部薄透镜被全岛均值抹掉。
      for (let i = 0; i < ns; ++i) for (let L = 0; L < 5; ++L) {
        const y = strataY[6*i+L], thick = y - strataY[6*i+L+1];
        if (thick <= 0) continue;
        const peak = strataState.peaks[L];
        const isPeak = !peak || thick > peak.thick;
        if (!isPeak && i % 64 && L !== 3) continue;
        const point = add(scene.origin, [strataXZ[2*i], y, strataXZ[2*i+1]]);
        if (isPeak) strataState.peaks[L] = {point, thick};
        strataState.anchors[L].push(point);
      }
      strataReady = true;
    }

    gl.bindVertexArray(null);
    subReady = true;
  }

  function uploadCutWall(sec) {
    const sheet=sectionSheet(sec,undergroundMesh);
    draw2DSectionPreview(sec,sheet);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, wallTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, sheet);

    const [x0, z0, x1, z1] = sec.line;
    const ox = scene.origin[0], oy = scene.origin[1], oz = scene.origin[2];
    const y0 = sec.y_min - oy, y1 = sec.y_max - oy;
    const p0x = x0 - ox, p0z = z0 - oz, p1x = x1 - ox, p1z = z1 - oz;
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

  function drawSingleStratumSlab(L, shiftY, alpha, drawBottomCap) {
    gl.uniform1i(uStrata.uLayerIdx, L);
    gl.uniform1f(uStrata.uShiftY, shiftY);
    gl.uniform1f(uStrata.uAlpha, alpha);

    gl.vertexAttrib1f(5, 0.0);
    gl.bindVertexArray(strataVA);
    gl.uniform1i(uStrata.uCapKind, 0);
    gl.drawElements(gl.TRIANGLES, scene.strata_triangles * 3, gl.UNSIGNED_INT, 0);

    if (drawBottomCap) {
      gl.uniform1i(uStrata.uCapKind, 1);
      gl.drawElements(gl.TRIANGLES, scene.strata_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    if (strataRimVertCount > 0) {
      gl.bindVertexArray(strataRimVA);
      gl.uniform1i(uStrata.uCapKind, 2);
      gl.drawArrays(gl.TRIANGLES, 0, strataRimVertCount);
    }
  }

  function render() {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!surfaceReady) return;

    // 观察窗相机已在包围盒外留出 80 m。前移近裁面，避免米级洞口水边在远焦下抖动。
    const near = selectedCavity && !cutState.mode ? Math.min(32,basis.range*.4) :
      Math.max(.4, basis.range*(camera.mode==='正对剖面' ? .05 : .0012));
    const far = basis.range + 3.5 * camera.far + strataState.explodeGap * 6.0;
    const clipA = (far + near) / (far - near), clipB = (-2 * far * near) / (far - near);
    const lensY = basis.lens / tangent, lensX = height / width * lensY;
    const windowOpen = selectedCavity && !cutState.mode && !isStrataModeActive();
    const mouth=windowOpen && portalView && selectedCavity[portalView.side];
    const eyeRel = sub(basis.eye, scene.origin);
    const opacity = 1 - Number($('alpha').value) / 100;
    const peel = $('peel-soil').checked ? 1.0 : 0.0;
    const contourStep = camera.distance > 6000 ? 100 : camera.distance > 1400 ? 25 : 5;
    const strataMode = strataReady && isStrataModeActive();
    const shifts = strataMode ? currentLayerShifts() : [0, 0, 0, 0, 0];

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const setupSolidUniforms = () => {
      gl.useProgram(progSolid);
      gl.uniform3fv(uSolid.uEye, eyeRel);
      gl.uniform3fv(uSolid.uRight, basis.right);
      gl.uniform3fv(uSolid.uUp, basis.up);
      gl.uniform3fv(uSolid.uBack, basis.back);
      gl.uniform2f(uSolid.uLens, lensX, lensY);
      gl.uniform2f(uSolid.uClip, clipA, clipB);
      gl.uniform1f(uSolid.uSoilPeel, peel);
      gl.uniform1fv(uSolid.uLayerShiftY, new Float32Array(shifts));
      gl.uniform1i(uSolid.uTheme, Number($('theme-mode').value));
      gl.uniform1i(uSolid.uClassMask, landformMask());
      gl.uniform1i(uSolid.uCavMask, cavityMask());
      gl.uniform1i(uSolid.uSolidClasses, $('solid-classes').checked ? 1 : 0);
      gl.uniform1i(uSolid.uShowContours, $('show-contours').checked ? 1 : 0);
      gl.uniform1i(uSolid.uCutActive, cutState.mode !== 0 ? 1 : 0);
      gl.uniform2fv(uSolid.uCutOrigin, cutState.originXZ);
      gl.uniform2fv(uSolid.uCutNormal, cutState.normalXZ);
      gl.uniform1i(uSolid.uSelectedCav, selectedCavity ? selectedCavity.id : -1);
      gl.uniform1i(uSolid.uExplodedTop, (strataMode && strataState.explodeGap > 25) ? 1 : 0);
      gl.uniform2f(uSolid.uWindow, windowOpen ? canvas.width : 0, canvas.height);
      if (mouth) gl.uniform3f(uSolid.uMouth,mouth[0]-scene.origin[0],mouth[2]-scene.origin[2],selectedCavity.mouthRadius||0);
      else gl.uniform3f(uSolid.uMouth,0,0,0);
      gl.uniform1f(uSolid.uOpacity, opacity);
      gl.uniform1f(uSolid.uOriginY, scene.origin[1]);
      gl.uniform1f(uSolid.uContourStep, contourStep);
      gl.uniform1f(uSolid.uDistance, camera.distance);
      gl.uniform2f(uSolid.uElevRange,
          scene.surface_bounds[0][1] - scene.origin[1],
          scene.surface_bounds[1][1] - scene.origin[1]);

      gl.vertexAttrib2f(1, 0, 0);
      gl.vertexAttrib3f(2, 0, 1, 0);
      gl.vertexAttribI4ui(3, 0, 0, 0, 0);
      gl.vertexAttrib4f(4, 0, 1, 0, 0);
      gl.vertexAttrib1f(5, 0);
    };

    const setupStrataUniforms = () => {
      gl.useProgram(progStrata);
      gl.uniform3fv(uStrata.uEye, eyeRel);
      gl.uniform3fv(uStrata.uRight, basis.right);
      gl.uniform3fv(uStrata.uUp, basis.up);
      gl.uniform3fv(uStrata.uBack, basis.back);
      gl.uniform2f(uStrata.uLens, lensX, lensY);
      gl.uniform2f(uStrata.uClip, clipA, clipB);
      gl.uniform1f(uStrata.uMinimum, strataState.magnify ? 120 : 0);
      gl.uniform4fv(uStrata.uBeds,scene.sediment_beds_m || [0,1,0,0]);
      gl.uniform1i(uStrata.uCutActive, cutState.mode !== 0 ? 1 : 0);
      gl.uniform2fv(uStrata.uCutOrigin, cutState.originXZ);
      gl.uniform2fv(uStrata.uCutNormal, cutState.normalXZ);
      gl.uniform1i(uStrata.uShowContours, $('show-contours').checked ? 1 : 0);
      gl.uniform1f(uStrata.uOriginY, scene.origin[1]);
      gl.uniform1f(uStrata.uContourStep, contourStep);
    };

    if (!strataMode) {
      setupSolidUniforms();

      // 实体先入深度缓冲，只让最近一层围岩覆盖它，避免多层透明底壳叠成不透明。
      if (subReady && cavityMask() !== 0 && scene.cavity_triangles > 0) {
        gl.uniform1i(uSolid.uPass, 2);
        gl.bindVertexArray(cavityVA);
        gl.drawElements(gl.TRIANGLES, scene.cavity_triangles * 3, gl.UNSIGNED_INT, 0);
      }
      if (subReady && ($('show-bottom').checked || cutState.mode !== 0) && scene.bottom_triangles > 0) {
        gl.uniform1i(uSolid.uPass, 1);
        gl.bindVertexArray(bottomVA);
        if (windowOpen) {
          gl.colorMask(false,false,false,false);
          gl.drawElements(gl.TRIANGLES,scene.bottom_triangles*3,gl.UNSIGNED_INT,0);
          gl.colorMask(true,true,true,true);
        }
        gl.drawElements(gl.TRIANGLES, scene.bottom_triangles * 3, gl.UNSIGNED_INT, 0);
      }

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
        setupSolidUniforms();
      }

      if (subReady && $('show-wt').checked && scene.wt_triangles > 0) {
        gl.depthMask(false);
        gl.uniform1i(uSolid.uPass, 3);
        gl.bindVertexArray(wtVA);
        gl.drawElements(gl.TRIANGLES, scene.wt_triangles * 3, gl.UNSIGNED_INT, 0);
        gl.depthMask(true);
      }

      const visChunks = scene.chunks.filter(visible);
      if (opacity > 0.01 && visChunks.length) {
        gl.uniform1i(uSolid.uPass, 0);
        gl.bindVertexArray(surfaceVA);
        if (windowOpen || opacity < 0.995) {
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

      if (mouth && portalView.ready && poolCount) {
        gl.depthMask(false);
        gl.uniform1i(uSolid.uPass,6);
        gl.bindVertexArray(poolVA);
        gl.drawElements(gl.TRIANGLES,poolCount,gl.UNSIGNED_INT,0);
        gl.depthMask(true);
      }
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
      return;
    }

    // === 整岛五层实心地层分层剥离与垂直爆炸全貌渲染管线 ===
    // 1. 先绘制所有处于「实心 (mode === 2)」的地质层块
    setupStrataUniforms();
    for (let L = 0; L < 5; L++) {
      if (strataState.modes[L] === 2) {
        const needBot = strataState.explodeGap > 0 || L === 4 || strataState.modes[L + 1] !== 2;
        drawSingleStratumSlab(L, shifts[L], 1.0, needBot);
      }
    }

    // 2. 绘制嵌在各对应宿主岩层内的三维溶洞暗河 (L=1)、倾斜断层金属矿脉 (L=2)、浮石巨洞 (L=4) 与潜水面
    setupSolidUniforms();
    if (subReady && cavityMask() !== 0 && scene.cavity_triangles > 0) {
      gl.uniform1i(uSolid.uPass, 2);
      gl.bindVertexArray(cavityVA);
      gl.drawElements(gl.TRIANGLES, scene.cavity_triangles * 3, gl.UNSIGNED_INT, 0);
    }

    if (cutState.mode !== 0 && strataState.explodeGap < 5 && wallReady) {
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
      setupSolidUniforms();
    }

    if (subReady && ($('show-wt').checked || strataState.modes[1] === 1) && scene.wt_triangles > 0) {
      gl.depthMask(false);
      gl.uniform1i(uSolid.uPass, 3);
      gl.bindVertexArray(wtVA);
      gl.drawElements(gl.TRIANGLES, scene.wt_triangles * 3, gl.UNSIGNED_INT, 0);
      gl.depthMask(true);
    }

    // 3. 按自下而上顺序绘制处于「半透玻璃态 (mode === 1)」的岩层，清晰透出其内部溶洞暗河与矿脉
    setupStrataUniforms();
    gl.depthMask(false);
    for (let L = 4; L >= 0; L--) {
      if (strataState.modes[L] === 1) {
        drawSingleStratumSlab(L, shifts[L], 0.28, false);
      }
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
  }

  function pickRay(px,py) {
    return add(mul(basis.rayBack,-1),add(mul(basis.right,(px-width/2)/basis.focal),
        mul(basis.rayUp,(height/2-py)/basis.focal)));
  }

  function raycastStrataColumn(px, py) {
    if (!strataReady || !strataXZ || !strataY || !strataTris) return null;
    const eye = sub(basis.eye, scene.origin);
    const ray = pickRay(px,py);
    const [rx, ry, rz] = ray;
    const shifts = isStrataModeActive() ? currentLayerShifts() : [0, 0, 0, 0, 0];
    let nearest = Infinity, hit = null;

    for (let L = 0; L < 5; L++) {
      if (isStrataModeActive() && strataState.modes[L] === 0) continue;
      if (!isStrataModeActive() && L > 0) break;
      const sh = shifts[L];

      for (let t = 0; t < strataTris.length; t += 3) {
        const ia = strataTris[t], ib = strataTris[t + 1], ic = strataTris[t + 2];
        const ta = strataY[ia * 6 + L] - strataY[ia * 6 + L + 1];
        const tb = strataY[ib * 6 + L] - strataY[ib * 6 + L + 1];
        const tc = strataY[ic * 6 + L] - strataY[ic * 6 + L + 1];
        if (ta + tb + tc <= 0) continue;

        const ax0 = strataXZ[ia * 2], az0 = strataXZ[ia * 2 + 1], ay0 = strataY[ia * 6 + L] + sh;
        const bx0 = strataXZ[ib * 2], bz0 = strataXZ[ib * 2 + 1], by0 = strataY[ib * 6 + L] + sh;
        const cx0 = strataXZ[ic * 2], cz0 = strataXZ[ic * 2 + 1], cy0 = strataY[ic * 6 + L] + sh;

        const e1x = bx0 - ax0, e1y = by0 - ay0, e1z = bz0 - az0;
        const e2x = cx0 - ax0, e2y = cy0 - ay0, e2z = cz0 - az0;
        const hx = ry * e2z - rz * e2y, hy = rz * e2x - rx * e2z, hz = rx * e2y - ry * e2x;
        const det = e1x * hx + e1y * hy + e1z * hz;
        if (Math.abs(det) < 1e-8) continue;
        const sx = eye[0] - ax0, sy = eye[1] - ay0, sz = eye[2] - az0;
        const u = (sx * hx + sy * hy + sz * hz) / det;
        if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const v = (rx * qx + ry * qy + rz * qz) / det;
        if (v < 0 || u + v > 1) continue;
        const distT = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (distT <= 0 || distT >= nearest) continue;

        const hitRel = add(eye, mul(ray, distT));
        if (cutState.mode !== 0) {
          const dx = hitRel[0] - cutState.originXZ[0], dz = hitRel[2] - cutState.originXZ[1];
          if (dx * cutState.normalXZ[0] + dz * cutState.normalXZ[1] > 0) continue;
        }
        const w0 = 1 - u - v;
        if (w0*ta + u*tb + v*tc <= 0) continue;
        nearest = distT;
        const hs = [0, 1, 2, 3, 4, 5].map(k =>
          (w0 * strataY[ia * 6 + k] + u * strataY[ib * 6 + k] + v * strataY[ic * 6 + k]) + scene.origin[1]
        );
        hit = {
          layerIdx: L,
          world: [hitRel[0] + scene.origin[0], hs[L], hitRel[2] + scene.origin[2]],
          visualWorld: add(hitRel, scene.origin),
          horizons: hs,
          thicks: [0, 1, 2, 3, 4].map(k => Math.max(0, hs[k] - hs[k + 1])),
        };
      }
    }
    return hit;
  }

  function raycastSurface(px, py) {
    if (!surfaceReady) return null;
    if (isStrataModeActive()) {
      const sh = raycastStrataColumn(px, py);
      return sh ? {
        world: sh.world, visualWorld: sh.visualWorld, landform: sh.layerIdx === 0 ? 5 : 2,
        hardFace: false, onCutWall: false, strataHit: sh,
      } : null;
    }

    const eye = sub(basis.eye, scene.origin);
    const ray = pickRay(px,py);
    const [rx, ry, rz] = ray;
    const peel = $('peel-soil').checked ? 1.0 : 0.0;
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
    loadSurface, loadSubsurface, updateStreamEdges, uploadPortal, uploadCutWall, clearCutWall,
    render, raycastSurface, raycastStrataColumn,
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

// 引线起点随实测顶盖投影，文字限在右侧一列。仰视时按屏幕顺序重新排列。
function drawLayerLabels(shifts) {
  const rows = [];
  for (const st of scene.strata_layers) {
    const L = st.index;
    if (!strataState.modes[L] || !layerIsPresent(L)) continue;
    let best = null;
    for (const p of strataState.anchors[L]) {
      const h = project([p[0], p[1]+shifts[L], p[2]]);
      if (h[2] > 0 && h[1] >= 0 && h[1] < height && h[0] >= 0 && h[0] < width &&
          (!best || h[0]>best[0])) best=h;
    }
    if (best) rows.push({st, anchor: best});
  }
  rows.sort((a,b) => a.anchor[1]-b.anchor[1]);
  const left = width - (width < 800 ? 133 : 185), top = Math.max(72,$('explode-btn').parentNode.offsetHeight+30);
  const stride = Math.min(33, (height-top-60)/Math.max(1,rows.length-1));
  let last = top-stride;
  ink.save();
  ink.font='12px "Microsoft YaHei",sans-serif';
  ink.textBaseline='middle';
  rows.forEach(({st,anchor:[x,y]},i) => {
    const cy = clamp(y, last+stride, height-60-(rows.length-i-1)*stride);
    last=cy;
    const title=['① 表土','② 海相沉积','③ 辉长岩','④ 蛇纹岩','⑤ 浮石'][st.index];
    ink.strokeStyle=st.color;
    ink.lineWidth=1.5;
    ink.beginPath(); ink.moveTo(x,y); ink.lineTo(left-22-i*4,y); ink.lineTo(left-8,cy); ink.lineTo(left,cy); ink.stroke();
    ink.fillStyle=st.color; ink.beginPath(); ink.arc(x,y,3,0,2*Math.PI); ink.fill();
    ink.fillStyle='#0d1d23ef'; ink.fillRect(left,cy-12,width-left-8,24);
    ink.fillStyle='#e5f1ed';
    ink.fillText(title + (width<800 ? ' ' : ' · 均厚 ') + meanThickness(st),left+6,cy,width-left-18);
  });
  ink.restore();
}

function draw() {
  frameReq = 0;
  if (!scene || !gpu) return;
  updateBasis();
  gpu.render();

  const ratio = overlay.width / width;
  ink.setTransform(ratio, 0, 0, ratio, 0, 0);
  ink.clearRect(0, 0, width, height);

  const shifts = isStrataModeActive() ? currentLayerShifts() : [0, 0, 0, 0, 0];

  if (strataState.explodeGap >= 200 && scene.strata_layers) drawLayerLabels(shifts);

  if (selectedCavity && !cutState.mode) {
    const sY = selectedCavity.kind === 0 ? shifts[1] : (selectedCavity.kind === 1 ? shifts[2] : shifts[4]);
    const shiftPt = p => [p[0], p[1] + sY, p[2]];
    drawBadge(project(shiftPt(selectedCavity.center)), `#${selectedCavity.id} ${selectedCavity.kind_name}`, '#ffd17d', true);
    const level=(side)=>portalView?.ready && portalView.side===side ? ' · 水深 '+fmt(portalView.depth,2)+' m' : '';
    if (selectedCavity.open_inlet) drawBadge(project(shiftPt(selectedCavity.inlet)), '落水洞口'+level('inlet'), '#ff9d78', false);
    if (selectedCavity.open_outlet) drawBadge(project(shiftPt(selectedCavity.outlet)), '返泉口'+level('outlet'), '#7cf2e4', false);
  }
  if (probeMarker) {
    drawBadge(project(probeMarker.visualWorld || probeMarker.world), probeMarker.label, '#8ef5ea', true);
  }
  if ((cutState.mode === 3 || cutState.pickingAB) && cutState.ptA) {
    drawBadge(project([cutState.ptA[0], scene.origin[1], cutState.ptA[1]]), '剖面起点 A', '#ffbe6b', true);
    if (cutState.ptB) drawBadge(project([cutState.ptB[0], scene.origin[1], cutState.ptB[1]]), '剖面终点 B', '#ffbe6b', false);
  }

  const metres = 95 * basis.range / basis.focal;
  const base10 = 10 ** Math.floor(Math.log10(Math.max(1, metres)));
  const unit = ([5, 2, 1].find(x => x * base10 <= metres) ?? 1) * base10;
  $('scale').style.width = (unit * basis.focal / basis.range) + 'px';
  $('scale').textContent = unit >= 1000 ? fmt(unit / 1000, 1) + ' km' : fmt(unit, 0) + ' m';

  for (const [id, m] of [['fit', '全岛'], ['top', '俯视'], ['side', '侧视'], ['under', '仰视岛底']]) {
    $(id).setAttribute('aria-pressed', camera.mode === m);
  }
  $('peel-quick-btn').setAttribute('aria-pressed', strataState.preset === 'bedrock');
  $('explode-btn').setAttribute('aria-pressed', strataState.preset === 'explode');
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
  camera.distance = clamp(camera.distance * mult, 15, camera.far * 6.5);
  redraw();
}

function focusStation(idx) {
  const p = scene?.review_points?.[idx];
  if (!p) return;
  applyStrataPreset('intact');
  activeStation = idx;
  camera.target = [p.x, p.bed_m, p.z];
  camera.distance = Math.max(80, p.span_m / (2 * tangent * Math.min(1, width / height)));
  camera.pitch = 0.62;
  camera.yaw = 0.48;
  camera.mode = '速览定位';
  $('review-reading').textContent = `${p.name} · X ${fmt(p.x, 1)}，Z ${fmt(p.z, 1)} · 连续地表高程 ${fmt(p.bed_m, 2)} m`;
  syncCrossLinks();
  redraw();
}

function focusLandformHotspot(lfId) {
  if (!scene) return;
  const list = scene.hotspots.filter(h => h.landform === lfId);
  if (!list.length) return;
  applyStrataPreset('intact');
  activeStation=-1;
  syncCrossLinks();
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
  if (fly && id!=='' && id!=null) {
    applyStrataPreset('intact');
    activeStation=-1;
    syncCrossLinks();
  }
  if (fly || id==null || id==='' || cutState.mode) portalView=null;
  selectedCavity = id == null || id === '' ? null : (scene.cavities.find(c => c.id === Number(id)) ?? null);
  $('cavity-select').value = selectedCavity ? String(selectedCavity.id) : '';
  $('cavity-detail').hidden = !selectedCavity;
  if (!selectedCavity) {
    redraw();
    return;
  }
  const cv = selectedCavity;
  $('show-cav-' + cv.kind).checked = true;
  $('show-bottom').checked = true;
  $('cav-title').textContent = '地下空间 #' + cv.id;
  $('cav-kind').textContent = cv.kind_name;
  $('cav-len').textContent = fmt(cv.length_m, 1) + ' m';
  $('span-name').textContent = cv.kind === 1 ? '最大脉宽（法向）' : '最大洞跨';
  $('cav-span').textContent = fmt(cv.max_span_m, 1) + ' m';
  $('cav-height').textContent = cv.vertical_extent_m ? fmt(cv.vertical_extent_m,1)+' m' : '旧档未记录';
  $('cav-forks').textContent = String(cv.branch_count ?? 0);
  $('cav-burial').textContent = fmt(cv.mean_burial_m, 1) + ' m';
  $('go-sink').hidden = !cv.open_inlet;
  $('go-spring').hidden = !cv.open_outlet;
  $('flow-name').textContent = cv.kind ? '类型' : scene.subsurface_network ? '当刻分流与返泉' : '旧档参考流量';
  $('cav-flow').textContent = cv.kind ? (cv.kind===1 ? '热液矿脉' : '闭孔空腔') :
    (scene.subsurface_network && !currentFlow ? '等待水情' : fmt(currentFlow?.flow_m3s[cv.id] ?? cv.flow_mean_m3s,4)+' m³/s');
  $('cav-note').textContent = '高程 ' + fmt(cv.min_y,1)+' ～ '+fmt(cv.max_y,1)+' m · 总长含分支。' +
    (cutState.mode ? '当前剖面穿过所选实体。' : '局部围岩半透，滚轮可查看全长。');
  if (fly) {
    camera.target = [...cv.center];
    camera.pitch = cv.kind === 2 ? -.92 : .68;
    camera.yaw = cv.kind === 2 ? .38 : Math.atan2(cv.outlet[2]-cv.inlet[2],cv.inlet[0]-cv.outlet[0]);
    camera.distance = cv.kind===0 ? Math.max(155,cv.max_span_m*16) :
      cv.kind===1 ? Math.max(450,cv.length_m*1.06) : Math.max(280,cv.length_m*.94);
    camera.mode = '地下空间';
  }
  redraw();
}

async function loadPortal(side) {
  if (!scene.subsurface_network || !selectedCavity) return;
  const active=portalView={side,ready:false};
  const q=new URLSearchParams(query);
  q.set('view',sceneToken);
  q.set('portal',selectedCavity.id);
  q.set('side',side);
  try {
    const data=await (await request('/api/island/terrain3d/flow?'+q)).json();
    if (portalView!==active) return;
    gpu.uploadPortal(data,selectedCavity[side]);
    active.ready=true;
    active.depth=Math.max(0,data.depths[Math.floor(data.depths.length/2)]);
    $('cav-note').textContent='洞口局部实床水深 '+fmt(active.depth,2)+' m · 点击“回到地下体”可查看廊道。';
    redraw();
  } catch(e) {
    if (portalView===active) $('cav-note').textContent='局部水面读取失败 · '+e.message;
  }
}

function focusPortal(key) {
  if (!selectedCavity) return;
  if (cutState.mode) {
    $('cut-mode').value='0';
    updateCutGeometry();
  }
  camera.target=[...selectedCavity[key]];
  camera.pitch=.68;
  camera.distance=66;
  camera.mode=key==='inlet' ? '落水洞' : '返泉口';
  loadPortal(key);
  redraw();
}

function syncStrataUI() {
  const expanded = strataState.magnify;
  $('true-scale').setAttribute('aria-pressed', !expanded);
  $('structure').setAttribute('aria-pressed', expanded);
  $('scale-mode').textContent = expanded ? '结构放大 · 有岩层处最小显示厚度 120 m'
    : '真实厚度 1∶1';
  $('thickness-note').textContent = expanded
    ? '结构放大仅改变显示厚度。均厚、最大厚度和钻孔仍按实际地层。'
    : '层厚取真实岩柱。点“单看”可对准该层最厚处。';
  $('peel-soil').checked = strataState.preset === 'bedrock';
  $('explode-gap').value = String(strataState.explodeGap);
  $('explode-gap-val').textContent = strataState.explodeGap > 0
      ? `层间拉开 ${strataState.explodeGap} m`
      : '0 m（原位闭合）';

  for (const [id, key] of [
    ['preset-intact', 'intact'],
    ['preset-bedrock', 'bedrock'],
    ['preset-xray', 'xray'],
    ['preset-explode', 'explode'],
  ]) {
    $(id).classList.toggle('active', strataState.preset === key);
  }
  buildStrataLayerList();
  redraw();
}

function applyStrataPreset(presetKey, reframe = false) {
  // 从洞内或剖面回到整岛图层时，恢复安全视距后再解除局部透视。
  const leaveDetail=!!selectedCavity || !!cutState.mode || cutState.pickingAB || strataState.preset.startsWith('solo-');
  if (cutState.mode || cutState.pickingAB) {
    $('cut-mode').value='0';
    updateCutGeometry();
  }
  selectCavity(null, false);
  probeMarker = null;
  $('alpha').value = '0';
  $('alpha-value').textContent = '0%';
  if (presetKey !== 'explode') strataState.magnify = false;
  strataState.preset = presetKey;
  if (presetKey === 'intact') {
    strataState.explodeGap = 0;
    strataState.modes = [2, 2, 2, 2, 2];
  } else if (presetKey === 'bedrock') {
    strataState.explodeGap = 0;
    strataState.modes = [0, 2, 2, 2, 2];
  } else if (presetKey === 'xray') {
    strataState.explodeGap = 0;
    strataState.modes = [0, 1, 1, 1, 1];
  } else if (presetKey === 'explode') {
    strataState.explodeGap = 3200;
    strataState.modes = [2, 2, 2, 2, 2];
  }
  if ((reframe || leaveDetail) && scene) {
    fitWholeIsland();
  }
  syncStrataUI();
}

function buildStrataLayerList() {
  const box = $('strata-layer-list');
  if (!box || !scene?.strata_layers) return;
  const labels = [['剥离', 0], ['半透', 1], ['实心', 2]];
  box.replaceChildren(...scene.strata_layers.map(st => {
    const L = st.index;
    const item = document.createElement('div');
    item.className = 'strata-item';

    const top = document.createElement('div');
    top.className = 'strata-top';

    const nm = document.createElement('div');
    nm.className = 'strata-name';
    const sw = document.createElement('i');
    sw.className = 'swatch';
    sw.style.background = st.color;
    const tx = document.createElement('span');
    tx.textContent = st.name;
    nm.append(sw, tx);

    const btnGroup = document.createElement('div');
    btnGroup.className = 'strata-modes';
    for (const [txt, mVal] of labels) {
      const b = document.createElement('button');
      b.textContent = txt;
      if (strataState.modes[L] === mVal) b.className = 'on-' + mVal;
      b.onclick = () => {
        if (selectedCavity || cutState.mode || cutState.pickingAB) applyStrataPreset('intact');
        strataState.modes[L] = mVal;
        strataState.preset = 'custom';
        syncStrataUI();
      };
      btnGroup.append(b);
    }
    const solo = document.createElement('button');
    solo.className = 'solo';
    solo.textContent = '单看';
    solo.disabled = !layerIsPresent(L);
    solo.setAttribute('aria-pressed', strataState.preset === 'solo-'+L);
    solo.onclick = () => isolateLayer(L);
    btnGroup.append(solo);
    top.append(nm, btnGroup);

    const subRow = document.createElement('div');
    subRow.className = 'strata-sub';
    const desc = document.createElement('span');
    desc.textContent = st.host_desc;
    const stat = document.createElement('span');
    stat.className = 'lf-stats';
    stat.textContent = layerIsPresent(L)
        ? '实测均厚 ' + meanThickness(st) + ' · 最厚 ' + fmt(st.max_thick_m,1) + ' m · ' + fmt(st.volume_km3,3) + ' km³'
        : '本岛无该层出露或留存';
    subRow.append(desc, stat);

    item.append(top, subRow);
    return item;
  }));
}

function isolateLayer(L) {
  const peak = strataState.peaks[L];
  if (!peak) return;
  const expanded = strataState.magnify;
  applyStrataPreset('intact');
  strataState.magnify = expanded;
  strataState.modes = [0,1,2,3,4].map(k => k === L ? 2 : 0);
  strataState.preset = 'solo-'+L;
  const thickness = Math.max(expanded ? 120 : 0,peak.thick);
  camera.target = add(peak.point,[0,-thickness/2,0]);
  camera.pitch = .44;
  camera.distance = Math.max(L===3 ? 900 : 2200, thickness*5);
  if (L===3) {
    const pts=strataState.anchors[L];
    const lo=[0,1,2].map(k=>Math.min(...pts.map(p=>p[k])));
    const hi=[0,1,2].map(k=>Math.max(...pts.map(p=>p[k])));
    lo[1]-=thickness;
    fitBounds([lo,hi],.32,.4);
  }
  camera.mode = '单层';
  syncStrataUI();
}

function setMagnify(on) {
  if (!scene) return;
  strataState.magnify = on;
  if (strataState.preset.startsWith('solo-')) isolateLayer(strataState.modes.indexOf(2));
  else if (on && strataState.explodeGap < 150) applyStrataPreset('explode',true);
  else syncStrataUI();
}

function updateStrataHoverCard(sh) {
  if (!sh || !scene?.strata_layers) return;
  const st = scene.strata_layers[sh.layerIdx] || scene.strata_layers[0];
  $('sc-swatch').style.background = st.color;
  $('sc-title').textContent = `${st.name} · X ${fmt(sh.world[0], 0)}，Z ${fmt(sh.world[2], 0)}`;
  const t = sh.thicks;
  $('sc-detail').textContent =
      `整柱厚度：表土 ${fmt(t[0], 1)}m ｜ 沉积灰岩/泥灰岩 ${fmt(t[1], 0)}m ｜ 辉长岩基底 ${fmt(t[2], 0)}m ｜ 蛇纹岩 ${fmt(t[3], 0)}m ｜ 浮石底壳 ${fmt(t[4], 0)}m`;
}

async function inspectBorehole(hit) {
  const [wx, wy, wz] = hit.world;
  const stamp=currentFlow;
  const visWorld = hit.visualWorld || hit.world;
  const lfInfo = hit.strataHit
      ? (scene.strata_layers?.[hit.strataHit.layerIdx] || {name: '三维地层'})
      : (scene.landforms[hit.landform] || {name: '地表'});
  probeMarker = {
    world: hit.world,
    visualWorld: visWorld,
    label: hit.onCutWall ? `剖面钻探 · Y ${fmt(wy, 1)} m` : `${lfInfo.name} · ${fmt(wy, 1)} m`,
  };
  if (hit.strataHit) updateStrataHoverCard(hit.strataHit);
  redraw();
  $('probe-summary').textContent = `正在钻探 X ${fmt(wx, 1)}，Z ${fmt(wz, 1)} 的完整三维地层柱…`;

  try {
    const q = new URLSearchParams({
      view: sceneToken,
      run: query.get('run'),
      node: query.get('node'),
      island: query.get('island'),
      year:query.get('year'),day:query.get('day'),seconds:query.get('seconds'),
      x: wx.toFixed(2),
      z: wz.toFixed(2),
    });
    const d = await (await request('/api/island/terrain3d/probe?' + q)).json();
    if(probeMarker?.world!==hit.world || currentFlow!==stamp) return;
    if (!d.land || (hit.onCutWall && (wy > d.ground_y + 15 || wy < d.bottom_y - 15))) {
      probeMarker = null;
      redraw();
      $('probe-summary').textContent = '所点位置位于岛体轮廓之外，请点击岛屿地表、分层岩体或剖切墙内部。';
      return;
    }
    const hitLayer = hit.onCutWall ? d.layers.find(ly => wy <= ly.top_y + .005 && wy >= ly.bot_y - .005) : null;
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
    const ksatTxt = d.ksat_m_day != null ? ` · 渗透 ${fmt(d.ksat_m_day, 2)} m/d` : '';
    $('pm-wt').textContent = `埋深 ${fmt(d.water_table_depth_m, 1)} m${ksatTxt}`;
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
  buildStrataLayerList();

  $('review').hidden = !scene.review_points?.length;
  $('review-stations').replaceChildren(...(scene.review_points || []).map((pt, idx) => {
    const b = document.createElement('button');
    b.textContent = pt.name;
    b.onclick = () => focusStation(idx);
    return b;
  }));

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
    if (loc.disabled) loc.title = '本岛没有该分类的有效定位点';
    loc.onclick = () => focusLandformHotspot(lf.id);

    row.append(lbl, st, loc);
    return row;
  }));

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
      `${scene.source} · 地表 ${fmt(scene.triangles, 0)} 三角面 + 五层实心地质体 ${fmt((scene.strata_triangles || 0) * 5, 0)} 面 + 地下空间 ${fmt(scene.cavity_triangles, 0)} 面（ZIB1 解码 ${scene.deserialize_ms} ms）`;
}

// 指针与相机交互
const pointers = new Map();
let dragStart = null, moved = false, panDrag = false, lastHoverTime = 0;
function pan(dx, dy) {
  updateBasis();
  const m = basis.range / basis.focal;
  camera.target = add(camera.target, add(mul(basis.right, -dx * m), mul(basis.rayUp, dy * m)));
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
    if (e.button === 1) panDrag = 'middle';
    moved = false;
  } else {
    moved = true;
  }
});

canvas.addEventListener('pointermove', e => {
  const last = pointers.get(e.pointerId);
  if (!last) {
    const now = performance.now();
    if (scene && gpu && now - lastHoverTime > 45) {
      lastHoverTime = now;
      const r = canvas.getBoundingClientRect();
      const sh = gpu.raycastStrataColumn(e.clientX - r.left, e.clientY - r.top);
      if (sh) updateStrataHoverCard(sh);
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
      const gain = panDrag === 'middle' ? 1.6 : 1.;
      pan((p[0]-last[0])*gain, (p[1]-last[1])*gain);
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
      if (cutState.pickingAB) {
        if (!cutState.ptA || cutState.ptB) {
          cutState.ptA = [hit.world[0], hit.world[2]];
          cutState.ptB = null;
          $('cut-status').textContent = '已定起点 A，请单击终点 B…';
          redraw();
        } else {
          cutState.ptB = [hit.world[0], hit.world[2]];
          if (Math.hypot(...sub3From2(cutState.ptA,cutState.ptB)) < 1) {
            cutState.ptB=null;
            $('cut-status').textContent='A、B 至少相距 1 米，请重选 B';
            return;
          }
          cutState.pickingAB = false;
          cutState.frameNext = true;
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

$('fit').onclick = () => {
  if (cutState.mode || cutState.pickingAB || selectedCavity) applyStrataPreset('intact');
  fitWholeIsland();
  redraw();
};
$('go-body').onclick=()=>{ if(selectedCavity) selectCavity(selectedCavity.id); };
$('go-sink').onclick = () => focusPortal('inlet');
$('go-spring').onclick = () => focusPortal('outlet');
$('top').onclick = () => { camera.pitch = Math.PI / 2 - 0.005; camera.mode = '俯视'; redraw(); };
$('side').onclick = () => { camera.pitch = Math.PI/24; camera.mode = '侧视'; redraw(); };
$('under').onclick = () => {
  $('show-bottom').checked = true;
  camera.pitch = -0.52;
  camera.mode = '仰视岛底';
  redraw();
};
$('closer').onclick = () => zoom(0.75);
$('farther').onclick = () => zoom(1.33);

// 顶栏与侧栏五层整岛地层快捷切换
$('peel-quick-btn').onclick = () => {
  if (strataState.preset === 'bedrock') {
    applyStrataPreset('intact', false);
  } else {
    applyStrataPreset('bedrock', false);
  }
};
$('explode-btn').onclick = () => {
  if (strataState.preset==='explode') {
    applyStrataPreset('intact', true);
  } else {
    applyStrataPreset('explode', true);
  }
};
$('preset-intact').onclick = () => applyStrataPreset('intact', true);
$('preset-bedrock').onclick = () => applyStrataPreset('bedrock', false);
$('preset-xray').onclick = () => applyStrataPreset('xray', false);
$('preset-explode').onclick = () => applyStrataPreset('explode', true);
$('explode-gap').oninput = () => {
  const prevHigh = strataState.explodeGap >= 80;
  const gap = Number($('explode-gap').value);
  if (selectedCavity || cutState.mode || cutState.pickingAB) applyStrataPreset('intact');
  strataState.explodeGap = gap;
  if (strataState.explodeGap < 150) strataState.magnify = false;
  strataState.preset = strataState.modes.every(m => m === 2) ? (gap ? 'explode' : 'intact') : 'custom';
  if (!prevHigh && strataState.explodeGap >= 80 && camera.mode === '全岛') {
    fitWholeIsland();
  }
  syncStrataUI();
};

$('theme-mode').onchange = redraw;
$('solid-classes').onchange = redraw;
$('peel-soil').onchange = () => applyStrataPreset($('peel-soil').checked ? 'bedrock' : 'intact');
$('structure').onclick = () => setMagnify(true);
$('true-scale').onclick = () => setMagnify(false);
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
  const mode = $('cut-mode').value;
  if (isStrataModeActive() || selectedCavity) applyStrataPreset('intact');
  $('cut-mode').value=mode;
  cutState.pickingAB=false;
  updateCutGeometry(true);
  if (mode==='0') fitWholeIsland();
};
$('face-wall').onclick=faceWall;
$('vertical').onchange=()=>{
  $('scale-mode').textContent='剖面 · 垂向 '+$('vertical').value+'×';
  faceWall();
};
$('section-preview').ondblclick=()=>$('section-preview').classList.toggle('large');
$('cut-cavity').onclick=()=>{
  if (!selectedCavity) return;
  const [x,,z]=selectedCavity.center;
  const span=Math.max(90,3*selectedCavity.max_span_m,3*(selectedCavity.vertical_extent_m||0));
  const angle=selectedCavity.kind===0 ?
      Math.atan2(selectedCavity.outlet[2]-selectedCavity.inlet[2],selectedCavity.outlet[0]-selectedCavity.inlet[0]) : 0;
  const dx=span*Math.cos(angle),dz=span*Math.sin(angle);
  $('cut-mode').value='3';
  cutState.pickingAB=false;
  cutState.ptA=[x-dx,z-dz];
  cutState.ptB=[x+dx,z+dz];
  cutState.frameNext=true;
  updateCutGeometry();
  selectCavity(selectedCavity.id,false);
};
$('cut-pos').oninput = () => {
  cutState.ratio = Number($('cut-pos').value) / 100;
  $('cut-pos-val').textContent = $('cut-pos').value + '%';
  updateCutGeometry(true);
};
$('cut-flip').onclick = () => {
  cutState.flip *= -1;
  updateCutGeometry(false);
  faceWall();
};
$('cut-pick-ab').onclick = () => {
  selectCavity(null,false);
  cutState.pickingAB = true;
  cutState.mode=0;
  cutState.section=null;
  clearTimeout(cutState.timer);
  $('cutaway-badge').hidden=true;
  $('scale-mode').textContent='选取 A、B · 真实厚度 1∶1';
  cutState.lineWorld=null;
  ++cutState.reqSeq;
  gpu.clearCutWall();
  fitWholeIsland();
  camera.pitch=Math.PI*.49;
  cutState.ptA = null;
  cutState.ptB = null;
  $('cut-status').textContent = '请在三维岛体上依次单击 A、B 两点…';
  redraw();
};
$('cavity-select').onchange = () => {
  if ($('cavity-select').value==='') applyStrataPreset('intact',true);
  else selectCavity($('cavity-select').value);
};

async function request(url) {
  const res = await fetch(url, {signal: AbortSignal.timeout(120000)});
  if (!res.ok) throw Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res;
}

let currentFlow=null, flowSeq=0;
function fillCalendar() {
  $('year').value=query.get('year');
  $('day').value=query.get('day');
  const s=Number(query.get('seconds'));
  $('clock').value=[Math.floor(s/3600),Math.floor(s/60)%60,Math.floor(s)%60].map(v=>String(v).padStart(2,'0')).join(':');
}

async function setDate(next) {
  const seq=++flowSeq;
  const q=new URLSearchParams(next);
  q.set('view',sceneToken);
  try {
    const flow=await (await request('/api/island/terrain3d/flow?'+q)).json();
    if (seq!==flowSeq) return;
    gpu.updateStreamEdges(flow);
    currentFlow=flow;
    if (probeMarker) {
      probeMarker=null;
      $('probe-metrics').hidden=true;
      $('borehole-bars').replaceChildren();
      $('probe-summary').textContent='岛历已更新，单击地表或剖面可重新钻探。';
    }
    for (const k of ['year','day','seconds']) query.set(k,next.get(k));
    const url=new URL(location.href);
    for (const [k,value] of query) url.searchParams.set(k,value);
    history.replaceState(null,'',url);
    $('date-error').hidden=true;
    $('calendar').title=flow.method;
    fillCalendar();
    if (selectedCavity) selectCavity(selectedCavity.id,false);
    if (portalView) loadPortal(portalView.side);
    if (cutState.mode) updateCutGeometry(true);
    syncCrossLinks();
  } catch (e) {
    if (seq!==flowSeq) return;
    fillCalendar();
    $('date-error').textContent='未切换岛历 · '+e.message;
    $('date-error').hidden=false;
  }
}

$('calendar').onsubmit=e=>{
  e.preventDefault();
  if (!sceneToken) return;
  const next=new URLSearchParams(query);
  next.set('year',$('year').value);
  next.set('day',$('day').value);
  next.set('seconds',String($('clock').valueAsNumber/1000));
  setDate(next);
};

async function start() {
  fillCalendar();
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
  if (scene.subsurface_network) await setDate(query);
  scene.chunks.forEach(c => {
    c.center = mul(add(c.min, c.max), 0.5);
    c.radius = norm(sub(c.max, c.min)) * 0.5;
  });
  camera.far = Math.max(500, norm(sub(scene.full_bounds[1], scene.full_bounds[0])));
  buildSidebarLists();
  syncStrataUI();

  $('load').textContent = '正在上传整岛三维贴线三角网与五层实心地质体至 GPU…';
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
  if (params.get('explode') === '1') {
    applyStrataPreset('explode', true);
  }
  if (params.get('structure')==='1') setMagnify(true);
  if (params.has('layer')) isolateLayer(Number(params.get('layer'))-1);
  if (params.has('cavity')) {
    selectCavity(params.get('cavity'));
    if (params.get('section')==='1' && selectedCavity) $('cut-cavity').click();
    else if (selectedCavity?.kind===0 && ['inlet','outlet'].includes(params.get('portal'))) focusPortal(params.get('portal'));
  }
  redraw();
}

start().catch(e => {
  console.error(e);
  $('load').hidden = false;
  $('load').classList.add('error');
  $('load').textContent = '无法打开岛屿地形与地下 3D 透视 · ' + e.message;
});
