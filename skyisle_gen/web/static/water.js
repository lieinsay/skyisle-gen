'use strict';
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const query = new URLSearchParams();
for (const [key, fallback] of Object.entries(
         {run: 'seed42', node: '0', island: '0', year: '0', day: '85', seconds: '27000'}))
  query.set(key, params.get(key) ?? fallback);
$('back').href = '/island.html?' + query;
const number = (n, digits = 2) => new Intl.NumberFormat('zh-CN', {maximumFractionDigits: digits}).format(n);
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const mul = (a, k) => a.map(v => v * k);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => Math.hypot(...a);
const waterClasses = ['其他地表水', '河道流水', '湖盆蓄水', '坡面径流', '小型洼地蓄水'];
const shownClasses = () => waterClasses.reduce((mask, _, id) => mask | (Number($('class-' + id).checked) << id), 0);
const title = {
  flowing: '正在出流',
  stored: '有存水 · 未出流',
  dry: '干通路',
  unknown: '缺测',
  reverse: '泉口倒灌'
};
const lineColors = {
  flowing: '#ffc178',
  stored: '#be946d',
  dry: '#a8b2ad',
  unknown: '#aa9dba',
  reverse: '#d5a7e1'
};
function status(p) {
  if (p.return_m3s == null || p.stock_m3 == null) {
    if (p.return_m3s > 0) return 'flowing';
    if (p.return_m3s < 0) return 'reverse';
    return 'unknown';
  }
  if (p.return_m3s < 0) return 'reverse';
  if (p.return_m3s > 0) return 'flowing';
  return p.stock_m3 > 0 ? 'stored' : 'dry';
}
function metric(id, v, unit, digits = 2) {
  const el = $(id);
  el.replaceChildren(document.createTextNode(
      v == null                                  ? '缺测' :
          v !== 0 && Math.abs(v) < 10 ** -digits ? v.toExponential(2) :
                                                   number(v, digits)));
  el.title = v == null ? '该时刻缺少源读数' : v + ' ' + unit;
  if (v != null) el.append(Object.assign(document.createElement('small'), {textContent: unit}));
}

let scene, sceneToken, gpu, selected = null, probe = null, frame = 0, width = 1, height = 1, basis;
const camera = {
  target: [0, 0, 0],
  yaw: .55,
  pitch: .65,
  distance: 1000,
  far: 1,
  mode: '全岛'
};
const tangent = Math.tan(38 * Math.PI / 360);
const canvas = $('model'), overlay = $('ink'), ink = overlay.getContext('2d');
let hitLines = [];
function updateBasis() {
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw), cp = Math.cos(camera.pitch),
        sp = Math.sin(camera.pitch);
  const right = [cy, 0, -sy], up = [-sy * sp, cp, -cy * sp], back = [sy * cp, sp, cy * cp];
  basis = {right, up, back, eye: add(camera.target, mul(back, camera.distance)), focal: height / (2 * tangent)};
}
function project(p) {
  const d = sub(p, basis.eye), z = -dot(basis.back, d);
  return [width / 2 + dot(basis.right, d) * basis.focal / z, height / 2 - dot(basis.up, d) * basis.focal / z, z];
}
function visible(bounds) {
  const d = sub(bounds.center, basis.eye), z = -dot(d, basis.back), r = bounds.radius;
  const horizontal = tangent * width / height;
  return z + r > 0 && Math.abs(dot(d, basis.right)) <= z * horizontal + r * Math.hypot(1, horizontal) &&
      Math.abs(dot(d, basis.up)) <= z * tangent + r * Math.hypot(1, tangent);
}
function redraw() {
  if (!frame) frame = requestAnimationFrame(draw);
}
function sceneURL() {
  const url = new URLSearchParams(query);
  if (selected) url.set('pipe', selected.id);
  if (camera.mode === '侧视') url.set('view', 'side');
  if (camera.mode === '俯视') url.set('view', 'top');
  history.replaceState(null, '', '?' + url);
}
function fit() {
  camera.target = scene.origin.slice();
  camera.yaw = .48;
  camera.pitch = .64;
  camera.mode = '全岛';
  updateBasis();
  let distance = 20;
  for (const x of [scene.bounds[0][0], scene.bounds[1][0]])
    for (const y of [scene.bounds[0][1], scene.bounds[1][1]])
      for (const z of [scene.bounds[0][2], scene.bounds[1][2]]) {
        const d = sub([x, y, z], camera.target);
        const margin = Math.max(Math.abs(dot(d, basis.right)) * height / width, Math.abs(dot(d, basis.up)));
        distance = Math.max(distance, dot(d, basis.back) + 1.08 * margin / tangent);
      }
  camera.distance = distance;
}
function faceRoute(p) {
  const d = sub(p.spring, p.inlet);
  if (Math.hypot(d[0], d[2]) > .01) camera.yaw = Math.atan2(-d[2], d[0]);
}
function selectPipe(id, focus = true) {
  probe = null;
  $('probe').hidden = true;
  selected = id == null ? null : scene.pipes.find(p => p.id === id) ?? null;
  const p = selected;
  $('detail').hidden = !p;
  $('overview').hidden = !!p;
  $('pipes').value = p ? String(p.id) : '';
  if (p) {
    $('show-pipes').checked = true;
    const s = status(p);
    $('pipe-id').textContent = '通路 ' + p.id;
    $('state').className = 'state ' + s;
    $('state').textContent = title[s];
    metric('stock', p.stock_m3, 'm³', 3);
    metric('flow', p.return_m3s, 'm³/s', 6);
    metric('length', p.length_m, 'm');
    metric('section', p.side_m, 'm');
    $('inlet-name').textContent = p.covered ? '入渗代表点' : '落水口';
    for (const end of ['inlet', 'spring']) {
      $(end + '-id').textContent = '顶点 ' + p[end + '_node'];
      const [x, y, z] = p[end];
      $(end).textContent = 'X ' + number(x) + ' · Y ' + number(y) + ' · Z ' + number(z) + ' m';
      $(end).title = p[end].join(', ') + ' m';
    }
    const before = p.before?.crossings.length, after = p.after?.crossings.length;
    const outletSide = p.return_m3s < 0 ? '倒灌前' : '泉口下游';
    const recharge = p.covered ? '覆盖河床分散入渗，标出登记代表点。' : '';
    $('link-info').textContent = recharge + (after == null ? '缺少当刻地表连通记录。' :
        (before == null ? '' : '落水前 ' + before + ' 条，') + outletSide + ' ' + after + ' 条有向过水边。高亮沿流量最大的连续分支。');
    if (focus) {
      camera.target = mul(add(p.inlet, p.spring), .5);
      faceRoute(p);
      camera.pitch = .31;
      camera.mode = '选中';
      camera.distance = Math.max(30, norm(sub(p.spring, p.inlet)) * 4.5 / Math.min(1, width / height));
    }
  } else if (focus)
    fit();
  gpu?.highlight(p);
  sceneURL();
  redraw();
}
function focusRadius() {
  return Math.max(60, camera.distance * .64, norm(sub(selected.spring, selected.inlet)));
}
function insideFocus(x, z, cut = true) {
  if (!selected) return true;
  const dx = x - camera.target[0], dz = z - camera.target[2], r = focusRadius();
  return dx * dx + dz * dz <= r * r &&
      (!cut || Math.abs(camera.pitch) > .50 || dx * basis.back[0] + dz * basis.back[2] <= r * .07);
}
function setAngle(mode) {
  if (!scene) return;
  camera.mode = mode;
  if (mode === '俯视') camera.pitch = Math.PI / 2;
  if (mode === '侧视') {
    if (selected) faceRoute(selected);
    camera.pitch = .19;
  }
  sceneURL();
  redraw();
}

function createGPU() {
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: true});
  if (!gl) throw Error('浏览器缺少 WebGL 2，无法绘制真实三角网。');
  const vertex = [
    '#version 300 es', 'precision highp float; precision highp int;',
    'layout(location=0) in vec3 position; layout(location=1) in float sourceDepth; layout(location=2) in uint cellClass; layout(location=3) in float belowSpill;',
    'uniform highp usampler2D marked; uniform int layer, rowSize;',
    'uniform vec3 eye, rightAxis, upAxis, backAxis; uniform vec2 lens, clip;',
    'out vec3 pos; out float depth, lakeDepth; flat out uint emphasis, kind;',
    'void main(){pos=position; depth=sourceDepth; lakeDepth=belowSpill; kind=cellClass%16u; emphasis=0u;',
    'if(layer==1){pos.y+=sourceDepth; int c=int(cellClass/16u); emphasis=texelFetch(marked,ivec2(c%rowSize,c/rowSize),0).r;}',
    'vec3 d=pos-eye;float z=-dot(backAxis,d); gl_Position=vec4(dot(rightAxis,d)*lens.x,dot(upAxis,d)*lens.y,clip.x*z+clip.y,z);}'
  ].join('\n');
  const fragment = [
    '#version 300 es', 'precision highp float; precision highp int;',
    'in vec3 pos; in float depth, lakeDepth; flat in uint emphasis, kind; out vec4 color; uniform int classMask;',
    'uniform int layer, hasSelection; uniform float opacity, originY, contour, focusRadius; uniform vec2 elevation, focus, cutDirection;',
    'void main(){vec2 delta=pos.xz-focus;if(hasSelection==1 && (length(delta)>focusRadius || (layer==0 && dot(delta,cutDirection)>focusRadius*.07)))discard;',
    'if(layer==2){color=vec4(.84,.82,.56,.58);return;}',
    'if(layer==1){uint k=lakeDepth>0.?((kind&8u)>0u?2u:4u):(kind&7u);if(depth<=0. || (uint(classMask)&(1u<<k))==0u)discard;',
    'vec3 c=k==1u?vec3(.22,.87,.85):k==2u?vec3(.33,.56,.91):k==4u?vec3(.49,.61,.76):k==3u?vec3(.60,.74,.51):vec3(.70,.73,.74);',
    'float a=(k==3u?.36:k==0u?.50:.94); c*=.86+.14*clamp(sqrt(depth),0.,1.);',
    'if(hasSelection==1){if(emphasis==0u)a*=.45;else{c=mix(c,vec3(1.),.25);a=1.;}} color=vec4(c,a);return;}',
    'vec3 n=normalize(cross(dFdx(pos),dFdy(pos))); if(n.y<0.) n=-n;',
    'float h=clamp((pos.y-elevation.x)/max(elevation.y-elevation.x,1.),0.,1.);',
    'vec3 albedo=mix(vec3(.43,.53,.46),vec3(.85,.84,.69),h); float shade=.52+.67*max(0.,dot(n,normalize(vec3(-.48,.77,-.42))));',
    'float v=(pos.y+originY)/contour;float width=fwidth(v);float dist=abs(fract(v+.5)-.5);',
    'float iso=(1.-smoothstep(.0,max(width*1.15,.004),dist))*(1.-smoothstep(.23,.65,width));',
    'color=vec4(albedo*shade*(1.-.25*iso),opacity);}'
  ].join('\n');
  function shader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    return s;
  }
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, vertex));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const uniform = Object.fromEntries([
    'eye', 'rightAxis', 'upAxis', 'backAxis', 'lens', 'clip', 'layer', 'rowSize', 'marked', 'elevation', 'opacity',
    'originY', 'contour', 'hasSelection', 'focus', 'focusRadius', 'cutDirection', 'classMask'
  ].map(k => [k, gl.getUniformLocation(program, k)]));
  const rowSize = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE));
  gl.uniform1i(uniform.rowSize, rowSize);
  const landVA = gl.createVertexArray(), networkVA = gl.createVertexArray(), wetVA = gl.createVertexArray();
  let pointLoaded = false, waterLoaded = false, positions, wetPoints, wetIds, bodyIds, shore, flags, mask;
  const lakeBounds = new Map();
  function texture(unit, internal, w, h, fmt, type, data) {
    if (h > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw Error('本岛数据超过浏览器纹理尺寸');
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    for (const key of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D, key, gl.NEAREST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, fmt, type, data);
    return tex;
  }
  function land(bytes) {
    const n = scene.points;
    if (bytes.byteLength !== 12 * (n + scene.triangles) + 8 * (scene.coast_edges + scene.channel_edges))
      throw Error('地形索引长度不符');
    positions = new Float32Array(bytes, 0, 3 * n);
    const triangles = new Uint32Array(bytes, positions.byteLength, 3 * scene.triangles);
    const edges = new Uint32Array(bytes, triangles.byteOffset + triangles.byteLength, 2 * scene.coast_edges);
    const channelEdges = new Uint32Array(bytes, edges.byteOffset + edges.byteLength, 2 * scene.channel_edges);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    // 共用床面坐标，各自绑定三角形或线段的索引。D3D11 下在同一 VAO 上切换会把河网画成扇面。
    for (const [va, indices] of [[landVA, triangles], [networkVA, channelEdges]]) {
      gl.bindVertexArray(va);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }
    shore = Array.from(
        edges,
        id =>
            [positions[id * 3] + scene.origin[0], positions[id * 3 + 1] + scene.origin[1],
             positions[id * 3 + 2] + scene.origin[2]]);
    flags = new Uint8Array(rowSize * Math.ceil(scene.cell_count / rowSize));
    mask = texture(1, gl.R8UI, rowSize, flags.length / rowSize, gl.RED_INTEGER, gl.UNSIGNED_BYTE, flags);
    gl.uniform1i(uniform.marked, 1);
    gl.bindVertexArray(null);
    pointLoaded = true;
  }
  function water(bytes) {
    if (bytes.byteLength !== 12 * scene.water_vertices) throw Error('湿面角点长度不符');
    const ids = new Uint32Array(bytes), source = new Float32Array(bytes);
    const vertices = new Float32Array(scene.water_vertices * 6), packed = new Uint32Array(vertices.buffer);
    bodyIds = new Int32Array(scene.water_vertices / 3);
    for (let t = 0; t < bodyIds.length; t++) {
      const at = t * 9, cell = ids[at + 2], feature = ids[at + 5], spill = source[at + 8];
      bodyIds[t] = (feature >>> 4) - 1;
      let bounds;
      if (feature & 8) {
        bounds = lakeBounds.get(bodyIds[t]);
        if (!bounds) {
          bounds = {min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity]};
          lakeBounds.set(bodyIds[t], bounds);
        }
      }
      for (let corner = 0; corner < 3; corner++) {
        const j = at + 3 * corner, k = t * 18 + 6 * corner, v = 3 * ids[j];
        vertices[k] = positions[v];
        vertices[k + 1] = positions[v + 1];
        vertices[k + 2] = positions[v + 2];
        vertices[k + 3] = source[j + 1];
        packed[k + 4] = cell * 16 + (feature & 15);
        vertices[k + 5] = Number.isFinite(spill) ? spill - positions[v + 1] : -1;
        if (bounds && source[j+1]>0 && ((feature & 7)===2 || vertices[k+5]>0)) {
          for (let axis=0; axis<3; axis++) {
            const coord = positions[v+axis] + (axis===1 ? source[j+1] : 0);
            bounds.min[axis] = Math.min(bounds.min[axis], coord);
            bounds.max[axis] = Math.max(bounds.max[axis], coord);
          }
        }
      }
    }
    positions = null;
    wetPoints = vertices;
    wetIds = packed;
    gl.bindVertexArray(wetVA);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 24, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 24, 16);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 24, 20);
    gl.bindVertexArray(null);
    waterLoaded = true;
  }
  function highlight(p) {
    if (!flags) return;
    flags.fill(0);
    if (p)
      for (const branch of [p.before, p.after])
        if (branch)
          for (const cell of branch.cells) flags[cell] = 1;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, mask);
    gl.texSubImage2D(
        gl.TEXTURE_2D, 0, 0, 0, rowSize, flags.length / rowSize, gl.RED_INTEGER, gl.UNSIGNED_BYTE, flags);
  }
  function drawModel() {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!pointLoaded) return;
    const near = Math.max(.15, camera.distance * .001), far = camera.distance + 3 * camera.far;
    gl.uniform2f(uniform.clip, (far + near) / (far - near), -2 * far * near / (far - near));
    gl.uniform2f(uniform.lens, height / width / tangent, 1 / tangent);
    gl.uniform3fv(uniform.eye, sub(basis.eye, scene.origin));
    gl.uniform3fv(uniform.rightAxis, basis.right);
    gl.uniform3fv(uniform.upAxis, basis.up);
    gl.uniform3fv(uniform.backAxis, basis.back);
    gl.uniform2f(uniform.elevation, scene.bounds[0][1] - scene.origin[1], scene.bounds[1][1] - scene.origin[1]);
    gl.uniform1f(uniform.originY, scene.origin[1]);
    gl.uniform1f(uniform.contour, camera.distance > 5000 ? 100 : camera.distance > 1000 ? 25 : 5);
    const opacity = 1 - Number($('alpha').value) / 100;
    gl.uniform1f(uniform.opacity, opacity);
    gl.uniform1i(uniform.hasSelection, selected ? 1 : 0);
    if (selected) {
      gl.uniform2f(uniform.focus, camera.target[0] - scene.origin[0], camera.target[2] - scene.origin[2]);
      gl.uniform1f(uniform.focusRadius, focusRadius());
      const cut = Math.abs(camera.pitch) <= .50;
      gl.uniform2f(uniform.cutDirection, cut ? basis.back[0] : 0, cut ? basis.back[2] : 0);
    }
    const chunks = scene.chunks.filter(visible);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(landVA);
    // Integer vertex shader inputs also need integer defaults on unbound arrays.
    gl.vertexAttribI4ui(2, 0, 0, 0, 0);
    if (opacity > 0) {
      gl.uniform1i(uniform.layer, 0);
      gl.colorMask(false, false, false, false);
      for (const t of chunks) gl.drawElements(gl.TRIANGLES, t.land[1], gl.UNSIGNED_INT, t.land[0] * 4);
      gl.colorMask(true, true, true, true);
      gl.depthMask(false);
      for (const t of chunks) gl.drawElements(gl.TRIANGLES, t.land[1], gl.UNSIGNED_INT, t.land[0] * 4);
    }
    if ($('show-network').checked && scene.channel_edges) {
      // 地形示意线垫在实测水面下面，缩小时仍能从线色辨出当天的水段。
      gl.uniform1i(uniform.layer, 2);
      gl.bindVertexArray(networkVA);
      gl.disable(gl.DEPTH_TEST);
      gl.drawElements(gl.LINES, 2 * scene.channel_edges, gl.UNSIGNED_INT, 0);
      gl.enable(gl.DEPTH_TEST);
    }
    if (waterLoaded && $('show-surface').checked) {
      gl.depthMask(true);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniform1i(uniform.layer, 1);
      gl.uniform1i(uniform.classMask, shownClasses());
      gl.bindVertexArray(wetVA);
      for (const t of chunks)
        if (t.water[1]) gl.drawArrays(gl.TRIANGLES, ...t.water);
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
  }
  function drawShore() {
    if (selected || !shore || Number($('alpha').value) === 100) return;
    ink.strokeStyle = 'rgba(195,211,187,' + (1 - Number($('alpha').value) / 100) * .8 + ')';
    ink.lineWidth = 1;
    ink.beginPath();
    for (let i = 0; i < shore.length; i += 2) {
      const a = project(shore[i]), b = project(shore[i + 1]);
      if (a[2] > 0 && b[2] > 0) {
        ink.moveTo(a[0], a[1]);
        ink.lineTo(b[0], b[1]);
      }
    }
    ink.stroke();
  }
  function probeSurface(x, y) {
    // 先与瓦片包围盒求交，再以 Möller–Trumbore 求湿面交点；水深按同一三角形的重心权重插值。
    if (!waterLoaded) return null;
    const eye = sub(basis.eye, scene.origin);
    const ray =
        add(mul(basis.back, -1),
            add(mul(basis.right, (x - width / 2) / basis.focal), mul(basis.up, (height / 2 - y) / basis.focal)));
    let nearest = Infinity, result = null;
    const classes = shownClasses();
    const [rx, ry, rz] = ray, p = wetPoints;
    for (const chunk of scene.chunks) {
      let low = 0, high = nearest;
      for (let k = 0; k < 3; k++) {
        if (Math.abs(ray[k]) < 1e-12) {
          if (basis.eye[k] < chunk.min[k] || basis.eye[k] > chunk.max[k]) high = -1;
          continue;
        }
        const l = (chunk.min[k] - basis.eye[k]) / ray[k], h = (chunk.max[k] - basis.eye[k]) / ray[k];
        low = Math.max(low, Math.min(l, h));
        high = Math.min(high, Math.max(l, h));
      }
      if (high < low) continue;
      const [start, count] = chunk.water;
      for (let i = 6 * start, last = 6 * (start + count); i < last; i += 18) {
        const h = p[i + 1] + p[i + 3], ax = p[i + 6] - p[i], ay = p[i + 7] + p[i + 9] - h,
              az = p[i + 8] - p[i + 2];
        const bx = p[i + 12] - p[i], by = p[i + 13] + p[i + 15] - h, bz = p[i + 14] - p[i + 2];
        const hx = ry * bz - rz * by, hy = rz * bx - rx * bz, hz = rx * by - ry * bx,
              det = ax * hx + ay * hy + az * hz;
        if (Math.abs(det) < 1e-10) continue;
        const sx = eye[0] - p[i], sy = eye[1] - h, sz = eye[2] - p[i + 2], u = (sx * hx + sy * hy + sz * hz) / det;
        if (u < -1e-9 || u > 1 + 1e-9) continue;
        const qx = sy * az - sz * ay, qy = sz * ax - sx * az, qz = sx * ay - sy * ax,
              v = (rx * qx + ry * qy + rz * qz) / det;
        if (v < -1e-9 || u + v > 1 + 1e-9) continue;
        const t = (bx * qx + by * qy + bz * qz) / det,
              depth = (1 - u - v) * p[i + 3] + u * p[i + 9] + v * p[i + 15];
        if (t <= 0 || t >= nearest || depth <= 0) continue;
        const belowSpill = (1 - u - v) * p[i + 5] + u * p[i + 11] + v * p[i + 17];
        const kind = belowSpill > 0 ? ((wetIds[i + 4] & 8) ? 2 : 4) : wetIds[i + 4] & 7;
        if (!(classes & (1 << kind))) continue;
        const point = add(basis.eye, mul(ray, t));
        if (!insideFocus(point[0], point[2], false)) continue;
        nearest = t;
        result = {point, depth, kind, cell: wetIds[i + 4] >>> 4, body: kind === 2 || kind === 4 ? bodyIds[i / 18] : -1};
      }
    }
    return result;
  }
  return {land, water, lakeBounds, highlight, drawModel, drawShore, probeSurface};
}

function strokePath(points, color, weight, dash = []) {
  if (points.length < 2) return;
  ink.strokeStyle = color;
  ink.lineWidth = weight;
  ink.setLineDash(dash);
  ink.beginPath();
  let started = false;
  for (const p of points) {
    if (p[2] <= .15) {
      started = false;
      continue;
    }
    if (started)
      ink.lineTo(p[0], p[1]);
    else
      ink.moveTo(p[0], p[1]);
    started = true;
  }
  ink.stroke();
  ink.setLineDash([]);
}
function tag(p, label, color, triangle, above) {
  if (p[2] <= 0 || p[0] < 0 || p[0] > width || p[1] < 0 || p[1] > height) return;
  const [x, y] = p;
  ink.fillStyle = color;
  ink.strokeStyle = '#17272a';
  ink.lineWidth = 2;
  ink.beginPath();
  if (triangle) {
    ink.moveTo(x - 6, y - 5);
    ink.lineTo(x + 6, y - 5);
    ink.lineTo(x, y + 5);
    ink.closePath();
  } else
    ink.arc(x, y, 5, 0, Math.PI * 2);
  ink.fill();
  ink.stroke();
  ink.font = '600 13px "Microsoft YaHei",sans-serif';
  const w = ink.measureText(label).width + 22, left = clamp(x - w / 2, 4, width - w - 4);
  const top = clamp(y + (above ? -47 : 20), 4, height - 28);
  strokePath([[x, y, 1], [clamp(x, left + 6, left + w - 6), top + (above ? 26 : 0), 1]], color, 1);
  ink.fillStyle = '#172a2df2';
  ink.strokeStyle = color;
  ink.lineWidth = 1;
  ink.beginPath();
  ink.roundRect(left, top, w, 26, 4);
  ink.fill();
  ink.stroke();
  ink.fillStyle = color;
  ink.textAlign = 'center';
  ink.fillText(label, left + w / 2, top + 18);
}
function drawLines() {
  hitLines = [];
  if (!$('show-pipes').checked) return;
  const projected = new Map();
  for (const p of scene.pipes) {
    if (selected && selected !== p && !insideFocus(p.inlet[0], p.inlet[2]) &&
        !insideFocus(p.spring[0], p.spring[2]))
      continue;
    const a = project(p.inlet), b = project(p.spring);
    if (a[2] <= .15 || b[2] <= .15) continue;
    if (Math.max(a[0], b[0]) < 0 || Math.min(a[0], b[0]) > width || Math.max(a[1], b[1]) < 0 ||
        Math.min(a[1], b[1]) > height)
      continue;
    hitLines.push({p, a, b});
    projected.set(p.id, [a, b]);
    if (p === selected) continue;
    const s = status(p), active = s === 'flowing';
    strokePath(
        [a, b], selected ? 'rgba(222,180,120,.17)' : lineColors[s], active ? 1.8 : 1.2,
        s === 'dry' ? [1, 4] : [4, 4]);
    if (!selected) {
      ink.fillStyle = lineColors[s];
      ink.fillRect(a[0] - 1, a[1] - 1, 2, 2);
    }
  }
  if (!selected) return;
  const [a, b] = projected.get(selected.id) ?? [project(selected.inlet), project(selected.spring)];
  if ($('show-surface').checked) {
    for (const [branch, end] of [[selected.before, selected.inlet], [selected.after, selected.spring]]) {
      const path =
          branch?.crossings.map(v => insideFocus(v[0], v[2], false) ? project(v.slice(0, 3)) : [0, 0, -1]) ?? [];
      if (path.length) strokePath([project(end), ...path], '#81f5e6', 2);
    }
  }
  strokePath([a, b], 'rgba(20,31,28,.93)', 5, [8, 6]);
  strokePath([a, b], '#ffd18d', 3, [8, 6]);
  tag(a, selected.covered ? '入渗代表点' : '落水口', '#ffae8a', true, true);
  tag(b, '返泉口', '#90eee0', false, false);
}
function draw() {
  frame = 0;
  if (!scene || !gpu) return;
  updateBasis();
  gpu.drawModel();
  const ratio = overlay.width / width;
  ink.setTransform(ratio, 0, 0, ratio, 0, 0);
  ink.clearRect(0, 0, width, height);
  gpu.drawShore();
  drawLines();
  if (probe && $('show-surface').checked) tag(project(probe.point), '水面取样', '#b6f6ff', false, true);
  $('cutaway').hidden = !(selected && Math.abs(camera.pitch) <= .50);
  const metres = 95 * camera.distance / basis.focal, base = 10 ** Math.floor(Math.log10(metres));
  const unit = ([5, 2, 1].find(x => x * base <= metres) ?? 1) * base;
  $('scale').style.width = unit * basis.focal / camera.distance + 'px';
  $('scale').textContent = unit >= 1000 ? number(unit / 1000) + ' km' : number(unit) + ' m';
  for (const [id, m] of [['fit', '全岛'], ['top', '俯视'], ['side', '侧视']])
    $(id).setAttribute('aria-pressed', camera.mode === m);
}
function resize() {
  const rect = canvas.getBoundingClientRect(), ratio = Math.min(1.6, window.devicePixelRatio || 1);
  width = Math.max(1, rect.width);
  height = Math.max(1, rect.height);
  for (const el of [canvas, overlay]) {
    el.width = Math.round(width * ratio);
    el.height = Math.round(height * ratio);
  }
  if (scene && !selected && camera.mode === '全岛') fit();
  redraw();
}
new ResizeObserver(resize).observe($('stage'));
function zoom(multiplier) {
  if (!scene) return;
  camera.distance = clamp(camera.distance * multiplier, 8, camera.far * 6);
  redraw();
}
function pick(x, y) {
  let nearest = null, score = 10;
  for (const l of hitLines) {
    const dx = l.b[0] - l.a[0], dy = l.b[1] - l.a[1];
    const t = clamp(((x - l.a[0]) * dx + (y - l.a[1]) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    const distance = Math.hypot(x - l.a[0] - t * dx, y - l.a[1] - t * dy);
    if (distance < score) {
      score = distance;
      nearest = l.p;
    }
  }
  if (nearest) {
    selectPipe(nearest.id);
    return;
  }
  if ($('show-surface').checked) {
    const sample = gpu.probeSurface(x, y);
    if (sample) inspectWater(sample);
  }
}
async function inspectWater(sample) {
  probe = sample;
  redraw();
  $('probe').hidden = false;
  const connected =
      scene.pipes.filter(p => p.before?.cells.includes(sample.cell) || p.after?.cells.includes(sample.cell));
  $('probe-depth').textContent =
      waterClasses[sample.kind] + ' · 水深 ' + shortMetric(sample.depth, 'm') + ' · 水面高程 ' + number(sample.point[1]) + ' m';
  $('probe-flux').textContent = '正在读取单元 ' + sample.cell + ' 的水账…';
  const link = $('probe-link');
  link.hidden = !connected.length;
  if (connected.length) {
    const p = connected.find(p => p === selected) ??
        connected.sort((a, b) => (b.return_m3s ?? 0) - (a.return_m3s ?? 0) || a.id - b.id)[0];
    link.textContent = '沿此水段查看通路 ' + p.id;
    link.onclick = () => selectPipe(p.id);
  }
  try {
    const position = new URLSearchParams({view: sceneToken, cell: sample.cell});
    if (sample.body >= 0) position.set('body', sample.body);
    const r = await (await request('/api/island/water/cell?' + position)).json();
    if (probe !== sample) return;
    if (r.body) $('probe-depth').textContent += '。蓄水体 #' + r.body.id + ' 在溢口以下占 ' +
        shortMetric(r.body.area_m2, 'm²') + '，蓄水 ' + shortMetric(r.body.volume_m3, 'm³') + '。';
    $('probe-flux').textContent = '单元 ' + r.cell + ' 存水 ' + shortMetric(r.volume_m3, 'm³') + '。' +
        r.incoming_faces + ' 条过水边汇入，合计 ' + shortMetric(r.inflow_m3s, 'm³/s') + '，流出 ' +
        shortMetric(r.outflow_m3s, 'm³/s') + '。';
  } catch (e) {
    if (probe === sample) $('probe-flux').textContent = '此单元的地表水账缺测 · ' + e.message;
  }
}
function shortMetric(value, unit) {
  return (value > 0 && value < .001 ? value.toExponential(2) : number(value, 3)) + ' ' + unit;
}
const pointers = new Map();
let dragStart = null, moved = false, panDrag = false;
function pan(dx, dy) {
  updateBasis();
  const metres = camera.distance / basis.focal;
  camera.target = add(camera.target, add(mul(basis.right, -dx * metres), mul(basis.up, dy * metres)));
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
  const prevDistance = pointers.size === 2 ? norm(sub(...pointers.values())) : 0;
  pointers.set(e.pointerId, p);
  if (pointers.size === 2) {
    const d = norm(sub(...pointers.values()));
    pan((p[0] - last[0]) / 2, (p[1] - last[1]) / 2);
    if (d > 0 && prevDistance > 0) zoom(prevDistance / d);
    return;
  }
  if (norm(sub(p, dragStart)) > 3) moved = true;
  if (moved) {
    if (panDrag) {
      pan(p[0] - last[0], p[1] - last[1]);
      return;
    }
    camera.yaw -= (p[0] - last[0]) * .007;
    camera.pitch = clamp(camera.pitch + (p[1] - last[1]) * .007, -1.564, 1.564);
    camera.mode = '自由';
    redraw();
  }
});
canvas.addEventListener('pointerup', e => {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (!moved && !panDrag) {
    const r = canvas.getBoundingClientRect();
    pick(e.clientX - r.left, e.clientY - r.top);
  } else if (!pointers.size && scene)
    sceneURL();
});
canvas.addEventListener('pointercancel', e => {
  pointers.delete(e.pointerId);
  moved = true;
});
canvas.addEventListener('lostpointercapture', e => pointers.delete(e.pointerId));
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  zoom(Math.exp(clamp(e.deltaY, -250, 250) * .0017));
}, {passive: false});
canvas.addEventListener('keydown', e => {
  const d = {ArrowRight: [-.1, 0], ArrowLeft: [.1, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08]}[e.key];
  if (d) {
    e.preventDefault();
    if (!scene) return;
    if (e.shiftKey) {
      pan(d[0] * width, -d[1] * height);
      return;
    }
    camera.yaw += d[0];
    camera.pitch = clamp(camera.pitch + d[1], -1.564, 1.564);
    camera.mode = '自由';
    redraw();
  } else if (e.key === '+' || e.key === '=')
    zoom(.8);
  else if (e.key === '-')
    zoom(1.25);
});
$('closer').onclick = () => zoom(.75);
$('farther').onclick = () => zoom(1.33);
$('fit').onclick = () => {
  if (scene) selectPipe(null);
};
$('top').onclick = () => setAngle('俯视');
$('side').onclick = () => setAngle('侧视');
$('alpha').oninput = () => {
  $('alpha-value').textContent = $('alpha').value + '%';
  redraw();
};
function updateSurface() {
  if (probe && (!$('show-surface').checked || !(shownClasses() & (1 << probe.kind)))) {
    probe = null;
    $('probe').hidden = true;
  }
  redraw();
}
$('show-surface').onchange = updateSurface;
waterClasses.forEach((_, id) => $('class-' + id).onchange = updateSurface);
$('show-network').onchange = redraw;
$('show-pipes').onchange = redraw;
$('pipes').onchange = () => selectPipe($('pipes').value === '' ? null : Number($('pipes').value));
async function request(url) {
  const res = await fetch(url, {signal: AbortSignal.timeout(120000)});
  if (!res.ok) throw Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res;
}
function installScene(next, resetCamera) {
  if (next.format !== 3) throw Error('当前端口仍在运行旧版服务，请打开新版水系调试台。');
  scene = next;
  scene.chunks.forEach(t => {
    t.center = mul(add(t.min, t.max), .5);
    t.radius = norm(sub(t.max, t.min)) * .5;
  });
  camera.far = Math.max(100, norm(sub(...scene.bounds)));
  if (resetCamera) { resize(); fit(); }
}
async function asset(view, part) {
  return (await request('/api/island/water/asset?' + new URLSearchParams({view, part}))).arrayBuffer();
}
async function start() {
  const opening = Number(query.get('seconds')), hh = Math.floor(opening / 3600),
        mm = Math.floor(opening % 3600 / 60), ss = opening % 60;
  const pad = n => String(n).padStart(2, '0');
  $('date').textContent = '第 ' + query.get('year') + ' 年 · 第 ' + query.get('day') + ' 天 ' + pad(hh) + ':' +
      pad(mm) + (ss ? ':' + pad(ss) : '');
  $('place').textContent = query.get('run') + '  /  群 ' + query.get('node') + '  /  岛 ' + query.get('island');
  const version = await fetch('/api/island/water/version', {signal: AbortSignal.timeout(15000)});
  if (!version.ok || (await version.json()).format !== 3)
    throw Error('这个端口仍在运行旧版生成器。请打开新版调试台地址，或重新启动此端口的服务。');
  gpu = createGPU();
  let res = await request('/api/island/water?prepare=1&' + query);
  const started = performance.now();
  let preview = false;
  while (res.status === 202) {
    const task = await res.json();
    $('load').textContent = task.message + ' · 已等 ' + Math.floor((performance.now() - started) / 1000) + ' 秒';
    if (task.bed_view && !preview) {
      const bed = await request('/api/island/water/status?view=' + encodeURIComponent(task.bed_view));
      installScene(await bed.json(), true);
      gpu.land(await asset(task.bed_view, 'terrain'));
      preview = true;
      $('load').classList.add('pending');
      $('counts').textContent = '选定时刻的通路水情正在回放';
      $('provenance').textContent = '已载入成熟床面和地形河网，可平移和缩放。';
      redraw();
    }
    await new Promise(resolve => setTimeout(resolve, 1500));
    res = await request('/api/island/water/status?view=' + encodeURIComponent(task.view));
  }
  sceneToken = res.headers.get('X-Water-View');
  installScene(await res.json(), !preview);
  $('load').textContent = '正在载入地形与湿面三角网…';
  const [land, water] = await Promise.all([preview ? null : asset(sceneToken, 'terrain'), asset(sceneToken, 'surface')]);
  if (land) gpu.land(land);
  gpu.water(water);
  const basins = [...gpu.lakeBounds.values()].filter(b => Number.isFinite(b.min[0]));
  const findLake = $('find-lake');
  findLake.disabled = !basins.length;
  findLake.textContent = basins.length ? '定位湖盆（' + basins.length + ' 处）' : '此刻无达到面积档的湖盆';
  let basinIndex = 0;
  findLake.onclick = () => {
    const basin = basins[basinIndex];
    if (!basin) return;
    selectPipe(null, false);
    $('show-surface').checked = $('class-2').checked = true;
    camera.target = add(scene.origin, mul(add(basin.min, basin.max), .5));
    camera.pitch = .91;
    camera.mode = '湖盆';
    camera.distance = Math.max(30, norm(sub(basin.max, basin.min)) * .85 / (tangent * Math.min(1, width / height)));
    findLake.textContent = '当前湖盆 ' + (basinIndex + 1) + ' / ' + basins.length + ' · 定位下一处';
    basinIndex = (basinIndex + 1) % basins.length;
    sceneURL();
    redraw();
  };
  const options = $('pipes');
  options.replaceChildren(new Option('全岛概览', ''));
  const counts = {};
  for (const p of scene.pipes) {
    const s = status(p);
    counts[s] = (counts[s] || 0) + 1;
    options.add(new Option('通路 ' + p.id + ' · ' + title[s], p.id));
  }
  options.disabled = !scene.pipes.length;
  const unobserved = scene.pipes.length && scene.pipes.every(p => p.return_m3s == null);
  $('counts').textContent = number(scene.pipes.length) + ' 条登记通路 · ' +
      (unobserved ? '当刻返流缺测' : number(counts.flowing || 0) + ' 条确认出流');
  $('key').replaceChildren(...Object.entries(title)
                               .filter(([s]) => s !== 'reverse' || counts[s])
                               .map(([s, label]) => Object.assign(document.createElement('span'), {
                                 className: 'key-item ' + s,
                                 textContent: label + ' ' + (counts[s] || 0)
                               })));
  const flowing =
      scene.pipes.filter(p => p.return_m3s > 0).sort((a, b) => b.return_m3s - a.return_m3s || a.id - b.id);
  $('find').disabled = !flowing.length;
  if (flowing.length)
    $('find').onclick = () => {
      const n = flowing.indexOf(selected);
      selectPipe(flowing[(n + 1) % flowing.length].id);
    };
  else if (!scene.pipes.length) $('find').textContent = '本岛没有登记通路';
  else if (unobserved) $('find').textContent = '缺少当刻返流记录';
  else if (scene.pipes.some(p => p.return_m3s == null)) $('find').textContent = '已测通路此刻均未出流';
  else $('find').textContent = '此刻没有正在出水的通路';
  $('provenance').textContent = scene.source + ' · ' + scene.run;
  const names = {
    moment_m3: '通路存水量',
    moment_return_m3s: '泉口流量',
    moment_stage: '地表水头',
    moment_volume: '地表库存',
    moment_flow: '地表边流量'
  };
  $('missing').textContent =
      scene.missing.length ? '此刻缺测：' + scene.missing.map(k => names[k] ?? k).join('、') : '';
  $('load').hidden = true;
  selectPipe(params.has('pipe') ? Number(params.get('pipe')) : null, !preview || params.has('pipe'));
  if (params.get('view') === 'side') setAngle('侧视');
  if (params.get('view') === 'top') setAngle('俯视');
}
start().catch(e => {
  console.error(e);
  $('load').hidden = false;
  $('load').classList.add('error');
  $('load').textContent = '无法打开水系视图 · ' + e.message;
});
