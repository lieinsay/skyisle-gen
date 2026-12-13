'use strict';
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const query = new URLSearchParams();
for (const [key, fallback] of Object.entries(
         {run: 'seed42', node: '0', island: '0', year: '0', day: '85', seconds: '27000'}))
  query.set(key, params.get(key) ?? fallback);
if (['calendar','analogue'].includes(params.get('mode'))) query.set('mode',params.get('mode'));
$('back').href = '/island.html?' + query;
const terrainSource = {'seed42-terrain-v4': 'terrain-sample-v4', 'seed42-terrain-v3': 'terrain-sample-v3',
                       'seed42-terrain': 'terrain-sample'}[query.get('run')];
if (terrainSource && ['127.0.0.1', 'localhost'].includes(location.hostname)) {
  const terrain = $('terrain-review');
  const terrainPort = terrainSource === 'terrain-sample-v4' || location.port === '8651' ? '8650' : '8648';
  terrain.href = 'http://127.0.0.1:' + terrainPort + '/?' + new URLSearchParams(
      {source: terrainSource, node: query.get('node'), island: query.get('island'), station: 'shore', mode: 'base'});
  terrain.hidden = false;
} else {
  const terrain = $('terrain-review');
  const t3dPort = location.port === '8667' ? '8668' : location.port;
  const hostPrefix = (t3dPort && ['127.0.0.1', 'localhost'].includes(location.hostname))
      ? (location.protocol + '//' + location.hostname + ':' + t3dPort) : '';
  const t3dParams = new URLSearchParams(query);
  t3dParams.delete('mode');
  if (params.has('station')) t3dParams.set('station', params.get('station'));
  terrain.textContent = '岛屿地形与地下 3D 透视 ↗';
  terrain.href = hostPrefix + '/terrain3d.html?' + t3dParams;
  terrain.hidden = false;
}
const number = (n, digits = 2) => new Intl.NumberFormat('zh-CN', {maximumFractionDigits: digits}).format(n);
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const mul = (a, k) => a.map(v => v * k);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => Math.hypot(...a);
const waterClasses = ['其他地表水', '河道流水', '湖盆蓄水', '坡面径流', '小型洼地蓄水'];
const shownClasses = () => waterClasses.reduce((mask, _, id) => mask | (Number($('class-' + id).checked) << id), 0);
const opaqueLand = () => scene?.body3d && !activeCatchment && Number($('alpha').value) === 0;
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
let activeCatchment = 0;
let reviewIndex = -1, bankAbove = false;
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
let hitLines = [], catchmentLabels = [];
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
  const region=scene?.catchments[activeCatchment-1];
  if (region?.number) url.set('catchment', region.number);
  else if (region) url.set('outlet',region.outlet_node);
  else if (activeCatchment===-1) url.set('areas','other');
  if ($('show-minor').checked) url.set('minor','1');
  $('back').href = '/island.html?' + url;
  if (selected) url.set('pipe', selected.id);
  if (camera.mode === '侧视') url.set('view', 'side');
  if (camera.mode === '俯视') url.set('view', 'top');
  if (camera.mode === '流域' && region) url.set('view','region');
  if (scene?.body3d) {
    if (!$('show-surface').checked) url.set('bare','1');
    const terrain = new URL($('terrain-review').href);
    if (reviewIndex >= 0 && !selected && !activeCatchment) {
      url.set('station', String(reviewIndex+1));
      terrain.searchParams.set('station', String(reviewIndex+1));
      if (bankAbove) url.set('above','1');
    } else terrain.searchParams.delete('station');
    $('terrain-review').href = terrain;
  }
  history.replaceState(null, '', '?' + url);
}
function fit() {
  reviewIndex = -1;
  waterProfile.focus(null);
  for (const button of $('review-stations').children) button.setAttribute('aria-pressed', 'false');
  $('bank-tools').hidden = true;
  $('review-reading').textContent = '';
  camera.yaw = .48;
  camera.pitch = .64;
  camera.mode = '全岛';
  fitBounds(scene.bounds);
}
function fitBounds(bounds) {
  camera.target = mul(add(...bounds), .5);
  updateBasis();
  let distance = 20;
  for (const x of [bounds[0][0], bounds[1][0]])
    for (const y of [bounds[0][1], bounds[1][1]])
      for (const z of [bounds[0][2], bounds[1][2]]) {
        const d = sub([x, y, z], camera.target);
        const margin = Math.max(Math.abs(dot(d, basis.right)) * height / width, Math.abs(dot(d, basis.up)));
        distance = Math.max(distance, dot(d, basis.back) + 1.08 * margin / tangent);
      }
  camera.distance = distance;
}
function areaLabel(area) {
  if (area >= 1000000) return number(area/1000000, 3) + ' km²';
  if (area >= 1000) return number(area/10000, 2) + ' 公顷';
  return shortMetric(area, 'm²');
}
function regionState(region) {
  // 同时用于界面与 GPU 的区域状态：其他、小河、待核验、主河。
  if (region.number) return region.major_scale ? 3 : 1;
  return region.channel_rank && region.flowing_edges==null ? 2 : 0;
}
function regionName(region) {
  if (region.number) return region.number + (region.major_scale ? '号主河流域' : '号小河集水区');
  return regionState(region)===2 ? '待核验区域' : '其他';
}
function populateCatchmentOptions() {
  const selector=$('catchments'), options=document.createDocumentFragment();
  options.append(new Option(scene.observed ? '全岛 · '+scene.mainCount+' 个主河流域' : '全岛 · 正在核验河段','0'));
  for (const main of [true,false]) {
    if (!main && !$('show-minor').checked) continue;
    const group=document.createElement('optgroup');
    group.label=main ? '主河流域' : '小河集水区';
    for (const region of scene.catchments) if (region.number && region.major_scale===main)
      group.append(new Option(regionName(region)+' · '+areaLabel(region.area_m2),String(region.id)));
    if (group.children.length) options.append(group);
  }
  options.append(new Option('其他','other'));
  selector.replaceChildren(options);
  selector.disabled=!scene.catchments.length;
  $('minor-total').textContent=scene.observed ? '（'+scene.smallCount+'）' : '';
}
function updateCatchmentPanel() {
  const region = scene.catchments[activeCatchment-1];
  const selector=$('catchments'), pending=$('pending-region');
  if (region && regionState(region)===2) {
    if (!pending) {const option=new Option('所点区域 · 等待水情','pending'); option.id='pending-region'; selector.add(option);}
    selector.value='pending';
  } else {
    pending?.remove();
    selector.value=region && !region.number ? 'other' : activeCatchment===-1 ? 'other' : String(activeCatchment);
  }
  $('focus-catchment').hidden = !region;
  if (activeCatchment===-1) {
    const other=scene.catchments.filter(r=>regionState(r)===0);
    const area=other.reduce((sum,r)=>sum+r.area_m2,0);
    const wet=other.reduce((sum,r)=>sum+(r.wet_area_m2??0),0);
    $('catchment-info').textContent='其他区域合计 '+areaLabel(area)+(scene.observed?'，当刻湿面 '+areaLabel(wet)+'。':'，当刻水面待观测。');
    return;
  }
  if (!region) {
    $('catchment-info').textContent = scene.observed ? '主河按岛内汇水面积和干支流层级识别，未测得河流的地方标为“其他”。' :
      '成熟床面已载入，等待当刻河段过水观测。';
    return;
  }
  const wet = region.wet_area_m2 == null ? '当刻水面待观测' :
    '当刻湿面 ' + areaLabel(region.wet_area_m2) + '（' + number(100*region.wet_area_m2/region.area_m2, 2) + '%）';
  const reason=region.number ? '' : !region.channel_rank ? '此处没有调查河道。' :
    region.flowing_edges==null ? '正在核验河段水情。' : '有地形河路，当刻未测得相通河段过水。';
  $('catchment-info').textContent = reason+(region.number?'汇水面积 ':'所点区域 ')+areaLabel(region.area_m2) + ' · ' + wet +
    '。' + (region.number && region.stream_order ? '出口河网 '+region.stream_order+' 级，最长调查河路 '+
      number(region.longest_channel_m/1000,2)+' km。' : '') + '出口高程 ' + number(region.outlet[1], 1) + ' m。';
  $('focus-catchment').textContent = region.number ? (region.major_scale ? '定位主河流域' : '定位小河集水区') : '定位所点区域';
}
function selectCatchment(id) {
  if (!scene) return;
  if (id && selected) selectPipe(null, false);
  activeCatchment = id===-1 ? -1 : (scene.catchments[id-1]?.id ?? 0);
  const region=scene.catchments[activeCatchment-1];
  if (region?.number && !region.major_scale && !$('show-minor').checked) {
    $('show-minor').checked=true;
    populateCatchmentOptions();
  }
  if (activeCatchment) $('show-catchments').checked = true;
  if (probe && probe.catchment !== activeCatchment) {probe = null; $('probe').hidden = true;}
  updateCatchmentPanel();
  sceneURL();
  redraw();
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
    if (activeCatchment) {activeCatchment = 0; updateCatchmentPanel();}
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
      $(end + '-id').textContent = '顶点 ' + p[end + '_node'] + ' · ' + regionName(scene.catchments[gpu.catchmentOf(p[end+'_node'])-1]);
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

// 仅用完整湿面求实际水面梯度。干端的负水深用于裁边，不能拿来求水面朝向。
// 各分块同一原生顶点只取一份面积加权法线，孤立湿边没有可用梯度时保持水平。
function waterNormals(points, ids, vertices) {
  const sums = new Float32Array(3*points);
  // 以最近干湿共边上真实的湿段比例估计一格内的覆盖率。原生点共用，
  // 仅用于岸带光学抗锯齿，不改变几何、分类、选取和水深查询。
  const coverage = new Float32Array(points).fill(1);
  for (let i=0; i<vertices.length; i+=18) {
    const low = Math.min(vertices[i+3],vertices[i+9],vertices[i+15]);
    if (low<=0) {
      for (let j=i/2; j<i/2+9; j+=3) {
        const d = vertices[2*j+3], id = ids[j];
        coverage[id] = d<=0 ? 0 : Math.min(coverage[id],d/(d-low));
      }
      continue;
    }
    const h = vertices[i+1]+vertices[i+3];
    const ax = vertices[i+6]-vertices[i], az = vertices[i+8]-vertices[i+2], ay = vertices[i+7]+vertices[i+9]-h;
    const bx = vertices[i+12]-vertices[i], bz = vertices[i+14]-vertices[i+2], by = vertices[i+13]+vertices[i+15]-h;
    const y = az*bx-ax*bz, sign = Math.sign(y);
    const x = sign*(ay*bz-az*by), z = sign*(ax*by-ay*bx);
    for (let j=i/2; j<i/2+9; j+=3) {
      const v=3*ids[j];
      sums[v]+=x; sums[v+1]+=Math.abs(y); sums[v+2]+=z;
    }
  }
  const normals = new Float32Array(vertices.length/6*4);
  for (let i=0; i<normals.length; i+=4) {
    const id=ids[i/4*3], v=3*id, x=sums[v], y=sums[v+1], z=sums[v+2];
    normals[i+3]=coverage[id];
    const len=Math.sqrt(x*x+y*y+z*z);
    if (len>0) {
      normals[i]=x/len; normals[i+1]=y/len; normals[i+2]=z/len;
    } else normals[i+1]=1;
  }
  return normals;
}

function createGPU() {
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: true});
  if (!gl) throw Error('浏览器缺少 WebGL 2，无法绘制真实三角网。');
  const vertex = [
    '#version 300 es', 'precision highp float; precision highp int;',
    'layout(location=0) in vec3 position; layout(location=1) in float sourceDepth; layout(location=2) in uint cellClass; layout(location=3) in float belowSpill;',
    'layout(location=4) in uint catchmentTag; uniform highp uint activeBasin; uniform highp usampler2D basinStates; uniform int otherAreas;',
    'layout(location=5) in vec4 waterNormal; out vec4 waterN;',
    'layout(location=6) in vec3 terrainNormal; out vec3 vTerrainN, vTangent;',
    'uniform highp usampler2D marked; uniform int layer, rowSize;',
    'uniform vec3 eye, rightAxis, upAxis, backAxis; uniform vec2 lens, clip;',
    'out vec3 pos; centroid out vec3 membership; centroid out float depth, lakeDepth; flat out uint emphasis, kind, regionTag, tier;',
    'void main(){pos=position; waterN=waterNormal; vTerrainN=terrainNormal; depth=sourceDepth; lakeDepth=belowSpill; kind=cellClass%16u; emphasis=0u;',
    'vec2 slope=-terrainNormal.xz/max(.35,terrainNormal.y); vTangent=vec3(slope,dot(slope,pos.xz));',
    'uint region=catchmentTag/8u; int rid=int(region); uint state=texelFetch(basinStates,ivec2(rid%rowSize,rid/rowSize),0).r;',
    'regionTag=catchmentTag; tier=state; membership=vec3(0.);',
    'membership[layer==1 ? gl_VertexID%3 : 0]=(otherAreas==1 ? state==0u : region==activeBasin) ? 1. : -1.;',
    'if(layer==1){pos.y+=sourceDepth; int c=int(cellClass/16u); emphasis=texelFetch(marked,ivec2(c%rowSize,c/rowSize),0).r;}',
    'vec3 d=pos-eye;float z=-dot(backAxis,d); gl_Position=vec4(dot(rightAxis,d)*lens.x,dot(upAxis,d)*lens.y,clip.x*z+clip.y,z);}'
  ].join('\n');
  const fragment = [
    '#version 300 es', 'precision highp float; precision highp int;',
    'in vec3 pos; centroid in vec3 membership; centroid in float depth, lakeDepth; flat in uint emphasis, kind, regionTag, tier; out vec4 color; uniform int classMask, colorBasins, otherAreas, showMinor; uniform highp uint activeBasin;',
    'in vec3 vTerrainN, vTangent; in vec4 waterN; uniform int layer, hasSelection, solidClasses, bankView; uniform float opacity, originY, contour, focusRadius; uniform vec2 elevation, focus, cutDirection; uniform vec3 eye;',
    'void main(){float change=fwidth(depth);vec3 face=cross(dFdx(pos),dFdy(pos));vec3 n=dot(vTerrainN,vTerrainN)>0.?normalize(vTerrainN):normalize(face);vec2 delta=pos.xz-focus;if(hasSelection==1 && (length(delta)>focusRadius || dot(delta,cutDirection)>focusRadius*.07))discard;',
    'bool filtered=activeBasin!=0u || otherAreas==1; if(layer==2){if(filtered && membership.x<0.)discard; color=vec4(.84,.82,.56,.58);return;}',
    'if(layer==1){uint k=lakeDepth>0.?((kind&8u)>0u?2u:4u):(kind&7u);if(depth<=0. || (uint(classMask)&(1u<<k))==0u)discard;',
    'vec3 w=abs(membership);int corner=w.x>=w.y && w.x>=w.z ? 0 : w.y>=w.z ? 1 : 2; if(filtered && membership[corner]<0.)discard;',
    'vec3 c=k==1u?vec3(.22,.87,.85):k==2u?vec3(.33,.56,.91):k==4u?vec3(.49,.61,.76):k==3u?vec3(.60,.74,.51):vec3(.70,.73,.74);',
    'if(waterN.y>0.)n=normalize(waterN.xyz); vec3 ray=normalize(eye-pos); float path=depth/max(abs(ray.y),.001);',
    'float absorbed=1.-exp(-.42*path);',
    'float reflectance=.04+.96*pow(1.-clamp(abs(dot(ray,n)),0.,1.),5.);',
    'float a=k==3u ? absorbed : mix(reflectance,1.,absorbed);',
    'if(waterN.y<=0. && (k==1u || k==2u || k==4u) && change>0.)a=mix(a,1.,.65*(1.-smoothstep(0.,change,depth)));',
    'if(solidClasses==1)a=k==3u?.36:k==0u?.50:.94;',
    'else if(bankView==1){c=mix(vec3(.32,.59,.59),vec3(.12,.35,.46),absorbed);c=mix(c,vec3(.61,.76,.84),reflectance);a=mix(reflectance,1.,absorbed);}',
    'if(solidClasses==0 && waterN.y>0.)a*=mix(smoothstep(0.,1.,waterN.w),1.,smoothstep(.4,1.2,depth));',
    'a*=smoothstep(0.,clamp(change,.02,.15),depth);if(hasSelection==1){if(emphasis==0u)a*=.45;else c=mix(c,vec3(1.),.25);} color=vec4(c,a);return;}',
    'if(n.y<0.) n=-n;',
    'float h=clamp((pos.y-elevation.x)/max(elevation.y-elevation.x,1.),0.,1.);',
    'vec3 albedo=mix(vec3(.43,.53,.46),vec3(.85,.84,.69),h); float shade=.52+.67*max(0.,dot(n,normalize(vec3(-.48,.77,-.42))));',
    // 与地形台一样，用顶点切平面修正等高线的线性内插误差，旧缓存无梯度时为零。
    'float corr=.5*(dot(vTangent.xy,pos.xz)-vTangent.z);',
    'float v=(pos.y+originY)/contour+.05*tanh(corr/(.05*contour));float width=fwidth(v);float dist=abs(fract(v+.5)-.5);',
    'float iso=(1.-smoothstep(.0,max(width*1.15,.004),dist))*(1.-smoothstep(.23,.65,width));',
    'const vec3 palette[8]=vec3[8](vec3(.84,.62,.26),vec3(.42,.68,.36),vec3(.78,.41,.60),vec3(.82,.44,.28),vec3(.28,.67,.59),vec3(.69,.68,.32),vec3(.32,.58,.84),vec3(.62,.45,.76));',
    'float a=opacity;if(filtered){if(membership.x>0.){vec3 tint=tier==3u?vec3(.98,.68,.29):tier==1u?vec3(.63,.84,.51):vec3(.76,.72,.65);albedo=mix(albedo,tint,.68);a=max(a,.52);}else{if(a==0.)discard;albedo=vec3(dot(albedo,vec3(.30,.59,.11))*.68);a*=.64;}}',
    'else if(colorBasins==1 && (tier==3u || (tier==1u && showMinor==1)))albedo=mix(albedo,palette[int(regionTag%8u)],tier==3u?.77:.46);',
    'color=vec4(albedo*shade*(bankView==1 ? 1. : 1.-mix(.08,.25,smoothstep(300.,1400.,length(eye-pos)))*iso),a);}'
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
    'eye', 'rightAxis', 'upAxis', 'backAxis', 'lens', 'clip', 'layer', 'rowSize', 'marked', 'elevation', 'opacity', 'bankView',
    'originY', 'contour', 'hasSelection', 'focus', 'focusRadius', 'cutDirection', 'classMask', 'solidClasses', 'colorBasins', 'activeBasin', 'basinStates', 'otherAreas', 'showMinor'
  ].map(k => [k, gl.getUniformLocation(program, k)]));
  const rowSize = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE));
  gl.uniform1i(uniform.rowSize, rowSize);
  const landVA = gl.createVertexArray(), networkVA = gl.createVertexArray(), wetVA = gl.createVertexArray();
  let pointLoaded = false, waterLoaded = false, positions, triangles, owners, catchmentTags, wetTags, landRanges, catchmentBounds, labelPoints;
  let wetPoints, wetIds, bodyIds, shore, flags, mask, basinStates;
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
  function updateCatchmentStates() {
    const rows=Math.ceil((scene.catchments.length+1)/rowSize);
    const states=new Uint8Array(rowSize*rows);
    for (const r of scene.catchments) states[r.id]=regionState(r);
    if (!basinStates) basinStates=texture(2,gl.R8UI,rowSize,rows,gl.RED_INTEGER,gl.UNSIGNED_BYTE,states);
    else {
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,basinStates);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,rowSize,rows,gl.RED_INTEGER,gl.UNSIGNED_BYTE,states);
    }
    gl.uniform1i(uniform.basinStates,2);
  }
  function land(bytes) {
    const n = scene.points;
    const packedNormals = scene.terrain_normals === 'snorm8x3';
    if (bytes.byteLength !== (packedNormals ? 19 : 16) * n + 12 * scene.triangles + 8 * (scene.coast_edges + scene.channel_edges))
      throw Error('地形索引长度不符');
    positions = new Float32Array(bytes, 0, 3 * n);
    triangles = new Uint32Array(bytes, positions.byteLength, 3 * scene.triangles);
    const edges = new Uint32Array(bytes, triangles.byteOffset + triangles.byteLength, 2 * scene.coast_edges);
    const channelEdges = new Uint32Array(bytes, edges.byteOffset + edges.byteLength, 2 * scene.channel_edges);
    owners = new Uint32Array(bytes, channelEdges.byteOffset + channelEdges.byteLength, n);
    const sourceNormals = packedNormals ? new Int8Array(bytes, owners.byteOffset + owners.byteLength, 3*n) : null;
    const terrain = buildCatchmentTerrain(positions, owners, triangles, scene.chunks, scene.catchments, sourceNormals);
    landRanges = terrain.ranges;
    catchmentBounds = terrain.bounds;
    labelPoints = Array.from(terrain.labelVertices, v =>
      [positions[3*v]+scene.origin[0],positions[3*v+1]+scene.origin[1],positions[3*v+2]+scene.origin[2]]);
    catchmentTags = terrain.tags.subarray(0,n);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, terrain.points, gl.STATIC_DRAW);
    const tagBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, tagBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, terrain.tags, gl.STATIC_DRAW);
    const normalBuffer = packedNormals ? gl.createBuffer() : null;
    if (normalBuffer) {
      gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, terrain.normals, gl.STATIC_DRAW);
    }
    // 共用床面坐标，各自绑定三角形或线段的索引。D3D11 下在同一 VAO 上切换会把河网画成扇面。
    for (const [va, indices] of [[landVA, terrain.indices], [networkVA, channelEdges]]) {
      gl.bindVertexArray(va);
      gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, tagBuffer);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, 0, 0);
      if (normalBuffer) {
        gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
        gl.enableVertexAttribArray(6);
        gl.vertexAttribPointer(6, 3, gl.BYTE, true, 0, 0);
      }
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
    updateCatchmentStates();
    gl.bindVertexArray(null);
    pointLoaded = true;
  }
  function water(bytes) {
    if (bytes.byteLength !== 12 * (scene.water_vertices+scene.split_shores)) throw Error('湿面角点或湖口长度不符');
    const ids = new Uint32Array(bytes), source = new Float32Array(bytes);
    const vertices = new Float32Array(scene.water_vertices * 6), packed = new Uint32Array(vertices.buffer);
    wetTags = new Uint32Array(scene.water_vertices);
    bodyIds = new Int32Array(scene.water_vertices / 3);
    for (let t = 0; t < bodyIds.length; t++) {
      const at = t * 9, cell = ids[at + 2], feature = ids[at + 5], shore = ids[at + 8];
      if (shore!==0xffffffff && shore>=scene.split_shores) throw Error('湖口角点索引超出范围');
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
        wetTags[t*3+corner] = catchmentTags[ids[j]];
        vertices[k] = positions[v];
        vertices[k + 1] = positions[v + 1];
        vertices[k + 2] = positions[v + 2];
        vertices[k + 3] = source[j + 1];
        packed[k + 4] = cell * 16 + (feature & 15);
        vertices[k + 5] = shore===0xffffffff ? -1 : source[3*scene.water_vertices+3*shore+corner];
        if (bounds && source[j+1]>0 && ((feature & 7)===2 || vertices[k+5]>0)) {
          for (let axis=0; axis<3; axis++) {
            const coord = positions[v+axis] + (axis===1 ? source[j+1] : 0);
            bounds.min[axis] = Math.min(bounds.min[axis], coord);
            bounds.max[axis] = Math.max(bounds.max[axis], coord);
          }
        }
      }
    }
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
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, wetTags, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, 0, 0);
    if (scene.body3d) {
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, waterNormals(scene.points, ids, vertices), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(5);
      gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 16, 0);
    }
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
    gl.uniform1ui(uniform.activeBasin, Math.max(0,activeCatchment));
    gl.uniform1i(uniform.otherAreas, activeCatchment===-1 ? 1 : 0);
    gl.uniform1i(uniform.colorBasins, $('show-catchments').checked ? 1 : 0);
    gl.uniform1i(uniform.showMinor, $('show-minor').checked ? 1 : 0);
    gl.uniform1i(uniform.hasSelection, selected ? 1 : 0);
    gl.uniform1i(uniform.bankView, Number(!!stationCamera(scene.review_points?.[reviewIndex]) && !selected && !activeCatchment));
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
    if (opacity > 0 || activeCatchment) {
      const ranges = chunks.map(t => landRanges.get(t.land[0]));
      gl.uniform1i(uniform.layer, 0);
      gl.colorMask(false, false, false, false);
      for (const [start,count] of ranges) gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, start*4);
      gl.colorMask(true, true, true, true);
      gl.depthMask(false);
      for (const [start,count] of ranges) gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, start*4);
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
      // 实体地形保留遮挡。只有透视或单独检查流域时才透过前景查看水面。
      if (!opaqueLand()) gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniform1i(uniform.layer, 1);
      gl.uniform1i(uniform.classMask, shownClasses());
      gl.uniform1i(uniform.solidClasses, Number($('solid-classes').checked));
      gl.bindVertexArray(wetVA);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(-1.0, -1.0);
      for (const t of chunks)
        if (t.water[1]) gl.drawArrays(gl.TRIANGLES, ...t.water);
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    gl.depthMask(true);
    gl.bindVertexArray(null);
  }
  function drawShore() {
    if (selected || !shore || Number($('alpha').value) === 100 || (scene.body3d && reviewIndex>=0)) return;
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
  function probeMesh(x, y, water) {
    const ray = add(mul(basis.back, -1),
        add(mul(basis.right, (x - width / 2) / basis.focal), mul(basis.up, (height / 2 - y) / basis.focal)));
    return castMesh(basis.eye, ray, water);
  }
  // 相机站脚和鼠标取样均与源三角面求交。重心权重最大的角拥有此处的控制面积。
  function castMesh(origin, ray, water) {
    if (!pointLoaded || (water && !waterLoaded)) return null;
    const eye = sub(origin, scene.origin);
    let nearest = Infinity, result = null;
    const classes = shownClasses();
    const [rx, ry, rz] = ray, p = water ? wetPoints : positions;
    for (const chunk of scene.chunks) {
      let low = 0, high = nearest;
      for (let k = 0; k < 3; k++) {
        if (Math.abs(ray[k]) < 1e-12) {
          if (origin[k] < chunk.min[k] || origin[k] > chunk.max[k]) high = -1;
          continue;
        }
        const l = (chunk.min[k] - origin[k]) / ray[k], h = (chunk.max[k] - origin[k]) / ray[k];
        low = Math.max(low, Math.min(l, h));
        high = Math.min(high, Math.max(l, h));
      }
      if (high < low) continue;
      const [start, count] = water ? chunk.water : chunk.land;
      for (let i = start, last = start + count; i < last; i += 3) {
        const a = water ? 6*i : 3*triangles[i], b = water ? a+6 : 3*triangles[i+1], c = water ? b+6 : 3*triangles[i+2];
        const h = p[a+1] + (water ? p[a+3] : 0);
        const ax = p[b]-p[a], ay = p[b+1]+(water ? p[b+3] : 0)-h, az = p[b+2]-p[a+2];
        const bx = p[c]-p[a], by = p[c+1]+(water ? p[c+3] : 0)-h, bz = p[c+2]-p[a+2];
        const hx = ry * bz - rz * by, hy = rz * bx - rx * bz, hz = rx * by - ry * bx,
              det = ax * hx + ay * hy + az * hz;
        if (Math.abs(det) < 1e-10) continue;
        const sx = eye[0] - p[a], sy = eye[1] - h, sz = eye[2] - p[a+2], u = (sx * hx + sy * hy + sz * hz) / det;
        if (u < -1e-9 || u > 1 + 1e-9) continue;
        const qx = sy * az - sz * ay, qy = sz * ax - sx * az, qz = sx * ay - sy * ax,
              v = (rx * qx + ry * qy + rz * qz) / det;
        if (v < -1e-9 || u + v > 1 + 1e-9) continue;
        const t = (bx * qx + by * qy + bz * qz) / det;
        if (t <= 0 || t >= nearest) continue;
        const w=1-u-v, corner=w>=u && w>=v ? 0 : u>=v ? 1 : 2;
        const catchment = water ? wetTags[i+corner] >>> 3 : owners[triangles[i+corner]];
        const point = add(origin, mul(ray, t));
        if (!insideFocus(point[0], point[2])) continue;
        if (water) {
          const depth = w*p[a+3]+u*p[b+3]+v*p[c+3];
          if (depth<=0 || (activeCatchment>0 && catchment!==activeCatchment) ||
              (activeCatchment===-1 && regionState(scene.catchments[catchment-1])!==0)) continue;
          const feature = wetIds[a+4];
          const kind = w*p[a+5]+u*p[b+5]+v*p[c+5]>0 ? ((feature & 8) ? 2 : 4) : feature & 7;
          if (!(classes & (1 << kind))) continue;
          result = {point, depth, kind, catchment, cell: feature >>> 4, body: kind===2 || kind===4 ? bodyIds[i/3] : -1};
        } else result = {point, catchment};
        nearest = t;
      }
    }
    return result;
  }
  return {land, water, lakeBounds, highlight, drawModel, drawShore, updateCatchmentStates,
    bedAt: (x,z) => castMesh([x, scene.bounds[1][1]+1, z], [0,-1,0], false)?.point[1],
    probeSurface: (x,y) => probeMesh(x,y,true), probeLand: (x,y) => probeMesh(x,y,false),
    labelAt: id => labelPoints?.[id], catchmentOf: v => owners[v],
    boundsOf: id => catchmentBounds?.[id]?.map(p => add(p,scene.origin))};
}

function drawCatchmentLabels() {
  catchmentLabels=[];
  if (!$('show-catchments').checked || selected || activeCatchment===-1 || (!activeCatchment && Number($('alpha').value)===100)) return;
  ink.save();
  ink.font='600 13px "Microsoft YaHei",sans-serif';
  ink.textAlign='center'; ink.lineWidth=3;
  ink.strokeStyle='#1b2927'; ink.fillStyle='#fff2d5';
  const regions=activeCatchment ? [scene.catchments[activeCatchment-1]] : scene.catchments;
  for (const region of regions) {
    if (!activeCatchment && (!region.number || (!region.major_scale && !$('show-minor').checked))) continue;
    const anchor=gpu.labelAt(region.id);
    if (!anchor) continue;
    const [x,y,z]=project(anchor);
    if (z<=0 || x<45 || x>width-45 || y<54 || y>height-28) continue;
    const label=regionName(region), half=ink.measureText(label).width/2+6;
    if (!activeCatchment && region.area_m2*(basis.focal/z)**2*Math.abs(Math.sin(camera.pitch)) < 4*half*22) continue;
    const labelY=[y,y-25,y+25].find(at=>at>=54 && at<=height-28 &&
      !catchmentLabels.some(p=>Math.abs(x-p.x)<half+p.half && Math.abs(at-p.y)<24));
    if (labelY===undefined) continue;
    if (labelY!==y) strokePath([[x,y,z],[x,labelY-4,z]],'#e4d6b3',1);
    ink.strokeStyle='#1b2927'; ink.lineWidth=3;
    ink.strokeText(label,x,labelY); ink.fillText(label,x,labelY);
    catchmentLabels.push({x,y:labelY,half,id:region.id});
    if (catchmentLabels.length===10) break;
  }
  ink.restore();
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
function drawProbe() {
  const tip = $('water-tip');
  tip.hidden = true;
  if (!probe || !$('show-surface').checked || !insideFocus(probe.point[0],probe.point[2])) return;
  const [x,y,z] = project(probe.point);
  if (z <= 0 || x < 0 || x > width || y < 0 || y > height) return;
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const left = clamp(x - w/2, 4, width - w - 4);
  const top = y >= h + 26 ? y - h - 21 : y + 21;
  tip.style.left = left + 'px';
  tip.style.top = top + 'px';
  strokePath([[x,y,z],[clamp(x, left+6, left+w-6), top < y ? top+h : top, z]], '#b6f6ff', 1.5);
  ink.beginPath();
  ink.arc(x, y, 4, 0, 2*Math.PI);
  ink.fillStyle = '#b6f6ff';
  ink.fill();
  ink.strokeStyle = '#172a2d';
  ink.stroke();
}
$('close-tip').onclick = () => {
  probe = null;
  $('probe').hidden = $('water-tip').hidden = true;
  canvas.focus({preventScroll:true});
  redraw();
};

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
  drawCatchmentLabels();
  waterProfile.overlay();
  if (activeCatchment>0) {
    const region=scene.catchments[activeCatchment-1];
    tag(project(region.outlet), region.number ? regionName(region)+'出口' : '所点区域排水出口', '#ffca77', false, true);
  }
  drawProbe();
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
  const label=catchmentLabels.find(p=>Math.abs(x-p.x)<p.half && y>=p.y-15 && y<=p.y+3);
  if (label && label.id!==activeCatchment) {selectCatchment(label.id); return;}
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
  let ground = null;
  if ($('show-surface').checked) {
    const sample = gpu.probeSurface(x, y);
    if (sample && opaqueLand()) ground = gpu.probeLand(x, y);
    if (sample && (!ground || norm(sub(sample.point,basis.eye)) <= norm(sub(ground.point,basis.eye)))) {
      if (!selected && !(scene.body3d && reviewIndex>=0)) selectCatchment(sample.catchment);
      inspectWater(sample);
      return;
    }
  }
  ground ??= gpu.probeLand(x, y);
  if (ground) selectCatchment(ground.catchment);
}
async function inspectWater(sample) {
  probe = sample;
  $('tip-depth').textContent = '水深 ' + shortMetric(sample.depth, 'm');
  waterProfile.focus(sample.point);
  redraw();
  $('probe').hidden = false;
  const connected =
      scene.pipes.filter(p => p.before?.cells.includes(sample.cell) || p.after?.cells.includes(sample.cell));
  $('probe-depth').textContent =
      regionName(scene.catchments[sample.catchment-1])+' · '+waterClasses[sample.kind] + ' · 水深 ' + shortMetric(sample.depth, 'm') + ' · 水面高程 ' + number(sample.point[1]) + ' m';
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
  if (waterProfile.down(e)) return;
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
  if (waterProfile.move(e)) return;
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
  if (waterProfile.up(e) || !pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (!moved && !panDrag) {
    const r = canvas.getBoundingClientRect();
    pick(e.clientX - r.left, e.clientY - r.top);
  } else if (!pointers.size && scene)
    sceneURL();
});
canvas.addEventListener('pointercancel', e => {
  waterProfile.cancel();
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
  if (scene) {selectCatchment(0); selectPipe(null);}
};
$('top').onclick = () => setAngle('俯视');
$('side').onclick = () => setAngle('侧视');
$('alpha').oninput = () => {
  $('alpha-value').textContent = $('alpha').value + '%';
  redraw();
};
function updateSurface() {
  if (scene?.body3d) {
    $('bare-bed').textContent = $('show-surface').checked ? '看裸床' : '看实水';
    sceneURL();
  }
  $('all-water').hidden = $('show-surface').checked && shownClasses() === (1 << waterClasses.length)-1;
  if (probe && (!$('show-surface').checked || !(shownClasses() & (1 << probe.kind)))) {
    probe = null;
    $('probe').hidden = true;
  }
  redraw();
}
$('show-surface').onchange = updateSurface;
$('bare-bed').onclick = () => {
  $('show-surface').checked = !$('show-surface').checked;
  updateSurface();
};
$('bank-view').onclick = () => focusStation(reviewIndex);
$('bank-above').onclick = () => focusStation(reviewIndex, true);
$('all-water').onclick = () => {
  $('show-surface').checked=true;
  waterClasses.forEach((_,i) => $('class-'+i).checked=true);
  updateSurface();
};
$('catchments').onchange = () => selectCatchment($('catchments').value==='other' ? -1 : Number($('catchments').value));
$('show-minor').onchange = () => {
  if (!scene) return;
  const region=scene.catchments[activeCatchment-1];
  if (!$('show-minor').checked && region?.number && !region.major_scale) selectCatchment(0);
  populateCatchmentOptions(); updateCatchmentPanel(); sceneURL(); redraw();
};
$('show-catchments').onchange = () => {
  if (!$('show-catchments').checked && activeCatchment) selectCatchment(0);
  else redraw();
};
function focusCatchment() {
  const bounds = gpu?.boundsOf(activeCatchment);
  if (!activeCatchment || !bounds) return;
  camera.mode='流域';
  fitBounds(bounds);
  sceneURL();
  redraw();
}
$('focus-catchment').onclick = focusCatchment;
waterClasses.forEach((_, id) => $('class-' + id).onchange = updateSurface);
$('solid-classes').onchange = redraw;
$('show-network').onchange = redraw;
$('show-pipes').onchange = redraw;
$('pipes').onchange = () => selectPipe($('pipes').value === '' ? null : Number($('pipes').value));
async function request(url) {
  const res = await fetch(url, {signal: AbortSignal.timeout(120000)});
  if (!res.ok) throw Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res;
}
function installScene(next, resetCamera) {
  if (next.format !== 8) throw Error('当前端口仍在运行旧版服务，请打开新版水系调试台。');
  scene = next;
  waterProfile.install();
  if (scene.body3d) {
    waterClasses[3] = $('class-3-name').textContent = '暴雨山溪';
    $('wet-note').textContent = '连通水域内有一处深达 8 厘米即保留整片水面，岸线取实床与水面的交线。浅雨洼与坡面湿痕由游戏地表材质表现。';
    if (resetCamera) $('show-surface').checked = params.get('bare') !== '1';
    if (scene.survey) showWaterSurvey(scene.survey, true);
    if (reviewIndex >= 0) showStationReading(scene.review_points[reviewIndex]);
  }
  $('review').hidden = !scene.review_points?.length;
  $('review-stations').replaceChildren(...(scene.review_points ?? []).map((point, index) => {
    const button = document.createElement('button');
    button.textContent = point.name;
    button.setAttribute('aria-pressed', String(index===reviewIndex));
    button.onclick = () => focusStation(index);
    return button;
  }));
  scene.numberedCount=scene.catchments.filter(r=>r.number).length;
  scene.mainCount=scene.catchments.filter(r=>r.number && r.major_scale).length;
  scene.smallCount=scene.numberedCount-scene.mainCount;
  scene.observed=scene.catchments.some(r=>r.flowing_edges!=null);
  if (resetCamera) {
    $('show-minor').checked=params.get('minor')==='1';
    const requested=Number(params.get('catchment'));
    const numbered=requested>0 && scene.catchments.find(r=>r.channel_rank===requested);
    const outlet=params.has('outlet') && scene.catchments.find(r=>r.outlet_node===Number(params.get('outlet')));
    // 兼容曾按所有网格出口编号的链接，例如旧 342 号现在指向同一片无编号坡面。
    activeCatchment=numbered?.id ?? outlet?.id ?? scene.catchments[requested-1]?.id ?? (params.get('areas')==='other' ? -1 : 0);
  }
  const picked=scene.catchments[activeCatchment-1];
  if ((picked?.number && !picked.major_scale) || (scene.smallCount && !scene.mainCount)) $('show-minor').checked=true;
  populateCatchmentOptions();
  updateCatchmentPanel();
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
function restoreRequestedView() {
  if (params.has('station') && scene.review_points?.length) {
    focusStation(Number(params.get('station')) - 1, params.get('above') === '1');
    return;
  }
  if (params.get('view') === 'side') setAngle('侧视');
  if (params.get('view') === 'top') setAngle('俯视');
  if (params.get('view') === 'region' && activeCatchment) focusCatchment();
}
function showStationReading(p) {
  const depth = p.depth_m == null ? '水情载入中' : '水深 ' + number(p.depth_m, 3) + ' 米';
  $('review-reading').textContent = p.name + ' · X ' + number(p.x) + '，Z ' + number(p.z) + ' · 床高 ' + number(p.bed_m,3) + ' 米 · ' + depth;
}
// 有登记相机时严格复用。其余验收点用游戏的落脚偏移，在实绘床面上测站脚和视线净空。
const stationViews = new WeakMap();
function stationCamera(p) {
  if (!scene.body3d || !p || p.bank_camera || !p.standing_offset_m) return p?.bank_camera;
  if (stationViews.has(p)) return stationViews.get(p);
  const [dx,dz] = p.standing_offset_m;
  if (!(Math.hypot(dx,dz) > 0)) return null;
  const bed = gpu.bedAt(p.x+dx, p.z+dz);
  if (bed == null) return null;
  const target = [p.x, p.bed_m + (p.depth_m ?? 0) + .35, p.z];
  let eyeY = Math.max(bed + 1.65, target[1] + .35);
  for (let i=1; i<8; ++i) {
    const t = i/8, y = gpu.bedAt(p.x+dx*t, p.z+dz*t);
    if (y != null) eyeY = Math.max(eyeY, target[1] + (y+.2-target[1])/t);
  }
  const view = {eye:[p.x+dx,eyeY,p.z+dz],target};
  stationViews.set(p,view);
  return view;
}
function focusStation(index, above = false) {
  const p = scene.review_points?.[index];
  if (!p) return;
  selectPipe(null, false);
  if (scene.body3d) selectCatchment(0);
  reviewIndex = index;
  waterProfile.focus([p.x, p.bed_m, p.z]);
  const view = stationCamera(p);
  bankAbove = above && !!view;
  for (const [i, button] of Array.from($('review-stations').children).entries())
    button.setAttribute('aria-pressed', String(i===index));
  $('bank-above').setAttribute('aria-pressed', String(bankAbove));
  $('bank-view').setAttribute('aria-pressed', String(!bankAbove));
  $('bank-tools').hidden = !view;
  camera.target = [p.x, p.bed_m, p.z];
  camera.distance = p.span_m / (2 * tangent * Math.min(1, width / height));
  camera.pitch = .82;
  camera.mode = '验收点';
  if (scene.body3d) {
    $('show-network').checked = $('show-pipes').checked = $('show-catchments').checked = $('solid-classes').checked = false;
    $('alpha').value = '0';
    $('alpha-value').textContent = '0%';
    waterClasses.forEach((_, i) => $('class-'+i).checked = true);
    if (view && !above) {
      camera.target = [...view.target];
      const back = sub(view.eye, camera.target);
      camera.distance = norm(back);
      camera.yaw = Math.atan2(back[0], back[2]);
      camera.pitch = Math.asin(back[1]/camera.distance);
    }
    updateSurface();
  }
  if (p.reference_camera) {
    const fixed=p.reference_camera;
    selectCatchment(0);
    camera.target=[p.x,fixed.level_m,p.z];
    camera.yaw=fixed.yaw;
    camera.pitch=fixed.pitch;
    camera.distance=fixed.distance_m*Math.max(1,fixed.aspect/(width/height));
    $('show-network').checked=$('show-surface').checked=$('solid-classes').checked=true;
    $('show-pipes').checked=false;
    if (Number.isFinite(fixed.terrain_transparency_pct)) {
      $('alpha').value=String(fixed.terrain_transparency_pct);
      $('alpha-value').textContent=$('alpha').value+'%';
    }
    for (let i=0;i<waterClasses.length;i++) $('class-'+i).checked=true;
    updateSurface();
  }
  showStationReading(p);
  const url = new URL(location.href);
  url.searchParams.set('station', String(index+1));
  history.replaceState(null, '', url);
  redraw();
}
async function start() {
  const opening = Number(query.get('seconds')), hh = Math.floor(opening / 3600),
        mm = Math.floor(opening % 3600 / 60), ss = opening % 60;
  const pad = n => String(n).padStart(2, '0');
  $('date').textContent = '第 ' + query.get('year') + ' 年 · 第 ' + query.get('day') + ' 天 ' + pad(hh) + ':' +
      pad(mm) + (ss ? ':' + pad(ss) : '');
  if (query.get('mode')==='calendar') $('date').textContent += ' · 当日估算';
  if (query.get('mode')==='analogue') $('date').textContent += ' · 相似实测日预览';
  $('place').textContent = query.get('run') + '  /  群 ' + query.get('node') + '  /  岛 ' + query.get('island');
  setupWaterCalendar(query).catch(() => { $('water-calendar').hidden = true; });
  const version = await fetch('/api/island/water/version', {signal: AbortSignal.timeout(15000)});
  if (!version.ok || (await version.json()).format !== 8)
    throw Error('这个端口仍在运行旧版生成器。请打开新版调试台地址，或重新启动此端口的服务。');
  gpu = createGPU();
  const viewQuery = new URLSearchParams(query);
  if (query.get('mode')==='analogue') {
    const estimate = await (await request('/api/island/water/analogue?'+query)).json();
    const reading = $('calendar-reading');
    const volume = new Intl.NumberFormat('zh-CN',{notation:'compact',maximumSignificantDigits:2}).format(estimate.estimated_surface_m3);
    reading.textContent = '所选时刻估算全岛地表存水约 '+volume+' m³。图上水深、湖盆和地下水读数来自相似的实测日，第 0 年第 '+
        estimate.reference.day+' 天 00:00。'+(estimate.outside?'所选日期的前期来水超出参考范围。':'');
    reading.hidden = false;
    viewQuery.delete('mode');
    for (const [k,v] of Object.entries(estimate.reference)) viewQuery.set(k,v);
  } else if (query.get('mode')==='calendar') {
    $('calendar-reading').textContent = '正在用所选日期的天气细算，午夜的地表存水和泉水库存来自参考日。';
    $('calendar-reading').hidden = false;
  }
  let res = await request('/api/island/water?prepare=1&' + viewQuery);
  const started = performance.now();
  let preview = false;
  while (res.status === 202) {
    const task = await res.json();
    const elapsed = Math.floor((performance.now() - started) / 1000);
    $('load').textContent = task.phase === 'queued' && task.ahead ? '排队中，前面还有 ' + task.ahead + ' 项 · 已等 ' + elapsed + ' 秒' :
        task.message + ' · 已用 ' + elapsed + ' 秒' +
        (task.last_update_seconds >= 10 ? '，上次进度在 ' + task.last_update_seconds + ' 秒前' : '');
    if (task.bed_view && !preview) {
      const bed = await request('/api/island/water/status?view=' + encodeURIComponent(task.bed_view));
      installScene(await bed.json(), true);
      gpu.land(await asset(task.bed_view, 'terrain'));
      if (!params.has('pipe')) restoreRequestedView();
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
  if (query.get('mode')==='calendar') $('calendar-reading').textContent = scene.source+'。';
  $('load').textContent = '正在载入地形与湿面三角网…';
  const [land, water] = await Promise.all([preview ? null : asset(scene.bed_view || sceneToken, 'terrain'), asset(sceneToken, 'surface')]);
  if (land) gpu.land(land);
  else gpu.updateCatchmentStates();
  gpu.water(water);
  const basins = [...gpu.lakeBounds.values()].filter(b => Number.isFinite(b.min[0]));
  const findLake = $('find-lake');
  findLake.disabled = !basins.length;
  findLake.textContent = basins.length ? '定位湖盆（' + basins.length + ' 处）' : '此刻无达到面积档的湖盆';
  let basinIndex = 0;
  findLake.onclick = () => {
    const basin = basins[basinIndex];
    if (!basin) return;
    selectCatchment(0);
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
  if (!preview || params.has('pipe')) restoreRequestedView();
}
start().catch(e => {
  console.error(e);
  $('load').hidden = false;
  $('load').classList.add('error');
  $('load').textContent = '无法打开水系视图 · ' + e.message;
});
