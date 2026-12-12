'use strict';

// 沿河里程与剖面高程来自当前岛体。画布只负责取端点和显示原始采样序列。
const waterProfile = (() => {
  const el = name => document.getElementById('profile-' + name);
  const chart = el('chart'), panel = el('panel'), hint = el('hint');
  const title = {along:'沿河纵剖', across:'过点横剖', line:'A–B 自选剖面'};
  const colors = {72:'#72d7ff', 85:'#7cf2bd', 94:'#e6a2ff'};
  let target, data, lines, index, serial = 0, measuring = false, pointer = null, a, cursor;
  let left, right;
  const metres = v => v == null ? '干' : v.toFixed(2) + ' m';
  const help = '选择测站或点击水面后纵剖、横剖，也可在岛面上拖出测线。';
  function cancel() {
    measuring = false;
    a = cursor = pointer = null;
    canvas.classList.remove('measuring');
    el('line').setAttribute('aria-pressed', 'false');
    hint.textContent = help;
    redraw();
  }
  function close() {
    ++serial;
    data = null;
    panel.hidden = true;
    cancel();
  }
  function focus(point) {
    target = point;
    if (data && data.profile !== 'line' && point) load(data.profile);
    else close();
  }
  async function load(mode, begin, end) {
    close();
    const key = serial;
    const from = begin ?? target ?? camera.target;
    const q = new URLSearchParams(query);
    for (const field of ['year', 'day', 'seconds']) if (scene[field] != null) q.set(field,scene[field]);
    q.set('profile', mode);
    q.set('whole', Number(el('whole').checked));
    q.set('x', from[0]); q.set('z', from[2]);
    if (end) { q.set('x1', end[0]); q.set('z1', end[2]); }
    hint.textContent = '正在取样原始基岩、河床与多日水面…';
    try {
      const next = await (await request('/api/island/water/profile?' + q)).json();
      if (serial !== key) return;
      data = next;
      index = data.labels.find(p => p[1] === '选点' || p[1] === '深泓')?.[0] ?? Math.floor(data.dist.length/2);
      lines = [
        {name:'原始基岩', values:data.rock, color:'#be9b81', dash:[4,3]},
        {name:'现行河床', values:data.bed, color:'#ffd793'},
        ...Object.entries(data.stages).map(([d,values]) => ({
          name:'第 ' + d + ' 天', values, color:colors[d] ?? '#ff9784', active:Number(d) === data.day
        }))
      ];
      el('title').textContent = title[mode] + (data.reach == null ? '' : ' · 河段 ' + data.reach);
      el('key').replaceChildren(...lines.map(l => {
        const span = document.createElement('span');
        span.textContent = (l.dash ? '┄ ' : '━ ') + l.name + (l.active ? '（当前）' : '');
        span.style.color = l.color;
        return span;
      }));
      const time = new Date(data.seconds*1000).toISOString().slice(11,19);
      hint.textContent = '第 ' + data.year + ' 年 ' + time + ' · 线条中断处为干床。悬停剖面或用方向键定位。' +
        (data.labels.some(p => p[1].includes('中心')) ? '湖内延至湖心，遇半岛优先沿水下测线。' : '');
      panel.hidden = false;
      drawChart();
      redraw();
    } catch (err) {
      if (serial !== key) return;
      close();
      hint.textContent = '剖面读取失败 · ' + err.message;
    }
  }
  function drawChart() {
    if (!data || panel.hidden || !chart.clientWidth) return;
    const w = chart.clientWidth, h = chart.clientHeight, ratio = Math.min(2,devicePixelRatio || 1);
    if (chart.width !== Math.round(w*ratio)) chart.width = Math.round(w*ratio);
    if (chart.height !== Math.round(h*ratio)) chart.height = Math.round(h*ratio);
    const ctx = chart.getContext('2d');
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const end = data.dist.at(-1), top = 22, bottom = h-21;
    left = 61; right = w-18;
    let low = Infinity, high = -Infinity;
    for (const line of lines) for (const h of line.values) if (h != null) {
      low = Math.min(low,h); high = Math.max(high,h);
    }
    const pad = Math.max(.05, (high-low)*.05);
    low -= pad; high += pad;
    const x = i => left + data.dist[i]/end*(right-left);
    const y = v => bottom - (v-low)/(high-low)*(bottom-top);
    function rule(x0,y0,x1,y1,color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x1,y1); ctx.stroke();
    }
    ctx.font = '11px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#c5d5d4';
    ctx.textAlign = 'right';
    ctx.fillText('高程 m',left-7,12);
    for (let k=0; k<=4; ++k) {
      const v = low+k*(high-low)/4;
      rule(left,y(v),right,y(v),'#34494b');
      ctx.fillText(v.toFixed(high-low<10 ? 2 : 1),left-7,y(v)+4);
      ctx.textAlign = k === 4 ? 'right' : 'center';
      ctx.fillText((k*end/4).toFixed(1)+' m',left+k*(right-left)/4,h-4);
      ctx.textAlign = 'right';
    }
    for (const [i,name] of data.labels) {
      rule(x(i),top,x(i),bottom,'#435c5e');
      ctx.textAlign = x(i)<left+55 ? 'left' : x(i)>right-55 ? 'right' : 'center';
      ctx.fillText(name,x(i),13);
    }
    for (const line of lines) {
      ctx.beginPath();
      ctx.strokeStyle = line.color;
      ctx.lineWidth = line.active ? 2.3 : 1.5;
      ctx.setLineDash(line.dash ?? []);
      let wet = false;
      for (let i=0; i<line.values.length; ++i) {
        const v = line.values[i];
        if (v == null) { wet = false; continue; }
        if (wet) ctx.lineTo(x(i),y(v)); else ctx.moveTo(x(i),y(v));
        wet = true;
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    rule(x(index),top,x(index),bottom,'#ffffffa0');
    for (const line of lines) if (line.values[index] != null) {
      ctx.beginPath(); ctx.arc(x(index),y(line.values[index]),3,0,2*Math.PI);
      ctx.fillStyle = line.color; ctx.fill();
    }
    const bed = data.bed[index];
    el('reading').textContent = ['距起点 '+metres(data.dist[index]),'基岩 '+metres(data.rock[index]),
      '床高 '+metres(bed),...Object.entries(data.stages).map(([day,v]) =>
        day+' 天 '+ (v[index] == null ? '干床' : '水位 '+metres(v[index])+' / 深 '+metres(v[index]-bed)))].join('  ·  ');
  }
  function locate(event) {
    if (!data) return;
    const pos = event.clientX-chart.getBoundingClientRect().left;
    const dist = (pos-left)/(right-left)*data.dist.at(-1);
    let lo=0, hi=data.dist.length-1;
    while (lo<hi) {
      const m=(lo+hi)>>1;
      if (data.dist[m]<dist) lo=m+1; else hi=m;
    }
    index = lo && dist-data.dist[lo-1] < data.dist[lo]-dist ? lo-1 : lo;
    drawChart(); redraw();
  }
  chart.addEventListener('pointermove', locate);
  chart.addEventListener('pointerdown', locate);
  chart.addEventListener('keydown', e => {
    if (!data || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    index = clamp(index+(e.key==='ArrowLeft' ? -1 : 1)*(e.shiftKey ? 10 : 1),0,data.dist.length-1);
    drawChart(); redraw();
  });
  new ResizeObserver(drawChart).observe(chart);
  function overlay() {
    if (!data && !a) return;
    ink.save();
    ink.lineWidth = 2; ink.strokeStyle = '#ffdfa1'; ink.fillStyle = '#ffdfa1';
    ink.beginPath();
    if (a) {
      const p=project(a);
      ink.moveTo(p[0],p[1]);
      if (cursor) ink.lineTo(...cursor);
      ink.stroke(); tag(p,'A','#ffdfa1',false,true);
    } else {
      let connected = false;
      const at = i => {
        const [x,z] = data.points[i], y = data.stages[data.day][i] ?? data.bed[i];
        return insideFocus(x,z) ? project([x,y,z]) : [0,0,-1];
      };
      for (let i=0; i<data.dist.length; ++i) {
        const [x,y,d]=at(i);
        if (d<=0) { connected=false; continue; }
        if (connected) ink.lineTo(x,y); else ink.moveTo(x,y);
        connected=true;
      }
      ink.stroke();
      for (const [i,letter] of [[0,'A'],[data.dist.length-1,'B'],[index,'测点']]) {
        const p=at(i);
        if (p[2]>0) tag(p,letter,'#ffdfa1',false,true);
      }
    }
    ink.restore();
  }
  const mouse = e => {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX-rect.left,e.clientY-rect.top];
  };
  function hit(e) {
    const xy=mouse(e);
    const water = $('show-surface').checked && gpu.probeSurface(...xy);
    const land = gpu.probeLand(...xy);
    return (water && (!land || norm(sub(water.point,basis.eye)) <= norm(sub(land.point,basis.eye))) ?
        water : land)?.point;
  }
  function down(e) {
    if (!measuring || e.button!==0) return false;
    if (pointer!=null) return true;
    a ??= hit(e);
    if (!a) { hint.textContent='请在可见岛面选择起点。'; return true; }
    pointer=e.pointerId;
    canvas.setPointerCapture(pointer);
    cursor=mouse(e);
    redraw();
    return true;
  }
  function move(e) {
    if (!measuring || !a || (pointer!=null && e.pointerId!==pointer)) return false;
    cursor=mouse(e); redraw();
    return true;
  }
  function up(e) {
    if (!measuring || pointer!==e.pointerId) return false;
    pointer=null;
    const b=hit(e);
    if (b && Math.hypot(b[0]-a[0],b[2]-a[2])>.1) load('line',a,b);
    else hint.textContent='已选 A，请点击可见岛面取 B。按 Esc 取消。';
    return true;
  }
  el('line').onclick = () => {
    if (measuring) return cancel();
    close(); measuring=true;
    el('line').setAttribute('aria-pressed','true');
    canvas.classList.add('measuring');
    hint.textContent='按住左键从 A 拖至 B，或依次点击两个端点。按 Esc 取消。';
  };
  el('along').onclick = () => load('along');
  el('across').onclick = () => load('across');
  el('whole').onchange = () => { if (data?.profile === 'along') load('along'); };
  el('close').onclick = close;
  document.addEventListener('keydown', e => { if (e.key==='Escape' && (data || measuring)) close(); });
  return {focus,down,move,up,cancel,overlay,install() {
    el('tools').hidden = !scene.body3d;
    if (data) close();
  }};
})();
