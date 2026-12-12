'use strict';
async function setupWaterCalendar(query) {
  const response = await fetch('/api/island/water/calendar?' + query);
  if (!response.ok) return;
  const cal = await response.json();
  const el = id => document.getElementById(id);
  const year = el('water-year'), month = el('water-month'), day = el('water-day'), time = el('water-time');
  const total = cal.year_days;
  if (cal.keep_station) el('exact-day').textContent = '查看水情';
  const months = cal.months;
  const first = m => Math.ceil((m - 1) * total / months);
  const ordinal = Number(query.get('day'));
  year.value = query.get('year');
  month.max = months;
  month.value = Math.floor(ordinal * months / total) + 1;
  day.value = ordinal - first(Number(month.value)) + 1;
  const seconds = Number(query.get('seconds'));
  const pad = v => String(v).padStart(2,'0');
  time.value = [Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(pad).join(':');
  const update = () => {
    day.max = first(Number(month.value)+1)-first(Number(month.value));
    const exact = cal.exact_year === null || Number(year.value)===cal.exact_year;
    el('exact-day').disabled = !exact;
    el('estimate-day').hidden = !cal.estimate;
    el('quick-day').hidden = !cal.estimate;
    el('date-method').textContent = cal.method || (cal.estimate ? '速查按当地雨雪估算全岛存水，地图显示最相似的实测日。当日估算从相近的午夜存量开始，细算到所选时刻。' : '') +
      (cal.exact_year === null ? '' : '本样板可精确回放第 '+cal.exact_year+' 年。');
  };
  month.oninput = year.oninput = update;
  update();
  const makeURL = (y,d,s,mode,whole) => {
    const url = new URL(location.href);
    for (const [k,v] of Object.entries({year:y,day:d,seconds:s})) url.searchParams.set(k,v);
    if (mode!=='exact') url.searchParams.set('mode',mode); else url.searchParams.delete('mode');
    if (whole) {
      for (const key of ['pipe','catchment','outlet','areas','view','minor']) url.searchParams.delete(key);
      if (!cal.keep_station) url.searchParams.delete('station');
    }
    return url;
  };
  for (const opt of cal.review_days) {
    const a = document.createElement('a');
    a.href = makeURL(0,opt.day,27000,'exact',true);
    if (cal.keep_station) a.onclick = () => { a.href = makeURL(0,opt.day,27000,'exact',true); };
    a.textContent = opt.label+' · '+opt.day+' 天';
    if (+year.value===0 && ordinal===opt.day && seconds===27000 && !query.has('mode')) a.setAttribute('aria-current','date');
    el('review-days').append(a);
  }
  el('date-jump').onsubmit = e => {
    e.preventDefault();
    const mode = e.submitter?.value || (cal.estimate ? 'analogue' : 'exact');
    const [h,m,s=0] = time.value.split(':').map(Number);
    location.assign(makeURL(Number(year.value),first(Number(month.value))+Number(day.value)-1,h*3600+m*60+s,mode,false));
  };
  if (cal.survey && (seconds===27000 || cal.survey.deep_pool)) showWaterSurvey(cal.survey);
  el('water-calendar').hidden = false;
}

function showWaterSurvey(s, fixed = false) {
  const el = id => document.getElementById(id);
  const fmt = v => v.toLocaleString('zh-CN',{maximumFractionDigits:1});
  const area = s.river_area_m2;
  let text = fixed ? '按本帧河道水面网格估算，' : '全岛河道流水中，';
  text += '深过 1 厘米的有 '+fmt(area['0.01'])+' 平方米，深过 1 米的有 '+fmt(area['1.0'])+' 平方米';
  if (area['3.0'] != null) text += '，深过 3 米的有 '+fmt(area['3.0'])+' 平方米';
  text += '。湖盆另计。';
  const pool = s.deep_pool;
  if (pool?.continuous_3m_len_m > 0) {
    text += fixed ? ' 从固定测点沿深泓量得，水深超过 3 米的连续河段长 ' : ' 主河独立深潭连续 ≥3 米段长 ';
    text += fmt(pool.continuous_3m_len_m)+' 米，'+(fixed ? '中点超过 3 米的水带宽 ' : '中点湿宽 ')+
      fmt(pool.mid_width_m)+' 米，最深 '+pool.peak_depth_m.toFixed(2)+' 米。';
    text += fixed ? '上、下游流量各为 '+pool.flow_m3s.toFixed(3)+'、'+pool.outflow_m3s.toFixed(3)+' m³/s。' :
      '流量 '+pool.flow_m3s.toFixed(3)+' m³/s。';
  } else if (fixed && pool) text += ' 固定测点此时没有超过 3 米的连续河道深水。';
  el('river-area').textContent = text;
  el('main-river-lines').replaceChildren(...s.rivers.map(river => {
    const p = document.createElement('p');
    const values = river.stations.map(st => st.max_depth_m===null || st.width_m<=0 ? '无连续河水' :
      '宽 '+fmt(st.width_m)+' 米、最深 '+(st.max_depth_m>=1 ? st.max_depth_m.toFixed(2)+' 米' : fmt(st.max_depth_m*100)+' 厘米'));
    const label = fixed ? '河段 '+river.reach+' 四等分处的三个断面' : river.rank+' 号流域最长河支的三个断面';
    p.textContent = label+'，从上游至下游依次为 '+values.join(' / ')+'。';
    return p;
  }));
  el('main-river-survey').hidden = false;
}
