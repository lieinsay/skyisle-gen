'use strict';
async function setupWaterCalendar(query) {
  const response = await fetch('/api/island/water/calendar?' + query);
  if (!response.ok) return;
  const cal = await response.json();
  const el = id => document.getElementById(id);
  const year = el('water-year'), month = el('water-month'), day = el('water-day'), time = el('water-time');
  const total = cal.year_days;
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
    if (whole) for (const key of ['station','pipe','catchment','outlet','areas','view','minor']) url.searchParams.delete(key);
    return url;
  };
  for (const opt of cal.review_days) {
    const a = document.createElement('a');
    a.href = makeURL(0,opt.day,27000,'exact',true);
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
  if (cal.survey && (seconds===27000 || cal.survey.deep_pool)) {
    const s = cal.survey, fmt = v => v.toLocaleString('zh-CN',{maximumFractionDigits:1});
    let areaText = '全岛归为河道流水的面积中，深过 1 厘米的有 '+fmt(s.river_area_m2['0.01'])+' 平方米，深过 1 米的有 '+fmt(s.river_area_m2['1.0'])+' 平方米';
    if (s.river_area_m2['3.0'] != null) areaText += '，深过 3 米的有 '+fmt(s.river_area_m2['3.0'])+' 平方米';
    areaText += '。湖盆和坡面另计。';
    if (s.deep_pool && s.deep_pool.continuous_3m_len_m > 0) {
      areaText += ' 主河独立深水潭（不含湖回水）连续 ≥3 米段长 '+fmt(s.deep_pool.continuous_3m_len_m)+' 米，中点湿宽 '+fmt(s.deep_pool.mid_width_m)+' 米，最深 '+s.deep_pool.peak_depth_m.toFixed(2)+' 米（流量 '+s.deep_pool.flow_m3s.toFixed(3)+' m³/s）。';
    }
    el('river-area').textContent = areaText;
    for (const river of s.rivers) {
      const p = document.createElement('p');
      const values = river.stations.map(st=>st.max_depth_m===null ? '中心线无连续河水' :
        '宽 '+fmt(st.width_m)+' 米、最深 '+(st.max_depth_m>=1.0 ? st.max_depth_m.toFixed(2)+' 米' : fmt(st.max_depth_m*100)+' 厘米'));
      p.textContent = river.rank+' 号流域沿最长河支取三个断面，从上游至下游依次为 '+values.join(' / ')+'。';
      el('main-river-lines').append(p);
    }
    el('main-river-survey').hidden = false;
  }
  el('water-calendar').hidden = false;
}
