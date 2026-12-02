// Render a read-only projection; all source/model text is treated as data.
const colors = {
  blocked:['被拦截','#903540','#f8edf0'], failed:['抓取失败','#6c5185','#f3eef8'],
  covered:['已覆盖','#22634e','#eaf4ee'], partial:['部分覆盖','#825719','#fcf4e6'],
  missing:['待取证','#546579','#f0f3f6'],
};
const esc = v => String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const $ = id => document.getElementById(id);
const archived = s => s.phase==='archive';
const stamp = s => archived(s)?'报告完成后 · 未注入':'TURN '+s.call+' · 调用前';
const stageId = (c,s) => 'task-'+c.id+(archived(s)?'-archive':'-call-'+s.call);
const bList = ids => ids.map(id=>'B'+id).join(' · ');
function statusLabel(s,x) {return archived(s)&&x.status==='blocked'?'受阻':colors[x.status][0];}
function itemCaption(s,x) {
  if(!archived(s)) return bList(x.refs)+' · '+x.tool+(x.similar?' · 另有 '+x.similar+' 条相似尝试':'');
  return x.refs.length ? bList(x.refs.slice(0,3))+(x.refs.length>3?'  +'+(x.refs.length-3):'') : '没有引用 Belief';
}
function diagram(c,s) {
  const h=55+50*s.items.length, last=76+50*(s.items.length-1);
  const branch=s.items.map((x,i)=>{
    const [,ink,tint]=colors[x.status], y=56+i*50;
    return `<g><title>${esc(x.text)}：${statusLabel(s,x)}。引用 ${esc(bList(x.refs))}</title>
      <path d="M13 ${y+20} H28" stroke="#a2afb9" fill="none"/>
      <rect x="28" y="${y}" width="268" height="42" rx="6" fill="${tint}" stroke="${ink}" stroke-opacity=".33"/>
      <text x="38" y="${y+17}" font-size="13" font-weight="650" fill="#182735">${esc(x.label)}</text>
      <text x="286" y="${y+17}" text-anchor="end" font-size="11.5" font-weight="700" fill="${ink}">${statusLabel(s,x)}</text>
      <text x="38" y="${y+33}" font-size="10.5" fill="#4b5f6f">${esc(itemCaption(s,x))}</text></g>`;
  }).join('');
  return `<svg class="diagram" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 ${h}" role="img"
    aria-label="${esc(c.title)} · ${stamp(s)}：${esc(s.title)}" font-family="system-ui, sans-serif">
    <title>${esc(c.title)} · ${stamp(s)}</title><desc>${esc(s.items.map(x=>x.label+'：'+statusLabel(s,x)).join('；'))}</desc>
    <path d="M13 43 V${last}" fill="none" stroke="#a2afb9"/>
    <rect x="3" y="2" width="293" height="43" rx="6" fill="${archived(s)?'#405254':'#21364b'}"/>
    <text x="13" y="18" font-size="10" fill="#ecf0f3">${archived(s)?'最终归档 · 交付清单':'调用前注入 · 工具尝试'}</text>
    <text x="13" y="35" font-size="13" font-weight="650" fill="white">${esc(c.title)}</text>${branch}</svg>`;
}
function card(c,s,i) {
  const count=s.items.length+(archived(s)?' 项交付要求':' 条注入记录');
  return `<figure class="stage ${archived(s)?'archive':''}" id="${stageId(c,s)}"><figcaption>
    <div class="card-top"><span class="turn">${stamp(s)}</span><span class="order">${i+1} / ${c.stages.length}</span></div>
    <h3>${esc(s.title)}</h3></figcaption>${diagram(c,s)}
    <div class="card-foot"><small>${count}</small><button class="open" type="button" data-task="${c.id}" data-index="${i}"
    aria-label="放大 Task ${c.id} ${stamp(s)}并查看证据">放大与证据</button></div></figure>`;
}
function section(c,i,run) {
  return `<section class="case" id="task-${c.id}" aria-labelledby="title-${c.id}"><div class="eyebrow">案例 0${i+1} · DRB2:${c.id}</div>
    <div class="case-head"><h2 id="title-${c.id}">${esc(c.title)}</h2>
    <a class="case-link" href="./index.html?run=${Number(run.slice(4))}&amp;benchmark=drb2&amp;task=${c.id}&amp;view=records">查看原始运行记录 ↗</a></div>
    <p class="case-lead">${esc(c.summary)}</p><blockquote><b>任务原文节选：</b>${esc(c.questionLead)}</blockquote>
    <div class="gallery">${c.stages.map((s,j)=>card(c,s,j)).join('')}</div></section>`;
}
function records(s) {
  const exact = id=>`<b class="belief-id">B${id}</b>　${esc(s.beliefs[id].text)}`;
  const items=s.items.map((x,i)=>`<details${i===0?' open':''}><summary><em class="${x.status}">${statusLabel(s,x)}</em>　${esc(x.label)}</summary>
      <div class="record-text"><p><strong>${archived(s)?'交付项原文：':esc(x.tool)+'：'}</strong>${esc(x.text)}</p>
      ${x.similar?`<p>这一条在注入文本中另标有 ${x.similar} 条相似尝试。</p>`:''}
      ${x.gap?`<p><b>归档中标出的缺口：</b>${esc(x.gap)}</p>`:''}
      <ul>${x.refs.map(id=>`<li>${exact(id)}</li>`).join('')}</ul></div></details>`).join('');
  return `<div class="records"><h3>${archived(s)?'最终交付清单与依据':'Agent 收到的尝试记录'}</h3>${items}
    ${archived(s)?`<p class="note"><strong>归档判断：</strong>${s.organized.ready_to_write?'可进入写作':'尚未准备好写作'}。 ${esc(s.organized.readiness_reason)}</p>`:''}</div>`;
}
const dialog=$('detail');
let cases=[], runName, selected, index;
function show(c,i) {
  selected=c;index=i;
  const s=c.stages[i], post=archived(s);
  $('detail-meta').textContent=runName+' ／ DRB2:'+c.id+' ／ '+stamp(s);
  $('detail-title').textContent=s.title;
  const source=post?`最终写入记录 requests.jsonl 第 ${s.flushLine} 行`:`调用记录 requests.jsonl 第 ${s.requestLines.join('、')} 行`;
  $('detail-body').innerHTML=`<div class="inspect"><div class="inspect-plot">${diagram(c,s)}
    <p class="note">${post?'这张图在最后一次模型调用之后生成，不能作为 Agent 先前已知交付进度的证据。':'B 编号指向工具调用 Belief。被拦截或失败是这次尝试的状态，不代表整项研究失败。'}</p></div>${records(s)}</div>
    <details class="source"><summary>${post?'查看最终归档的交付清单原文（JSON）':'查看本轮实际注入 Agent 的 &lt;task_state&gt; 原文'}</summary><pre tabindex="0"></pre></details>
    <p class="note">${esc(runName)} / drb2:${c.id} · ${source}，graph_snapshots.jsonl 第 ${s.snapshotLine} 行。已入图 ${s.ingested} 条消息。</p>`;
  $('detail-body').querySelector('pre').textContent=post?JSON.stringify(s.organized,null,2):s.injection;
  $('detail-body').scrollTop=0;
  $('previous').disabled=i===0; $('next').disabled=i===c.stages.length-1;
  $('position').textContent=(i+1)+' / '+c.stages.length;
  if(!dialog.open) dialog.showModal();
}
$('close-detail').addEventListener('click',()=>dialog.close());
$('previous').addEventListener('click',()=>{if(index>0) show(selected,index-1);});
$('next').addEventListener('click',()=>{if(index+1<selected.stages.length) show(selected,index+1);});
$('examples').addEventListener('click',event=>{
  const button=event.target.closest('button[data-task]');
  if(button) show(cases.find(c=>c.id===button.dataset.task),Number(button.dataset.index));
});
try {
  const resp=await fetch('./task-state-examples.json');
  if(!resp.ok) throw Error('snapshot unavailable');
  const data=await resp.json();
  cases=data.cases; runName=data.run;
  if(!/^RUN-\d+$/.test(runName)) throw Error('invalid run');
  $('run-label').textContent=runName;
  $('case-nav').innerHTML=cases.map(c=>`<a href="#task-${c.id}">Task ${c.id} · ${esc(c.title)}</a>`).join('');
  $('examples').innerHTML=cases.map((c,i)=>section(c,i,runName)).join('');
  if(/^#task-\d+(?:-call-\d+|-archive)?$/.test(location.hash)) document.getElementById(location.hash.slice(1))?.scrollIntoView();
} catch {
  $('examples').textContent='示例快照未能加载，请刷新页面重试。';
} finally {
  $('examples').setAttribute('aria-busy','false');
}
