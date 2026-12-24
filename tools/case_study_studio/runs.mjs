import {api, storedToken, storeToken, logout, caseLink, recordsLink, canViewRecords, benchmarkLabel, modelLabel, contextModeLabel, usesBeliefGraph, classificationModeLabel, runModeSummaryLabel, matchesRunModeOption, runModeFilterSummary, collectRunAgentOptions, matchesRunAgentOption, runAgentFilterSummary, matchesRunStatusOption, runStatusFilterSummary, filterRunsByMode, defaultRunTitle, taskAnnotationStatus, canAnnotateTask, annotationProgress, reportScoreLabel, runDisplayStatus, runScoreSummary} from './shared.mjs';
import {mountTaskPicker} from './task-picker.mjs';
import {mountScoreDetails} from './score-details.mjs';
import {renderVersion, versionLabel} from './run-version.mjs';
import {meanTokensPerTask,runCostView} from './shared.mjs';

const $=s=>document.querySelector(s);
const escape=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=x=>typeof x==='number'?x.toLocaleString('en-US'):'—';
const time=x=>x?new Date(x).toLocaleString('zh-CN',{hour12:false}):'—';
const names={queued:'排队中',starting:'正在启动',running:'运行中',finished:'已结束',finished_with_task_errors:'已结束 · 有失败',completed:'已产出报告',timeout:'超时',cancelled:'已停止',interrupted:'已中断',failed:'启动 / 执行失败',not_run:'未执行',agent_error:'Agent 错误',worker_error:'执行错误',empty_report:'无报告',graph_fallback:'Graph 回退',score_error:'评分错误'};
const effortLabel=value=>({on:'开启',off:'关闭',none:'none（关闭）'}[value]||value);
const draftEfforts=new Map();
const draftWindows=new Map();
const windowLabel=tokens=>`${tokens/1024}K`;
Object.assign(names,{judging:'报告评分中',finished_with_judge_errors:'已结束 · 评分未完成'});
const badge=status=>`<span class="run-status ${escape(status)}">${escape(names[status]||status)}</span>`;
let user=null,settings=null,selected=Number(new URLSearchParams(location.search).get('run'))||0,refreshTask=null,cancelTarget=0,noticeTimer,refreshFeedbackTimer;
let suggestedRunTitle='';
let deleteTarget=null,deletingRun=false;
let retryTarget=null;
let taskPicker=null;
let cachedRuns=[];
const pendingReviews=new Set();
const scoreDetails=mountScoreDetails($('#score-dialog'));

function reviewAction(run,task){
  if(task.clm_recording){
    const link=`<a class="button primary" href="./clm.html?run=${encodeURIComponent(task.clm_recording)}">CLM 轨迹</a>`;
    return link+reviewAction(run,{...task,clm_recording:null});
  }
  if(!canAnnotateTask(task)&&canViewRecords(task))return `<button class="button" disabled title="仅正常完成的任务可以标注">AI 标注</button><a class="button primary" href="${escape(recordsLink(run.id,task.benchmark,task.id))}">查看记录</a>`;
  const ai=task.ai_review||{},key=`${run.id}/${task.benchmark}/${task.id}`;
  const attributes=`data-ai-review="${escape(task.id)}" data-benchmark="${escape(task.benchmark)}" data-run-id="${run.id}"`;
  if(!canAnnotateTask(task))return `<button class="button" ${attributes} disabled title="仅正常完成的任务可以标注">AI 标注</button>`;
  if(ai.status==='completed')return `<a class="button ai-review-link" href="${escape(caseLink(run.id,task.benchmark,task.id,'ai'))}" title="查看已完成的 AI 标注">查看 AI 标注</a>`;
  if(pendingReviews.has(key))return '<button class="button" disabled>正在提交…</button>';
  if(['queued','running'].includes(ai.status))return `<button class="button ai-review-busy" disabled aria-busy="true"><span class="ai-review-label">${ai.status==='queued'?'AI 标注排队中':'AI 标注中'}</span><span class="ai-review-spinner" aria-hidden="true"></span></button>${ai.batches?`<small class="ai-review-progress"><span>已分析 ${ai.completed_batches} / ${ai.batches} 批</span>${ai.completed_batches===ai.batches?'<span>正在汇总</span>':''}</small>`:''}`;
  const failed=['failed','interrupted'].includes(ai.status);
  return `<button class="button" ${attributes} ${failed?'data-retry="true"':''} ${task.report?'':'disabled'} title="${failed?'重试 · ':''}LiteLLM · GPT-6.1-Sol · medium">${failed?'重试 AI 标注':'AI 标注'}</button>${failed?`<small class="ai-review-error">${escape(ai.error||'AI 标注未完成')}</small>`:''}`;
}

function annotationStatus(task){
  const status=taskAnnotationStatus(task);
  const reviewers=(task.reviews||[]).map(r=>`${r.name} · ${r.status==='reviewed'?'已完成':'草稿'}`).join('；');
  return `<span class="run-status ${status.completed?'completed':status.inProgress?'running':'not_run'}" data-annotation-status="${status.completed?'completed':status.inProgress?'in_progress':'not_started'}" title="${escape(reviewers)}">${status.label}</span>`;
}

function notice(text){$('#run-notice').textContent=text;$('#run-notice').hidden=false;clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>$('#run-notice').hidden=true,7000);}
function hideIdentityToken(){
  $('#identity-token').value='';$('#identity-token-panel').hidden=true;
  $('#show-token').textContent='查看身份码';$('#show-token').setAttribute('aria-expanded','false');
}
function identity(){
  $('#identity-form').hidden=!!user;$('#identity-current').hidden=!user;
  $('#identity-title').textContent=user?'标注者信息':'标注身份';
  $('#identity-name').textContent=user?.name||'';
  $('#identity-error').textContent='';hideIdentityToken();
  if(!$('#identity-dialog').open)$('#identity-dialog').showModal();
  if(!user)$('#identity-form [name=name]').focus();
}
// Patch these read-only, escaped templates in place. Replacing a scroll container
// on every poll and restoring scrollLeft wakes the browser's overlay scrollbar,
// even when the data is unchanged. Stable keys also preserve rows and focus.
const liveKey=node=>node.nodeType===1?(node.getAttribute('data-live-key')||node.id):'';
function patchLiveChildren(parent,nextParent){
  const keyed=new Map([...parent.childNodes].filter(liveKey).map(node=>[liveKey(node),node]));
  const nextKeys=new Set([...nextParent.childNodes].map(liveKey).filter(Boolean));
  let cursor=parent.firstChild;
  for(const next of [...nextParent.childNodes]){
    const key=liveKey(next);
    let node=key?keyed.get(key):cursor&&!liveKey(cursor)?cursor:null;
    if(!node||node.nodeType!==next.nodeType||node.nodeName!==next.nodeName){
      node=next.cloneNode(true);parent.insertBefore(node,cursor);
    }else{
      // Remove obsolete siblings instead of unnecessarily detaching a retained
      // keyed section (for example when a run-level error notice disappears).
      if(key)while(cursor&&cursor!==node&&!nextKeys.has(liveKey(cursor))){
        const after=cursor.nextSibling;cursor.remove();cursor=after;
      }
      if(node!==cursor)parent.insertBefore(node,cursor);
      if(!node.isEqualNode(next)){
        if(node.nodeType===1){
          for(const {name} of [...node.attributes])if(!next.hasAttribute(name)&&!(name==='open'&&node.matches('details[data-preserve-open]')))node.removeAttribute(name);
          for(const {name,value} of next.attributes)if(node.getAttribute(name)!==value)node.setAttribute(name,value);
          patchLiveChildren(node,next);
        }else if(node.nodeValue!==next.nodeValue)node.nodeValue=next.nodeValue;
      }
    }
    cursor=node.nextSibling;
  }
  while(cursor){const next=cursor.nextSibling;cursor.remove();cursor=next;}
}
function renderLive(parent,html,{reset=false}={}){
  const template=document.createElement('template');template.innerHTML=html;
  if(reset)parent.replaceChildren(template.content);
  else patchLiveChildren(parent,template.content);
}
const classificationLabel=run=>escape(classificationModeLabel(run));
const runModeLabel=runModeSummaryLabel;
const selectedModes=()=>[...document.querySelectorAll('#run-mode-menu input[name="run-mode-option"]:checked')].map(el=>el.value);
const selectedAgents=()=>[...document.querySelectorAll('#run-agent-menu input[name="run-agent-option"]:checked')].map(el=>el.value);
const selectedStatuses=()=>[...document.querySelectorAll('#run-status-menu input[name="run-status-option"]:checked')].map(el=>el.value);
const currentFilter=()=>({modes:selectedModes(),agents:selectedAgents(),statuses:selectedStatuses(),query:$('#run-mode-search')?.value||''});
const hasActiveFilter=()=>{const {modes,agents,statuses,query}=currentFilter();return Boolean(modes.length||agents.length||statuses.length||query.trim());};
function syncAgentMenuOptions(runs=cachedRuns){
  const menu=$('#run-agent-menu');
  if(!menu)return [];
  const options=collectRunAgentOptions(runs,settings?.profiles);
  const existing=[...menu.querySelectorAll('input[name="run-agent-option"]')].map(el=>el.value);
  if(existing.length!==options.length||existing.some((v,i)=>v!==options[i].value)){
    const checked=new Set(selectedAgents());
    menu.innerHTML=options.map(opt=>`<label class="runs-mode-option"><input type="checkbox" name="run-agent-option" value="${escape(opt.value)}" ${checked.has(opt.value)?'checked':''}><span>${escape(opt.label)}</span><small data-agent-count="${escape(opt.value)}">0</small></label>`).join('');
  }
  return options;
}
function updateModeMenuUI(runs=cachedRuns){
  const agentOptions=syncAgentMenuOptions(runs);
  const modes=selectedModes(),agents=selectedAgents(),statuses=selectedStatuses(),query=$('#run-mode-search')?.value||'';
  const modeTrigger=$('#run-mode-trigger'),modeLabel=$('#run-mode-trigger-label');
  if(modeLabel)modeLabel.textContent=runModeFilterSummary(modes);
  if(modeTrigger)modeTrigger.classList.toggle('is-active',modes.length>0);
  const modePool=filterRunsByMode(runs,{agents,statuses,query});
  for(const badgeEl of document.querySelectorAll('#run-mode-menu [data-mode-count]')){
    const opt=badgeEl.dataset.modeCount;
    badgeEl.textContent=String(modePool.filter(r=>matchesRunModeOption(r,opt)).length);
  }
  const agentTrigger=$('#run-agent-trigger'),agentLabel=$('#run-agent-trigger-label');
  if(agentLabel)agentLabel.textContent=runAgentFilterSummary(agents,agentOptions);
  if(agentTrigger)agentTrigger.classList.toggle('is-active',agents.length>0);
  const agentPool=filterRunsByMode(runs,{modes,statuses,query});
  for(const badgeEl of document.querySelectorAll('#run-agent-menu [data-agent-count]')){
    const opt=badgeEl.dataset.agentCount;
    badgeEl.textContent=String(agentPool.filter(r=>matchesRunAgentOption(r,opt)).length);
  }
  const statusTrigger=$('#run-status-trigger'),statusLabel=$('#run-status-trigger-label');
  if(statusLabel)statusLabel.textContent=runStatusFilterSummary(statuses);
  if(statusTrigger)statusTrigger.classList.toggle('is-active',statuses.length>0);
  const statusPool=filterRunsByMode(runs,{modes,agents,query});
  for(const badgeEl of document.querySelectorAll('#run-status-menu [data-status-count]')){
    const opt=badgeEl.dataset.statusCount;
    badgeEl.textContent=String(statusPool.filter(r=>matchesRunStatusOption(r,opt)).length);
  }
}
function resetRunFilter(){
  if($('#run-mode-search'))$('#run-mode-search').value='';
  for(const cb of document.querySelectorAll('#run-mode-menu input[name="run-mode-option"],#run-agent-menu input[name="run-agent-option"],#run-status-menu input[name="run-status-option"]'))cb.checked=false;
  for(const id of ['run-mode-dropdown','run-agent-dropdown','run-status-dropdown'])if($('#'+id))$('#'+id).open=false;
  renderList();
}
function renderList(runs=cachedRuns){
  cachedRuns=runs;
  updateModeMenuUI(runs);
  const active=hasActiveFilter(),visible=filterRunsByMode(runs,currentFilter());
  if($('#run-filter-reset'))$('#run-filter-reset').hidden=!active;
  if($('#runs-list-summary'))$('#runs-list-summary').textContent=active?`匹配 ${visible.length} / ${runs.length} 条运行记录`:'按启动编号查看结果';
  const empty=runs.length
    ?'<div class="run-filter-empty" data-live-key="filter-empty"><p class="muted">没有匹配的运行记录。</p><button type="button" class="button subtle" data-clear-run-filter="true">清除筛选</button></div>'
    :'<p class="muted">暂无测试。点击右上角启动测试。</p>';
  renderLive($('#run-list'),visible.length?visible.map(run=>{
    const usesGraph=usesBeliefGraph(run.mode);
    const tsgTag=usesGraph?(run.task_state_organizer?` · TSG(${escape(modelLabel(run.tsg||'gpt-6-luna'))})`:run.task_state?' · 纯规则 TS':''):'';
    return `<button class="run-item ${run.id===selected?'selected':''}" data-run="${run.id}" data-live-key="run-${run.id}"><div><strong>${escape(run.number)}</strong>${badge(runDisplayStatus(run))}</div><p class="run-name">${escape(run.title)}</p><small class="run-mode-label">${escape(runModeLabel(run))}${run.graph_classification==='decision_model'?' · Decision Model':''}${tsgTag}</small><div><small>${run.ended} / ${run.total} 已结束</small><small>${run.reports} 份报告</small></div><small class="run-version-label">${escape(versionLabel(run))}</small></button>`;
  }).join(''):empty);
}
function renderRunConfigChips(run){
  const usesGraph=usesBeliefGraph(run.mode);
  const prefix=run.compaction_route==='prefix_graph';
  const interval=run.tsg_interval_turns||4;
  const chips=[
    ['上下文模式',prefix?'BCG 单调前缀':contextModeLabel(run.mode)],
    ['Agent 模型',modelLabel(run.agent)||'待启动'],
  ];
  if(run.agent_reasoning_effort)chips.push(['Agent 思考强度',effortLabel(run.agent_reasoning_effort)]);
  if(run.context_window)chips.push(['Agent Context Window',windowLabel(run.context_window)]);
  if(usesGraph){
    chips.push(['BCG 模型',modelLabel(run.graph)||'GPT-6-Luna']);
    if(!prefix&&run.mode==='bcg_compaction'){
      chips.push(['压缩保留',run.compaction_turns==='all'?'全部轮次':`最近 ${run.compaction_turns??5} 轮`]);
      chips.push(['TS 节点筛选',run.compaction_task_state_filter?`开启（${run.compaction_task_state_hops??2} 跳）`:'关闭']);
    }
    if(run.task_state===false){
      chips.push(['Task State 编排','未启用全局任务状态']);
      chips.push(['TSG 模型','未启用']);
    }else if(run.task_state_organizer){
      chips.push(['Task State 编排',prefix?'预算触发与积压补跑':`TSG 周期编排（每 ${interval} 轮）`,true]);
      chips.push(['TSG 模型',modelLabel(run.tsg||'gpt-6-luna'),true]);
    }else{
      chips.push(['Task State 编排','纯规则投影（不调 TSG 模型）']);
      chips.push(['TSG 模型','未启用']);
    }
    if(run.graph_classification==='decision_model')chips.push(['建图分类',classificationModeLabel(run)]);
  }else{
    chips.push(['BCG / TSG','不启用']);
  }
  const limits=[
    run.generation_pool==='remote'?'纯远程池':run.generation_pool==='local'?'本地 vLLM 池':'',
    run.workers?`并发上限 ${run.workers}`:'',
    run.allocated_workers!=null?`已分配 ${run.allocated_workers} 个任务位`:'',
    run.max_turns?`上限 ${run.max_turns} 轮`:'',
    run.timeout?`${run.timeout}s`:'',
    run.search_calls!=null||run.fetch_calls!=null?`搜索 ${run.search_calls??'—'} / 抓取 ${run.fetch_calls??'—'}`:'',
  ].filter(Boolean).join(' · ');
  if(limits)chips.push(['运行参数',limits]);
  return `<div class="run-config-bar" data-live-key="run-config" aria-label="本次测试配置">${chips.map(([k,v,accent])=>`<span class="run-config-chip${accent?' is-accent':''}"><span>${escape(k)}</span><strong>${escape(v)}</strong></span>`).join('')}</div>`;
}
function renderRun(run){
  const current=$('#run-content');
  const agent=run.tasks.reduce((n,t)=>n+(t.agent_tokens||0),0),graph=run.tasks.reduce((n,t)=>n+(t.graph_tokens||0),0);
  const tokenLabel=run.tasks.some(t=>t.calls>0&&(t.agent_tokens==null||t.graph_tokens==null))?'已记录模型 Token · 用量不完整':'累计模型 Token';
  const tokenAverage=meanTokensPerTask(run.tasks);
  const annotations=annotationProgress(run.tasks);
  const scores=runScoreSummary(run.tasks);
  const cost=runCostView(run.cost);
  const scoreTotal=scores.points===null?'—':scores.points.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
  const annotationText=annotations.total?`已标注 ${annotations.completed} / ${annotations.total} 题`:'暂无可标注任务';
  const seconds=run.active_seconds??(run.started_at?Math.max(0,(new Date(run.finished_at||Date.now())-new Date(run.started_at))/1000):0);
  const failedIds=run.retry_task_ids||[];
  const exportButton=['finished','finished_with_task_errors','finished_with_judge_errors','cancelled','interrupted','failed'].includes(run.status)
    ? `<button type="button" class="button" data-export-cases="${run.id}" title="下载 ZIP；解压后可一次导入多个单题标注包">导出整批标注包</button>` : '';
  const retryButton=run.managed&&failedIds.length?`<button type="button" class="button" id="retry-failed" data-run-id="${run.id}" data-number="${escape(run.number)}" data-ids="${escape(failedIds.join(','))}" data-revision="${escape(run.finished_at)}" ${run.can_retry_failed?'':'disabled'} title="只重跑执行失败的题目，不重跑已出报告但评分失败的题目">重跑失败题目（${failedIds.length}）</button>`:'';
  renderLive(current,`<section class="run-heading" data-live-key="heading">
    <span class="eyebrow">${escape(run.number)}</span>
    <div class="run-heading-row">
      <h1>${escape(run.title)}</h1>
      <div class="run-heading-actions">${exportButton}<a class="button" href="./annotation-stats.html?run=${run.id}">标注统计</a>${badge(runDisplayStatus(run))}${retryButton}${run.managed&&['queued','starting','running','judging'].includes(run.status)?`<button class="button" id="stop-run" data-run-id="${run.id}" ${run.cancel_requested?'disabled':''}>${run.cancel_requested?'正在停止…':runDisplayStatus(run)==='judging'?'停止评分':'停止测试'}</button>`:''}<button type="button" class="button delete-run" id="delete-run" data-run-id="${run.id}" data-run-number="${escape(run.number)}" ${run.can_delete?'':'disabled'} title="${escape(run.delete_blocked_reason||'删除该运行及其结果和标注')}">删除运行</button></div>
    </div>
    ${renderRunConfigChips(run)}
    <p>启动时间：${time(run.started_at||run.created_at)}${run.finished_at?` · 结束：${time(run.finished_at)}`:''}</p>
    ${run.judge?.enabled?`<p>Report 评分：${run.tasks.filter(t=>t.scoring_status==='official_protocol_scored').length} / ${run.tasks.filter(t=>t.status==='completed').length} 份报告${run.judge.model?` · Judge ${escape(modelLabel(run.judge.model))}`:''}${run.judge.reasoning_effort?`（${escape(run.judge.reasoning_effort)}）`:''}</p>`:''}
    ${renderVersion(run)}
    ${run.retrying_ids?.length?`<p data-live-key="retry-progress">本次重跑题号：${escape(run.retrying_ids.join('、'))}</p>`:run.last_retry?`<p data-live-key="retry-complete">最近替换：${escape(run.last_retry.task_ids.join('、'))} · ${time(run.last_retry.finished_at)}${run.last_retry.code_version?` · 重跑版本：${escape(versionLabel(run.last_retry))}`:''}</p>`:''}
    </section>
    ${run.error?`<div class="notice amber" data-live-key="run-error">${escape(run.error)}</div>`:''}
    <section class="run-stats" data-live-key="stats">
      <div class="run-stat"><span>已产出报告 / 任务数</span><strong>${run.reports} / ${run.total}</strong></div>
      <div class="run-stat run-score-stat" title="只按已完成 Judge 评分的题目计算均分和总分，未评分不算零分。"><span>Judge 均分（满分 100）</span><strong class="run-score-average">${scores.average===null?'—':scores.average.toFixed(1)}</strong><small class="run-score-total">总分 ${scoreTotal}</small><small class="run-score-coverage">已评分 ${scores.scored} / ${scores.total} 题</small></div>
      <div class="run-stat"><span>超时 / 错误 / 中断</span><strong>${run.failed}</strong></div>
      <div class="run-stat run-token-stat" title="每题平均仅统计已结束且有 Agent 和 Graph 用量的题目，含失败题，不含 Judge。累计包含运行中的已记录用量。"><span>每题平均 Token</span><strong>${num(tokenAverage.mean===null?null:Math.round(tokenAverage.mean))}</strong><small>${tokenLabel} ${num(agent+graph)}</small><small>均值计入 ${tokenAverage.count} 道已结束题目</small></div>
      <div class="run-stat run-cost-stat" title="仅计 Agent（含归纳）与 Graph（含任务状态），不含 Judge 评分或重评。优先使用接口金额，否则按 LiteLLM 标准单价估算；无缓存明细按普通输入估算。本地模型不计 API 费，不含搜索、机器及标注费用。"><span>累计 Cost · USD（不含 Judge）</span><strong>${escape(cost.total)}</strong><small>${escape(cost.coverage)}</small><small>${escape(cost.breakdown)}</small></div>
      <div class="run-stat"><span>批次耗时</span><strong>${Math.floor(seconds/60)} <small>分钟</small></strong></div>
    </section>
    <section class="run-progress" aria-label="测试与标注进度" data-live-key="progress">
      <div class="progress-track progress-test"><div class="progress-track-heading"><label for="run-test-progress">测试进度</label><span>已结束 ${run.ended} / ${run.total} 题</span></div><progress id="run-test-progress" value="${run.ended}" max="${run.total||1}" aria-valuetext="已结束 ${run.ended} / ${run.total} 题"></progress></div>
      <div class="progress-track progress-annotation"><div class="progress-track-heading"><label for="run-annotation-progress" title="人工或 AI 任一完成即计入，每题只计一次">标注进度 <small>仅统计可标注任务</small></label><span>${annotationText}</span></div><progress id="run-annotation-progress" value="${annotations.completed}" max="${annotations.total||1}" aria-valuetext="${annotationText}"></progress></div>
      <div class="progress-usage">Agent ${num(agent)} · Graph ${num(graph)}</div>
    </section>
    <section class="run-table-wrap" data-live-key="task-table"><table class="run-table"><colgroup><col class="run-col-task"><col class="run-col-status"><col class="run-col-score"><col class="run-col-calls"><col class="run-col-search"><col class="run-col-agent"><col class="run-col-graph"><col class="run-col-reviews"><col class="run-col-result"></colgroup><thead><tr><th>Benchmark / Task</th><th>运行状态</th><th title="LLM Judge 对最终 Report 的评分，满分 100 分">分数</th><th>模型调用 / 轮次</th><th>搜索 / 抓取</th><th>Agent Token</th><th>Graph Token</th><th class="review-names">标注情况</th><th>结果</th></tr></thead><tbody>${run.tasks.map(task=>{
      const mine=task.reviews.find(r=>r.mine);
      const scoreButton=task.score_details_available?`<button type="button" class="button score-view-button" data-score-task="${escape(task.id)}" data-score-benchmark="${escape(task.benchmark)}" data-score-run="${run.id}" data-score-number="${escape(run.number)}" aria-label="查看 Task ${escape(task.id)} 的 Report 评分详情">查看</button>`:'';
      return `<tr data-live-key="${escape(task.benchmark)}:${escape(task.id)}"><td><strong>${escape(benchmarkLabel(task.benchmark))}</strong><small>${escape(task.id)}</small></td><td class="task-status">${badge(task.status)}${task.duration?`<small>${(task.duration/60).toFixed(1)} 分钟</small>`:''}</td><td class="task-score" data-scoring-status="${escape(task.scoring_status||'official_pending')}"><span class="report-score">${escape(reportScoreLabel(task))}</span>${scoreButton}</td><td>${num(task.calls)} 次<small>第 ${num(task.turn)} 轮</small>${run.mode==='quest'?`<small>归纳 ${num(task.quest_condenser_calls)} 次</small>`:''}</td><td>${num(task.searches)} / ${num(task.fetches)}${task.blocked?`<small>${task.blocked} 次来源拦截</small>`:''}</td><td class="task-agent-tokens" title="${run.mode==='quest'?`含归纳 ${num(task.quest_condenser_tokens)} Token`:'Agent Token'}"><span class="token-total">${num(task.agent_tokens)}</span><small class="token-breakdown"><span>输入 ${num(task.agent_input)}</span><span>输出 ${num(task.agent_output)}</span></small></td><td class="task-graph-tokens"><span class="token-total">${num(task.graph_tokens)}</span><small class="token-breakdown"><span>输入 ${num(task.graph_input)}</span><span>输出 ${num(task.graph_output)}</span></small></td><td class="review-names">${annotationStatus(task)}</td><td><div class="task-review-actions">${canAnnotateTask(task)?`<a class="button ${mine?'':'primary'}" href="${escape(caseLink(run.id,task.benchmark,task.id))}">人工标注</a>`:'<button class="button" disabled title="仅正常完成的任务可以标注">人工标注</button>'}${reviewAction(run,task)}</div></td></tr>`;
    }).join('')}</tbody></table></section>`,{reset:current.dataset.liveRun!==String(run.id)});
  current.dataset.liveRun=String(run.id);
}
function refresh(){
  if(!user||deletingRun)return Promise.resolve(false);
  // A manual click can join an in-flight automatic refresh instead of reporting
  // success before the outstanding request has actually finished.
  if(refreshTask)return refreshTask;
  refreshTask=(async()=>{
  try{
    const {runs}=await api('runs');
    if(!runs.some(r=>r.id===selected)){
      selected=runs[0]?.id||0;
      history.replaceState(null,'',selected?'?run='+selected:location.pathname);
    }
    renderList(runs);
    if(selected)renderRun(await api(`runs/${selected}`));
    else $('#run-content').innerHTML='<section class="run-heading"><div><span class="eyebrow">BCG DEEP RESEARCH</span><h1>启动测试，直接查看与标注</h1><p>同一个运行编号下查看任务进度、最终报告、运行轨迹和 Belief Graph。</p></div></section>';
    $('#connection').textContent='已更新 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
    return true;
  }catch(error){$('#connection').textContent='连接中断 · 正在重试';if(error.status===401){user=null;identity();}else notice(error.message);return false;}
  finally{refreshTask=null;}
  })();
  return refreshTask;
}
async function manualRefresh(){
  const button=$('#refresh-button');
  if(button.disabled)return;
  if(!user)return identity();
  clearTimeout(refreshFeedbackTimer);
  const setState=state=>{
    button.dataset.state=state;
    button.querySelector('.refresh-label').textContent={idle:'刷新',loading:'刷新中…',success:'已刷新',error:'刷新失败'}[state];
  };
  button.disabled=true;
  button.setAttribute('aria-busy','true');
  setState('loading');
  // Keep very fast local requests perceptible; do not delay rendering the data.
  const [ok]=await Promise.all([refresh(),new Promise(resolve=>setTimeout(resolve,700))]);
  setState(ok?'success':'error');
  button.disabled=false;
  button.setAttribute('aria-busy','false');
  refreshFeedbackTimer=setTimeout(()=>setState('idle'),1600);
}
document.addEventListener('click',async event=>{
  const batch=event.target.closest('[data-export-cases]');
  if(batch){
    let frame=document.querySelector('#batch-download-target');
    if(!frame){
      frame=document.createElement('iframe');frame.id=frame.name='batch-download-target';frame.hidden=true;
      frame.onload=()=>{try{const msg=JSON.parse(frame.contentDocument.body.textContent);if(msg.error)notice(msg.error);}catch{/* native download or blank frame */}};
      document.body.append(frame);
    }
    document.querySelector('#batch-download-form')?.remove();
    const form=document.createElement('form'), token=document.createElement('input');
    form.id='batch-download-form';
    form.method='post';form.action='/api/runs/'+batch.dataset.exportCases+'/case-bundle';form.target=frame.name;form.hidden=true;
    token.type='hidden';token.name='token';token.value=storedToken();form.append(token);
    // Chrome schedules native form navigation after this handler; removing the
    // form here cancels the download. Replace it on the next export instead.
    document.body.append(form);form.submit();notice('正在打包，完成后浏览器会开始下载。');return;
  }
  const retry=event.target.closest('#retry-failed');
  if(retry&&!retry.disabled){
    const {runId,number,ids,revision}=retry.dataset;
    retryTarget={id:Number(runId),confirmation:number,task_ids:ids.split(','),revision:revision||null};
    $('#retry-description').textContent=`${number} · ${retryTarget.task_ids.length} 道题：${retryTarget.task_ids.join('、')}`;
    $('#retry-error').textContent='';$('#retry-dialog').showModal();return;
  }
  const remove=event.target.closest('#delete-run');
  if(remove&&!remove.disabled){
    deleteTarget={id:Number(remove.dataset.runId),number:remove.dataset.runNumber};
    $('#delete-form').reset();$('#delete-error').textContent='';$('#delete-submit').disabled=true;
    $('#delete-number').textContent=deleteTarget.number;
    $('#delete-confirmation').placeholder=deleteTarget.number;
    $('#delete-dialog').showModal();$('#delete-confirmation').focus();return;
  }
  const stop=event.target.closest('#stop-run');
  if(stop&&!stop.disabled){cancelTarget=Number(stop.dataset.runId);$('#cancel-error').textContent='';$('#cancel-dialog').showModal();return;}
  const score=event.target.closest('[data-score-task]');
  if(score){
    await scoreDetails.open({run:Number(score.dataset.scoreRun),number:score.dataset.scoreNumber,benchmark:score.dataset.scoreBenchmark,task:score.dataset.scoreTask});
    return;
  }
  const review=event.target.closest('[data-ai-review]');
  if(review && !review.disabled){
    const key=`${review.dataset.runId}/${review.dataset.benchmark}/${review.dataset.aiReview}`;
    if(pendingReviews.has(key))return;
    pendingReviews.add(key);review.disabled=true;review.textContent='正在提交…';
    try{
      const result=await api(`runs/${key.split('/')[0]}/tasks/${review.dataset.benchmark}/${encodeURIComponent(review.dataset.aiReview)}/ai-review`,{method:'POST',body:{retry:review.dataset.retry==='true'}});
      notice(result.status==='completed'?'AI 标注已完成，可点击查看':'AI 标注已加入后台队列，关闭页面不影响执行');
    }catch(error){notice(error.message);}
    finally{pendingReviews.delete(key);await refresh();}
    return;
  }
  const filterDropdownIds=['run-mode-dropdown','run-agent-dropdown','run-status-dropdown'];
  for(const id of filterDropdownIds){
    const dd=$('#'+id);
    if(dd?.open&&!event.target.closest('#'+id))dd.open=false;
  }
  const clearFilter=event.target.closest('[data-clear-run-filter]');if(clearFilter){resetRunFilter();return;}
  const close=event.target.closest('[data-close]');if(close)$('#'+close.dataset.close).close();
  const run=event.target.closest('[data-run]');if(run){selected=Number(run.dataset.run);history.replaceState(null,'','?run='+selected);await refresh();}
});
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'){
    for(const [ddId,trigId] of [['run-mode-dropdown','run-mode-trigger'],['run-agent-dropdown','run-agent-trigger'],['run-status-dropdown','run-status-trigger']]){
      if($('#'+ddId)?.open){event.preventDefault();$('#'+ddId).open=false;$('#'+trigId)?.focus();break;}
    }
  }
});
for(const activeId of ['run-mode-dropdown','run-agent-dropdown','run-status-dropdown']){
  $('#'+activeId)?.addEventListener('toggle',()=>{
    if(!$('#'+activeId).open)return;
    for(const otherId of ['run-mode-dropdown','run-agent-dropdown','run-status-dropdown']){
      if(otherId!==activeId&&$('#'+otherId))$('#'+otherId).open=false;
    }
  });
}
$('#run-mode-search').addEventListener('input',()=>renderList());
$('#run-mode-search').addEventListener('keydown',async event=>{
  if(event.key==='Escape'&&$('#run-mode-search').value){event.preventDefault();$('#run-mode-search').value='';renderList();return;}
  if(event.key==='Enter'){
    event.preventDefault();
    const visible=filterRunsByMode(cachedRuns,currentFilter());
    if(visible.length&&!visible.some(r=>r.id===selected)){selected=visible[0].id;history.replaceState(null,'','?run='+selected);await refresh();}
  }
});
for(const sel of ['#run-mode-menu','#run-agent-menu','#run-status-menu'])$(sel)?.addEventListener('change',async()=>{
  renderList();
  const visible=filterRunsByMode(cachedRuns,currentFilter());
  if(visible.length&&!visible.some(r=>r.id===selected)){selected=visible[0].id;history.replaceState(null,'','?run='+selected);await refresh();}
});
$('#run-filter-reset').addEventListener('click',resetRunFilter);
$('#refresh-button').addEventListener('click',manualRefresh);
$('#identity-button').addEventListener('click',identity);
$('#identity-dialog').addEventListener('close',hideIdentityToken);
$('#show-token').addEventListener('click',()=>{
  if(!$('#identity-token-panel').hidden)return hideIdentityToken();
  $('#identity-token').value=storedToken();$('#identity-token-panel').hidden=false;
  $('#show-token').textContent='隐藏身份码';$('#show-token').setAttribute('aria-expanded','true');
  $('#identity-token').focus();$('#identity-token').select();
});
$('#logout-button').addEventListener('click',()=>{logout();user=null;$('#identity-button').textContent='标注身份';$('#identity-token').value='';$('#identity-form').reset();identity();});
$('#identity-form').addEventListener('submit',async event=>{
  event.preventDefault();const button=event.submitter;button.disabled=true;$('#identity-error').textContent='';
  try{const form=new FormData(event.target),result=await api('session',{method:'POST',body:{name:form.get('name'),token:form.get('token')}});storeToken(result.token);user=result.user;$('#identity-dialog').close();$('#identity-button').textContent=user.name;notice('标注会保存到服务器，个人身份码可在右上角查看。');await refresh();}
  catch(error){$('#identity-error').textContent=error.message;}finally{button.disabled=false;}
});
$('#launch-button').addEventListener('click',()=>{
  if(!user)return identity();
  if(!settings?.profiles?.length)return notice('服务器尚未配置可启动的模型');
  const title=$('#launch-form').elements.title;
  if(!title.value.trim() || title.value===suggestedRunTitle){
    suggestedRunTitle=defaultRunTitle();
    title.value=suggestedRunTitle;
  }
  $('#launch-error').textContent='';
  $('#launch-dialog').showModal();
});
function updateLaunchModels(){
  const mode=$('#launch-mode').value;
  const profile=settings?.profiles?.find(p=>p.id===$('#launch-profile').value);
  const effort=$('#launch-agent-effort'),options=profile?.effort_options||[];
  if(effort.dataset.profile!==(profile?.id||'')){
    if(effort.dataset.profile&&effort.value)draftEfforts.set(effort.dataset.profile,effort.value);
    effort.replaceChildren(...options.map(value=>new Option(effortLabel(value),value)));
    effort.dataset.profile=profile?.id||'';
    const previous=draftEfforts.get(profile?.id);
    effort.value=options.includes(previous)?previous:(profile?.default_effort||'');
  }
  effort.disabled=!options.length;
  const selectWindow=$('#launch-context-window'),windows=profile?.context_windows||[];
  if(selectWindow.dataset.profile!==(profile?.id||'')){
    if(selectWindow.dataset.profile&&selectWindow.value)draftWindows.set(selectWindow.dataset.profile,selectWindow.value);
    selectWindow.replaceChildren(...windows.map(w=>new Option(windowLabel(w.tokens),String(w.tokens))));
    selectWindow.dataset.profile=profile?.id||'';
    const prior=draftWindows.get(profile?.id);
    if(windows.some(w=>String(w.tokens)===prior))selectWindow.value=prior;
  }
  const windowSpec=windows.find(w=>w.tokens===Number(selectWindow.value));
  $('#window-hint').textContent=windowSpec?`输入 ${windowSpec.max_input_tokens.toLocaleString('en-US')} · 输出 ${windowSpec.max_output_tokens.toLocaleString('en-US')} tokens`:'';
  const graph=settings?.graph_profiles?.find(p=>p.id===$('#launch-graph-profile').value);
  const tsgList=settings?.tsg_profiles||settings?.graph_profiles||[];
  const tsg=tsgList.find(p=>p.id===$('#launch-tsg-profile').value);
  const usesGraph=usesBeliefGraph(mode);
  $('#launch-graph-profile').disabled=!usesGraph||!graph;
  const canUseTSG=usesGraph&&settings?.task_state_organizer_supported!==false;
  $('#launch-tsg-mode-field').hidden=!usesGraph;
  $('#launch-tsg-field').hidden=!usesGraph;
  if(!canUseTSG&&$('#launch-tsg-mode').value==='on')$('#launch-tsg-mode').value='off';
  $('#launch-tsg-mode').disabled=!canUseTSG;
  const tsgOn=canUseTSG&&$('#launch-tsg-mode').value==='on';
  $('#launch-tsg-profile').disabled=!tsgOn||!tsg;
  $('#launch-tsg-profile').title=tsgOn?(tsg?.label||''):'将「Task State 编排方案」切换为「TSG 模型周期编排」后可选';
  if(profile){
    const agentLimit=profile.max_workers_by_mode?.[mode]??profile.max_workers;
    let max=usesGraph&&graph?Math.min(agentLimit,graph.max_workers):agentLimit;
    if(tsgOn&&tsg)max=Math.min(max,tsg.max_workers);
    const routes=[profile,...(usesGraph?[graph]:[]),...(tsgOn?[tsg]:[])];
    const pool=!settings.judge_uses_local_vllm&&routes.every(p=>p?.provider==='litellm')?'remote':'local';
    const poolLimit=settings.task_pool_limits?.[pool]??settings.global_task_limit??2;
    max=Math.min(max,poolLimit);
    $('#launch-pool-note').textContent=`${pool==='remote'?'纯远程池':'本地 vLLM 池'}共享 ${poolLimit} 个任务位，本次最多 ${max}。`;
    const workers=$('#launch-form').elements.workers;
    workers.max=max;workers.value=Math.min(Number(workers.value),max);
  }
  const tsgInfo=tsgOn?` · TSG 模型：${escape(tsg?.label||'GPT-6-Luna · LiteLLM · Thinking 关闭')}`:'';
  const graphInfo=`BCG 模型：${escape(graph?.label||'GPT-6-Luna · LiteLLM · Thinking 关闭')}${tsgInfo}`;
  $('#launch-task-state').disabled=true;
  $('#launch-task-state').checked=usesGraph;
  if($('#launch-task-state-note'))$('#launch-task-state-note').textContent=tsgOn
    ?'按预算和已折叠进度调用独立编排模型。'
    :'复用建图模型，按预算和已折叠进度更新任务状态。';
  $('#launch-context-info').innerHTML=mode==='default'
    ?'单 Agent Default · 按顺序保留系统提示、用户输入、Assistant 回复和工具结果<br>不建图、不注入 Graph、不按最近两轮裁剪；仍受模型上下文长度限制<br>报告生成后自动进行同一套 LLM Judge 评分'
    :mode==='simple_default'
    ?'FrontierAgent simple · 最近 5 条工具结果保留原文，并行结果分别计数；较早的长结果改为简短记录。<br>保留原始问题和 Assistant 交互，不建图，不调用模型生成摘要。'
    :mode==='benchmark_default'
    ?`FrontierAgent (Single Agent) · 预计下次输入达到阈值${windowSpec?.frontier_threshold_tokens?'（'+windowSpec.frontier_threshold_tokens.toLocaleString('en-US')+' tokens）':''}时启动分层压缩。<br>先缩短旧工具结果；仍超过目标${windowSpec?.frontier_relief_tokens?'（'+windowSpec.frontier_relief_tokens.toLocaleString('en-US')+' tokens）':''}时，由同一个 Agent 模型摘要较早的交互。不建图。`
    :mode==='quest'
    ?`QUEST 上下文策略 · 阈值前保留正常交互，达到阈值${windowSpec?.quest_threshold_tokens?'（'+windowSpec.quest_threshold_tokens.toLocaleString('en-US')+' tokens）':''}后由同一模型归纳搜索、来源和已核验或待核验证据。<br>状态附在原始问题后，替换旧交互；不建图。压缩消耗计入 Agent Token。`
    :mode==='clm'
    ?`单 Agent CLM · 固定保留 System 和初始用户任务<br>模型可主动编辑历史 Context 文件。回退阈值：${windowSpec?.clm_threshold_tokens?windowSpec.clm_threshold_tokens.toLocaleString('en-US')+' tokens':'以运行时配置为准'}；超过才回退最近交互，预算提醒本身不触发自动压缩。<br>逐轮保存编辑前后 Context 与模型 I/O；报告生成后自动进行同一套 LLM Judge 评分`
    :`BCG 单调前缀 · 保留用户输入，按预算折叠已确认的步骤。<br>已折叠证据与任务状态构成冻结前缀，最新交互保留原文。<br>${graphInfo}`;
}
$('#launch-profile').addEventListener('change',event=>{
  // Also preselect disabled components, without enabling them. Other changes preserve manual overrides.
  const id=event.currentTarget.value;
  for(const select of [$('#launch-graph-profile'),$('#launch-tsg-profile')]){
    if([...select.options].some(option=>option.value===id))select.value=id;
  }
  updateLaunchModels();
});
$('#launch-context-window').addEventListener('change',updateLaunchModels);
for(const selector of ['#launch-graph-profile','#launch-mode','#launch-tsg-mode','#launch-tsg-profile'])$(selector).addEventListener('change',updateLaunchModels);
$('#launch-form').addEventListener('submit',async event=>{
  event.preventDefault();const button=event.submitter;button.disabled=true;$('#launch-error').textContent='';
  try{
    const form=new FormData(event.target);
    if(!taskPicker)throw new Error('题目选择器尚未加载，请稍后再试。');
    const ids=taskPicker.value();
    const tasks={drb2:ids};
    const body={title:form.get('title'),profile:form.get('profile'),mode:form.get('mode'),tasks,task_state:['bcg','bcg_compaction'].includes(form.get('mode'))||form.has('task_state')};
    if(form.has('agent_reasoning_effort'))body.agent_reasoning_effort=form.get('agent_reasoning_effort');
    body.judge_profile=form.get('judge_profile');
    body.context_window=Number(form.get('context_window'));
    if(['bcg','bcg_compaction'].includes(body.mode)&&form.get('graph_profile')){
      body.graph_profile=form.get('graph_profile');
      body.graph_classification='graph_model';
    }
    if(['bcg','bcg_compaction'].includes(body.mode)&&$('#launch-tsg-mode').value==='on'&&!$('#launch-tsg-mode').disabled){
      body.task_state_organizer=true;
      body.tsg_profile=$('#launch-tsg-profile').value||form.get('tsg_profile');
    }
    for(const key of ['workers','timeout','max_turns','search_calls','fetch_calls'])body[key]=Number(form.get(key));
    const run=await api('runs',{method:'POST',body});
    $('#launch-judge-profile').value=settings.default_judge_profile;
    if(hasActiveFilter()&&!filterRunsByMode([run],currentFilter()).length)resetRunFilter();selected=run.id;history.replaceState(null,'','?run='+selected);event.target.elements.title.value='';suggestedRunTitle='';$('#launch-dialog').close();notice(`${run.number} 已加入队列`);await refresh();
  }catch(error){$('#launch-error').textContent=error.message;}finally{button.disabled=false;}
});
$('#cancel-form').addEventListener('submit',async event=>{
  event.preventDefault();event.submitter.disabled=true;$('#cancel-error').textContent='';
  try{await api(`runs/${cancelTarget}/cancel`,{method:'POST',body:{}});event.target.reset();$('#cancel-dialog').close();notice('已请求停止；正在保留记录并关闭本次专用 Graph 服务');await refresh();}
  catch(error){$('#cancel-error').textContent=error.message;}finally{event.submitter.disabled=false;}
});
$('#retry-form').addEventListener('submit',async event=>{
  event.preventDefault();const button=$('#retry-submit');if(!retryTarget||button.disabled)return;
  button.disabled=true;const {id,...body}=retryTarget;$('#retry-error').textContent='';
  const closers=$('#retry-form').querySelectorAll('[data-close]');for(const el of closers)el.disabled=true;
  try{const r=await api(`runs/${id}/retry-failed`,{method:'POST',body});$('#retry-dialog').close();notice(`${r.number} 的 ${r.task_ids.length} 道失败题已加入队列`);await refresh();}
  catch(error){$('#retry-error').textContent=error.message;}finally{button.disabled=false;for(const el of closers)el.disabled=false;}
});
$('#retry-dialog').addEventListener('cancel',event=>{if($('#retry-submit').disabled)event.preventDefault();});
$('#delete-confirmation').addEventListener('input',()=>{
  $('#delete-submit').disabled=deletingRun||$('#delete-confirmation').value.trim()!==deleteTarget?.number;
});
$('#delete-confirmation').addEventListener('keydown',event=>{
  if(event.key!=='Tab'||event.shiftKey||event.altKey||event.ctrlKey||event.metaKey||event.isComposing)return;
  const field=event.currentTarget,number=deleteTarget?.number;
  if(!number||deletingRun||!$('#delete-dialog').open||field.value===number||!number.startsWith(field.value.toUpperCase()))return;
  event.preventDefault();
  field.value=number;
  field.dispatchEvent(new Event('input',{bubbles:true}));
});
$('#delete-dialog').addEventListener('cancel',event=>{if(deletingRun)event.preventDefault();});
$('#delete-form').addEventListener('submit',async event=>{
  event.preventDefault();
  if(!deleteTarget||deletingRun||$('#delete-confirmation').value.trim()!==deleteTarget.number)return;
  const target={...deleteTarget},button=$('#delete-submit');
  deletingRun=true;button.disabled=true;button.textContent='正在删除…';$('#delete-error').textContent='';
  $('#delete-form').setAttribute('aria-busy','true');
  for(const close of $('#delete-form').querySelectorAll('[data-close]'))close.disabled=true;
  try{
    // Let any poll finish before deleting, so a stale response cannot restore it.
    if(refreshTask)await refreshTask;
    const result=await api(`runs/${target.id}`,{method:'DELETE',body:{confirmation:target.number}});
    if(selected===target.id)selected=0;
    deleteTarget=null;$('#delete-dialog').close();
    notice(result.cleanup_pending?`${target.number} 已移除，部分文件清理失败，请联系维护者检查`:`${target.number} 及其结果、标注已删除`);
  }catch(error){$('#delete-error').textContent=error.message;}
  finally{
    deletingRun=false;button.textContent='永久删除';
    $('#delete-form').setAttribute('aria-busy','false');
    for(const close of $('#delete-form').querySelectorAll('[data-close]'))close.disabled=false;
    button.disabled=!deleteTarget||$('#delete-confirmation').value.trim()!==deleteTarget.number;
    await refresh();
  }
});
try{
  settings=await api('settings');
  const judgeSelect=$('#launch-judge-profile');
  judgeSelect.innerHTML=(settings.judge_profiles||[]).map(p=>`<option value="${escape(p.id)}">${escape(modelLabel(p.model))}（${escape(p.reasoning_effort)}）</option>`).join('');
  judgeSelect.value=settings.default_judge_profile;
  $('#launch-graph-profile').innerHTML=(settings.graph_profiles||[]).map(p=>`<option value="${escape(p.id)}" title="${escape(p.label)}">${escape(modelLabel(p.model))}</option>`).join('');
  $('#launch-graph-profile').value=settings.default_graph_profile||'gpt6-luna';
  const tsgProfiles=settings.tsg_profiles||settings.graph_profiles||[];
  $('#launch-tsg-profile').innerHTML=tsgProfiles.map(p=>`<option value="${escape(p.id)}" title="${escape(p.label)}">${escape(modelLabel(p.model))}</option>`).join('');
  $('#launch-tsg-profile').value=settings.default_tsg_profile||'gpt6-luna';
  for(const option of $('#launch-mode').options){
    option.disabled=!settings.context_modes?.includes(option.value)||(option.value==='clm'&&!settings.clm?.available);
    if(option.value==='clm')option.title=settings.clm?.reason||'模型编辑文件，自行管理上下文';
  }
  const preferredMode=settings.default_context_mode||'bcg_compaction';
  if(![...$('#launch-mode').options].find(o=>o.value===preferredMode)?.disabled)$('#launch-mode').value=preferredMode;
  $('#launch-mode').dispatchEvent(new Event('change'));
  taskPicker=mountTaskPicker($('#launch-task-picker'),{
    defaults:settings.default_tasks.drb2,limit:settings.max_tasks,catalog:settings.task_catalog?.drb2,
  });
  $('#launch-profile').innerHTML=settings.profiles.map(p=>`<option value="${escape(p.id)}">${escape(modelLabel(p.agent))}</option>`).join('');
  if(settings.profiles.length)$('#launch-profile').dispatchEvent(new Event('change'));
  if(storedToken()){try{({user}=await api('session'));}catch{logout();}}
  if(user){$('#identity-button').textContent=user.name;await refresh();}
  else{$('#run-content').innerHTML='<section class="run-heading"><div><h1>测试与标注，集中在一个工作区</h1><p>填写昵称后即可启动或停止测试、查看运行结果、阅读轨迹并独立标注。</p></div></section>';identity();}
}catch(error){$('#connection').textContent='服务不可用';notice(error.message);}
setInterval(()=>{if(!document.hidden)refresh();},3000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
