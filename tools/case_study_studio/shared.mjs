import {loadEvidence} from './evidence-loader.mjs';
import {previewCacheKey,readPreviewCache,writePreviewCache,deletePreviewCache} from './evidence-cache.mjs';

const TOKEN_KEY = 'bcg-studio-personal-token';
const owners = new Map();
export const storedToken = () => {try {return localStorage.getItem(TOKEN_KEY) || '';} catch {return '';}};
export function storeToken(token) {localStorage.setItem(TOKEN_KEY, token);}
export function logout() {localStorage.removeItem(TOKEN_KEY);}
export const benchmarkLabel = id => id === 'drb2' ? 'DeepResearch Bench II' : id;
export const modelLabel = name => name === 'gpt-5.5' ? 'GPT-5.5' : RUN_AGENT_OPTIONS.find(option=>option.value===name)?.label ?? name;
export function contextModeLabel(mode) {
  return {bcg:'BCG',bcg_no_retrieval:'BCG w/o Retrieval',bcg_compaction:'BCG Compaction',default:'Default',simple_default:'Simple Default',benchmark_default:'FrontierAgent (Single Agent)',quest:'QUEST',clm:'CLM'}[mode] || mode || 'BCG';
}
export const usesBeliefGraph = mode => ['bcg','bcg_no_retrieval','bcg_compaction'].includes(mode || 'bcg');
export function compactionModeLabel(turns, filter=false) {
  const base = turns === 'all' ? '全部轮次' : `最近 ${turns ?? 5} 轮`;
  return filter ? `${base} · Task State 筛选` : base;
}
export function classificationModeLabel(run) {
  if (run?.graph_classification === 'decision_model') {
    return run.classifier_model ? `Decision Model (${run.classifier_model})` : 'Decision Model';
  }
  return '原始 BCG';
}
export function runModeSummaryLabel(run) {
  const base = contextModeLabel(run?.mode);
  return run?.mode === 'bcg_compaction'
    ? `${base} · ${compactionModeLabel(run.compaction_turns, run.compaction_task_state_filter)}`
    : base;
}
export const RUN_MODE_OPTIONS = Object.freeze([
  Object.freeze({value:'bcg_compaction',label:'BCG Compaction',short:'Compaction'}),
  Object.freeze({value:'bcg',label:'BCG',short:'BCG'}),
  Object.freeze({value:'default',label:'Default',short:'Default'}),
  Object.freeze({value:'simple_default',label:'Simple Default',short:'Simple Default'}),
  Object.freeze({value:'benchmark_default',label:'FrontierAgent (Single Agent)',short:'FrontierAgent (Single Agent)'}),
  Object.freeze({value:'quest',label:'QUEST',short:'QUEST'}),
  Object.freeze({value:'clm',label:'CLM',short:'CLM'}),
]);
export function matchesRunModeOption(run, option) {
  const rawMode = run?.mode || 'bcg';
  return RUN_MODE_OPTIONS.some(item => item.value === option) && rawMode === option;
}
export function runModeFilterSummary(modes=[]) {
  const chosen = RUN_MODE_OPTIONS.filter(opt => modes.includes(opt.value));
  if (!chosen.length) return '全部模式（可多选）';
  if (chosen.length <= 2) return chosen.map(opt => opt.short).join(' + ');
  return `${chosen[0].short} + ${chosen[1].short} 等 ${chosen.length} 项`;
}
export const RUN_STATUS_OPTIONS = Object.freeze([
  Object.freeze({value:'running',label:'运行中 / 评分中',short:'运行中'}),
  Object.freeze({value:'queued',label:'排队中',short:'排队中'}),
  Object.freeze({value:'finished',label:'已结束（正常完成）',short:'已结束'}),
  Object.freeze({value:'finished_with_errors',label:'已结束 · 有失败 / 未评',short:'有失败'}),
  Object.freeze({value:'cancelled',label:'已停止',short:'已停止'}),
  Object.freeze({value:'failed',label:'失败 / 已中断',short:'失败/中断'}),
]);
export function matchesRunStatusOption(run, option) {
  const s = runDisplayStatus(run || {});
  if (option === 'running') return ['starting', 'running', 'judging'].includes(s);
  if (option === 'queued') return s === 'queued';
  if (option === 'finished') return s === 'finished';
  if (option === 'finished_with_errors') return ['finished_with_task_errors', 'finished_with_judge_errors'].includes(s);
  if (option === 'cancelled') return s === 'cancelled';
  if (option === 'failed') return ['failed', 'interrupted'].includes(s);
  return s === option;
}
export function runStatusFilterSummary(statuses=[]) {
  const chosen = RUN_STATUS_OPTIONS.filter(opt => statuses.includes(opt.value));
  if (!chosen.length) return '全部状态（可多选）';
  if (chosen.length <= 2) return chosen.map(opt => opt.short).join(' + ');
  return `${chosen[0].short} + ${chosen[1].short} 等 ${chosen.length} 项`;
}
export const RUN_AGENT_OPTIONS = Object.freeze([
  Object.freeze({value:'Qwen3.5-9B',label:'Qwen3.5-9B',short:'Qwen3.5-9B'}),
  Object.freeze({value:'gpt-6-luna',label:'GPT-6-Luna',short:'GPT-6-Luna'}),
  Object.freeze({value:'gpt-6-sol',label:'GPT-6-Sol',short:'GPT-6-Sol'}),
]);
export function normalizeAgentOptionValue(agent) {
  const raw = String(agent || '').trim();
  if (!raw) return '';
  const lower = raw.toLowerCase();
  const gpt = /^gpt-?6-(luna|sol)$/.exec(lower);
  if (gpt) return 'gpt-6-'+gpt[1];
  if (lower === 'qwen3.5-9b' || lower === 'qwen35-9b') return 'Qwen3.5-9B';
  return raw;
}
export function collectRunAgentOptions(runs=[], profiles=[]) {
  const map = new Map(RUN_AGENT_OPTIONS.map(opt => [opt.value, opt]));
  for (const profile of Array.isArray(profiles) ? profiles : []) {
    const key = normalizeAgentOptionValue(profile?.agent);
    if (key && !map.has(key)) {
      const text = modelLabel(profile.agent) || key;
      map.set(key, Object.freeze({value:key, label:text, short:text}));
    }
  }
  for (const run of Array.isArray(runs) ? runs : []) {
    const key = normalizeAgentOptionValue(run?.agent);
    if (key && !map.has(key)) {
      const text = modelLabel(run.agent) || key;
      map.set(key, Object.freeze({value:key, label:text, short:text}));
    }
  }
  return [...map.values()];
}
export function matchesRunAgentOption(run, option) {
  const target = normalizeAgentOptionValue(option);
  return Boolean(target) && normalizeAgentOptionValue(run?.agent) === target;
}
export function runAgentFilterSummary(agents=[], options=RUN_AGENT_OPTIONS) {
  const normalized = agents.map(normalizeAgentOptionValue).filter(Boolean);
  const pool = Array.isArray(options) && options.length ? options : RUN_AGENT_OPTIONS;
  const known = pool.filter(opt => normalized.includes(opt.value));
  const extra = normalized
    .filter(val => !known.some(opt => opt.value === val))
    .map(val => ({value:val, short:modelLabel(val) || val}));
  const chosen = [...known, ...extra];
  if (!chosen.length) return '全部 Agent 模型（可多选）';
  if (chosen.length <= 2) return chosen.map(opt => opt.short).join(' + ');
  return `${chosen[0].short} + ${chosen[1].short} 等 ${chosen.length} 项`;
}
const STATUS_SEARCH_ALIASES = Object.freeze({
  queued: '排队中 queued 待运行',
  starting: '正在启动 运行中 starting running',
  running: '运行中 running',
  judging: '报告评分中 评分中 judging running',
  finished: '已结束 正常完成 finished completed',
  finished_with_task_errors: '已结束 有失败 部分失败 finished_with_task_errors',
  finished_with_judge_errors: '已结束 评分未完成 finished_with_judge_errors',
  cancelled: '已停止 已取消 cancelled stopped',
  failed: '启动失败 执行失败 失败 failed',
  interrupted: '已中断 中断 interrupted',
});
export function filterRunsByMode(runs, {modes=[], mode='', agents=[], agent='', statuses=[], status='', query=''}={}) {
  if (!Array.isArray(runs)) return [];
  const selectedModes = [
    ...(Array.isArray(modes) ? modes : modes ? [...modes] : []),
    ...(mode ? [mode] : []),
  ].map(m => String(m || '').trim()).filter(Boolean);
  const selectedAgents = [
    ...(Array.isArray(agents) ? agents : agents ? [...agents] : []),
    ...(agent ? [agent] : []),
  ].map(normalizeAgentOptionValue).filter(Boolean);
  const selectedStatuses = [
    ...(Array.isArray(statuses) ? statuses : statuses ? [...statuses] : []),
    ...(status ? [status] : []),
  ].map(s => String(s || '').trim()).filter(Boolean);
  const terms = String(query || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
  return runs.filter(run => {
    const rawMode = run?.mode || 'bcg';
    if (selectedModes.length && !selectedModes.some(opt => matchesRunModeOption(run, opt))) return false;
    if (selectedAgents.length && !selectedAgents.some(opt => matchesRunAgentOption(run, opt))) return false;
    if (selectedStatuses.length && !selectedStatuses.some(opt => matchesRunStatusOption(run, opt))) return false;
    if (!terms.length) return true;
    const displayStatus = runDisplayStatus(run || {});
    const aliases = [
      rawMode,
      runModeSummaryLabel(run),
      rawMode === 'bcg_compaction' ? '压缩 compaction' : '',
      rawMode === 'bcg_no_retrieval' ? '无检索 全图 no retrieval without retrieval' : '',
      rawMode === 'default' ? '默认 基线 baseline' : '',
      rawMode === 'simple_default' ? '简单 基线 baseline FrontierAgent' : '',
      rawMode === 'benchmark_default' ? '分层压缩 摘要 基线 baseline FrontierAgent' : '',
      usesBeliefGraph(rawMode) ? classificationModeLabel(run) : '',
      run?.graph_classification === 'decision_model' ? 'decision_model 决策分类' : '',
      run?.task_state ? '任务状态 task state' : '',
      run?.task_state_organizer ? 'tsg 编排 organizer 模型编排' : '',
      displayStatus || '',
      STATUS_SEARCH_ALIASES[displayStatus] || '',
      run?.number || '',
      run?.title || '',
      modelLabel(run?.agent || '') || '',
      run?.agent || '',
      modelLabel(run?.graph || '') || '',
      run?.graph || '',
      modelLabel(run?.tsg || '') || '',
      run?.tsg || '',
    ].join(' ').toLowerCase();
    return terms.every(term => aliases.includes(term));
  });
}
export const canAnnotateTask = task => task?.status === 'completed' && task.annotatable === true;
export const canViewRecords = task => task?.viewable === true;
export const runDisplayStatus = run => run.status === 'running' && run.phase === 'judging' ? 'judging' : run.status;
export function reportScoreLabel(task) {
  if(task.scoring_status === 'official_protocol_scored' && Number.isFinite(task.official_score))
    return `${(task.official_score * 100).toFixed(1)} / 100`;
  if(task.scoring_status === 'judge_error') return '评分失败';
  if(task.scoring_status === 'not_judged') return '未评分';
  return task.status === 'completed' ? '待评分' : '—';
}
export function runScoreSummary(tasks) {
  const scores=tasks.filter(task=>task.scoring_status==='official_protocol_scored'
    && Number.isFinite(task.official_score) && task.official_score>=0 && task.official_score<=1);
  const points=scores.length?scores.reduce((sum,task)=>sum+task.official_score*100,0):null;
  return {scored:scores.length,total:tasks.length,points,average:points===null?null:points/scores.length};
}
export function taskAnnotationStatus(task) {
  const reviews=task.reviews||[],ai=task.ai_review?.status;
  const humanDone=reviews.some(r=>r.status==='reviewed'),aiDone=ai==='completed';
  const completed=humanDone||aiDone;
  const inProgress=!completed&&(reviews.some(r=>r.status==='draft')||['queued','running'].includes(ai));
  const sources=completed?[...(humanDone?['人工']:[]),...(aiDone?['AI']:[])]:[];
  const label=humanDone&&aiDone?'AI 和人工已标注':aiDone?'AI 已标注':humanDone?'人工已标注':inProgress?'标注中':'未标注';
  return {completed,inProgress,label,sources};
}
export function annotationProgress(tasks) {
  const eligible=tasks.filter(canAnnotateTask);
  return {completed:eligible.filter(t=>taskAnnotationStatus(t).completed).length,total:eligible.length};
}
export function defaultRunTitle(date=new Date()) {
  const pad=value=>String(value).padStart(2,'0');
  const stamp=`${date.getFullYear()}-${pad(date.getMonth()+1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  return `${benchmarkLabel('drb2')} 测试 · ${stamp}`;
}
export async function api(path, {method='GET', body, token=storedToken()}={}) {
  const headers = {};
  if(token) headers.Authorization = 'Bearer ' + token;
  if(body !== undefined) headers['Content-Type'] = 'application/json';
  const response = await fetch('/api/' + path, {method,headers,body:body===undefined?undefined:JSON.stringify(body),cache:'no-store'});
  const data = await response.json();
  if(!response.ok) {const error=new Error(data.error || '请求失败');error.status=response.status;throw error;}
  return data;
}
export function remoteLocation(search=location.search) {
  const q=new URLSearchParams(search);
  if(!q.has('run')) return null;
  const run=q.get('run'),benchmark=q.get('benchmark'),task=q.get('task');
  if(benchmark !== 'drb2') throw new Error('共享页面仅保留 DeepResearch Bench II；其他 Benchmark 的历史文件和标注仍保留在服务器');
  if(!/^\d+$/.test(run) || !/^[A-Za-z0-9_-]{1,80}$/.test(task||'')) throw new Error('运行或任务链接无效');
  if(q.has('review') && q.get('review') !== 'ai') throw new Error('标注类型无效');
  if(q.has('view') && (q.get('view') !== 'records' || q.has('review'))) throw new Error('浏览类型无效');
  return {run:Number(run),benchmark,task,...(q.get('review')==='ai'?{review:'ai'}:{}),...(q.get('view')==='records'?{view:'records'}:{})};
}
export const casePath = remote => `runs/${remote.run}/tasks/${remote.benchmark}/${encodeURIComponent(remote.task)}`;
export const caseLink = (run,benchmark,task,review) => './index.html?' + new URLSearchParams({run,benchmark,task,...(review==='ai'?{review}:{})});
export const recordsLink = (run,benchmark,task) => caseLink(run,benchmark,task)+'&view=records';

// Browser source IDs change on every import. Bind only by original file hash,
// path, JSONL line and call, never by task ID or call alone.
export function bindAIAnnotation(c, annotation, model) {
  const result=structuredClone(annotation);
  if(model) result.reviewer=model;
  for(const event of result.events.flatMap(e=>[e,...(e.relatedOccurrences||[])])) {
    const p=event.sourceLocator;
    const files=c.files.filter(f=>f.path===p?.path && f.digest===p?.digest);
    const records=c.sources.filter(s=>files.some(f=>f.id===s.fileId)).flatMap(s=>s.records)
      .filter(r=>r.index===p?.index && String(r.call)===String(p?.call) && r.role==='assistant');
    if(records.length!==1) throw new Error('AI 标注与原始证据不匹配，未关联到其他轮次');
    event.sourceRef='record:'+records[0].id;
  }
  return result;
}

function validatePreview(value,remote,sha) {
  const p=value.projection;
  if(!/^[a-f0-9]{64}$/.test(sha||'') || p?.kind!=='review-preview' || p.version!==1 || p.source_sha256!==sha || !Array.isArray(p.omitted_files))
    throw new Error('AI 标注的证据版本已变化，未加载不同版本的结果');
  validateTask(value.c,remote);
}
function validateTask(c,remote) {
  // Routes use the runner's short name; exported results use the adapter's
  // canonical name. Only this explicit pair identifies the same benchmark.
  const benchmarkKey=name=>name==='drb2'?'deepresearch_bench_ii':name;
  if(String(c.taskId)!==String(remote.task)||benchmarkKey(c.benchmark)!==benchmarkKey(remote.benchmark))
    throw new Error('证据与当前任务不匹配');
}
async function fetchEvidence(remote,preview=false) {
  const resource=remote.view==='records'?'records':'evidence';
  const response=await fetch('/api/'+casePath(remote)+'/'+resource+(preview?'-preview':''),{
    headers:{Authorization:'Bearer '+storedToken()},cache:'no-store'});
  if(!response.ok)throw new Error((await response.json()).error||'证据加载失败');
  return response;
}

export async function loadSharedCase(remote, cached=[]) {
  const token=storedToken();
  const isAI=remote.review==='ai';
  const isRecords=remote.view==='records';
  const [{user},run,review]=await Promise.all([api('session'),api(`runs/${remote.run}`),isRecords?Promise.resolve({}):api(casePath(remote)+(isAI?'/ai-review':'/annotation'))]);
  if(isAI && review.status!=='completed') throw new Error('AI 标注尚未完成，请返回运行页面查看进度');
  const key=isAI?previewCacheKey(remote,review.evidence_sha):null;
  let value=isAI?await readPreviewCache(key):null,sha=review.evidence_sha;
  if(value) {
    try{validatePreview(value,remote,sha);bindAIAnnotation(value.c,review.annotation,review.model);}
    catch{await deletePreviewCache(key);value=null;}
  }
  if(!value) {
    const response=await fetchEvidence(remote,isAI||isRecords);
    sha=response.headers.get('X-Evidence-SHA256');
    if(isAI&&sha!==review.evidence_sha)throw new Error('AI 标注的证据版本已变化，未加载不同版本的结果');
    value=await loadEvidence(await response.blob());
    validateTask(value.c,remote);
    if(isRecords)validatePreview(value,remote,sha);
    if(isAI){
      validatePreview(value,remote,sha);
      bindAIAnnotation(value.c,review.annotation,review.model);
      // Cache evidence only; personal identity and annotations are attached below.
      void writePreviewCache(key,value);
    }
  }
  let c=value.c;
  c.id=`shared-${remote.run}-${remote.benchmark}-${remote.task}-${isRecords?'records':isAI?'ai':user.id}`;
  c.remote={...remote,user,revision:review.revision,evidence_sha:sha,dirty:false,readOnly:isAI||isRecords,
    deferredEvidence:(isAI||isRecords)&&value.projection.omitted_files.length>0};
  if(isRecords)return {c,run,user};
  if(isAI) {
    c.annotation=bindAIAnnotation(c,review.annotation,review.model);
    c.remote.ai={model:review.model,reasoning_effort:review.reasoning_effort,usage:review.usage,coverage:review.coverage,finished_at:review.finished_at};
    return {c,run,user};
  }
  if(review.annotation) c.annotation=review.annotation;
  c.annotation.reviewer=user.name;
  const local=typeof cached==='function'?await cached(c.id):cached.find(x=>x.id===c.id);
  const draft=local?.remote?.dirty?local:null;
  if(draft) {
    c=draft;
    c.remote.conflict=c.remote.revision!==review.revision || c.remote.evidence_sha!==sha;
  }
  owners.set(c.id,token);
  return {c,run,user};
}

export async function loadFullSharedEvidence(c) {
  if(!c.remote?.deferredEvidence)return c;
  const response=await fetchEvidence(c.remote);
  if(response.headers.get('X-Evidence-SHA256')!==c.remote.evidence_sha)
    throw new Error('完整 Graph 与标注的证据版本不匹配');
  const value=await loadEvidence(await response.blob()),full=value.c;
  if(value.projection)throw new Error('未获得完整证据，请重试');
  validateTask(full,c.remote);
  if(c.files.some(f=>!full.files.some(g=>f.path===g.path&&f.digest===g.digest)))
    throw new Error('完整 Graph 与已加载的证据不匹配');
  full.id=c.id;
  full.remote={...c.remote,deferredEvidence:false,graphLoading:false,graphError:''};
  full.annotation=c.remote.view==='records'?c.annotation:bindAIAnnotation(full,c.annotation,c.remote.ai?.model);
  return full;
}

export async function saveSharedCase(c) {
  if(c.remote?.readOnly) throw new Error('当前页面只读，不会写入或覆盖标注');
  if(!owners.has(c.id) || owners.get(c.id)!==storedToken()) throw new Error('登录身份已变化。请先导出草稿备份，再重新打开任务');
  const annotation=structuredClone(c.annotation),before=JSON.stringify(annotation);
  const result=await api(casePath(c.remote)+'/annotation',{method:'PUT',body:{
    revision:c.remote.revision,evidence_sha:c.remote.evidence_sha,annotation}});
  c.remote.revision=result.revision;
  c.remote.dirty=JSON.stringify(c.annotation)!==before;
  c.remote.conflict=false;
  return result;
}
const endedTaskStatuses = new Set(['completed','timeout','agent_error','worker_error','empty_report',
  'score_error','graph_fallback','interrupted','cancelled']);

export function meanTokensPerTask(tasks) {
  let sum=0, count=0;
  for(const {status,agent_tokens,graph_tokens} of tasks) {
    if(!endedTaskStatuses.has(status) || !Number.isFinite(agent_tokens) || !Number.isFinite(graph_tokens)) continue;
    sum+=agent_tokens+graph_tokens;
    count++;
  }
  return {mean:count ? sum/count : null, count};
}

// Model API charges for recorded calls; a missing price is not a zero charge.
export function runCostView(cost) {
  const stages = [['Agent', cost?.agent], ['Graph', cost?.graph]];
  const usd = n => n > 0 && n < 0.0001 ? '<$0.0001' : '$' + n.toLocaleString('en-US', {
    minimumFractionDigits:2, maximumFractionDigits:n < 1 ? 4 : 2});
  const value = s => (s.reported_usd || 0) + (s.estimated_usd || 0);
  const known = stages.some(([,s]) => s?.priced_calls > 0);
  const missing = stages.reduce((n,[,s]) => n + (s?.unpriced_calls || 0), 0);
  const estimated = stages.some(([,s]) => s?.estimated_calls > 0);
  return {
    total:known ? (estimated ? '≈ ' : '') + usd(stages.reduce((n,[,s]) => n + (s ? value(s) : 0),0)) : '—',
    coverage:missing ? '部分未计价' : known ? (estimated ? '含估算' : '已记录') : '暂无费用记录',
    breakdown:stages.map(([name,s]) => name+' '+(s?.priced_calls ? usd(value(s)) : '—')).join(' · '),
  };
}
