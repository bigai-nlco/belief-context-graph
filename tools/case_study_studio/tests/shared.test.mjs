import assert from 'node:assert/strict';
import {test} from 'node:test';
import {meanTokensPerTask,runCostView} from '../shared.mjs';

test('per-task token mean uses finished tasks with known usage, independent of judging',()=>{
  const row=(status,agent_tokens,graph_tokens)=>({status,agent_tokens,graph_tokens,judge_tokens:5000});
  assert.deepEqual(meanTokensPerTask([]),{mean:null,count:0});
  assert.deepEqual(meanTokensPerTask([row('running',40,5),row('queued',0,0),row('not_run',0,0),
    row('completed',null,5),row('timeout',100,null)]),{mean:null,count:0});
  assert.deepEqual(meanTokensPerTask([row('completed',101,20),row('timeout',20,0),row('running',100,70)]),
    {mean:70.5,count:2});
  assert.deepEqual(meanTokensPerTask([row('completed',0,0)]),{mean:0,count:1});
});

test('cost card distinguishes unknown, zero and partially estimated USD',()=>{
  assert.equal(runCostView({agent:{unpriced_calls:1}}).total,'—');
  assert.equal(runCostView({agent:{priced_calls:3}}).total,'$0.00');
  const c=runCostView({agent:{priced_calls:1,estimated_calls:1,estimated_usd:.125},
    graph:{priced_calls:1,reported_usd:.25},judge:{priced_calls:1,reported_usd:10,unpriced_calls:1}});
  assert.equal(c.total,'≈ $0.375');
  assert.equal(c.coverage,'含估算');
  assert.equal(c.breakdown,'Agent $0.125 · Graph $0.25');
  assert.equal(runCostView({agent:{unpriced_calls:1}}).coverage,'部分未计价');
  assert.deepEqual(runCostView({judge:{priced_calls:1,reported_usd:10}}),runCostView({}));
});
import {RUN_MODE_OPTIONS,benchmarkLabel,modelLabel,contextModeLabel,compactionModeLabel,runModeSummaryLabel,runModeFilterSummary,collectRunAgentOptions,runAgentFilterSummary,runStatusFilterSummary,filterRunsByMode,remoteLocation,caseLink,defaultRunTitle,bindAIAnnotation,saveSharedCase,taskAnnotationStatus,canAnnotateTask,annotationProgress,reportScoreLabel,runDisplayStatus,runScoreSummary} from '../shared.mjs';

test('model labels use display capitalization without changing API identifiers',()=>{
  assert.equal(modelLabel('gpt-6-luna'),'GPT-6-Luna');
  assert.equal(modelLabel('Qwen3.5-9B'),'Qwen3.5-9B');
  assert.equal(modelLabel('other-model'),'other-model');
  assert.equal(modelLabel(undefined),undefined);
});

test('full-graph ablation is displayed separately from BCG and Default',()=>{
  assert.equal(contextModeLabel('bcg'),'BCG');
  assert.equal(contextModeLabel('bcg_no_retrieval'),'BCG w/o Retrieval');
  assert.equal(contextModeLabel('default'),'Default');
  assert.equal(contextModeLabel(undefined),'BCG');
});

test('run mode labels omit task-state details without relabelling legacy modes',()=>{
  assert.equal(contextModeLabel('bcg',true),'BCG');
  assert.equal(contextModeLabel('bcg_no_retrieval',true),'BCG w/o Retrieval');
  assert.equal(contextModeLabel('bcg',false),'BCG');
  assert.equal(contextModeLabel('bcg_no_retrieval',false),'BCG w/o Retrieval');
  assert.equal(contextModeLabel('default',false),'Default');
  assert.equal(contextModeLabel('default',true),'Default');
  assert.equal(contextModeLabel('bcg',undefined),'BCG');
});

test('run total sums only recorded Judge scores, with zero distinct from unscored',()=>{
  const scored=official_score=>({scoring_status:'official_protocol_scored',official_score});
  assert.deepEqual(runScoreSummary([]),{scored:0,total:0,points:null,average:null});
  assert.deepEqual(runScoreSummary([scored(0)]),{scored:1,total:1,points:0,average:0});
  const pending=[{status:'running'}, {scoring_status:'judge_error',official_score:.5},
    {scoring_status:'not_judged',official_score:1}, {scoring_status:'official_pending',official_score:1},
    ...[null,undefined,NaN,Infinity,'0.5',-.2,1.2].map(scored)];
  assert.deepEqual(runScoreSummary(pending),{scored:0,total:pending.length,points:null,average:null});
  assert.deepEqual(runScoreSummary([scored(.25),scored(.5),scored(0),...pending]),
    {scored:3,total:pending.length+3,points:75,average:25});
  // Aggregate original scores, not rounded per-task labels.
  const summary=runScoreSummary([scored(1/3),scored(1/3),scored(1/3)]);
  assert.equal(summary.points.toFixed(1),'100.0');
  assert.equal(summary.average.toFixed(1),'33.3');
});

test('report judging is separate from report generation and annotation',()=>{
  assert.equal(runDisplayStatus({status:'running',phase:'judging'}),'judging');
  assert.equal(runDisplayStatus({status:'cancelled',phase:'judging'}),'cancelled');
  assert.equal(runDisplayStatus({status:'finished_with_judge_errors',phase:'judging'}),'finished_with_judge_errors');
  assert.equal(reportScoreLabel({status:'completed'}),'待评分');
  assert.equal(reportScoreLabel({status:'running'}),'—');
  assert.equal(reportScoreLabel({scoring_status:'official_protocol_scored',official_score:0}),'0.0 / 100');
  assert.equal(reportScoreLabel({scoring_status:'official_protocol_scored',official_score:0.735}),'73.5 / 100');
  assert.equal(reportScoreLabel({scoring_status:'official_protocol_scored',official_score:1}),'100.0 / 100');
  assert.equal(reportScoreLabel({scoring_status:'official_protocol_scored',official_score:null,status:'completed'}),'待评分');
  assert.equal(reportScoreLabel({scoring_status:'official_protocol_scored',official_score:NaN,status:'completed'}),'待评分');
  assert.equal(reportScoreLabel({scoring_status:'official_pending',official_score:1,status:'completed'}),'待评分');
  assert.equal(reportScoreLabel({scoring_status:'judge_error'}),'评分失败');
  assert.equal(reportScoreLabel({scoring_status:'not_judged'}),'未评分');
  assert.equal(taskAnnotationStatus({scoring_status:'official_protocol_scored',official_score:1}).completed,false);
});

test('annotation progress counts eligible tasks once and excludes failures and drafts',()=>{
  const task=(reviews=[],ai='not_started',changes={})=>({status:'completed',annotatable:true,reviews:reviews.map(status=>({status})),ai_review:{status:ai},...changes});
  assert.deepEqual(annotationProgress([]),{completed:0,total:0});
  assert.deepEqual(annotationProgress([task(['reviewed']),task([],'completed'),task(['reviewed'],'completed'),task(['draft'],'running')]),{completed:3,total:4});
  assert.deepEqual(annotationProgress([task(['reviewed'],'completed',{status:'timeout'}),task([],'completed',{status:'agent_error'}),task([],'not_started',{status:'running'}),task([],undefined,{annotatable:false}),task(['draft'])]),{completed:0,total:1});
  assert.deepEqual(annotationProgress([task([],undefined,{status:'not_run'})]),{completed:0,total:0});
});

test('annotation is only available for successfully completed tasks',()=>{
  assert.equal(canAnnotateTask({status:'completed',annotatable:true}),true);
  assert.equal(canAnnotateTask({status:'completed',annotatable:false}),false);
  assert.equal(canAnnotateTask(undefined),false);
  for(const status of ['failed','timeout','agent_error','worker_error','empty_report','score_error','graph_fallback','interrupted','cancelled','queued','running','not_run','unknown']){
    assert.equal(canAnnotateTask({status,annotatable:true,report:true,ai_review:{status:'completed'}}),false,status);
  }
});

test('either completed human or AI annotation marks the task annotated, never drafts or running jobs',()=>{
  const status=(human,ai)=>taskAnnotationStatus({reviews:human.map(s=>({status:s})),ai_review:{status:ai}});
  assert.deepEqual(status([],'not_started'),{completed:false,inProgress:false,label:'未标注',sources:[]});
  for(const state of ['queued','running'])assert.equal(status([],state).label,'标注中');
  assert.equal(status(['draft'],'failed').completed,false);
  assert.equal(status(['draft'],'not_started').label,'标注中');
  assert.deepEqual(status([],'completed'),{completed:true,inProgress:false,label:'AI 已标注',sources:['AI']});
  assert.deepEqual(status(['reviewed'],'not_started').sources,['人工']);
  assert.equal(status(['reviewed'],'running').label,'人工已标注');
  assert.deepEqual(status(['draft'],'completed').sources,['AI']);
  assert.deepEqual(status(['reviewed','draft'],'completed').sources,['人工','AI']);
  assert.equal(status(['reviewed','draft'],'completed').label,'AI 和人工已标注');
  assert.equal(status(['draft'],'completed').label,'AI 已标注');
});

test('shared routes and labels retain only DeepResearch Bench II',()=>{
  assert.equal(benchmarkLabel('drb2'),'DeepResearch Bench II');
  assert.equal(remoteLocation(''),null);
  assert.deepEqual(remoteLocation('?run=5&benchmark=drb2&task=30'),{run:5,benchmark:'drb2',task:'30'});
  assert.equal(caseLink(5,'drb2','30'),'./index.html?run=5&benchmark=drb2&task=30');
  assert.throws(()=>remoteLocation('?run=5&benchmark=drbench&task=DR0001'),/DeepResearch Bench II/);
  assert.throws(()=>remoteLocation('?run=5&benchmark=drb2&task=..%2Fsecret'),/无效/);
});

test('AI route is separate from personal annotation and read-only',async()=>{
  assert.deepEqual(remoteLocation('?run=1&benchmark=drb2&task=2&review=ai'),{run:1,benchmark:'drb2',task:'2',review:'ai'});
  assert.equal(caseLink(1,'drb2','2','ai'),'./index.html?run=1&benchmark=drb2&task=2&review=ai');
  assert.throws(()=>remoteLocation('?run=1&benchmark=drb2&task=2&review=other'),/类型/);
  await assert.rejects(saveSharedCase({remote:{readOnly:true}}),/只读/);
});

test('AI source locators bind to fresh browser record IDs using path, digest, line and call',()=>{
  const c={files:[{id:'fresh-file',path:'agent/trajectories/react_agent.jsonl',digest:'abc'}],
    sources:[{fileId:'fresh-file',records:[{id:'fresh-record',index:2,call:1,role:'assistant'}]}]};
  const annotation={events:[{sourceRef:'old-random-id',sourceLocator:{path:c.files[0].path,digest:'abc',index:2,call:1}}]};
  assert.equal(bindAIAnnotation(c,annotation).events[0].sourceRef,'record:fresh-record');
  assert.equal(annotation.events[0].sourceRef,'old-random-id','saved annotation is not mutated');
  for(const field of ['path','digest','index','call']){
    const changed=structuredClone(annotation);changed.events[0].sourceLocator[field]='incorrect';
    assert.throws(()=>bindAIAnnotation(c,changed),/不匹配/);
  }
  c.sources[0].records.push({...c.sources[0].records[0],id:'ambiguous-record'});
  assert.throws(()=>bindAIAnnotation(c,annotation),/不匹配/);
});

test('AI reviewer uses only the configured model name, including legacy annotations',()=>{
  const annotation={reviewer:'AI · GPT-6.1-Sol',events:[]};
  for(const model of ['gpt-6.1-sol','another-review-model']){
    assert.equal(bindAIAnnotation({},annotation,model).reviewer,model);
  }
  assert.equal(annotation.reviewer,'AI · GPT-6.1-Sol','stored annotation is not mutated');
});

test('grouped AI occurrences also require exact source binding',()=>{
  const source={path:'agent/trajectories/react_agent.jsonl',digest:'abc',index:2,call:1};
  const other={...source,index:4,call:2};
  const c={files:[{id:'file',path:source.path,digest:'abc'}],sources:[{fileId:'file',records:[
    {id:'one',role:'assistant',index:2,call:1},{id:'two',role:'assistant',index:4,call:2}]}]};
  const annotation={events:[{sourceLocator:source,relatedOccurrences:[{sourceLocator:other}]}]};
  assert.equal(bindAIAnnotation(c,annotation).events[0].relatedOccurrences[0].sourceRef,'record:two');
  annotation.events[0].relatedOccurrences[0].sourceLocator.digest='wrong';
  assert.throws(()=>bindAIAnnotation(c,annotation),/不匹配/);
});

test('new run titles include local date and minute, without seconds',()=>{
  assert.equal(defaultRunTitle(new Date(2026,9,26,15,8,47)), 'DeepResearch Bench II 测试 · 2026-10-26 15:08');
  assert.equal(defaultRunTitle(new Date(2026,0,2,0,3,59)), 'DeepResearch Bench II 测试 · 2026-01-02 00:03');
  assert.equal(defaultRunTitle(new Date(2027,0,1,0,0,0)), 'DeepResearch Bench II 测试 · 2027-01-01 00:00');
});

test('run mode search filters exact context modes, compaction variants, models and keywords',()=>{
  const fixtures=[
    {id:1,number:'RUN-0001',title:'基线 BCG 测试',mode:'bcg',agent:'Qwen3.5-9B',graph:'gpt-6-luna',graph_classification:'graph_model',task_state:true},
    {id:2,number:'RUN-0002',title:'决策分类对照',mode:'bcg',agent:'Qwen3.5-9B',graph:'gpt-6-luna',graph_classification:'decision_model',classifier_model:'gpt-6-luna'},
    {id:3,number:'RUN-0003',title:'压缩最近五轮',mode:'bcg_compaction',compaction_turns:5,compaction_task_state_filter:false,agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:4,number:'RUN-0004',title:'压缩筛选实验',mode:'bcg_compaction',compaction_turns:'all',compaction_task_state_filter:true,agent:'gpt-6-luna',graph:'gpt-6-luna'},
    {id:5,number:'RUN-0005',title:'全图无检索消融',mode:'bcg_no_retrieval',agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:6,number:'RUN-0006',title:'原始上下文基线',mode:'default',agent:'Qwen3.5-9B',graph:null},
    {id:7,number:'RUN-0007',title:'CLM 自编辑实验',mode:'clm',agent:'Qwen3.5-9B',graph:null},
    {id:8,number:'RUN-0008',title:'TSG 编排实验',mode:'bcg_compaction',compaction_turns:5,task_state:true,task_state_organizer:true,agent:'Qwen3.5-9B',graph:'gpt-6-luna',tsg:'Qwen3.5-9B'},
  ];
  const snapshot=structuredClone(fixtures);
  assert.equal(compactionModeLabel(5,false),'最近 5 轮');
  assert.equal(compactionModeLabel('all',true),'全部轮次 · Task State 筛选');
  assert.equal(runModeSummaryLabel(fixtures[3]),'BCG Compaction · 全部轮次 · Task State 筛选');
  assert.deepEqual(RUN_MODE_OPTIONS.map(o=>o.value),['bcg_compaction','bcg','default','simple_default','benchmark_default','quest','clm']);
  const simple={id:9,mode:'simple_default',graph:null};
  assert.equal(runModeSummaryLabel(simple),'Simple Default');
  assert.deepEqual(filterRunsByMode([...fixtures,simple],{modes:['simple_default']}),[simple]);
  const bench={id:10,mode:'benchmark_default',graph:null};
  assert.equal(runModeSummaryLabel(bench),'FrontierAgent (Single Agent)');
  assert.deepEqual(filterRunsByMode([...fixtures,simple,bench],{modes:['benchmark_default']}),[bench]);
  assert.deepEqual(filterRunsByMode([simple],{modes:['default']}),[]);
  assert.deepEqual(filterRunsByMode([simple],{query:'原始 BCG'}),[]);
  assert.deepEqual(filterRunsByMode(fixtures).map(r=>r.id),[1,2,3,4,5,6,7,8]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg']}).map(r=>r.id),[1,2],'exact BCG excludes compaction and no-retrieval');
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg_compaction']}).map(r=>r.id),[3,4,8]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['default']}).map(r=>r.id),[6]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['clm']}).map(r=>r.id),[7]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['default','clm','bcg_compaction']}).map(r=>r.id),[3,4,6,7,8],'multi-select combines chosen modes with OR');
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg','default'],query:'Qwen3.5-9B'}).map(r=>r.id),[1,2,6],'multi-select modes AND with search query');
  assert.equal(runModeFilterSummary([]),'全部模式（可多选）');
  assert.equal(runModeFilterSummary(['bcg_compaction','bcg']),'Compaction + BCG');
  assert.equal(runModeFilterSummary(['bcg_compaction','bcg','default']),'Compaction + BCG 等 3 项');
  assert.deepEqual(filterRunsByMode(fixtures,{query:'compaction 筛选'}).map(r=>r.id),[4]);
  assert.deepEqual(filterRunsByMode(fixtures,{query:'全部轮次'}).map(r=>r.id),[4]);
  assert.deepEqual(filterRunsByMode(fixtures,{query:'无检索'}).map(r=>r.id),[5]);
  assert.deepEqual(filterRunsByMode(fixtures,{query:'decision'}).map(r=>r.id),[2]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg_compaction'],query:'RUN-0003'}).map(r=>r.id),[3]);
  assert.deepEqual(filterRunsByMode(fixtures,{query:'nonexistent-mode'}),[]);
  assert.deepEqual(fixtures,snapshot,'filtering never mutates run records');
});

test('run status filter works orthogonally with context mode and search query',()=>{
  const fixtures=[
    {id:1,number:'RUN-0001',title:'排队压缩实验',mode:'bcg_compaction',status:'queued',agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:2,number:'RUN-0002',title:'运行中压缩实验',mode:'bcg_compaction',status:'running',agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:3,number:'RUN-0003',title:'评分中基线实验',mode:'default',status:'running',phase:'judging',agent:'Qwen3.5-9B',graph:null},
    {id:4,number:'RUN-0004',title:'已完成 TSG 实验',mode:'bcg_compaction',status:'finished',task_state:true,task_state_organizer:true,agent:'gpt-6-luna',graph:'gpt-6-luna',tsg:'Qwen3.5-9B'},
    {id:5,number:'RUN-0005',title:'有失败题实验',mode:'bcg',status:'finished_with_task_errors',agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:6,number:'RUN-0006',title:'已停止实验',mode:'bcg_compaction',status:'cancelled',agent:'Qwen3.5-9B',graph:'gpt-6-luna'},
    {id:7,number:'RUN-0007',title:'中断实验',mode:'clm',status:'interrupted',agent:'Qwen3.5-9B',graph:null},
  ];
  assert.equal(runStatusFilterSummary([]),'全部状态（可多选）');
  assert.equal(runStatusFilterSummary(['running','queued']),'运行中 + 排队中');
  assert.equal(runStatusFilterSummary(['running','queued','finished']),'运行中 + 排队中 等 3 项');
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['running']}).map(r=>r.id),[2,3],'running includes judging phase');
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['queued']}).map(r=>r.id),[1]);
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['finished']}).map(r=>r.id),[4]);
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['finished_with_errors']}).map(r=>r.id),[5]);
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['cancelled']}).map(r=>r.id),[6]);
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['failed']}).map(r=>r.id),[7]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg_compaction'],statuses:['running','queued']}).map(r=>r.id),[1,2],'mode AND status orthogonal intersection');
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg_compaction'],statuses:['finished']}).map(r=>r.id),[4]);
  assert.deepEqual(filterRunsByMode(fixtures,{modes:['bcg'],statuses:['queued']}).map(r=>r.id),[]);
  assert.deepEqual(filterRunsByMode(fixtures,{statuses:['running'],query:'default'}).map(r=>r.id),[3]);
  assert.deepEqual(filterRunsByMode(fixtures,{query:'已停止'}).map(r=>r.id),[6]);
  assert.equal(runAgentFilterSummary([]),'全部 Agent 模型（可多选）');
  assert.equal(runAgentFilterSummary(['Qwen3.5-9B']),'Qwen3.5-9B');
  assert.equal(runAgentFilterSummary(['Qwen3.5-9B','gpt-6-luna']),'Qwen3.5-9B + GPT-6-Luna');
  const opts=collectRunAgentOptions([...fixtures,{id:99,agent:'offline-fixture'}]);
  assert.deepEqual(opts.map(o=>o.value),['Qwen3.5-9B','gpt-6-luna','gpt-6-sol','offline-fixture']);
  assert.equal(runAgentFilterSummary(['gpt6-sol']),'GPT-6-Sol');
  assert.equal(runAgentFilterSummary(['Qwen3.5-9B','gpt-6-luna','offline-fixture'],opts),'Qwen3.5-9B + GPT-6-Luna 等 3 项');
  assert.deepEqual(filterRunsByMode(fixtures,{agents:['gpt-6-luna']}).map(r=>r.id),[4]);
  assert.deepEqual(filterRunsByMode(fixtures,{agents:['GPT-6-Luna']}).map(r=>r.id),[4],'case-insensitive Agent key normalization');
  assert.deepEqual(filterRunsByMode(fixtures,{agents:['Qwen3.5-9B'],modes:['bcg_compaction'],statuses:['running','queued']}).map(r=>r.id),[1,2],'orthogonal mode x agent x status intersection');
  assert.deepEqual(filterRunsByMode(fixtures,{agents:['gpt-6-luna'],statuses:['queued']}).map(r=>r.id),[]);
});
