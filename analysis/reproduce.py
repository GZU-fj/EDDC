# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Recompute the paper's saved outcomes. Standard library; no model/environment imports."""
import argparse,collections,csv,hashlib,json,math,os,statistics,subprocess,sys
from pathlib import Path
RUNS=[
 ('EDDC','eddc_v1_2_1_main_10ep_500steps_seed123',10,-184.6,60.732930843891346),
 ('DRL','drl_only_all_agents_10ep_500steps_seed123_20260911_153406',10,-224.0,154.43373264211994),
 ('GPT-5.6-Luna hybrid','castro_1llm4keep_gpt56_luna_20260916_230040_357998745',2,-269.0,69.29646455628166),
 ('GPT-5.5 hybrid','castro_1llm4keep_gpt55_20260916_225958_727882977',2,-364.5,51.61879502661797),
 ('GPT-6-Luna all-LLM','castro_gpt6luna_20261002_202952_890878584',3,-2937.3333333333335,1077.7060514506418),
 ('GPT-6.1-Sol all-LLM','castro_gpt61sol_20261002_204908_141281840',3,-3417.3333333333335,382.7810514293169),
 ('GPT-6-Luna hybrid','castro_1llm4keep_gpt6luna_20261003_151551_625758866',3,-242.66666666666666,101.39197864394073),
 ('GPT-6.1-Sol hybrid','castro_1llm4keep_gpt61sol_20261003_151635_844941117',3,-236.33333333333334,32.86842456421258)]
MAIN='runs/contrast_experiment/eddc_v1_2_1_action_endpoint_xai_panel_main100_v2_4_offline_main_20260910T015735625637Z_131b1930'
AUTO='eddc/contrast_experiment/frozen_verifiability_outputs/20260918_paper_automatic_analysis_v21_02'
def extended(p):
 p=Path(p).absolute()
 return Path('\\\\?\\'+str(p)) if os.name=='nt' and not str(p).startswith('\\\\?\\') else p
def sha(p):
 h=hashlib.sha256()
 with extended(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def rows(p):
 with extended(p).open(encoding='utf-8-sig') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def write_json(p,d):extended(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write_csv(p,rs):
 rs=list(rs)
 if not rs:return
 with extended(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def typ(x):return str(x or 'UNKNOWN').strip('[]').split()[0]
def key(x):return x['episode'],x['step'],x['agent']
def check(ok,message):
 if not ok:raise ValueError(message)
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parents[1]/'data/recompute')
 parser.add_argument('--output-dir',type=Path,required=True)
 parser.add_argument('--skip-typed-audit',action='store_true',help='Skip the separately reported rule/identity audit, not enabled by default')
 args=parser.parse_args();root=args.data_root.resolve();out=args.output_dir.resolve()
 check(root.is_dir(),'Missing data root');check(out!=root and root not in out.parents,'Output cannot be inside input data');check(not out.exists(),'Output already exists; choose a new directory')
 public_mode=(root/'manifest.json').is_file() or (root/'historical_identities.json').is_file()
 if public_mode:
  import public_data
  public_data.verify_package(root,Path(__file__).resolve().parents[1])
 out.mkdir(parents=True);used={};report={'status':'IN_PROGRESS','additional_model_calls':0,'additional_environment_steps':0,'new_policy_forwards':0}
 def source(rel):
  p=root/rel;check(extended(p).is_file(),'Missing input: '+rel)
  if rel not in used:used[rel]=sha(p)
  return p
 try:
  rewards=[];episodes=[];curves=[];profiles=[];component_rows=[];component_means={};ed_traces=None
  for label,name,n,expected,sd in RUNS:
   run='runs/baseline/'+name;prefix=run+('/results' if label not in ['EDDC','DRL'] else '')
   es=list(rows(source(prefix+'/episodes.jsonl')));check(len(es)==n and len({e['episode'] for e in es})==n,'Episode count '+label)
   vals=[e['total_reward'] for e in es];check(math.isclose(statistics.mean(vals),expected,abs_tol=1e-8),'Reward '+label);check(math.isclose(statistics.stdev(vals),sd,abs_tol=1e-8),'SD '+label)
   rewards.append(dict(method=label,n=n,mean=statistics.mean(vals),sample_sd=statistics.stdev(vals)))
   episodes.extend(dict(method=label,episode=e['episode'],seed=e['episode_seed'],reward=e['total_reward']) for e in es)
   steps=collections.defaultdict(list);sums=collections.defaultdict(collections.Counter);seen=set()
   fn='reward_components.jsonl' if label in ['EDDC','DRL'] else 'step_rewards.jsonl'
   for d in rows(source(prefix+'/'+fn)):
    k=(d['episode'],d['step']);check(k not in seen,'Duplicate step');seen.add(k)
    v=d['observed_wrapper_step_reward'] if label in ['EDDC','DRL'] else d['team_reward'];steps[d['episode']].append((d['step'],v))
    if label in ['EDDC','DRL']:
     cc=collections.Counter()
     for c in d['components']:cc[c['component_type']]+=c['contribution']
     check(math.isclose(sum(cc.values()),v,abs_tol=1e-8),'Reward component reconciliation');sums[d['episode']].update(cc)
   matrix=[]
   for e in es:
    ss=sorted(steps[e['episode']]);want=500 if label in ['EDDC','DRL'] else 499
    check(len(ss)==want and [s for s,v in ss]==list(range(want)),'Transition count/order '+label)
    total=0;cum=[]
    for s,v in ss:total+=v;cum.append(total)
    check(math.isclose(total,e['total_reward'],abs_tol=1e-8),'Episode reconciliation '+label);matrix.append(cum)
   for i,vs in enumerate(zip(*matrix),1):curves.append(dict(method=label,step=i,n=n,mean=statistics.mean(vs),sample_sd=statistics.stdev(vs)))
   if sums:
    total=collections.Counter()
    for ep,cc in sums.items():total.update(cc)
    component_means[label]={k:v/n for k,v in total.items()}
    component_rows.extend(dict(method=label,component=k,total=v,mean=v/n,n=n) for k,v in total.items())
   ts=list(rows(source(prefix+'/action_execution_trace.jsonl')));check(len(ts)==len({key(t) for t in ts}),'Duplicate trace tick')
   if label=='EDDC':ed_traces=ts
   byep=collections.defaultdict(collections.Counter);in_progress={}
   for t in sorted(ts,key=lambda x:(x['episode'],x['agent'],x['step'])):
    if label in ['EDDC','DRL']:
     eligible=t['eligible_blue_action_record'] is True;action=t.get('wrapper_combined_action')
    else:
     stream=(t['episode'],t['agent'])
     eligible=not in_progress.get(stream,False);action=t.get('submitted_action')
     in_progress[stream]=t['action_success']=='IN_PROGRESS'
    if eligible and action is not None:byep[t['episode']][typ(action)]+=1
   types=sorted(set().union(*(set(x) for x in byep.values())))
   for action in types:
    vs=[100*c[action]/sum(c.values()) for c in byep.values()];profiles.append(dict(method=label,action=action,n=len(vs),mean_percentage=statistics.mean(vs),sample_sd=statistics.stdev(vs)))
  write_csv(out/'online_rewards.csv',rewards);write_csv(out/'episode_rewards.csv',episodes);write_csv(out/'cumulative_rewards.csv',curves);write_csv(out/'reward_components.csv',component_rows);write_csv(out/'action_distribution.csv',profiles)
  profile_lookup={(r['method'],r['action']):r['mean_percentage'] for r in profiles}
  for k,v in {( 'EDDC','AllowTrafficZone'):43.40,('DRL','AllowTrafficZone'):43.24,('EDDC','Analyse'):17.70,('DRL','Analyse'):16.68,('GPT-6-Luna all-LLM','Analyse'):48.79,('GPT-6.1-Sol all-LLM','DeployDecoy'):67.70}.items():
   check(round(profile_lookup[k],2)==v,'Paper action profile '+str(k))
  report['online_rewards']=rewards;report['reward_components']=component_means;report['action_profile_definition']='New submissions only: EDDC/DRL eligible flag; Castro previous same-agent tick not IN_PROGRESS. Unweighted episode proportions.'
  paired={label:{r['seed']:r['reward'] for r in episodes if r['method']==label} for label in ['EDDC','DRL']}
  check(set(paired['EDDC'])==set(paired['DRL']) and len(paired['EDDC'])==10,'Paired episode seed identity')
  differences=[dict(seed=seed,eddc=paired['EDDC'][seed],drl=paired['DRL'][seed],difference=paired['EDDC'][seed]-paired['DRL'][seed]) for seed in sorted(paired['EDDC'])]
  check(math.isclose(statistics.mean(r['difference'] for r in differences),39.4),'Paired difference')
  report['paired_comparison']=dict(n=10,mean_difference=39.4,penalty_reduction_percent=100*39.4/224)
  write_csv(out/'paired_rewards.csv',differences)
  # Decision eligibility, review, repair and execution are separate denominators.
  decs=list(rows(source('runs/baseline/'+RUNS[0][1]+'/llm_explanations.jsonl')));dm={key(d):d for d in decs};tm={key(t):t for t in ed_traces};check(len(dm)==len(decs)==15422,'Decision identity/count')
  check(len(tm)==25000 and sum(t['eligible_blue_action_record'] is True for t in ed_traces)==15422,'Tick denominator')
  funnel=collections.Counter();links={};pending={};overrides=[]
  for d in decs:
   k=key(d);t=tm[k];check(t['eligible_blue_action_record'] is True,'Ineligible joined decision');check(d['override_recommended']==d['override_applied'],'Override disagreement')
   check(str(t['submitted_action'])==str(t['applied_action']),'Submitted/applied mismatch')
   a=d.get('generated_strategy_audit') or {};di=(d.get('security_report') or {}).get('llm_diagnostics') or {}
   for field,v in [('audited',d.get('audit_executed') is True),('generation_attempted','strategy_generation' in di),('second_audit_recorded',bool(a)),('second_audit_approved',a.get('approved') is True and a.get('decision')=='approve'),('applied_alternative',d.get('applied_action_source')=='eddc_generated_strategy'),('applied_fallback',d.get('applied_action_source')=='eddc_fail_closed_fallback')]:funnel[field]+=int(v)
   if d['override_applied']:overrides.append(k)
  for t in sorted(ed_traces,key=lambda x:(x['episode'],x['agent'],x['step'])):
   stream=(t['episode'],t['agent']);k=key(t);status=t['execution_status']
   if t['eligible_blue_action_record'] is True:
    # A second pending submission is ambiguous and must never be silently overwritten.
    if status=='submitted_started_wait':check(stream not in pending,'Ambiguous pending submission');pending[stream]=t
    elif status=='submitted_and_executed' and str(t['executed_action']).strip('[]')==t['wrapper_combined_action']:links[k]=('same_tick_confirmed',t['step'])
   elif status=='in_progress_completed' and stream in pending:
    prior=pending.pop(stream)
    if str(t['executed_action']).strip('[]')==prior['wrapper_combined_action']:links[key(prior)]=('delayed_confirmed',t['step'])
  check(len(overrides)==105 and all(k in links for k in overrides),'Unconfirmed intervention')
  check(funnel['audited']==10154 and funnel['applied_alternative']==104 and funnel['applied_fallback']==1,'Intervention totals')
  check(funnel['generation_attempted']==1919 and funnel['second_audit_recorded']==1907 and funnel['second_audit_approved']==1463,'Repair funnel')
  report['intervention']=dict(decisions=len(decs),ticks=len(ed_traces),preapproved=len(decs)-funnel['audited'],overrides=len(overrides),confirmed_overrides=len(overrides),**dict(funnel))
  dispositions=collections.Counter(d['execution_disposition'] for d in decs)
  check(dict(dispositions)==dict(original_approved=13503,preserve_original=1814,generated_override=104,monitor_override=1),'Final dispositions')
  retention=[]
  for label,selected in [('Restore',[d for d in decs if typ(d['original_action'])=='Restore']),('Other actions',[d for d in decs if typ(d['original_action'])!='Restore'])]:
   retention.append(dict(proposal=label,total=len(selected),original=sum(not d['override_applied'] for d in selected),alternative=sum(d['applied_action_source']=='eddc_generated_strategy' for d in selected),fallback=sum(d['applied_action_source']=='eddc_fail_closed_fallback' for d in selected)))
  check(retention[0]==dict(proposal='Restore',total=888,original=783,alternative=104,fallback=1),'Restore retention table')
  check(collections.Counter(links[k][0] for k in overrides)==dict(delayed_confirmed=104,same_tick_confirmed=1),'Execution completion type')
  report['dispositions']=dict(dispositions);write_csv(out/'intervention_retention.csv',retention);write_csv(out/'dispositions.csv',[dict(disposition=k,count=v) for k,v in dispositions.items()])
  write_csv(out/'repair_funnel.csv',[dict(stage=k,count=v) for k,v in funnel.items()]);write_csv(out/'execution_confirmations.csv',[dict(episode=k[0],step=k[1],agent=k[2],link=links[k][0],completion_step=links[k][1],source=dm[k]['applied_action_source']) for k in overrides])
  # Recompute equality from canonical saved views, not only summary booleans.
  off=list(rows(source(MAIN+'/results.jsonl')));check(len(off)==len({d['record_id'] for d in off})==100,'main100 identity');check(collections.Counter(d['episode'] for d in off)=={i:20 for i in range(5)},'main100 episode balance')
  counts=collections.Counter();byep=collections.Counter()
  for d in off:
   check(d['status']=='VALID','main100 terminal status')
   for kind in ['action','control_decision','disposition','strict_decision']:
    c=d['endpoint_comparison'][kind+'_equivalence'];eq=c['expected']==c['observed'];check(eq==c['equivalent'],'Saved equivalence mismatch');counts[kind]+=eq
    if kind=='strict_decision':byep[d['episode']]+=eq
  check(dict(counts)==dict(action=99,control_decision=99,disposition=92,strict_decision=92),'main100 counts')
  check([byep[i] for i in range(5)]==[19,17,17,19,20],'main100 per-episode matches')
  report['main100']=dict(counts);write_csv(out/'offline_consistency.csv',[dict(component=k,matches=v,n=100) for k,v in counts.items()]);write_csv(out/'offline_by_episode.csv',[dict(episode=k,matches=v,n=20) for k,v in sorted(byep.items())])
  facts=[]
  for dataset,expected in [('main100',(81,243,0,1065)),('eval100',(70,60,0,649))]:
   rs=list(rows(source(AUTO+'/'+dataset+'_eddc/records.jsonl')));check(len(rs)==100,'Factual record denominator')
   c=collections.Counter();F=0
   for d in rs:
    check(d['eligibility']=='APPLICABLE' and d['scoring_state']=='SCORED','Factual completion')
    claims=d['claims'];check(len({x['claim_id'] for x in claims})==len(claims),'Duplicate factual claim');F+=bool(claims);c.update(x['label'] for x in claims)
   check((F,c['M'],c['C'],c['U'])==expected,'Factual counts '+dataset)
   facts.append(dict(dataset=dataset,assigned=100,applicable=100,completed=100,F=F,M=c['M'],C=c['C'],U=c['U'],FOC=F,VC=100*(c['M']+c['C'])/sum(c.values()),SR=100*c['M']/(c['M']+c['C']),CR=100*c['C']/(c['M']+c['C'])))
  write_csv(out/'factual_verification.csv',facts);report['factual_verification']=facts
  # Retain published comparison values as external reported results, not local reruns.
  paper_dir = 'EDDC-paper' if public_mode else 'EDDC\u82f1\u6587'
  rel = f'eddc/paper/my_paper/{paper_dir}/experiment_revision_20260912/data/castro_reported_rewards.csv'
  p=source(rel)
  with p.open(encoding='utf-8-sig') as f:published=list(csv.DictReader(f))
  write_csv(out/'published_comparisons.csv',published)
  if not args.skip_typed_audit:
   cmd=[sys.executable,'-B',str(Path(__file__).with_name('typed_audit_public.py' if public_mode else 'typed_audit.py')),'--data-root',str(root),'--output-dir',str(out/'typed')]
   result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
   (out/'typed_audit.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8');check(result.returncode==0,'Typed audit failed; see typed_audit.log')
   report['typed']=json.loads((out/'typed/audit_summary.json').read_text());check(report['typed']['status']=='PASS','Typed audit provenance gap')
  for rel,h in used.items():check(sha(root/rel)==h,'Source changed during analysis: '+rel)
  if public_mode:public_data.verify_package(root,Path(__file__).resolve().parents[1])
  report.update(status='PASS',source_files=len(used),interpretation='Saved-data recomputation; no claim of a fresh environment or model reproduction.')
  write_json(out/'input_hashes.json',used);write_json(out/'validation.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
 except Exception as e:
  report.update(status='FAILED',error=str(e));write_json(out/'validation.json',report);raise
if __name__=='__main__':main()
