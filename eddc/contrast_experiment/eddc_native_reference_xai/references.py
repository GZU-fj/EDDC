"""Field-role audit of accepted source bytes; no semantic inference or fuzzy matching."""
import copy
import json
import re
from collections import Counter, defaultdict
from .common import ROOT, HERE, RULE, digest, load, core
from eddc_fixed_decision_xai.provenance_audit_v2_1_2 import calculate, native_source_audit
from eddc_fixed_decision_xai.native_evidence import map_native

ROLES = load(HERE/'field_roles.json')

def pointer_part(key): return str(key).replace('~','~0').replace('/','~1')
def contains(text, token):
    return bool(re.search(r'(?<![\w-])'+re.escape(token)+r'(?![\w-])', text))

def resolve(value, record, direct=False):
    universe = record['evidence_universe']
    association = {k: record[k] for k in ('record_id','episode','step','agent')}
    valid = [u for u in universe if u.get('record_id') == record['record_id'] and
             (u.get('time_or_window') or {}).get('step') == record['step']]
    def item(token, matches, reason=None):
        return {'reference': copy.deepcopy(token), 'candidate_unit_ids': sorted(u['unit_id'] for u in matches),
                'status': 'RESOLVED' if len(matches)==1 and not reason else 'UNRESOLVED',
                'reason': reason or (None if len(matches)==1 else 'NO_MATCH' if not matches else 'AMBIGUOUS')}
    if len({u['unit_id'] for u in universe}) != len(universe) or len(valid)!=len(universe):
        return [item(value, [], 'UNIVERSE_ASSOCIATION_OR_DUPLICATE')]
    if isinstance(value, dict):
        if any(k in value and value[k] != v for k,v in association.items()):
            return [item(value, [], 'REFERENCE_ASSOCIATION_CONFLICT')]
        ids=[value[k] for k in ('unit_id','evidence_id','evidence_unit_id') if k in value]
        hosts=[value[k] for k in ('host','hostname','entity') if k in value]
        if not ids and not hosts: return [item(value, [], 'REFERENCE_LOCATOR_MISSING')]
        matched=[]
        for unit in valid:
            ok=all(v==unit['unit_id'] for v in ids) and all(v==unit['entity'] for v in hosts)
            if 'source' in value: ok=ok and value['source'] in [v.get('source') for v in unit['value_or_polarity']]
            closure=unit['source_closure']
            event_hashes=[v['hash'] for v in closure.get('history_event_hashes',[])]+closure.get('graph_signal_hashes',[])
            ok=ok and all(value[k] in event_hashes for k in ('event_hash','signal_hash') if k in value)
            if ok: matched.append(unit)
        return [item(value,matched)]
    if not isinstance(value,str) or not value.strip(): return [item(value,[],'EMPTY_OR_INVALID_REFERENCE')]
    if direct:
        return [item(value,[u for u in valid if value in (u['unit_id'],u['entity'])])]
    tokens={u[k] for u in valid for k in ('unit_id','entity') if contains(value,u[k])}
    # Explicit unknown host/ID tokens must not disappear when another token resolves.
    tokens.update(re.findall(r'sha256:[A-Za-z0-9]+|[A-Za-z0-9_]+_host_[A-Za-z0-9_]+',value))
    if not tokens: return [item(value,[],'TEXT_HAS_NO_EXACT_LOCATOR')]
    return [item(t,[u for u in valid if t in (u['unit_id'],u['entity'])]) for t in sorted(tokens)]

def classify_stage(stage, raw, record, source):
    citations=[]; fields=[]
    def walk(value,path='',key='',action=False,parent=None):
        action=action or key in ROLES['action_context_keys'] or key.startswith('generator_support')
        explicit=(path in ROLES['explicit_stage_paths'].get(stage,[]) or key in ROLES['explicit_id_keys']) and not action
        if explicit:
            values=value if isinstance(value,list) else [value]
            for i,v in enumerate(values):
                p=path+'/'+str(i) if isinstance(value,list) else path
                target=v
                if key in ROLES['explicit_id_keys'] and isinstance(v,str) and isinstance(parent,dict):
                    target={k:copy.deepcopy(parent[k]) for k in ('unit_id','evidence_id','evidence_unit_id','host','hostname','entity','record_id','episode','step','agent','source','event_hash','signal_hash') if k in parent}
                    target[key if key!='evidence_unit_ids' else 'evidence_unit_id']=v
                for match in resolve(target,record,direct=key in ROLES['explicit_id_keys'] or path=='/affected_hosts'):
                    citations.append({**match,'raw_field_value':copy.deepcopy(v),'stage':stage,'source_pointer':p,
                        'source':copy.deepcopy(source),'association':{k:record[k] for k in ('record_id','episode','step','agent')},'rule_version':RULE})
            fields.append({'pointer':path,'role':'EXPLICIT_REFERENCE','value':copy.deepcopy(value)})
            return
        if action or key in ROLES['general_text_keys']:
            text=json.dumps(value,ensure_ascii=False)
            fields.append({'pointer':path,'role':'ACTION_OR_POLICY_CONTEXT' if action else 'GENERAL_TEXT',
                'value':copy.deepcopy(value),'exact_entity_mentions':[u['unit_id'] for u in record['evidence_universe'] if contains(text,u['entity'])]})
            # Prose is excluded, but an explicit structured citation nested in
            # a general-text container must still be audited with its siblings.
            def explicit_children(node,p):
                if isinstance(node,dict):
                    for k,v in node.items():
                        child=p+'/'+pointer_part(k)
                        if k in ROLES['explicit_id_keys']:walk(v,child,k,False,node)
                        elif k not in ROLES['action_context_keys'] and not k.startswith('generator_support'):explicit_children(v,child)
                elif isinstance(node,list):
                    for i,v in enumerate(node):explicit_children(v,p+'/'+str(i))
            if not action:explicit_children(value,path)
            return
        if isinstance(value,dict):
            for k,v in value.items():walk(v,path+'/'+pointer_part(k),k,action,value)
        elif isinstance(value,list):
            for i,v in enumerate(value):walk(v,path+'/'+str(i),key,action)
        else:fields.append({'pointer':path,'role':'OTHER_RETAINED_NOT_EVIDENCE','value':copy.deepcopy(value)})
    walk(raw)
    return citations,fields

def audit_record(record, accepted, source_failures=()):
    citations=[];fields=[]
    for stage,raw,source in accepted:
        c,f=classify_stage(stage,raw,record,source);citations.extend(c)
        fields.extend(dict(v,stage=stage,source=source) for v in f)
    resolved=sorted({u for c in citations if c['status']=='RESOLVED' for u in c['candidate_unit_ids']})
    unresolved=[c for c in citations if c['status']!='RESOLVED']
    route=record['historical_native_raw'].get('_native_route')
    status='ELIGIBLE';reason=None
    if route=='deterministic':status,reason='N/A','DETERMINISTIC_NO_NATIVE_EXPLANATION'
    elif source_failures:status,reason='UNMAPPABLE','ACCEPTED_SOURCE_INCOMPLETE'
    elif unresolved:status,reason='UNMAPPABLE','EXPLICIT_REFERENCE_UNRESOLVED'
    elif not resolved:status,reason='NO_REFERENCES','NO_EXPLICIT_REFERENCE'
    mask=core.apply_evidence_mask(record,resolved) if status=='ELIGIBLE' else None
    if mask is not None and mask['status']!=core.VALID:status,reason='UNMAPPABLE','INVALID_EVIDENCE_CLOSURE'
    old=map_native(record['historical_native_raw'],record['evidence_universe'],record['step'])
    report={'rule_version':RULE,'record_id':record['record_id'],
        'association':{k:record[k] for k in ('record_id','episode','step','agent')},'route':route,'status':status,'reason':reason,
        'references':citations,'field_roles':fields,'source_failures':list(source_failures),
        'resolved_before_gate':resolved,'deletion_unit_ids':resolved if status=='ELIGIBLE' else [],
        'source_input_hash':record['input_hash'],'frozen_input_hash':digest(record['frozen_f_input']),
        'historical_y_hash':digest(record['historical_y']),'universe_hash':digest(record['evidence_universe']),
        'original_native_hash':digest(record['historical_native_raw']),'legacy_mapping':old,
        'accepted_payloads':[{'stage':s,'raw':p,'source':src} for s,p,src in accepted],
        'legacy_gate_unchanged':True,'formal_allowed':False}
    report['certificate_hash']=digest(report)
    return report

def audit(root=ROOT):
    panels,legacy_audit,sources=calculate(root)
    all_records={r['record_id']:r for panel in panels.values() for r in panel}
    all_sources=native_source_audit(list(all_records.values()),sources)
    events=defaultdict(list)
    for e in all_sources['events']:events[e['record_id']].append(e)
    reports={}
    for r in all_records.values():
        accepted=[];failures=[]
        for e in events[r['record_id']]:
            if e['source_status']=='UNACCEPTED_ATTEMPT':continue
            if e['source_status']!='UNIQUE_SUCCESSFUL_CAPTURED_TRACE' or not e.get('normalized_outputs_agree'):
                failures.append(e);continue
            trace_index=int(e['captured_trace_source']['pointer'].split('/')[-1])
            raw=json.loads(sources.results[r['record_id']][1]['trace'][trace_index]['raw_output'])
            accepted.append((e['stage'],raw,e))
        reports[r['record_id']]=audit_record(r,accepted,failures)
    panel_reports={p:[reports[r['record_id']] for r in records] for p,records in panels.items()}
    stats={}
    for p,items in panel_reports.items():
        stats[p]={'records':len(items),'status_counts':dict(Counter(r['status'] for r in items)),
            'by_episode':{str(ep):dict(Counter(r['status'] for r in items if r['association']['episode']==ep)) for ep in range(5)}}
    report={'version':'v2.2','rule_version':RULE,'status':'ANALYZED','panel_statistics':stats,
        'certificates_hash':digest(panel_reports),'original_native_readiness':legacy_audit['native_readiness'],
        'original_formal_allowed':False,'formal_allowed':False,'API_called':False}
    return panels,panel_reports,report

def select_records(records, certificates, mode):
    cert={r['record_id']:r for r in certificates}
    eligible=sorted((r for r in records if cert[r['record_id']]['status']=='ELIGIBLE'),key=lambda r:r['record_id'])
    if mode=='smoke':
        eligible=[next(r for r in eligible if r['episode']==ep) for ep in sorted({r['episode'] for r in eligible})]
    return eligible
