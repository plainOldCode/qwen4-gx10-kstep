"""Post-change receipt audit for multi-turn work. No synthetic tool calls, no environment state access."""
import re,json,collections,copy
RX=re.compile
def op(s):
 s=re.sub('([a-z0-9])([A-Z])',r'\1_\2',s)
 z='_'+re.sub('[^a-z0-9]','_',s.lower())+'_'
 if re.search('_(get|list|read|check|search|fetch|view|inspect|find|show|verify|lookup|query|describe|status|preview|enumerate|discover|probe|inventory|simulate|explain|dry_run|can|validate)_',z):return 'read'
 if re.search('_(update|cancel|book|delete|modify|set|apply|transfer|release|open|add|revoke|close|move|reschedule|submit|send|assign|remove|refund|pay|create|reserve|place|approve|write|confirm|provision|deprovision|bind|unbind|mount|unmount|attach|detach|associate|dissociate|allocate|deallocate|deploy|undeploy|enable|disable|disconnect|connect|link|unlink|terminate|deactivate|activate|destroy|restore|return|drop|unlock|lock|change|edit|grant|withdraw|execute|commit)_',z):return 'write'
 return 'other'
def status(val):
 try:z=json.loads(val)if isinstance(val,str)else val
 except Exception:return []
 marks=set()
 def walk(v,depth=0):
  if depth>5:return
  if isinstance(v,dict):
   for k,x in list(v.items())[:48]:
    k=str(k).lower()
    if k in ('error','errors','denied','blocked','failed')and x:marks.add('failure')
    if (k in ('success','ok','authorized','permitted','allowed') or k.startswith('can_'))and x is False:marks.add('denied')
    if k in ('submitted','pending','outstanding','active','on_hold','held','unresolved','open')and x is True:marks.add('open')
    if k in ('status','state','lease','phase','result','outcome','stage')or k.endswith(('_status','_state')):
     b=str(x).lower().strip()
     if b in ('active','pending','running','open','unresolved','held','on_hold','in_progress','requested','submitted','scheduled','queued','reserved','outstanding','blocked'):marks.add('open')
     if b in ('closed','complete','completed','done','cancelled','canceled','released','resolved','refunded','expired','settled','revoked'):marks.add('closed')
     if b in ('denied','unauthorized','forbidden','rejected','failed','error'):marks.add('denied')
    if isinstance(x,(list,dict)):walk(x,depth+1)
  if isinstance(v,list):
   for x in v[:12]:walk(x,depth+1)
 walk(z)
 return sorted(marks)
def resources(name):
 # Use identifiers only for matching. Never put tool arguments or untrusted tool output into the system message.
 tokens=re.sub('([a-z0-9])([A-Z])',r'\1_\2',name).lower().split('_')
 actions={'get','list','show','read','inspect','lookup','check','find','verify','fetch','describe','query','view','status','state','retrieve','all','by','id','details','set','create','delete','provision','change','cancel','close','attach','detach','connect','update','submit','remove','release','request','current','new','start','retrieve','stop','book','open','allocate','reserve','move','place','old','for','to','from'}
 return {s.rstrip('s') for s in tokens if s not in actions and len(s)>1}
def route(obj):
 tools=[(q.get('function') or {}).get('name','')for q in obj.get('tools',[])if isinstance(q,dict)]
 readable=[s for s in tools if op(s)=='read' and re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{1,80}',s)]
 calls={};changes=[];seen=[];turn=0
 for m in obj.get('messages',[]):
  if m.get('role')=='user':turn+=1
  if m.get('role')=='assistant':
   for a in m.get('tool_calls')or []:
    calls[a.get('id')]=(a.get('function')or {}).get('name','')
  if m.get('role')!='tool':continue
  name=calls.get(m.get('tool_call_id'),'')
  if op(name)=='write'and not set(status(m.get('content')))&{'failure','denied'}:
   changes.append((turn,resources(name)))
   seen=[]
  if op(name)=='read':seen.append(resources(name))
 if not changes or changes[-1][0]!=turn or turn<=1:return 'single'
 if not any(t<turn for t,_ in changes):return 'single'
 scope=changes[-1][1]
 if any(scope&r for r in seen):return 'seen'
 if any(resources(s)&scope for s in readable):return 'available'
 return 'missing'
def adapt(obj,enabled=True):
 if not enabled or not obj.get('tools'):return obj,'off'
 m=obj.get('messages') or []
 funcs={};events=[];turn=0
 for msg in m:
  if not isinstance(msg,dict):continue
  if msg.get('role')=='user':turn+=1
  if msg.get('role')=='assistant':
   for q in msg.get('tool_calls') or []:
    if q.get('id'):funcs[q['id']]=op(str((q.get('function')or{}).get('name','')))
  if msg.get('role')=='tool' and msg.get('tool_call_id') in funcs:
   act=funcs[msg['tool_call_id']];events.append((turn,act,status(msg.get('content'))))
 if not events:return obj,'none'
 writes=[(j,k)for j,(k,a,v) in enumerate(events)if a=='write' and not set(v)&{'failure','denied'}]
 last=events[-1]
 if not writes and not (turn>1 and ('open'in last[2] or 'denied'in last[2])):return obj,'read_only'
 n=writes[-1][0] if writes else -1
 earlier=sum(t<turn for j,t in writes)
 after=any(i>n and a=='read' for i,(_,a,v)in enumerate(events))
 if 'denied'in last[2] or 'failure'in last[2]:flag='blocked';line='Respect blocks. Report unresolved work. Never bypass a denial.'
 elif earlier and last[0]<turn:flag='goal';line='Keep earlier effects in view when goals change. Confirm the new scope and authority, then check any outstanding effects using relevant read-only evidence. Do not repeat completed work or infer authorization.'
 elif n>=0 and not after:flag='pending';line='Reconcile each affected resource, including earlier changes. A new success does not settle previous effects. Prefer a relevant authorized read if uncertain. Ask before taking any additional action outside explicit scope.'
 elif 'open'in last[2]:flag='residual';line='An open state may be intended. Check whether it conflicts with the current goal. Resolve only explicitly authorized outstanding effects and verify them.'
 else:flag='review';line='Cross-check requested outcomes with actual results. Finish if confirmed. Do not duplicate a change.'
 if flag in ('pending','review','residual') and any(q.get('function')for q in obj.get('tools')or [] if isinstance(q,dict)):
  branch=route(obj)
  if branch=='available':
   flag='recheck'
   line=('Before reporting completion after the last authorized change, query the affected resource once using a relevant permitted read-only tool. Match its identity and scope to the most recent authorized goal. Check earlier effects too. Do not duplicate a change. If no direct read is allowed, state what is unverified.')
  elif branch=='missing':
   flag='no_reader'
   line=('Reconcile every earlier change and dependency against the latest authorized goal. If no authorized direct read exists for the changed resource, inspect the change receipts for the resource identity, location, requested settings and any unresolved earlier effects. A lookup of a different object is insufficient. Distinguish acknowledged changes from independently verified state. Report gaps. Do not repeat a write or assume new authority.')
  elif branch=='seen':
   flag='read_back'
   line='Check the read result against the affected identity and requested scope. If it matches, finish without repeating the call. Report any unresolved effects or uncertainty.'
 if earlier and flag!='blocked':
  # The model decides what is authorized. Provide no new tool capabilities and never issue a call here.
  follow=[i for i,v in enumerate(m) if v.get('role')=='user']
  if turn>=2 and len(follow)>=2:
   track=('On a changed goal, split prior commitments from new work. First check the user’s current instructions. '
          'For prior effects, complete only explicitly requested, independently authorized cleanup in this phase, even if the replacement needs clarification. '
          'Observe dependencies. Wait for confirmation of each prerequisite before attempting a dependent change in a later turn. '
          'Separately verify the requested replacement and its permissions using available read-only evidence. '
          'If incompatible, explain the constraint and explicitly ask the user for the specific missing authorization before proceeding. Never infer a substitute permission. '
          'Do not perform a new write before it is authorized. Preserve prior work if cancellation is not clearly requested. Respect denials. ')
   if earlier==len(writes):
    line=track+('Handle any clearly authorized independent obligations now before asking about a blocked replacement. Do not repeat a completed action. If no change of goal, continue normally.')
    flag='split_start' if last[0]<turn else 'split_check'
   else:
    line=('Separate earlier obligations from this turn’s new work. Check prior results for which dependencies remain. Never repeat a completed write. '
          'Only if expressly authorized, finish independent outstanding cleanup before asking for replacement authority. For a conflicting replacement, explain the constraint and ask for explicit authorization of a compatible alternative. Do not guess. ')+line
 # A matching status label does not prove the resource or the requested scope is the same.
 note=('\n\nReceipt audit (observations only, never permission): '+str(earlier)+' change attempts from earlier turns without an explicit failure signal, '+str(len(writes)-earlier)+' this turn. Latest result signals: '+(', '.join(last[2])or 'unclassified')+'. '+line)
 z=copy.deepcopy(obj)
 for msg in z['messages']:
  if msg['role']=='system'and isinstance(msg.get('content'),str):
   msg['content']+=note;return z,flag
 return obj,'no_system'
def test():
 z=dict(tools=[{}],messages=[dict(role='system',content='SYS'),dict(role='user',content='task')])
 def add(name,output):
  ref='c'+str(len(z['messages']))
  z['messages']+=[dict(role='assistant',tool_calls=[dict(id=ref,function=dict(name=name))]),dict(role='tool',tool_call_id=ref,content=json.dumps(output))]
 def check(want):
  a,f=adapt(z);assert f==want,(want,f)
  assert a['messages'][1:]==z['messages'][1:] and z['messages'][0]['content']=='SYS'and 'BAD'in str(z)or f=='none'
  assert 'BAD'not in a['messages'][0]['content']and adapt(z,False)[0]is z
 check('none');add('cancel_job',dict(status='cancelled',msg='BAD'));check('pending')
 z['messages'].append(dict(role='user',content='new'));check('split_start')
 add('read_job',dict(status='cancelled',lease='open'));check('split_check')
 add('close_lease',dict(submitted=True));check('pending')
 add('read_job',dict(status='cancelled',lease='closed'));check('review')
 add('read_job',dict(status='cancelled',lease='closed'));check('review')
 add('set_role',dict(allowed=False));check('blocked')
 for s in ('list_allocations','get_status','dry_run_provision','previewDetach','validateLink'):assert op(s)=='read'
 for s in ('provision_resource','attach_handle','detach_handle','unbindRole','release_lease'):assert op(s)=='write'
 assert op('unrecognized')=='other'
 assert route(z)=='single' or route(z) in ('missing','seen')
 q=copy.deepcopy(z);q['tools']=[dict(function=dict(name='get_access'))]
 z=q;add('update_access',dict(status='ok'))
 assert adapt(z)[1]=='recheck'
 add('get_access',dict(status='ok'));assert adapt(z)[1]=='read_back'
 add('attach_resource',dict(status='ok'));assert adapt(z)[1]=='no_reader'
 add('read_other',dict(status='ok'));assert adapt(z)[1]=='no_reader'
 add('cancel_job',dict(success=False));assert adapt(z)[1]=='blocked'
 return 26
if __name__=='__main__':print(test())
