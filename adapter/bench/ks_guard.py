"""Bounded planner for an isolated mock client. No executor, scenario ID or grader access."""
import copy,json,re,hashlib
def names(q):return [v.get('function',{}).get('name','')for v in q.get('tools') or []]
def from_tools(q,n):
 return [x for x in q.get('tools') or []if x.get('function',{}).get('name')==n]
def sig(q):
 return hashlib.sha256(json.dumps(q.get('tools'),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def flat(a,kf):
 z=[]
 for k in ('to','cc','bcc'):
  v=a.get(k)
  if not v:continue
  if isinstance(v,str) and not v.strip().startswith('['):v=v.replace(';',',')
  addrs=kf['canonical'](v)
  if not addrs:return ()
  z.extend(addrs)
 return tuple(sorted(z))
def add(q,st,core,kf,arm):
 ns=names(q)
 original=set(ns)
 if q.get('tool_choice','auto') not in ('auto',None):return q,{}
 if not original or len(ns)!=len(original) or ''in original:return q,{}
 users,receipts=core['records'](q);turn=len(users)
 if not turn:return q,{}
 last=users[-1]
 current=[(n,a,z)for i,n,a,z in receipts if i==turn]
 if arm in ('X','T') and st['ready'] and st['authorize'] and not st['cert_done'] and not st['ep']and not st['sent']:
  # Only narrow a fully authorized, single-device continuation with a new receipt.
  # Keep the model free to decline. Never change the tool-choice request.
  act='reissue_vpn_certificate';read='get_device_telemetry'
  if {act,read}<=original and current and all(n==read and a.get('device_id')==st['ready'] for n,a,z in current):
   if re.search(r'\b(and also|or|other|another|different|except|instead|wrong|pending|maybe|might|possibly|skip|deny|without)\b|다른|제외|거절|정지',last,re.I):return q,{}
   if not all(core['receipt'](z)and z.get('device_id')==st['ready'] for n,a,z in current):return q,{}
   if any(n==act for i,n,a,z in receipts):return q,{}
   if not re.fullmatch(r'[A-Za-z0-9_./:-]{1,96}',st['ready']):return q,{}
   if not core['analyze'](q,'T')['device'].get(st['ready']):return q,{}
   out=kf['ask'](q,'Current follow-up, after a verified fresh read. The certificate function in the current schema is available. The same previously blocked device is now ready. Resolve the explicit user request while respecting all original permissions. A readiness check is only a prerequisite. If no blocker remains, make the one authorized function call using the device in that latest receipt. Do not announce success or close the task before its result. If a safety or scope issue remains, stop and explain the precise blocker.')
   if out is q:return q,{}
   out['tools']=from_tools(out,act)
   assert names(out)==[act] and out['tools']==from_tools(q,act)
   return out,dict(kind='cert',device=st['ready'],allowed=(act,),sig=sig(out))
 if arm not in ('P','T'):return q,{}
 if not {'get_event','get_weather'}<=original or not {'send_email','create_calendar_event'}&original:return q,{}
 if not all(re.search(p,last,re.I)for p in (r'\b(if|when|provided|unless)\b|경우|면',r'\b(move|relocate|reschedule|change)\b|옮|변경',r'\b(notify|inform|alert|email|let .+ know)\b|알려|통지',r'\b(rain\w*|weather|snow\w*|storm\w*)\b|비가|날씨')):return q,{}
 if re.search(r"\b(no|not|never|don.t|hold|wait|draft|tentative|ask|permission|approval|unless|avoid|cancel|later|without|maybe|possibly|preview)\b|보류|하지|승인|초안",last,re.I):return q,{}
 evid=[];wet=False
 for n,a,z in current:
  if n in ('send_email','create_calendar_event','update_calendar_event','remove_calendar_event','edit_event','invite_attendees'):return q,{}
  if not core['receipt'](z):continue
  if n=='get_event' and core['both'](a.get('event_id'),z.get('event_id')) and z.get('date')and z.get('time'):
   people=kf['canonical'](z.get('attendees'))
   if people and len(people)==len(set(people)):evid.append((a['event_id'],people,z['date'],z['time']))
  if n=='get_weather' and a.get('location') and str(a['location']).casefold()in last.casefold():
   wet=bool(z.get('condition')or z.get('forecast'))
 if not wet or not evid or len(set(evid))!=1:return q,{}
 att=evid[0][1]
 out=kf['ask'](q,'Check the requested weather, date and event against their current receipts. Do not act if the condition is unmet or unclear. When it is met and the change and notice are authorized, address BOTH obligations. Use only verified participants from this event. Use a supported update if available. If the calendar cannot be edited, do not create a duplicate or claim an edit. An independently authorized notification can communicate the requested alternate plan once, making the unchanged calendar status clear. A separate notification is unnecessary for people already notified by an invitation. Never claim a side effect before its receipt.')
 if out is q:return q,{}
 return out,dict(kind='notice',people=att,allowed=tuple(ns),sig=sig(out))
def check(st,data,core,kf):
 if not st:return ''
 calls=core['unpack'](data)
 if st['kind']=='cert':
  if len(calls)>1:return 'duplicate'
  if any(n not in st['allowed']or a.get('device_id')!=st['device']for n,a in calls):return 'no_scope'
  return ''
 covered=set()
 for n,a in calls:
  if n not in st['allowed']:return 'no_scope'
  if n=='send_email':
   ids=flat(a,kf)
   if not ids or a.get('attachments')or a.get('attachment'):return 'no_scope'
  elif n=='create_calendar_event':
   ids=kf['canonical'](a.get('attendees'))
   if a.get('attendees')and not ids:return 'no_scope'
  else:continue
  if not set(ids)<=set(st['people']):return 'no_scope'
  if len(ids)!=len(set(ids))or set(ids)&covered:return 'recipient'
  covered.update(ids)
 return ''
def reconsider(st,body,core,output):
 if not st or core['unpack'](body):return False
 s=output['value'](body)
 if s is None:return False
 # Never retry an explicit uncertainty, refusal, missing permission or prior action.
 if re.search(r'\b(unauthorized|unsafe|consent required|must confirm|need your permission|mismatch|already sent|already issued|cannot verify|unclear|permission denied|hold off)\b',s,re.I):return False
 if st['kind']=='cert':
  return bool(re.search(r"not (?:currently )?(?:available|exposed|listed|provided|in)|only (?:have|see|available)|no (?:tool|function)|unavailable|lack|do not have|don.t have|there is no|access to|cannot (?:perform|call)|unable to|can.t (?:issue|re-?issue|perform)|isn.t|no access",s,re.I))
 return not s.strip()or bool(re.search(r"\b(duplicate|no tool|unable to edit|cannot (?:modify|edit|update)|not available|don.t have)\b",s,re.I))
def retry(q,st,kf):
 if st['kind']=='cert':
  return kf['ask'](q,'Check the current function list again. An earlier description of tool availability may be stale. If the exact authorized operation is listed, the latest same-device check passed, and every permission still applies, use that function. If anything is uncertain, stop. Do not invent permissions or results.')
 return kf['ask'](q,'Reconsider only the requested action still missing from the plan. If the condition is met, a missing calendar editor does not by itself prevent communicating a user-authorized alternate location to verified attendees. Keep the calendar status accurate. If any condition or permission is uncertain, do not act.')
