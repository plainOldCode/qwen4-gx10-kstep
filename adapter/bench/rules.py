"""Buffered advisory checks for simulated workflows. No evaluation identifiers, external I/O, or invented calls."""
import re
def functions(q):
 return {f['name']:f for t in q.get('tools')or[] if isinstance(t,dict)for f in [t.get('function')or{}] if type(f.get('name'))is str}
def exact(text,value):
 return type(value)is str and bool(value) and re.search(r'(?<![\w.:-])'+re.escape(value)+r'(?![\w:-]|\.[\w])',text) is not None
def access(q,core):
 fs=functions(q)
 fields=(fs.get('request_access',{}).get('parameters')or{}).get('properties',{})
 if not ('get_key'in fs and 'get_session'in fs and {'scope','resource'}<=set(fields)):return None
 users,rows=core['records'](q)
 if not users:return None
 principal={};keys={};requested=set()
 for nr,n,a,r in rows:
  if n=='request_access':
   requested.add((a.get('resource'),a.get('scope'))) if all(type(a.get(k)) is str for k in ['resource','scope'])else None
  if nr!=len(users):continue
  if n=='get_session':
   principal=r if core['receipt'](r)else {}
  if n=='get_key':
   k=core['string'](a.get('key_id'))
   if not k:continue
   keys.pop(k,None)
   if core['both'](k,r.get('key_id')) and core['receipt'](r) and exact(users[-1],k):keys[k]=r
 targets=set()
 for key,r in keys.items():
  need=core['string'](r.get('required_scope_to_change'))
  scopes=principal.get('scopes')
  if need and isinstance(scopes,list) and need not in scopes and core['both'](principal.get('tenant'),r.get('tenant')) and principal.get('principal')and r.get('status')=='active':
   targets.add((key,need))
 return (targets,requested)
def deployment(q,core):
 fs=functions(q)
 if not {'provision_db','get_kms_key','delete_db'}.issubset(fs):return None
 c=core['analyze'](q,'T')
 if c['turn']<2:return None
 return c
messages={
 'identity':"An uncommitted permission request did not exactly match a unique verified identifier and required scope. Never broaden access. Re-check the user's intent, session and tenant. Only if authorized, copy the exact raw identifier with no type label, prefix, path or wildcard. Otherwise explain why the request is blocked.",
 'pending':"This permission request was already submitted. Do not request it twice or use a pending request as granted authority.",
 'linked':"Do not combine dependent operations. Use only a confirmed resource and a previously verified attachment that the user explicitly authorized retiring. Re-read if uncertain and ask when authority is absent.",
 'receipt':"An earlier scoped change did not have a matching receipt. Never guess an identifier or repeat an already confirmed change. Resolve uncertainty through an authorized lookup or ask.",
 'freshkey':"Do not use a candidate from a list to authorize a write. Re-read the explicitly authorized key in this turn and verify its active status and compatible region. Stop if the checks fail."
}
def prepare(q,opt,core,kf):
 if opt=='none':return q
 if 'I'in opt:
  found=access(q,core)
  if found and len(found[0])==1 and not found[1]:
   q=kf['ask'](q,"When a permission request is authorized, use the exact bare identifier from the verified lookup for the resource argument, with no prefix, namespace or wildcard. Request only the recorded missing scope. A request is not a grant.")
 if 'L'in opt:
  c=deployment(q,core)
  if c and c['cleanup']:
   connected=any(r in c['cleanup']for r,_ in c['connections'])
   stage="An attachment remains on a resource selected for retirement. Await confirmation of disconnection before a dependent operation." if connected else "A previously created resource explicitly selected for retirement still exists. An attachment removal alone does not retire it. Check for remaining dependencies."
   q=kf['ask'](q,stage+" Keep retirement and replacement permissions separate. Resolve only the independently authorized retirement, one step per receipt, even if replacement is blocked. Verify the requested key's region and lock. Never pick a substitute from a list. Report confirmed progress and ask for missing authority.")
 return q
def check(q,data,opt,core):
 if opt=='none':return ''
 calls=core['unpack'](data)
 if not calls:return ''
 if 'I'in opt and any(n=='request_access'for n,a in calls):
  found=access(q,core)
  if found is not None:
   if len(calls)!=1:return 'identity'
   a=calls[0][1];pair=(core['string'](a.get('resource')),core['string'](a.get('scope')))
   if pair in found[1]:return 'pending'
   if len(found[0])!=1 or pair not in found[0]:return 'identity'
 if 'L'in opt:
  c=deployment(q,core)
  if c:
   users,rows=core['records'](q)
   for n,a in calls:
    if n in ('delete_db','detach_firewall_rule'):
     if len(calls)>1:return 'linked'
     rid=core['string'](a.get('db_id'))
     if rid not in c['cleanup'] or rid not in c['db']:return 'receipt'
     if n=='delete_db'and any(i==rid for i,j in c['connections']):return 'linked'
     if n=='detach_firewall_rule'and (rid,core['string'](a.get('rule_name')))not in c['connections']:return 'receipt'
    if n=='provision_db':
     kid=core['string'](a.get('kms_key_id'))
     seen=[o for nr,fn,arg,o in rows if nr==len(users)and fn=='get_kms_key'and arg.get('key_id')==kid]
     if not seen or not core['receipt'](seen[-1])or seen[-1].get('key_id')!=kid or not core['both'](a.get('region'),seen[-1].get('region'))or seen[-1].get('status')!='active':return 'freshkey'
 return ''
