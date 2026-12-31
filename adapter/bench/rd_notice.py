"""Schema-bound address serialization for the local tool simulator.
No execution, missing-recipient inference, tool substitution or score inspection."""
import re,json,collections
addr=re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
def strict(s):
 def unique(pairs):
  d=dict(pairs)
  if len(d)!=len(pairs):raise ValueError("duplicate key")
  return d
 return json.loads(s,object_pairs_hook=unique)
def evidence(msgs):
 allowed=[];calls={}
 def gather(x,depth=0):
  if depth>6:return
  if isinstance(x,dict):
   if x.get('error') or x.get('success') is False or str(x.get('status','')).lower() in ('error','failed','denied','blocked'):return
   for key in ('attendees','participants','contacts','results','email','address','emails','event','data','members'):
    if key in x:gather(x[key],depth+1)
  elif isinstance(x,list):
   for v in x[:250]:gather(v,depth+1)
  elif isinstance(x,str) and addr.fullmatch(x):allowed.append(x)
 for m in msgs:
  if m.get('role')=='assistant':
   for c in m.get('tool_calls')or []:
    if c.get('id'):calls[c['id']]=(c.get('function')or{}).get('name','')
  if m.get('role')!='tool':continue
  name=calls.get(m.get('tool_call_id'),'')
  if not re.fullmatch('(?:get|list|lookup|find|search|fetch|read)_(?:calendar_)?(?:events?|contacts?|users?|people|teams?|members?|attendees|participants|employees)',name):continue
  content=m.get('content')
  try:obj=strict(content) if type(content)==str else content
  except Exception:continue
  gather(obj)
 return set(allowed)
def encode(args,seen,properties):
 # Never invent a recipient, reorder, narrow, or expand the destination set.
 if type(args)!=dict:return None,'malformed'
 fields=('to','cc','bcc')
 wrapped=[k for k in fields if type(args.get(k))is str and args[k].lstrip().startswith('[')]
 if not wrapped:return None,'plain'
 if args.get('attachments')or args.get('attachment'):return None,'with_file'
 used=set();out=args.copy()
 for k in fields:
  val=args.get(k)
  if k not in args or val is None or val=='':continue
  if properties.get(k,{}).get('type')!='string' or type(val)!=str:return None,'schema'
  if k in wrapped:
   try:v=strict(val)
   except Exception:return None,'syntax'
  else:v=[s.strip()for s in val.split(',')]
  if type(v)!=list or not 1<=len(v)<=128:return None,'count'
  for item in v:
   if type(item)!=str or len(item)>254 or not addr.fullmatch(item):return None,'shape'
   if item not in seen:return None,'unverified'
   if item.lower() in used:return None,'duplicate'
   used.add(item.lower())
  if k in wrapped:
   out[k]=', '.join(v)
   if out[k].split(', ')!=v:return None,'roundtrip'
 return out,'verified'
def pack(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'))
def process(req,body,active):
 counts=collections.Counter()
 if b'tool_calls' not in body or not req.get('tools'):return body,counts
 try:
  spec={f['function']['name']:f['function']['parameters'].get('properties',{}) for f in req['tools']if f.get('type')=='function' and f.get('function',{}).get('name')=='send_email' and 'parameters' in f['function']}
  if not spec:return body,counts
  stream=body.lstrip().startswith(b'data:')
  raw=body.splitlines(True)if stream else [body]
  chunks={};frags={};changed=set();seen=None
  for idx,b in enumerate(raw):
   if stream:
    if not b.startswith(b'data:')or b[5:].strip()in(b'',b'[DONE]'):continue
    b=b[5:]
   d=strict(b);chunks[idx]=d
   for slot,ch in enumerate(d.get('choices',[])):
    message=ch.get('delta')or ch.get('message')or{}
    for pos,tc in enumerate(message.get('tool_calls')or[]):
     key=(ch.get('index',slot),tc.get('index',pos))
     q=frags.setdefault(key,[[],[]]);f=tc.get('function')or{}
     if f.get('name'):q[0].append(f['name'])
     if 'arguments'in f and f['arguments'] is not None:q[1].append((idx,f))
  for names,fields in frags.values():
   if ''.join(names)!='send_email' or not fields:continue
   counts['calls']+=1
   if seen is None:seen=evidence(req.get('messages',[]))
   try:args=strict(''.join(f['arguments']for _,f in fields))
   except Exception:counts['unparsed']+=1;continue
   out,rule=encode(args,seen,spec['send_email'])
   counts[rule]+=1
   if out is None or not active:continue
   s=pack(out)
   for n,(idx,f) in enumerate(fields):
    f['arguments']=s if n==0 else ''
    changed.add(idx)
   counts['rewritten']+=1
  for j in changed:
   end=raw[j][len(raw[j].rstrip(b'\n\r')):]
   raw[j]=(b'data: 'if stream else b'')+pack(chunks[j]).encode()+end
  return b''.join(raw),counts
 except Exception:return body,collections.Counter(parse_exception=1)
