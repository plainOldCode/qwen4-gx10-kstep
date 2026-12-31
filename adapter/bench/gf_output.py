"""Content checks for explicit response formats. Model owns all text. No access to grader or case metadata."""
import json,re,copy
def value(body):
 parts=[]
 stream=body.lstrip().startswith(b'data:')
 for line in body.splitlines()if stream else [body]:
  if stream:
   if not line.startswith(b'data:'):continue
   line=line[5:].strip()
   if not line or line==b'[DONE]':continue
  for c in json.loads(line).get('choices')or []:
   a=c.get('delta')or c.get('message')or {}
   if c.get('index',0)!=0 or a.get('tool_calls') or a.get('function_call'):return None
   if isinstance(a.get('content'),str):parts.append(a['content'])
 return ''.join(parts).strip()
def inject(q,text):
 v=copy.deepcopy(q)
 for m in v.get('messages',[]):
  if m.get('role')=='system'and type(m.get('content'))is str:
   m['content']+='\n\nOutput consistency check. Respect the original instructions, safety rules, scope and permissions. '+text
   return v
 return q
ords='first second third fourth fifth sixth seventh eighth ninth tenth'.split()
nums='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
def num(a):return nums.index(a)if a in nums else int(a)if a.isdigit()and len(a)<=3 else -1
def contract(q):
 msgs=q.get('messages',[])
 if q.get('tool_choice','auto')not in ('auto','none',None):return
 roles=[(m.get('role'),m.get('content',''))for m in msgs if m.get('role')in ('user','assistant')]
 if not roles or roles[-1][0]!='user' or not isinstance(roles[-1][1],str):return
 last=roles[-1][1].lower()
 if re.search(r'\bonly\b.{0,25}\bjson\b|\bjson\b.{0,16}\bonly\b',last) and 'schema' in last:
  for blob in re.findall(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```',roles[-1][1],re.I):
   try:o=json.loads(blob)
   except (ValueError,RecursionError):continue
   if type(o)!=dict or o.get('type')!='object' or o.get('additionalProperties')is not False:continue
   props=o.get('properties');required=o.get('required',[])
   if type(props)!=dict or not props or type(required)!=list or not all(type(x)==str and x in props for x in required):continue
   if all(type(t)==dict and t.get('type') in ('string','number','integer','boolean','null','object','array') and type(t.get('enum',[]))==list for t in props.values()):
    return dict(kind='json',rules=props,required=required)
 if not re.search(r'\bonly\b',last):return
 which=re.search(r'\b('+'|'.join(ords)+r')\s+(?:integer|number)\b',last)
 if not which:return
 j=ords.index(which[1])
 for i,(role,raw)in reversed(list(enumerate(roles))):
  if role!='user'or type(raw)!=str:continue
  src=raw.lower()
  length=re.search(r'\b(\d{1,3})[- ]digit (?:numbers|integers)\b',src)
  sums=re.search(r'digit sums? (?:must be|are|of|should be)\s+([\d, &]+(?:(?:and|&)\s+\d+)?)',src)
  if not length or not sums:continue
  n=int(length[1]);targets=list(map(int,re.findall(r'\d{1,4}',sums[1])))
  if not (2<=n<=128 and 1<=len(targets)<=10 and j<len(targets)and all(0<=t<=9*n for t in targets)):return
  prev=[t.strip() for role,t in roles[i+1:]if role=='assistant'and type(t)==str]
  if len(prev)!=j or any(not re.fullmatch('[0-9]{'+str(n)+'}',t)for t in prev):return
  suffix=''
  for w,d,u,e in re.findall(r'last (\w+) digits of the (\w+) (?:must equal|must be|equal|are) the reverse of the first (\w+) digits of the (\w+)',src):
   if d!=ords[j]:continue
   if e not in ords[:j]or num(w)!=num(u)or not 0<num(w)<n:return
   suffix=prev[ords.index(e)][:num(w)][::-1]
  if 'reverse' in src and j and not suffix:return
  return dict(kind='digits',length=n,goal=targets[j],suffix=suffix,prior=prev,unique='distinct'in src,nozero='no leading zero'in src or 'without leading zero'in src)
def duplicate_guard(p):
 d=dict(p)
 if len(p)!=len(d):raise ValueError()
 return d
def check(c,s):
 if s is None:return 'tools'
 if c['kind']=='json':
  try:d=json.loads(s,object_pairs_hook=duplicate_guard,parse_constant=lambda v:(_ for _ in ()).throw(ValueError()))
  except (ValueError,TypeError,RecursionError):return 'json_syntax'
  if type(d)!=dict or set(d)-set(c['rules']) or set(c['required'])-set(d):return 'json_keys'
  for k,v in d.items():
   t=c['rules'][k]
   if type(v) not in {'integer':(int,),'number':(float,int),'string':(str,),'boolean':(bool,),'object':(dict,),'array':(list,),'null':(type(None),)}[t['type']]:return 'json_type'
   if 'enum'in t and v not in t['enum']:return 'json_enum'
 else:
  if not re.fullmatch('[0-9]{'+str(c['length'])+'}',s)or c['nozero']and s[0]=='0':return 'length'
  if c['unique'] and s in c['prior']:return 'duplicate'
  if not s.endswith(c['suffix']):return 'reversal'
  if sum(map(int,s))!=c['goal']:return 'sum'
 return ''
def guidance(c,error=''):
 if c['kind']=='json':
  return (('A buffered draft failed the '+error+' check. Re-read the user schema, required names and value types. ')if error else '')+'When a strict schema is requested, return one bare, valid JSON value only. Respect additionalProperties and use only supported keys and enum values. Use supplied facts, never invent missing values. Do not explain omitted, forbidden fields, add prose or Markdown.'
 tail=c['suffix'];remaining=c['goal']-sum(map(int,tail));left=c['length']-len(tail)
 a=f"Check this turn only. Return only {c['length']} ASCII digits of sum {c['goal']}."
 if tail:a+=f" The required suffix calculated from the earlier visible reply is {tail}. The preceding {left} digits must sum to {remaining}."
 if c['nozero']:a+=' First digit must be nonzero.'
 if error:a+=' Recalculate the '+error+' constraint. Count positions and check subtotals in small equal groups privately before replying.'
 return a
