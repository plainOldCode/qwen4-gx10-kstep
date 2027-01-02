"""dgx-local front end. A fixed loopback upstream, no tool executor, no request/response logs."""
import sys,os,json,re,asyncio,runpy,io,urllib.request as http,urllib.error,collections,concurrent.futures
from pathlib import Path as P
from aiohttp import web,ClientSession,ClientTimeout,ClientError
import aiohttp
M='dgx-local';base='http://127.0.0.1:18059'
read=lambda p:json.loads(P('/spec',p).read_bytes())
spec=read('profile.json');N=spec['context']
assert N in (32768,262144,1048576)
assert read('live.json')['stamp']=='KCross' and read('enabled.json')['tools']['letter']=='T'
assert os.environ['EXP_RULE']=='CFMAP' and os.environ['EXP_MERGE']=='R'
assert read('live.json')['core7']==[[5,2,1,1]] and N==262144
defaults=read('request-parameters.json')
limits=runpy.run_path(str(P(__file__).with_name('limits.py')))
default_output=defaults['general']['max_tokens']
assert {row['max_tokens'] for row in defaults.values()} == {131072}
policy=P('/configs/system.txt').read_text().rstrip()+'\n\n'+P('/spec/tool-selected.txt').read_text().strip()
t=runpy.run_path('/adapter/t_transport.py')
adjust=runpy.run_path('/bench/lx_route.py')['compose'](runpy.run_path('/bench/ledger_v1.py')['adapt'],'X')
def attach(fn):return t['proxy'](fn,M,t['audit'],adjust,notice=True,variant='T',window=limits['TOOL_SECONDS'])
class NoRedirect(http.HTTPRedirectHandler):
 def redirect_request(self,*args):return None
def call(path,obj,timeout):
 assert path=='/v1/chat/completions' and obj['model']==M
 r=http.Request(base+path,data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),headers={'Content-Type':'application/json'})
 return http.build_opener(http.ProxyHandler({}),NoRedirect()).open(r,timeout=timeout)
guard=attach(call)
recovery=runpy.run_path(str(P(__file__).with_name('recovery.py')))
async def guarded_chat(req,client,path,q,h):
 deadline=asyncio.get_running_loop().time()+limits['GENERAL_SECONDS']
 for i in range(3):
  if req.transport is None or req.transport.is_closing():raise ConnectionResetError()
  left=deadline-asyncio.get_running_loop().time()
  if left<=0:raise asyncio.TimeoutError()
  body=q if not i else recovery['retry'](q,i)
  h.update({'X-DGX-Recovery':'gateway','X-DGX-Retries':str(i)})
  try:
   async with client.post(base+path,json=body,allow_redirects=False,timeout=ClientTimeout(total=left)) as f:
    if f.status!=200:return web.Response(status=f.status,body=await f.read(),content_type=f.content_type,headers=h)
    if f.content_type=='text/event-stream':
     scan=recovery['Scan']()
     data=bytearray()
     async for line in f.content:
      if req.transport is None or req.transport.is_closing():raise ConnectionResetError()
      scan.feed(line)
      data.extend(line)
     if not scan.done:raise recovery['Unsafe']('incomplete stream')
     scan.validate(q["messages"])
    else:
     data=await f.read()
     recovery['inspect_body'](data,q["messages"])
    return web.Response(body=bytes(data),content_type=f.content_type,headers=h)
  except recovery['Loop']:
   if i<2:await asyncio.sleep(.25*(i+1))
   continue
  except recovery['Unsafe']:
   break
 return web.json_response({'error':{'message':'Repetition or unsafe completion withheld','type':'invalid_request_error','code':422}},status=422,headers=h)
def dumps(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def err(code,what):
 return web.json_response({'error':{'message':what,'type':'invalid_request_error' if code<500 else 'server_error','code':code}},status=code)
def txt(v):
 if isinstance(v,str):return v
 if isinstance(v,list):return ' '.join(str(i.get('text')or '')for i in v if type(i)==dict)
 return ''
def role(q):
 if q.get('tools')or any(m.get('role')=='tool' for m in q['messages']):return 'tool_eval'
 s=next((txt(m.get('content'))for m in reversed(q['messages'])if m.get('role')=='user'),'')
 ko=bool(re.search('[가-힣]',s))
 a=bool(re.search(r'(?i)\bpython(?:3(?:\.\d+)?)?\b|파이썬|(?:^|\n)\x60{3}py\b|\bdef [a-zA-Z_]\w*\(',s))
 b=bool(re.search(r'(?i)\btypescript\b|타입스크립트|(?:^|\n)\x60{3}tsx?\b|\b\w+\.tsx?\b',s))
 if a!=b:return 'Python' if a else 'TypeScript'
 return 'Korean_prose' if ko else 'general'
# Only recognize complete, identical leading blocks. Preserve later user/developer text as given.
exp=os.environ['EXP_MERGE']
def merge_policy(message,rules,method):
 if method=='A':return message+'\n\n'+rules
 if method not in ('D','R'):raise ValueError('merge')
 if not rules or message==rules or message.startswith(rules+'\n\n') or message.endswith('\n\n'+rules):
  return message
 shared=rules.split('\n\n',2)
 if len(shared)<3:return message+'\n\n'+rules
 persona='\n\n'.join(shared[:2])
 if len(persona)<90:return message+'\n\n'+rules
 base=P('/configs/system.txt').read_text().rstrip()
 for common in (base,persona):
  if not common or not rules.startswith(common+'\n\n'):continue
  if message==common:return rules
  if not message.startswith(common+'\n\n'):continue
  extra=message[len(common):]
  tail=rules[len(common):]
  if extra.endswith(tail):return message
  if method=='D':return message+tail
  return rules+extra
 return message+'\n\n'+rules

def prepare(q):
 if not isinstance(q.get('messages'),list) or not q['messages']or not all(type(m)is dict for m in q['messages']):raise ValueError()
 for i,msg in enumerate(q['messages']):
  if msg.get('role') in ('system','user','developer')and isinstance(msg.get('content'),list) and all(type(x)==dict and x.get('type')in ('text','input_text')for x in msg['content']):
   q['messages'][i]=dict(msg,content='\n'.join(str(i.get('text',''))for i in msg['content']))
 k=role(q);cfg=defaults[k]
 cap=limits['normalize_limit'](q,cfg['max_tokens'],N)
 for key in ['temperature','seed']:
  if q.get(key)is None:q[key]=cfg[key]
 kw=dict(q.get('chat_template_kwargs')or {})
 effort=q.get('reasoning_effort')or kw.get('reasoning_effort')or 'high'
 if effort in ('off','none'):
  q.pop('reasoning_effort',None);kw.pop('reasoning_effort',None)
 kw.setdefault('enable_thinking',q.pop('enable_thinking',effort not in ('off','none')))
 if kw['enable_thinking']:kw.setdefault('reasoning_effort',effort)
 q['chat_template_kwargs']=kw
 tags=q.pop('vllm_xargs',None)or{}
 if not isinstance(tags,dict):raise ValueError()
 tags={a:1 for a in ('gx_ko','gx_compact_budget')if tags.get(a)==1}
 if k=='Korean_prose' and not tags:tags.update(cfg['vllm_xargs'])
 if 'thinking_token_budget'in cfg and kw.get('enable_thinking') and effort=='high' and not tags.get('gx_ko'):
  b=cfg['thinking_token_budget']
  if cap>b and q.get('thinking_token_budget')in (None,b):
   q['thinking_token_budget']=b;tags['gx_compact_budget']=1
 if tags:q['vllm_xargs']=tags
 if k=='tool_eval':
  if q.get('tools') is None:q.pop('tools',None)
  if any(not isinstance(z,dict)or z.get('type')!='function'or not isinstance(z.get('function'),dict)for z in q.get('tools',())):raise ValueError()
  if (q.get('n')or 1)!=1:raise ValueError()
  msgs=q['messages']
  if msgs and msgs[0].get('role')=='system' and isinstance(msgs[0].get('content'),str):
   msgs[0]=dict(msgs[0],content=merge_policy(msgs[0]['content'],policy,exp))
  else:msgs.insert(0,dict(role='system',content=policy))
 return k
def meta(k):return {'X-DGX-Recipe':'KStep-S52-KShort-CFMAP','X-DGX-Route':k,'X-DGX-Context':str(N)}
def public(data):
 models=[i for i in data['data']if i['id']==M]
 if len(models)!=1 or int(models[0].get('max_model_len')or 0)!=N:raise ValueError('engine mismatch')
 row=models[0]
 row.update(input_modalities=['text','image'],tools=dict(available=True),default_chat_template_kwargs=defaults['general']['chat_template_kwargs'],reasoning=dict(in_content=False),root=M,context_length=N,max_model_len=N,context_window=N,context={'request_limit_tokens':N})
 return {'object':'list','data':[row]}
count=collections.Counter()
pool=concurrent.futures.ThreadPoolExecutor(max_workers=16)
async def start(app):
 app['client']=ClientSession(timeout=ClientTimeout(total=limits['GENERAL_SECONDS'],sock_connect=5),trust_env=False,auto_decompress=True,cookie_jar=aiohttp.DummyCookieJar())
async def finish(app):
 await app['client'].close();pool.shutdown(wait=False,cancel_futures=True)
async def handle(req):
 client=req.app['client'];path=req.path
 try:
  if req.method in ('GET','HEAD'):
   if path in ('/v1/models','/models','/v1/models/'+M,'/health','/v1/health'):
    async with client.get(base+'/v1/models',timeout=5,allow_redirects=False) as f:
     if f.status!=200:return err(503,'Model unavailable')
     obj=public(await f.json())
    if path.endswith('/health'):
     async with client.get(base+'/health',timeout=6,allow_redirects=False)as f:
      if f.status!=200:return err(503,'Engine unavailable')
     obj=dict(status='ok',model=M,recipe='KStep',policy='S52+KShort',tools='CFMAP',max_model_len=N,max_num_seqs=16,
       default_output_tokens=default_output,request_timeout_seconds=limits['GENERAL_SECONDS'],
       tool_timeout_seconds=limits['TOOL_SECONDS'])
    elif path.endswith('/'+M):obj=obj['data'][0]
    return web.json_response(obj,headers=meta('status'))
   return err(404,'Not found')
  if req.method!='POST'or path not in ('/v1/chat/completions','/v1/responses','/v1/completions'):return err(404,'Not found')
  if count['active']>=48:return err(429,'Server busy')
  count['active']+=1
  try:
   q=await req.json()
   if not isinstance(q,dict)or q.get('model',M)!=M:return err(404,'Select dgx-local')
   q['model']=M
   for key in ('return_token_ids','prompt_token_ids','kv_transfer_params','cache_salt','chat_template','io_processor_plugin','request_id','priority','logits_processors','mm_processor_kwargs','media_io_kwargs','return_tokens_as_token_ids'):
    q.pop(key,None)
   if path!='/v1/chat/completions':q.pop('vllm_xargs',None)
   if path=='/v1/responses' and any(v.get('type')!='function'for v in (q.get('tools')or [])):return err(400,'Only client functions are supported')
   if path=='/v1/chat/completions':
    k=prepare(q)
    cap=q['max_tokens']
   else:
    k='native'
    cap=limits['normalize_limit'](q,default_output,N,responses=path=='/v1/responses')
   h=meta(k if k!='tool_eval' else'T')
   h['X-DGX-Output-Limit']=str(cap)
   if k=='tool_eval':
    offset=req.headers.get("X-DGX-Retry-Offset","0")
    offset=int(offset) if offset in ("0","1","2") else 0
    control={"limit":3-offset,"client_retry":req.headers.get("X-DGX-Client-Retry")=="v1"}
    future=asyncio.get_running_loop().run_in_executor(pool,guard,q,control)
    try:
     while not future.done():
      if req.transport is None or req.transport.is_closing():raise ConnectionResetError()
      await asyncio.wait([future],timeout=.1)
     status,data,ct=future.result()
    finally:control['cancelled']=True
    h.update({'X-DGX-Recovery':'gateway','X-DGX-Retries':str(control.get('retries',0))})
    if control.get("reason"):
     h["X-DGX-Reason"]=control["reason"]
    if control.get("delegate"):
     h["X-DGX-Retryable"]="1"
    if control.get("events") or control.get("retries") or offset:
     print("dgx_guard",dumps(dict(reasons=control.get("events",[]),status=status,retries=control.get("retries",0),offset=offset)),flush=True)
    if status>=400 and ct!='application/json':return err(status,'Tool request failed')
    return web.Response(status=status,body=data,content_type=ct,headers=h)
   if path=='/v1/chat/completions' and (q.get('n') or 1)==1:
    if req.headers.get('X-DGX-Recovery')!='hermes-v1':
     return await guarded_chat(req,client,path,q,h)
    h['X-DGX-Recovery']='hermes-v1'
   async with client.post(base+path,data=dumps(q).encode(),headers={'Content-Type':'application/json'},allow_redirects=False)as f:
    if f.status!=200 or f.content_type!='text/event-stream':
     return web.Response(status=f.status,body=await f.read(),content_type=f.content_type,headers=h)
    resp=web.StreamResponse(headers={**h,'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-cache','X-Accel-Buffering':'no'})
    await resp.prepare(req)
    async for v in f.content.iter_any():
     if req.transport is None or req.transport.is_closing():break
     await resp.write(v)
    await resp.write_eof()
    return resp
  finally:count['active']-=1
 except web.HTTPRequestEntityTooLarge:return err(413,'Request too large')
 except (ValueError,KeyError,TypeError,AttributeError)as e:
  print('invalid',type(e).__name__,flush=True);return err(400,'Invalid request or options')
 except (OSError,ClientError,asyncio.TimeoutError)as e:
  return err(503,'Upstream unavailable')
 except Exception as e:
  print('withheld',type(e).__name__,flush=True);return err(502,'Unable to deliver a verified response')
def selftest():
 import copy
 sys.path.insert(0,'/bench')
 runpy.run_path('/bench/kt_mock.py',run_name='__main__')
 def prep(s,**kw):
  obj=dict(model=M,messages=[dict(role='user',content=s)],**kw)
  return prepare(obj),obj
 for x,r in [('한국어 요약','Korean_prose'),('English','general'),('Write Python','Python'),('TypeScript unit test','TypeScript')]:
  k,q=prep(x);assert r==k and all(q.get(a)==b for a,b in defaults[r].items()),(k,r)
  assert 'gx_track'not in prep(x,vllm_xargs={'gx_track':13})[1].get('vllm_xargs',{})
  assert q['max_tokens']==131072
  for field in ('max_tokens','max_completion_tokens'):
   short=prep(x,**{field:32})[1]
   assert short['max_tokens']==32 and 'thinking_token_budget' not in short
 assert prep('Test',max_tokens=131072,max_completion_tokens=32)[1]['max_tokens']==32
 assert not prep('간단',chat_template_kwargs={'enable_thinking':False})[1]['chat_template_kwargs']['enable_thinking']
 class Fake(io.BytesIO):
  headers=__import__('email.message',fromlist=['Message']).Message()
 for stream in [False,True]:
  fn={'type':'function','function':{'name':'get_status','parameters':{'type':'object','properties':{}}}}
  k,obj=prep('Read only status.',tools=[fn],stream=stream)
  assert k=='tool_eval' and obj['max_tokens']==131072
  def probe(p,q,timeout):
   assert q['max_tokens']==131072 and 5390<timeout<=5400
   assert p=='/v1/chat/completions' and q['tools']==[fn] and 'Use brief reasoning' in q['messages'][0]['content']
   message={'role':'assistant','content':None,'tool_calls':[{'index':0,'id':'c1','type':'function','function':{'name':'get_status','arguments':'{}'}}]}
   out=dumps({'choices':[{'index':0,'delta' if stream else 'message':message,'finish_reason':'tool_calls'}]})
   return Fake((('data: '+out+'\n\ndata: [DONE]\n\n') if stream else out).encode())
  a,b,_=attach(probe)(obj)
  assert a==200 and b.count(b'get_status')==1
 print('gateway-ok',N,'roles=4, T JSON+SSE, aiohttp',aiohttp.__version__)
if __name__=='__main__':
 if '--selftest'in sys.argv:selftest()
 else:
  app=web.Application(client_max_size=32*1024*1024)
  app.on_startup.append(start);app.on_cleanup.append(finish)
  app.router.add_route('*','/{rest:.*}',handle)
  web.run_app(app,host='127.0.0.1',port=8000,access_log=None,print=None,shutdown_timeout=8)
