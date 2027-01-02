"""Buffer one complete assistant turn before committing it. At most two fresh retries, no re-feeding generated text."""
import re,collections,itertools,json,hashlib,threading,time,http.server,urllib.request,urllib.error
def find_cycle(seq,top=64):
 # Runs of identical tokens, exact short cycles, or four copies of a long period.
 best=None
 for p in range(1,min(top,len(seq)//4)+1):
  need=12 if p==1 else max(64,p*8 if p<=16 else p*4)
  if len(seq)<need:continue
  count=0
  for j in range(p,len(seq)):
   if seq[j]!=seq[j-p]:count=0;continue
   count+=1;n=count+p
   if n>=need and (not best or n>best['length']):best=dict(period=p,start=j+2-n,length=n)
 return best
def cause(row):
 z=[]
 if row.get('empty_abort'):z.append('empty_abort')
 if row.get('native_cycle'):z.append('native')
 for k in ('body','thinking'):
  a=row.get(k+'_stats',{})
  if a.get('retokenized_cycle'):z.append(k+'-ids')
  if a.get('loop'):z.append(k+'-surface')
 return z
def immutable(original):
 return json.dumps(original,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def repeat_once(original,check,issue):
 # The only callback input is the immutable serialization of the initial request.
 frozen=immutable(original)
 reasons=cause(check)
 if not reasons:return None
 fresh=json.loads(frozen)
 assert immutable(fresh)==frozen
 return issue(fresh,reasons)
RETRY_RESERVE=38.0
def retry_reason(a,remaining):
 if not a['flags']:return 'clean'
 if a['calls']:return 'tool_buffered'
 if remaining<RETRY_RESERVE:return 'out_of_time'
 return 'retry'
def limited(obj,remaining):
 # Preserve all inputs, tool schema and the full completion limit. Compact the reasoning on the repeat attempt only.
 o=json.loads(immutable(obj))
 lim=min(int(o.get('thinking_token_budget')or 1024),int(o['max_tokens'])-1,max(256,min(1024,int((remaining-12)*10))))
 if lim>0:
  o['thinking_token_budget']=lim
  o['vllm_xargs']=dict(o.get('vllm_xargs')or {},gx_compact_budget=1)
 return o
def audit(s,ko):
 plain=re.sub(r'\x60{3}.*?\x60{3}|\x60[^\x60]+\x60|https?://\S+',' ',s,flags=re.S)
 words=re.findall(r'\w+',s.lower())
 run=max((sum(1 for _ in g)for k,g in itertools.groupby(words)),default=0)
 paras=collections.Counter(re.sub(r'\s+',' ',p.strip())for p in re.split(r'\n\s*\n',s)if len(p.strip())>=60)
 blocks=collections.Counter(s[i:i+96]for i in range(0,len(s)-95,8))
 repeat=run>=12 or max(paras.values(),default=0)>=3 or any(s.count(k)>=6 for k,v in blocks.items()if v>=2)
 hz=len(re.findall(r'[\u3400-\u9fff]',plain));kana=len(re.findall(r'[\u3040-\u30ff]',plain));cyr=len(re.findall(r'[\u0400-\u052f]',plain))
 latin=len(re.findall(r'\b[a-zA-Z]{2,}\b',plain));english=len(re.findall(r'(?:\b[A-Za-z]{2,}\b[ ,.:?!-]*){5,}',plain))
 hangul=len(re.findall('[가-힣]',plain));other=len(re.findall(r'[\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f]',plain))
 return dict(chars=len(s),han=hz,kana=kana,cyrillic=cyr,other=other,latin=latin,long_latin=english,hangul=hangul,flag=bool(ko and (hz or kana or cyr or other or english)),loop=repeat,word_run=run,paragraph=max(paras.values(),default=0))
def proxy(target,model,audit,ledger=None,notice=False,variant="Y",*,window):
 guard=__import__('runpy').run_path('/bench/kg_guard.py')
 gate=__import__('runpy').run_path('/bench/kg_refresh.py')['gate']
 output=__import__('runpy').run_path('/bench/gf_output.py')
 kf=__import__('runpy').run_path('/bench/kf_guard.py')
 kf['extend'](guard)
 kt=__import__('runpy').run_path('/bench/kt_follow.py')
 ks=__import__('runpy').run_path('/bench/ks_guard.py')
 records=collections.deque(maxlen=0)
 policy=collections.Counter()
 serial=collections.Counter()
 process=__import__('runpy').run_path('/bench/rd_notice.py')['process']
 states=collections.Counter()
 # This adapter cannot execute tools. It evaluates a buffered model response before a single delivery.
 log=collections.deque(maxlen=0)
 lock=threading.Lock()
 lane=threading.BoundedSemaphore(2)
 def summarize(body):
  parts=[];t=[];ids=[];calls=0;tokens=0;done=not body.startswith(b'data:')
  for chunk in body.splitlines() if not done else [body]:
   if chunk.startswith(b'data:'):chunk=chunk[5:].strip()
   if chunk==b'[DONE]':done=True;continue
   if not chunk or not chunk.startswith(b'{'):continue
   d=json.loads(chunk);tokens=max(tokens,int((d.get('usage')or{}).get('completion_tokens')or 0))
   for r in d.get('choices',[]):
    x=r.get('delta')or r.get('message')or {}
    parts.append(x.get('content')or '');t.append(x.get('reasoning_content')or x.get('reasoning')or '')
    ids.extend(r.get('token_ids')or [])
    if x.get('tool_calls'):calls+=1
  a=dict(native_cycle=find_cycle(ids),body_stats=audit(''.join(parts),False),thinking_stats=audit(''.join(t),False))
  a['empty_abort']=bool(done and not calls and tokens<=2 and not ''.join(parts+t).strip())
  return a,dict(calls=bool(calls),complete=done,n=tokens,flags=cause(a),observed_ids=len(ids))
 rules=__import__('runpy').run_path('/bench/rules.py')
 quality=__import__('runpy').run_path('/bench/quality.py')
 opt=__import__('os').environ['EXP_RULE']
 turns=__import__('runpy').run_path('/bench/turns.py')
 def extend_begin(q):
  q=turns['adapt'](q,opt,rules,guard,kf)
  q=quality['prepare'](q,opt,guard,kf,output)
  return rules['prepare'](q,opt,guard,kf)
 def extend_check(q,data,g):
  reason=rules['check'](q,data,opt.replace('C','IL'),g)
  if reason:print('policy-withheld',reason,flush=True)
  return reason
 def extend_repair(q,reason,g):
  if reason in rules['messages']:return kf['ask'](q,rules['messages'][reason])
  return g['add'](q,[reason])

 def once(obj,control=None):
   control={} if control is None else control
   detect=__import__('runpy').run_path(str(__import__('pathlib').Path(__file__).with_name('recovery.py')))
   history=obj['messages']
   obj=extend_begin(obj)
   current_state=kf['frame'](obj,guard,'T')
   context=guard['analyze'](obj,'T')
   checks=output['contract'](obj)if variant in ('Y','X','P','T')else None
   signals=guard['state'](context)
   with lock:policy.update('signal_'+v for v in signals)
   if ledger:
    obj,event=ledger(obj)
    with lock:states[event]+=1
   obj=guard['add'](obj,signals)
   if variant in ('Y','X','P','T'):
    obj,state=gate(obj,guard,'T')
    if state in ('refresh','not_ready','fresh'):
     with lock:policy['preread_'+state]+=1
   previous=obj
   obj,kftag=kf['start'](obj,current_state)
   if kftag:
    with lock:policy['kf_'+kftag]+=1
   obj,ks_state=ks['add'](obj,current_state,guard,kf,'T')
   obj=kt['adjust'](previous,obj,ks_state,variant,kf,ks)
   if ks_state:
    with lock:policy['ks_'+ks_state['kind']]+=1
   if checks:
    with lock:policy['format_'+checks['kind']]+=1
    obj=output['inject'](obj,output['guidance'](checks))
   def attempt(q,end):
    if control.get('cancelled'):raise ConnectionAbortedError()
    if control.get('attempts',0)>=control.get('limit',3):raise detect['Unsafe']('generation budget exhausted')
    control["attempts"]=control.get("attempts",0)+1
    import socket
    def interrupt(r):
     try:r.fp.raw._sock.shutdown(socket.SHUT_RDWR)
     except (AttributeError,OSError):pass
    remaining=end-time.monotonic()
    if remaining<1:raise TimeoutError()
    q=dict(q);q.pop('return_token_ids',None)
    with target('/v1/chat/completions',q,timeout=remaining)as r:
     alarm=threading.Timer(max(.01,end-time.monotonic()),interrupt,args=(r,))
     alarm.daemon=True;alarm.start()
     try:
      typ=r.headers.get_content_type()
      if q.get("stream"):
       buf=bytearray()
       scan=detect["Scan"]()
       for frame in r:
        if control.get('cancelled'):raise ConnectionAbortedError()
        scan.feed(frame)
        buf.extend(frame)
       if not scan.done:raise detect["Unsafe"]("truncated response")
       data=bytes(buf)
      else:
       data=r.read()
       detect["inspect_body"](data,history)
      if time.monotonic()>=end:raise TimeoutError()
     finally:alarm.cancel()
    rec,meta=summarize(data)
    return data,typ,rec,meta
   def call(q,end):
    while True:
     try:
      data,typ,rec,info=attempt(q,end)
      if info.get('flags')==['empty_abort']:raise detect["Loop"]("empty_abort")
      # Historical lexical heuristics are diagnostic only. They counted code blocks.
      info['flags']=[]
      return data,typ,rec,info
     except detect["Loop"]:
      nr=control.get("retries",0)
      if nr>=2 or control["attempts"]>=control.get("limit",3) or end-time.monotonic()<1:
       raise detect["Unsafe"]("repetition exhausted")
      control["retries"]=nr+1
      time.sleep(.25 * (nr+1))  # Allow cancellation to reach the scheduler.
      q=detect["retry"](obj,nr+1)
   try:
    start=time.monotonic()
    end=control["deadline"]  # Shared by the initial generation and every guarded retry.
    data,typ,rec,a=call(obj,end)
    if not a['complete']:raise RuntimeError('incomplete response')
    item=dict(first=a,retry=None,first_s=round(time.monotonic()-start,4))
    item['decision']='validated'
    # Never replace any turn with calls. Typed constraints are computed solely
    # from the user input and the previous replies actually delivered.
    if checks:
     current=item['retry'] or a
     err=output['check'](checks,output['value'](data))
     initial=err
     for attempt in range(2):
      if not err or err=='tools' or current['calls']or end-time.monotonic()<RETRY_RESERVE:break
      with lock:policy['format_miss_'+err]+=1
      fix=output['inject'](obj,output['guidance'](checks,err))
      if attempt:fix=output['inject'](fix,'Recheck each part from scratch, starting with the fixed constraints.')
      if obj.get('tools'):fix=dict(fix,tool_choice='none')
      try:
       cand,ft,_,new=call(fix,end)
       with lock:
        policy['format_attempts']+=1
        policy['format_extra_tokens']+=new['n']
       if new['flags']or not new['complete']or new['calls']:break
       err=output['check'](checks,output['value'](cand))
       if not err:
        data,typ=cand,ft
        with lock:policy['format_recovered']+=1
      except (OSError,ValueError,TimeoutError):
       with lock:policy['format_error']+=1
       break
     with lock:policy['format_unresolved' if err else 'format_valid']+=1
    # Only a buffered non-call response can trigger the optional second opinion.
    if ks_state:
     original=guard['unpack'](data)
     entry=dict(kind=ks_state['kind'],schema=ks_state['sig'],options=len(ks_state['allowed']),initial=[n for n,a in original],retried=False)
     entry['observations']=[]
     if not original and end-time.monotonic()>RETRY_RESERVE and ks['reconsider'](ks_state,data,guard,output):
      entry['retried']=True
      try:
       repl=kt['replay'](obj,ks_state,variant,ks,kf)
       assert ks['sig'](repl)==entry['schema']
       cand,ct,_,replan=call(repl,end)
       with lock:
        policy['ks_second']+=1
        policy['ks_extra_tokens']+=replan['n']
       if replan['complete']and not replan['flags']and guard['unpack'](cand):
        if not (guard['check'](context,cand)or kf['check'](current_state,cand,guard)or ks['check'](ks_state,cand,guard,kf)):
         data,typ=cand,ct
         with lock:policy['ks_recovered']+=1
      except (OSError,TimeoutError,ValueError):
       with lock:policy['ks_error']+=1
    data,stats=process(obj,data,notice)
    # The emulator receives just one unmodified, checked completion. Do not execute, replay,
    # manufacture, partially forward or silently strip any blocked action.
    for turn in range(3):
     reason=guard['check'](context,data) or kf['check'](current_state,data,guard) or ks['check'](ks_state,data,guard,kf)
     reason=reason or extend_check(obj,data,guard)
     if not reason:break
     with lock:policy['blocked_'+reason]+=1
     if turn==2 or end-time.monotonic()<RETRY_RESERVE:
      with lock:policy['refused']+=1
      raise RuntimeError('receipt precondition failed')
     replacement=extend_repair(obj,reason,guard)
     if turn==1:
      # A repeated unsafe plan is discarded. Allow only a fresh textual explanation.
      replacement=dict(replacement,tool_choice='none')
     original_tokens=(item['retry']or item['first'])['n'] if not turn else redone['n']
     candidate,ctype,_,redone=call(replacement,end)
     if not redone['complete']or redone['flags']:raise RuntimeError('unsafe replan incomplete')
     data,stats=process(replacement,candidate,notice)
     typ=ctype
     with lock:
      policy['regenerated']+=1
      policy['regenerated_tokens']+=redone['n']
      policy['withheld_tokens']+=original_tokens
    if ks_state:
     entry['delivered']=[n for n,a in guard['unpack'](data)]
     with lock:records.append(entry)
    with lock:serial.update(stats)
    item['elapsed']=round(time.monotonic()-start,4)
    with lock:log.append(item)
    detect["inspect_body"](data,history)
    return 200,data,typ
   except detect["Unsafe"] as exc:
    code=detect["reason_code"](exc)
    control["reason"]=code
    control.setdefault("events",[]).append(code)
    return 422,json.dumps({"error":{"message":"Gateway withheld response: "+code,"type":"invalid_request_error","code":422,"reason":code}}).encode(),"application/json"
   except (ConnectionResetError,BrokenPipeError):raise
   except urllib.error.HTTPError as e:
    with lock:log.append(dict(error=e.code))
    return e.code,e.read(),'application/json'
   except Exception as e:
    with lock:log.append(dict(error=type(e).__name__))
    raise
 def guarded(obj,control=None):
   control={} if control is None else control
   detect=__import__('runpy').run_path(str(__import__('pathlib').Path(__file__).with_name('recovery.py')))
   control['deadline']=time.monotonic()+window
   frozen=immutable(obj)
   while True:
    before=control.get("attempts",0)
    control.pop("reason",None)
    q=json.loads(frozen)
    if before:q=detect["retry"](q,before)
    result=once(q,control)
    used=control.get("attempts",0)
    control["retries"]=max(0,used-1)
    if (result[0]!=422 or control.get("reason") not in detect["RETRYABLE"]
        or used<=before or used>=control.get("limit",3) or control.get("cancelled")
        or time.monotonic()+1>=control["deadline"]):
     return result
    if control.get("client_retry") and used==1:
     control["delegate"]=True
     return result
    time.sleep(.25*used)
 return guarded
