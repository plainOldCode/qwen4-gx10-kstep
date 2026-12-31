import copy,json,io
from ks_mock import context,go,ks,k,g,act,read,commit
import kt_follow as kt
n=0
for arm in 'YXPT':
 for ready,last in [(False,'Please reissue now.'),(True,'Done. Please reissue it now.'),(True,'Hold off on reissuing it.'),(True,'Please do not reissue.'),(True,'Please reissue it for a different device.'),(True,'Please reissue it later.')]:
  q=dict(context(last,ok=ready),model="unit");before=copy.deepcopy(q)
  o,st=go(q,'T')
  d=kt.adjust(q,o,st,arm,vars(k),vars(ks))
  assert q==before
  if ready and 'Done.'in last:
   assert st and d['tools']==ks.from_tools(q,act)
   assert d['messages'][-1]['role']==('system'if arm in 'XT' else 'tool')
   assert d.get('return_token_ids')
   rr=kt.replay(d,st,arm,vars(ks),vars(k))
   assert ks.sig(rr)==ks.sig(d)
   c=kt.evidence(lambda path,data,timeout:io.BytesIO(json.dumps(dict(prompt='<tools>'+act+'</tools>')).encode()),d,json.dumps(dict(prompt_token_ids=[1,2],choices=[dict(token_ids=[1,2])])).encode(),st,vars(g),1)
   assert c['source']=='returned_ids'and c['inventory']and c['decoded']and not c['native'],c
  else:assert not st and q==d,(last,st)
  n+=1
print('KStep offline contexts',n)
