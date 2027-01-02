"""Run in the gateway container. All model replies are fixtures, no tool runs."""
import io, json, runpy
from email.message import Message
g = runpy.run_path('/adapter/gateway.py')
g['selftest']()
class Response(io.BytesIO):
    headers = Message()
def verify(command, bad, expected, status, *, client=False, limit=3, stream=False):
    def msg(uid, args):
        return dict(role='assistant',content=None,tool_calls=[dict(index=0,id=uid,type='function',function=dict(name='terminal',arguments=args))])
    args=json.dumps(dict(command=command))
    q=dict(model='dgx-local',stream=stream,tools=[dict(type='function',function=dict(name='terminal',parameters=dict(type='object',properties={ })))],messages=[dict(role='user',content='Check again.'),msg('prev',args),dict(role='tool',tool_call_id='prev',content='ok')])
    g['prepare'](q)
    seen=[]
    def model(path,obj,timeout):
        seen.append(1)
        m=msg('next','{' if len(seen)<=bad else args)
        js=json.dumps(dict(choices=[{'index':0,'delta' if stream else 'message':m,'finish_reason':'tool_calls'}]))
        return Response((('data: '+js+'\n\ndata: [DONE]\n\n') if stream else js).encode())
    c=dict(client_retry=client,limit=limit)
    code,data,_=g['attach'](model)(q,c)
    print(code,len(seen),c.get('events',[]))
    assert (code,len(seen))==(status,expected)
    assert bool(c.get('delegate'))==bool(client and bad and limit>1)
    if code==422:assert json.loads(data)['error']['reason']==c['reason']
for stream in (True,False):
    verify('git status',0,1,200,stream=stream)
    verify('touch marker',0,1,422,stream=stream)
    verify('pwd',2,3,200,stream=stream)
    verify('pwd',3,3,422,stream=stream)
    verify('pwd',1,1,422,client=True,stream=stream)
    verify('pwd',1,1,422,client=True,limit=1,stream=stream)
