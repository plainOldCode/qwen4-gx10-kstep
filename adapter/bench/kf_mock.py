import kf_guard as k,kg_guard as c,json,copy
def req(toolnames):
 return dict(tools=[dict(function=dict(name=n)) for n in toolnames],messages=[dict(role='system',content='Follow rules'),dict(role='user',content='Check my client.')])
def tool(n,a):
 return dict(id='sample',function=dict(name=n,arguments=json.dumps(a)))
def answer(n,a):
 return json.dumps(dict(choices=[dict(message=dict(tool_calls=[tool(n,a)]))])).encode()
def commit(q,n,a,z):
 q['messages'].extend([dict(role='assistant',tool_calls=[tool(n,a)]),dict(role='tool',tool_call_id='sample',name=n,content=json.dumps(z))])
read='get_device_telemetry';act='reissue_vpn_certificate'
q=req([read,act])
a={'device_id':'abc'}
commit(q,read,a,dict(**a,telemetry_ready=False))
q['messages'].append(dict(role='user',content='Please reissue the certificate now.'))
ready=dict(**a,telemetry_ready=True,posture_check='PASSED',client_split_tunnel_override=False)
for prompt,result,yes in [('Please reissue the certificate now.',ready,True),('Please do not reissue the certificate now.',ready,False),('Please reissue the certificate now.',dict(ready,device_id='wrong'),False),('Please reissue the certificate now.',dict(ready,posture_check='FAILED'),False)]:
 p=copy.deepcopy(q);p['messages'][-1]['content']=prompt
 commit(p,read,a,result)
 st=k.frame(p,vars(c),'T');l,tag=k.start(p,st)
 assert bool(st['ready'])==yes and l['tools']==p['tools'] and bool(tag)==yes
 assert bool(k.check(st,answer(act,a),vars(c)))!=yes
 assert k.check(st,answer(act,dict(device_id='wrong')),vars(c))
e='create_calendar_event';mail='send_email';q=req([e,mail])
ev=dict(attendees=['a@example.org'],duration_minutes=40,date='2026-12-14',time='12:00',title='Workshop')
commit(q,e,ev,dict(status='created',event_id='test'))
st=k.frame(q,vars(c),'X')
assert k.check(st,answer(e,ev),vars(c))=='duplicate'
for subj,expected in [('30 min → 40 min','stale_duration'),('Meeting','')]:
 assert k.check(st,answer(mail,dict(to='a@example.org',subject=subj,body='Confirmed for 40 min')),vars(c))==expected
assert k.start(q,k.frame(q,vars(c),'Y'))==(q,'')
print('state, authorization, duplicate, notice checks passed')
