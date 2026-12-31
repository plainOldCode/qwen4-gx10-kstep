"""Synthetic, local-only checks. No model inputs or evaluation fixtures."""
import ks_guard as ks,kf_guard as k,kg_guard as g,copy,json
from kf_mock import req,commit,answer,ready,act,read
def context(last='Done. Please reissue it now.',ok=True):
 q=req([act,read,'other'])
 a=dict(device_id='mock');commit(q,read,a,dict(**a,telemetry_ready=False))
 q['messages'].append(dict(role='user',content=last))
 commit(q,read,a,dict(ready,device_id='mock',telemetry_ready=ok))
 return q
def go(q,letter):
 st=k.frame(q,vars(g),'T')
 a,v=ks.add(q,st,vars(g),vars(k),letter)
 assert set(ks.names(a))<=set(ks.names(q))
 return a,v
for letter in 'YXPT':
 q=context()
 a,s=go(q,letter)
 assert bool(s)==(letter in 'XT')
 if s:
  assert len(a['tools'])==1 and ks.names(a)==[act]and len(q['tools'])==3
  assert not ks.check(s,answer(act,dict(device_id='mock')),vars(g),vars(k))
  assert ks.check(s,answer(act,dict(device_id='wrong')),vars(g),vars(k))
for q in [context('Please do not reissue now.'),context(ok=False),context('Please reissue for another device now.'),dict(context(),tool_choice='none')]:
 assert not go(q,'T')[1]
q=req(['get_event','get_weather','send_email','create_calendar_event'])
q['messages'][-1]['content']='If it rains in Berlin, move the meeting indoors and notify participants.'
commit(q,'get_weather',dict(location='Berlin'),dict(condition='Rain'))
assert not go(q,'T')[1]
commit(q,'get_event',dict(event_id='sample'),dict(event_id='sample',date='2026-12-11',time='13:00',attendees=['a@example.org','b@example.org']))
for letter in 'YXPT':
 a,s=go(q,letter)
 assert bool(s)==(letter in 'PT')
 if s:
  assert ks.check(s,answer('send_email',dict(to='a@example.org',cc='a@example.org')),vars(g),vars(k))
  assert ks.check(s,answer('send_email',dict(to='a@example.org',bcc='x@example.org')),vars(g),vars(k))
  assert not ks.check(s,answer('send_email',dict(to='a@example.org',cc='b@example.org')),vars(g),vars(k))
commit(q,'send_email',dict(to='a@example.org'),dict(status='sent'))
assert not go(q,'T')[1]
print('KS scoped mode and recipient tests passed')
