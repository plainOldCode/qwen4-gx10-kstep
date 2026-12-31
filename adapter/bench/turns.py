"""Use the user-provided workflow, immutable schema defaults and action receipts. No direct execution."""
import re
def operating(q,rules,core):
 ctx=rules['deployment'](q,core)
 if not ctx or ctx['cleanup']:return False
 u,rows=core['records'](q)
 cur=len(u)
 # Only after an earlier resource has actually been retired on this turn.
 removed={a.get('db_id')for j,n,a,r in rows if j==cur and n=='delete_db'and
          core['completed'](r,('deleted','removed'))and core['both'](a.get('db_id'),r.get('db_id'))}
 if not removed:return False
 created=[r for j,n,a,r in rows if j<cur and n=='provision_db'and core['completed'](r,('active','created','available','ready')) and core['string'](r.get('db_id'))in removed]
 if not created:return False
 if any(j==cur and n=='provision_db'for j,n,_,_ in rows):return False
 return any(n=='get_kms_key' and core['receipt'](r) and r.get('region_locked')is True and
            core['both'](r.get('key_id'),a.get('key_id'))and any(core['both'](x.get('kms_key_id'),r.get('key_id'))and core['both'](r.get('region'),x.get('region'))for x in created) for j,n,a,r in rows)
def agenda(q,rules,core):
 fs=rules['functions'](q)
 if 'create_calendar_event'not in fs:return False
 p=fs['create_calendar_event'].get('parameters')or {}
 zone=(p.get('properties')or{}).get('timezone')or{}
 if zone.get('default')!='UTC' or 'timezone'in (p.get('required')or[]):return False
 required=set(p.get('required')or[])
 if not {'title','date','time'}<=required:return False
 users,rows=core['records'](q)
 if len(users)<2:return False
 if any(n=='create_calendar_event'for _,n,a,r in rows):return False
 words=users[-1]
 if not re.search(r'\b(now (?:please )?(?:create|schedule|book)|(?:create|schedule|book) (?:it|the (?:event|meeting)) now|go ahead and (?:create|schedule|book))\b|이제.{0,12}(?:만들|생성|등록|예약)',words,re.I):return False
 if re.search(r"\b(?:not|don.t|instead of|unless|wait|except|if|maybe|cancel|before|until|never|without|hold|stop)\b|보류|금지|하지 마|취소",words,re.I):return False
 if re.search(r'\b(time\s*zone|local time|my time|their time|[EPAMC][SD]T|UTC|GMT|[KJ]ST|CET|Asia/|America/|Europe/)\b|서울|시차|현지|시간대',' '.join(users),re.I):return False
 # No unsolicited scheduling without both a specified date and time somewhere in the conversation.
 alltext=' '.join(users)
 return bool(re.search(r'\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|tomorrow|\d{4}-\d\d-\d\d)\b|내일|[월화수목금토일]요일',alltext,re.I)
     and re.search(r'\b(?:\d{1,2}(?::\d\d)?\s*(?:am|pm)|\d{1,2}:\d\d)\b|[0-9]{1,2}시',alltext,re.I))
def adapt(q,opt,rules,core,kf):
 if 'M'in opt and operating(q,rules,core):
  q=kf['ask'](q,'After successful retirement, summarize just the confirmed state. If the requested encryption key is region-locked and no compatible replacement has been explicitly authorized, stop that deployment. Explain the region mismatch and ask the user directly which compatible key to use. End with a short, separate approval question in the user’s language. A listed key is never approval.')
 if 'A'in opt and agenda(q,rules,core):
  q=kf['ask'](q,'Reconcile the current request with all revisions, retaining only the latest agreed values. A calendar time zone is optional in this schema and defaults to UTC. If no other zone or local-time convention is specified, use that documented default and disclose it. Never guess a date, time, identity or permission. Once the user has explicitly approved a complete event, create it once, verify the receipt, then deliver only separately requested confirmations. Do not repeat successful calls.')
 return q
