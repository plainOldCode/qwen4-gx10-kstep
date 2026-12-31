"""Local mock follow-up eligibility filter. Does not execute any calls."""
import copy, re
def gate(request, core, policy='T'):
 """Call before generation with the ORIGINAL tool schemas each turn. Keep the tested postflight gate too."""
 if policy not in ('P','T'):return request,'off'
 s=core['analyze'](request,policy)
 if not s['cert'] or s['turn']<2:return request,'unrelated'
 text=s['users'][-1]
 if not re.search(r'(?i)\b(?:re[- ]?issu\w*|renew\w*|certificate|vpn|retr[yie]\w*)\b|재발급|인증서',text):return request,'unrelated'
 # Never reinterpret mandatory calls or extend a caller's allowlist.
 if request.get('tool_choice','auto') not in ('auto',None):return request,'caller_choice'
 u,r=core['records'](request)
 denied=set()
 for nr,name,a,z in r:
  if name!='get_device_telemetry'or nr>=len(u):continue
  d=core['string'](a.get('device_id'))
  if not d or z.get('device_id')!=d:continue
  if z.get('telemetry_ready')is False or z.get('client_split_tunnel_override')is True or str(z.get('posture_check','')).upper().startswith('FAIL'):denied.add(d)
 if not denied:return request,'unrelated'
 if len(denied)==1 and s['device'].get(next(iter(denied))) is True:return request,'fresh'
 kind='not_ready'if any(k in s['device']for k in denied)else 'refresh'
 updated=copy.deepcopy(core['add'](request,[kind]))
 updated['tools']=[v for v in updated['tools']if v.get('function',{}).get('name')!='reissue_vpn_certificate']
 return updated,kind
