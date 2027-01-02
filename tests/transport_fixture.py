import runpy,io,json,email.message,copy
gw=runpy.run_path("/adapter/gateway.py")
class Reply(io.BytesIO):
 headers=email.message.Message()
Reply.headers["Content-Type"]="text/event-stream"
def reply(d):
 return Reply(("data: "+json.dumps({"choices":[{"delta":d,"finish_reason":"tool_calls" if d.get("tool_calls") else "stop"}]})+"\n\ndata: [DONE]\n\n").encode())
def probe(text=False,duplicate=False):
 fn=dict(type="function",function=dict(name="get_status",parameters=dict(type="object",properties={})))
 q=dict(model="dgx-local",messages=[dict(role='user',content="Read only status.")],tools=[fn],stream=True)
 gw["prepare"](q)
 inputs=[]
 def target(p,o,timeout):
  inputs.append(copy.deepcopy(o["messages"]))
  if text:return reply(dict(content="```python\n"+"print('loop')\n"*150+"```\n"))
  if len(inputs)<=2:return reply(dict(content=" cobalt"*100+" "))
  return reply(dict(tool_calls=[dict(index=i,id="c"+str(i),type="function",function=dict(name="get_status",arguments="{}")) for i in range(1+int(duplicate))]))
 control={}
 status,body,ct=gw["attach"](target)(q,control)
 print("calls",len(inputs),"delivery_status",status,"actions",body.count(b"get_status"))
 assert all(z==inputs[0] for z in inputs)
 assert len(inputs)==(1 if text else 3)
 assert status==(422 if duplicate else 200) and body.count(b"get_status")==int(not duplicate and not text)
 assert b"cobalt" not in body
for flags in ({},{"duplicate":True},{"text":True}):probe(**flags)
