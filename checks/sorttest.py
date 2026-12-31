"""Startup validation of the exact decode destination, replay PDL calls outside timed host work."""
import torch,json,os,statistics as st
from pathlib import Path
def run(device,phase,predict,verify,pick,supply):
 from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import _gx_expand
 from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices
 def iv(v):return torch.tensor(v,dtype=torch.int32,device=device)
 flag=iv([1])
 g=torch.Generator(device=device).manual_seed(37131)
 def case(n,mode):
  pos=[-1,0,2,3,17,128,2039,2044,2046,2047,2048,2049,2050,2051,2052,2221,8191,8192,8193,8194,32765]
  pos=iv([pos[(i*5+n)%len(pos)] if mode=='varied' else 5123+i if mode=='late' else 1536+i for i in range(n)]).long()
  blocks=torch.full((n,520),-1,dtype=torch.int32,device=device)
  for i,p in enumerate(pos.tolist()):
   size=(p+1)//4
   if size==0:continue
   idx=torch.arange(size,device=device)if mode=='early' or (mode=='varied'and i%4==0) else torch.randperm(size,generator=g,device=device)
   if mode=='varied' and i%4==1 and size>3:idx[0]=idx[2]
   if mode=='varied' and i%9==2 and size>8:idx[:7]=idx[8]
   if mode=='varied' and i%7==1 and size>5:idx[4]=-1
   blocks[i,:min(size,512)]=idx[:512]
  b=blocks[:,:512]
  out=torch.empty((n,2052),dtype=torch.int32,device=device)
  orig=out.clone();sorted_full=out.clone()
  col=torch.arange(2051,device=device)[None,:]
  def raw(a):expand_qsa_block_indices(b,pos,4,a[:,:-1],valid_counts_out=a[:,-1])
  def legacy():
   raw(sorted_full)
   valid=col<sorted_full[:,-1:]
   q=sorted_full[:,:-1]
   ordered=torch.sort(torch.where(valid,q,2147483647),dim=-1).values
   q.copy_(torch.where(valid,ordered,q))
  raw(orig);legacy()
  ops={'stock':lambda:raw(orig),'sort2051':legacy,'fused512':lambda:_gx_expand(b,pos,out,flag)}
  for enable,ref in [(0,orig),(1,sorted_full)]:
   flag.fill_(enable);out.fill_(-13);ops['fused512']()
   if not torch.equal(out,ref):
    for i,j in torch.nonzero(out!=ref)[:20].tolist():
     print('DIFF',i,j,int(pos[i]),int(out[i,j]),int(ref[i,j]),flush=True)
   assert torch.equal(out,ref),(n,mode,enable,int((out!=ref).sum().item()))
  return ops
 rows=0;stats=[]
 for n in (1,7,8,16,32,64,96,128):
  case(n,'varied')
  rows+=n
 def bench(fn):
  # Batch 12 identical operations per graph. Use the same stream and buffers.
  for _ in range(5):fn()
  stream=torch.cuda.Stream(device=device); stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph,stream=stream):
    for _ in range(12):fn()
   for _ in range(4):graph.replay()
   times=[]
   for _ in range(7):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for j in range(16):graph.replay()
    b.record();b.synchronize()
    times.append(a.elapsed_time(b)*1000/(12*16))
  torch.cuda.current_stream().wait_stream(stream)
  return st.median(times)
 for n in (8,32,64,128):
  for typ in ('early','late'):
   work=case(n,typ);rows+=n
   m={k:bench(f)for k,f in work.items()}
   stats.append(dict(n=n,kind=typ,us=m))
 # A synthetic slot permutation, negative index and non-Korean neighbour exercise the adjustment.
 ids=torch.arange(16,device=device)[None,:].expand(4,16).contiguous()
 A=torch.ones(4,dtype=torch.int32,device=device)*31
 f=torch.zeros((3,8),dtype=torch.int32,device=device);f[2,0]=1;f[2,2]=1
 hist=torch.full((3,64),-1,device=device,dtype=torch.int32)
 hist[2,:4]=iv([5,31,5,31]); counters=torch.zeros((3,4),device=device,dtype=torch.int32)
 kinds=torch.zeros(248320,device=device,dtype=torch.uint8);kinds[0]=1
 init=torch.zeros_like(ids,dtype=torch.float32);init[:,0]=.3
 import runpy
 from vllm.gx_watch import _kf_first,_ks_pool
 runpy.run_path('/bench/kf_test_gpu.py')['expand'](device,_ks_pool)
 runpy.run_path('/bench/kf_test_gpu.py')['check'](device,_kf_first)
 for mix in ([0.,0.,1.],[1.,.6,1.]):
  u=init.clone();sample=iv([2,0,-1,1])
  predict[(4,)](ids,u,sample,A,f,kinds,hist,torch.tensor([0.,0.,1.,0.]+mix+[0.]*9,device=device),counters,torch.full((3,2,128),-1,dtype=torch.int32,device=device),torch.zeros((3,2,4),dtype=torch.int32,device=device),iv([0]*3),torch.ones(8,device=device,dtype=torch.float32),3,1,K=16,Steps=1,num_warps=1)
  assert torch.equal(u[1:],init[1:]) and u[0].argmax().item()==(5 if mix[0]else 0)
  if not mix[0]:assert torch.equal(u,init)
 assert counters[2].tolist()==[2,1,2,2]
 # A rejected lane must not count the unvisited suffix as independent errors.
 h=torch.full((4,2,128),-1,dtype=torch.int32,device=device)
 b=torch.zeros((4,2,32),dtype=torch.int32,device=device)
 f=torch.zeros((4,8),dtype=torch.int32,device=device)
 f[0,0]=f[2,0]=f[3,0]=1;f[2,2]=1
 d0=iv([[1,2,3,-1,-1,-1,-1],[1,3,2,4,-1,-1,-1],[1,3,-1,-1,-1,-1,-1],[248069,7,8,10,-1,-1,-1]])
 y=iv([[8,-1,-1,-1],[1,5,-1,-1],[248069,7,8,9],[1,3,-1,-1]])
 c=torch.zeros((4,7,16),device=device,dtype=torch.int64);c[0,1,3]=5
 verify[(4,)](iv([2,0,3,1]),iv([0,4,8,13,18]),iv([1,2,4,2]),y,d0,c,f,iv([0,0,1,0]),kinds,b,h,torch.zeros_like(f),torch.zeros((4,16),device=device,dtype=torch.int32),4,1,7,1,K=7,TOP=16,num_warps=1)
 assert b[2,1,:9].tolist()==[1,2,0,1,1,1,1,0,0]
 assert b[0,0,:9].tolist()==[1,3,1,1,1,0,0,1,0]
 assert b[3,0,:5].tolist()==[1,1,1,0,0]and b[3,1,:9].tolist()==[1,3,2,1,0,0,0,0,1]
 assert not b[1].sum().item()and not b[:,:,13].sum().item()
 assert h[0,0,1].item()==2 and h[0,0,65].item()==5
 # A repeated error in one phase should not affect the other phase or other slots.
 test_rows=iv([0,1,2,3]);uu=init.clone();uu[:,2]=.4;f[2,2]=1
 h[2,1,1]=2;h[2,1,65]=5
 predict[(4,)](ids,uu,test_rows,A,f,kinds,torch.full((4,64),-1,device=device,dtype=torch.int32),torch.tensor([0.,0.,1.,0.,0.,0.,1.,.9],device=device),torch.zeros((4,4),device=device,dtype=torch.int32),h,torch.zeros((4,2,4),dtype=torch.int32,device=device),iv([0]*4),torch.ones(8,device=device,dtype=torch.float32),4,1,K=16,Steps=1,num_warps=1)
 assert uu.argmax(-1).tolist()==[2,2,5,2]
 # Source selection must not use the prompt, reasoning, other slots or future tokens.
 idx=iv([2,-1,1,0]);mask=torch.zeros((4,8),dtype=torch.int32,device=device);mask[2,0]=mask[2,2]=1
 mask[0,0]=1
 w=torch.zeros((64,2048),device=device,dtype=torch.bfloat16);w[42,0]=2
 xx=torch.zeros((4,3,2048),device=device,dtype=torch.bfloat16);xx[:,:,0]=1
 scale=torch.ones(1,device=device)
 seq=iv([[7,8,35,248069,7,8,42,19,7,8]]*4)
 for do_add,boost,lim,expect in [(0,0,2,0),(1,0,2,1),(1,1.5,2,1),(1,1.5,3,0)]:
  mm=torch.zeros((4,8),device=device,dtype=torch.int32)
  cfg=torch.tensor([do_add,boost,lim],dtype=torch.float32,device=device)
  pick[(4,)](idx,iv([1]*4),iv([10]*4),iv([2]*4),seq,mask,kinds,mm,cfg,10,N=4,num_warps=4)
  assert (mm[2,0].item()==42)==(lim==2)
  assert mm[0].tolist()==[-1,0,0,0,0,0,0,0] and not mm[[1,3]].any().item(),mm.tolist()
  cc=torch.arange(16,device=device).repeat(4,3,1);uu=torch.zeros_like(cc,dtype=torch.float32);uu[:,:,0]=1
  supply[(4,)](cc,uu,idx.repeat_interleave(3),iv([8]*4),xx,w,scale,mm,mask,cfg,2048,1,64,N=4,Steps=3,num_warps=4)
  assert int((cc==42).sum())==expect
  if expect:assert mm[2,7].item()==3 and cc[0,0,-1].item()==42 and uu[0,0,-1].item()>=2
  assert not (cc[:,1:]==42).any().item()
 # A foreign script token and an occurrence in reasoning are not eligible.
 cfg[2]=2
 seq[2,6]=0
 pick[(4,)](idx,iv([1]*4),iv([10]*4),iv([2]*4),seq,mask,kinds,mm,cfg,10,N=4,num_warps=4)
 assert mm[2,0].item()==-1
 # Same BC history is visible beyond 1K only on the extended path.
 def extra(v,typ,lim,want):
  ll=len(v);m=torch.zeros_like(mm)
  seq=iv([v]*4)
  q=torch.tensor([typ,0,lim],dtype=torch.float32,device=device)
  pick[(4,)](idx,iv([1]*4),iv([ll]*4),iv([2]*4),seq,mask,kinds,m,q,ll,N=4,num_warps=4)
  assert int(m[2,0])==want and not m[[1,3]].any().item(),(ll,typ,m.tolist())
 pat=[4,5,248069,7,8,42]+[16]*1150+[7,8]
 extra(pat,1,2,-1);extra(pat,2,2,42)
 extra([4,5,248069,27,8,42,3,8,42,12,8,42,5,8],3,1,42)
 extra([4,5,248069,27,8,42,3,8,42,5,8],3,1,-1)
 extra([4,5,7,8,42,248069,31,17,7,8],2,2,-1)
 extra([4,5,248069,7,8,42]+[16]*4100+[7,8],2,2,-1)
 d=dict(extended=6,phase=phase,kbody=True,reject_tests=True,checked=rows,errors=0,cols=2052,metrics=stats,predict=True,zero_baseline=True)
 Path('/scratch/public/q512-'+phase+'.json').write_text(json.dumps(d))
 print('[GX-Q512] tests',phase,rows,flush=True)
