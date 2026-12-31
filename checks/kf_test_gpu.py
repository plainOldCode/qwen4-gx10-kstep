def check(device,kernel):
 import torch
 def ints(a):return torch.tensor(a,device=device,dtype=torch.int32)
 k=3;n=8
 c=ints([[[j for j in range(16,32)]]*k]*n)
 u=torch.zeros((n,k,16),device=device);u[:,:,1]=1.0
 m=ints([q//k for q in range(n*k)])
 anchors=ints([39]*n)
 flags=ints([[int(q<2),0,int(q==1),0,0,0,0,0]for q in range(n)])
 classes=torch.zeros(248320,device=device,dtype=torch.uint8)
 h=ints([[17]*8+[-1]*56]*n)
 e=torch.zeros((n,k,16,16),device=device);e[:,0,0,0]=.16;e[:,1,1,0]=3.0
 for vec,expected in [([0.0]*8,[]),([.4,0,0,0,0,1,1,2],[0,1]),([0,0,.4,0,0,1,0,2],[0]),([0,.5,0,0,0,0,1,2],[1]),([0,0,0,.30,0,1,1,2],[0,1])]:
  b=e.clone();obs=ints([[0]*32]*n)
  kernel[(n,)](b,u,c,m,anchors,flags,classes,h,torch.tensor(vec,device=device,dtype=torch.float32),obs,1,N=n,Steps=k,num_warps=1)
  assert torch.nonzero((b!=e).flatten(1).any(1)).flatten().tolist()==expected,vec
  assert torch.nonzero(b[:,0,0].argmax(1)).flatten().tolist()==expected
  assert torch.equal(e[:,1:],b[:,1:]) and torch.equal(e[:,0,1:],b[:,0,1:])
  assert obs[0,24]==16 and obs[0,26]==1 and obs[1,27]==1 and not obs[2:].any()
 print('KFirst synthetic OK',device,flush=True)
def expand(device,kernel):
 import torch
 n,k,v,d=8,7,64,256
 def ints(x):return torch.tensor(x,device=device,dtype=torch.int32)
 idx=torch.arange(32,device=device,dtype=torch.long).repeat(n*k,1)
 raw=idx+8
 logits=(-idx/40).float()
 pre=torch.zeros((v,d),device=device,dtype=torch.float32 if str(device)=="cpu" else torch.bfloat16)
 suc=torch.zeros_like(pre);pre[2,0]=1.;suc[39,0]=2.
 feat=torch.ones((n,k,d),device=device,dtype=torch.float32 if str(device)=="cpu" else torch.bfloat16)
 orig=raw[:,:16].contiguous().view(n,k,16)
 scores=logits[:,:16].contiguous().view(n,k,16)*1.16
 o=idx[:,:16].contiguous()
 flags=ints([[int(x!=3),0,int(x!=0),0,0,0,0,0]for x in range(n)])
 # A supplementary proposal must survive. Only row 1 should promote token 39.
 orig[1,0,15]=45
 scores[1,0,15]=.2
 orig[2,0,15]=39
 scores[2,0,15]=3.
 slot=ints([x for x in [0,1,2,3,4,-1,6,7]for j in range(k)])
 for val in (0,1):
  data=ints([[0]*112]*n)
  c=orig.clone();u=scores.clone()
  # req 4 has neutral anchor, req 6/7 have high-scoring KGWideB insertions.
  u[6:,0,15]=7.
  old_u=u.clone()
  args=(c,u,raw,logits,o,pre,suc,feat,ints([2,2,2,2,3,2,2,2]),slot,flags,ints([val]),data,1)
  kernel[(n,)](*args,N=n,Steps=k,R=d,V=v,num_warps=4)
  rows=torch.nonzero((c!=orig).flatten(1).any(1)).flatten().tolist()
  assert rows==([1]if val else []),(rows,val,data[:,64:67])
  assert (c!=orig).sum()==val and torch.equal(c[:,:,15],orig[:,:,15])
  assert torch.equal(old_u[c==orig],u[c==orig])
  assert not data[3].any()and not data[5].any()
  assert data[1,66]==val*2 and data[2,66]==val
  if val:
   assert data[1,64]==45 and data[1,65]==39
   assert 39 in c[1,0].tolist() and c[1,0].unique().numel()==16
   assert torch.allclose(u[1,0][c[1,0]==39],logits[k,-1:]*1.16)
 print("K32 pool OK",device,flush=True)
