import torch,os,json
def run(device,fn):
 def seq(k):return torch.arange(512,dtype=torch.int32,device=device)+900
 def iv(x):return torch.tensor(x,dtype=torch.int32,device=device)
 def cases(mode):
  # 48 supported periods. Additional negatives exercise history, language, partial pattern, reasoning and threshold.
  patterns=[(p,True)for p in range(17,65)]+[(18,False)]*5
  n=len(patterns);h=torch.stack([seq(i)for i in range(n)]);f=torch.zeros((n,8),dtype=torch.int32,device=device)
  e=f.clone();stats=torch.zeros((n,12),dtype=torch.int32,device=device);z=f.clone()
  d=torch.full((n,7),101,dtype=torch.int32,device=device);f[:,0]=1;e[:,2]=104;e[:,4]=4  # isolate existing long-substring check
  for i,(p,_)in enumerate(patterns):h[i,-3*p:]=h[i,-p:].clone().repeat(3)
  f[-1,0]=0;e[-2,2]=0;e[-3,2]=460;h[-4,-54]=9999;h[-5,-1]=9999
  fn[(n,)](iv(list(range(n))),iv([1]*n),iv([512]*n),iv([0]*n),h,512,d,7,1,f,stats,e,z,mode,torch.full((n,64),-1,dtype=torch.int32,device=device),K=7,num_warps=2)
  expected=iv([int(t and mode==3)for p,t in patterns])
  passed=((z[:,0]==expected)&(f[:,4]==expected)&(d[:,0]==torch.where(expected==1,-1,101))&(stats[:,5]==0))
  assert bool(passed.all()),(mode,passed.tolist())
  return dict(n=n,passed=int(passed.sum()),triggers=int(z[:,0].sum()),suppressed=int(z[:,2].sum()))
 report=dict(old=cases(2),new=cases(3),rank=int(os.environ['GX_RANK']))
 with open('/scratch/public/tri-test-'+os.environ['GX_GDN_PHASE']+'.json','w')as f:json.dump(report,f)
 print('[GX-3cycle]',report,flush=True)
