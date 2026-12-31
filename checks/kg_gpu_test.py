# Synthetic inputs in the existing GPU self-test. Never use workload labels, saved tokens or prompts.
def check(device,pick,supply,verify):
 import torch
 def i(a):return torch.tensor(a,device=device,dtype=torch.int32)
 mapping=i([2,1,0]); counts=i([1]*3); pf=i([0,0,0]);n=i([10,10,10])
 f=i([[1]+[0]*7,[0]*8,[1]+[0]*7])
 classes=torch.zeros((248320,),dtype=torch.uint8,device=device)
 h=i([[5,6,42,43,7,248069,13,17,5,6],[5,6,42,43,7,8,13,17,5,6],[5,6,42,43,7,8,13,17,5,6]])
 m=i([[0]*16]*3)
 opt=torch.tensor([3.,2.,1.4,.7,0.,6.],device=device)
 def run():
  pick[(3,)](mapping,counts,n,pf,h,f,classes,m,opt,10,N=3,num_warps=4)
 run()
 assert m[2,0].item()==42 and m[2,4].item()==43 and m[0,0].item()==-1 and m[1,7].item()==0,m.tolist()
 a=i([[6],[6],[6]])
 cc=i([list(range(1,17))]*6).reshape(3,2,16)
 edges=torch.zeros_like(cc,dtype=torch.float32)
 feat=torch.zeros((3,2,2048),device=device,dtype=torch.bfloat16)
 w=torch.zeros((64,2048),device=device,dtype=torch.bfloat16)
 stats=i([[0]*32]*3)
 past=i([[[-1]*128]*2]*3)
 gain=torch.ones((1,),device=device)
 supply[(6,)](cc,edges,i([2,2,1,1,0,0]),a,feat,w,gain,m,f,opt,classes,past,stats,2048,1,64,N=3,Steps=2,num_warps=4)
 assert cc[0,:,-1].tolist()==[42,43]and cc[1:].max().item()==16 and edges[1:].abs().sum().item()==0
 assert (edges[0,:,-1]>0).all().item()
 y=i([[42,43,12],[7,5,3],[1,3,4]])
 d=i([[0,0],[0,0],[42,43]])
 verify[(6,)](mapping,i([0,3,6,9]),i([3,1,1]),y,d,f,i([0,0,0]),m,stats,3,1,2,1,N=3,num_warps=1)
 assert stats[2].tolist()[:16]==[1,1,1,1,1,1,0,0]*2,stats.tolist()
 pf[2]=2;run()
 assert int(m[2,0])==-1 and int(m[2,8])==0
 opt.zero_();run()
 assert int(m[2,7])==0
 print('[KG-tested] suffix, isolation, labels, scoring and slot reuse OK',flush=True)
