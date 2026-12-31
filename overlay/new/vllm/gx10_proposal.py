"""Local KO/EN draft refinement. Used only by the DFlash2 proposal head."""
import torch
import triton
import triton.language as tl
from vllm.logger import init_logger

log=init_logger('vllm.gx10_proposal')
_GAIN=None

def attach(draft,weight):
    global _GAIN
    assert weight.dtype==torch.bfloat16 and weight.is_contiguous() and weight.shape[1]==2048
    object.__setattr__(draft,'_gx10_bf16',weight)
    _GAIN=torch.full((1,),1.15,dtype=torch.float32,device=weight.device)
    object.__setattr__(draft,'_gx10_gain',_GAIN)
    log.info('[ENKO] attached BF16 rerank over 32 candidates; output 16; no target changes')

def adjust(new_scale):
    if _GAIN is not None and 0.7<=new_scale<=1.5:
        _GAIN.fill_(new_scale)
        log.info('[ENKO] proposal unary scale %.3f',new_scale)

@triton.jit(do_not_specialize=['stride_x'])
def _rank(X,W,ID,GAIN,Y,stride_x,WIDTH:tl.constexpr,DIM:tl.constexpr,B:tl.constexpr,C:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.program_id(1)*B+tl.arange(0,B)
    ids=tl.load(ID+row*WIDTH+cols).to(tl.int64)
    acc=tl.zeros((B,),tl.float32)
    for j in range(0,DIM,C):
        k=j+tl.arange(0,C)
        x=tl.load(X+row.to(tl.int64)*stride_x+k).to(tl.float32)
        w=tl.load(W+ids[:,None]*DIM+k[None,:]).to(tl.float32)
        acc+=tl.sum(w*x[None,:],axis=1)
    gain=tl.load(GAIN)
    tl.store(Y+row*WIDTH+cols,acc*gain)

def scores(x,w,ids,gain):
    assert x.shape[1]==2048 and x.stride(1)==1 and ids.shape[1]==32
    out=torch.empty(ids.shape,device=x.device,dtype=torch.float32)
    _rank[(x.shape[0],8)](x,w,ids.contiguous(),gain,out,x.stride(0),32,2048,4,512,num_warps=4)
    return out

def rerank(m,x,idx,ks_pool=False):
    ids=m._vp_hot_ids[idx]
    logits=scores(x,m._gx10_bf16,ids,m._gx10_gain)
    vals,order=torch.topk(logits,16,dim=1,sorted=True)
    best=ids.gather(1,order)
    if ks_pool:return best,vals,ids,logits,order
    return best,vals
