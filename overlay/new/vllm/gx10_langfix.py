# LangFix v4 scoring, adapted to the screened target head in this recipe.
# The gate and correction matrices come from https://github.com/yi-sudo/qwen4-langfix.
import hashlib
import torch
import triton
import triton.language as tl

@triton.jit
def _v4_gate(P, A, Claimed, C, T0: tl.constexpr, T1: tl.constexpr, RHO: tl.constexpr):
    row = tl.program_id(0)
    cls = tl.arange(0, 32)
    lang = tl.arange(0, 32)
    p = tl.load(P + row * 30 + lang, mask=lang < 30, other=0.0)
    peak = tl.max(p, 0)
    gate = tl.maximum(0., tl.minimum(1., (peak - T0) / (T1 - T0)))
    plausible = (p >= tl.minimum(peak, RHO)) & (lang < 30)
    use = tl.load(Claimed + cls, mask=cls < 18, other=0)
    penalty = tl.load(A + cls[:, None] * 30 + lang[None, :],
                      mask=(cls[:, None] < 18) & (lang[None, :] < 30), other=0.)
    agreed = tl.max(tl.where(plausible[None, :], penalty, -float('inf')), 1)
    avg = tl.sum(penalty * p[None, :], 1)
    final = gate * avg + (1. - gate) * tl.where(use != 0, agreed, 0.)
    tl.store(C + row * 18 + cls, final, mask=cls < 18)

@triton.jit(do_not_specialize=["YS"])
def _v4_screen(Y, C, IDX, Out, YS, V: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(1)
    col = tl.program_id(0) * B + tl.arange(0, B)
    valid = col < V
    group = tl.load(IDX + col, mask=valid, other=0).to(tl.int32)
    value = tl.load(Y + r * YS + col, mask=valid, other=0.).to(tl.float32)
    corr = tl.load(C + r * 18 + group)
    tl.store(Out + r * V + col, value + corr, mask=valid)

class LangFix4:
    def __init__(self,path,device):
        with open(path,'rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        if sha != '5c9126410c4134b38753d3323f0c6848a629fd6fe8ffd919613f4fcbe8b5045b':
            raise ValueError('Unexpected LangFix v4 checksum')
        with torch.device('cpu'):
            w=torch.load(path,weights_only=True,map_location='cpu')
            u,idx=torch.unique(w['A'],dim=0,return_inverse=True)
            self.gate=tuple(float(w[k]) for k in ('gate_t0','gate_t1','gate_rho'))
            assert w['A'].shape==(248320,30) and w['D'].shape==(30,2048)
            assert u.shape==(18,30) and w['beta']==1.0 and 'ko' in w['langs']
            assert self.gate==(0.9,0.99,0.1)
            self.D=w['D'].float().contiguous().to(device)
            self.b=w['b'].float().contiguous().to(device)
            self.cls=idx.to(torch.uint8).contiguous().to(device)
            self.A=u.float().contiguous().to(device)
            self.claim=(u.amax(-1)>=0).int().contiguous().to(device)
        self.seen=set()
        print(f'[KOLF4] attached target lm_head {sha[:12]} 30 languages / 18 classes gate={self.gate} beta=1.0',flush=True)

    def correction(self,x):
        assert x.ndim==2 and x.shape[1]==2048 and x.device==self.D.device
        p=torch.softmax(torch.addmm(self.b,x.float(),self.D.t()),dim=1)
        assert p.is_contiguous() and p.dtype==torch.float32
        c=torch.empty((x.shape[0],18),device=x.device,dtype=torch.float32)
        _v4_gate[(x.shape[0],)](p,self.A,self.claim,c,*self.gate,num_warps=2)
        from vllm import gx_watch as _hm
        if _hm.kb_config is not None:
            c.mul_(_hm.kb_config[4])
        return c

    def screen(self,x,y,compact):
        assert y.shape==(x.shape[0],248320) and y.stride(-1)==1
        c=self.correction(x)
        z=torch.empty(y.shape,dtype=torch.float32,device=x.device)
        _v4_screen[(triton.cdiv(y.shape[1],1024),y.shape[0])](y,c,self.cls,z,y.stride(0),y.shape[1],1024,num_warps=4)
        key=(bool(compact),min(x.shape[0],33))
        if key not in self.seen:
            self.seen.add(key)
            print(f'[KOLF4] screening and exact correction compact={bool(compact)} rows={x.shape[0]} dtype={y.dtype}',flush=True)
        return z,c
