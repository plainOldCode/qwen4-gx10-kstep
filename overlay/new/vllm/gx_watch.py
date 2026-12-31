"""Local TP2 row policy for repeat handling and opt-in Korean text."""
import os,json,time,hashlib
import torch
import triton
import triton.language as tl
# GX-Q512. Proposal-only correction. The target, its softmax and the verifier are unchanged.
sort_device=None
sort_seen=False
ko_seen=False
recent_ids=None
ko_device=None
ko_measures=None

# Korean-only measurements. Counts are per request slot and verified token phase.
# Only generated text after the reasoning boundary is eligible.
kb_meta=None
kb_count=None
kb_config=None
lx_role=None
lx_control=None

# Merged verbatim in vllm/gx_watch.py. No access to prompts, other slots, or unverified suffixes.
import triton
import triton.language as tl
kg_meta=None
kg_ctrl=None
kg_count=None

@triton.jit
def _kg_pick(Index, Counts, Length, Pf, Hist, Flags, Types, M, Opt, hs, N:tl.constexpr):
    r=tl.program_id(0)
    slot=tl.load(Index+r).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(Flags+slot*8)!=1:return
    m=M+slot*16
    tl.store(m,-1)
    tl.store(m+4,-1)
    tl.store(m+8,0)
    tl.store(m+7,0)
    tl.store(m+12,0)
    mode=tl.load(Opt).to(tl.int32)
    if (mode==0)|(tl.load(Counts+r)<=0):return
    n=tl.load(Length+slot).to(tl.int64)
    length=(n-tl.load(Pf+slot)).to(tl.int32)
    if length<5:return
    p=Hist+slot*hs+n-1
    anchor=tl.load(p).to(tl.int32)
    if (anchor<0)|(anchor>=248000):return
    x=tl.arange(0,2048)
    cur=tl.load(p-x,mask=x<length,other=-1).to(tl.int32)
    # A short answer must never borrow its hidden reasoning. Reject all special tokens.
    last_boundary=tl.min(tl.where(cur>=248000,x,2048),0)
    avail=tl.minimum(length,last_boundary)
    body=(tl.load(Flags+slot*8+2)>0)|(last_boundary<2048)
    if ((mode==1)&body)|((mode==2)&(~body)):return
    tl.store(m+1,anchor)
    tl.store(m+3,body.to(tl.int32))
    tl.store(m+2,0)
    tl.store(m+5,0)
    tl.store(m+6,0)
    tl.store(m+7,1)
    ok=(cur>0)&(cur<248000)&(cur!=anchor)&(x<avail)
    ok=ok&(tl.load(Types+cur,mask=ok,other=1)==0)
    # Longest verified suffix. Do not allow the two predicted IDs to overlap the query suffix.
    size=tl.zeros((2048,),tl.int32)
    for j in tl.static_range(6):
        valid=ok&(x>=j+1)&(x+j+1<avail)
        prev=tl.load(p-x-1-j,mask=valid,other=-2)
        now=tl.load(p-j,mask=j<avail,other=-3)
        size+=((size==j)&valid&(prev==now)).to(tl.int32)
    best=tl.max(size,0)
    if (best<tl.load(Opt+1).to(tl.int32))|(best<1):return
    same=ok&(size==best)
    at=tl.min(tl.where(same,x,2048),0)
    pred=tl.load(p-at,mask=at<avail,other=-1).to(tl.int32)
    support=tl.sum((same&(cur==pred)).to(tl.int32),0)
    total=tl.sum(same.to(tl.int32),0)
    if (best==1)&((support<2)|(support*2<=total)):return
    if (best==2)&(support*2<total):return
    tl.store(m,pred)
    tl.store(m+2,best)
    tl.store(m+5,support)
    tl.store(m+6,total)
    if (at>best)&(best>=2):
        next_id=tl.load(p-at+1).to(tl.int32)
        good=(next_id>0)&(next_id<248000)&(next_id!=pred)&(next_id!=anchor)
        if good&(tl.load(Types+next_id,mask=good,other=1)==0):
            tl.store(m+4,next_id)

@triton.jit
def _kg_supply(C,U,I,A,X,W,Gain,M,F,Opt,Types,H,Stats,sx,sa,nv,N:tl.constexpr,Steps:tl.constexpr):
    t=tl.program_id(0)
    req=t//2
    col=t%2
    if col>=Steps:return
    row=req*Steps+col
    slot=tl.load(I+row).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(F+slot*8)!=1:return
    if tl.load(Opt)==0.:return
    m=M+slot*16
    rec=m+8+col*4
    if tl.load(m+7)!=1:return
    anchor=tl.load(A+req*sa).to(tl.int32)
    if tl.load(m+1)!=anchor:return
    gain=tl.load(Opt+2+col)
    if gain<=0.:return
    phase=tl.load(m+3)
    cnt=Stats+slot*32+(phase*2+col)*8
    tl.store(cnt,tl.load(cnt)+1)
    pred=tl.load(m+col*4).to(tl.int32)
    n=tl.load(m+2)
    supp=tl.load(m+5)
    total=tl.load(m+6)
    agree=supp.to(tl.float32)/tl.maximum(total,1)
    conf=tl.minimum(1.6,0.22+0.18*n+0.17*tl.minimum(supp,3))*agree
    q=tl.arange(0,16)
    ids=tl.load(C+row*16+q).to(tl.int32)
    old=tl.load(U+row*16+q).to(tl.float32)
    best=tl.max(old,0)
    top=tl.load(C+row*16+tl.argmax(old,0)).to(tl.int32)
    # If suffix lookup misses, require two consistent local verifier corrections.
    if (pred<=0)&(col==0)&(tl.load(Opt+4)>0.):
        off=H+(slot*2+phase)*128
        j=tl.arange(0,64)
        wrong=tl.load(off+j)
        right=tl.load(off+j+64)
        mask=(wrong==top)&(right>0)&(right<248000)&(right!=anchor)&(right!=top)
        loc=tl.min(tl.where(mask,j,64),0)
        alt=tl.load(off+64+loc,mask=loc<64,other=-1).to(tl.int32)
        wins=tl.sum((mask&(right==alt)).to(tl.int32),0)
        seen=tl.sum(mask.to(tl.int32),0)
        clean=tl.load(Types+alt,mask=(alt>0)&(alt<248000),other=1)==0
        if clean&(wins>=2)&(wins*3>=seen*2):
            pred=alt
            conf=tl.load(Opt+4)*tl.minimum(1.2,0.28*wins.to(tl.float32))
            tl.store(cnt+7,tl.load(cnt+7)+1)
    if (pred<=0)|(pred>=nv):return
    pos=tl.min(tl.where(ids==pred,q,16),0)
    # Evaluate an out-of-shortlist candidate with the original full BF16 draft head.
    extra=tl.load(U+row*16+pos,mask=pos<16,other=-1.e6).to(tl.float32)
    if pos==16:
        i=tl.arange(0,2048)
        h=tl.load(X+row*sx+i).to(tl.float32)
        weight=tl.load(W+pred.to(tl.int64)*2048+i).to(tl.float32)
        extra=tl.sum(h*weight,0)*tl.load(Gain)*1.16
    bonus=tl.minimum(3.0,gain*conf)
    if (extra+bonus<best-tl.load(Opt+5))|(extra!=extra)|(tl.abs(extra)>1.e4):return
    insert=pos==16
    ix=tl.where(insert,15,pos)
    before=tl.load(C+row*16+ix).to(tl.int32)
    tl.store(C+row*16+ix,pred)
    tl.store(U+row*16+ix,extra+bonus)
    tl.store(rec+1,pred)
    tl.store(rec+2,tl.where(insert,before,-1))
    tl.store(rec+3,phase)
    tl.store(rec,1)
    tl.store(cnt+1,tl.load(cnt+1)+1)
    tl.store(cnt+2,tl.load(cnt+2)+insert.to(tl.int32))

@triton.jit
def _kg_verify(I,CU,Counts,Y,D,F,Copy,M,S,sy,ty,sd,td,N:tl.constexpr):
    t=tl.program_id(0)
    r=t//2
    col=t%2
    slot=tl.load(I+r).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if (tl.load(F+slot*8)!=1)|(tl.load(Copy+slot)>0):return
    rec=M+slot*16+8+col*4
    if (tl.load(rec)!=1)|(tl.load(Counts+r)<=col):return
    if tl.load(CU+r+1)-tl.load(CU+r)-1<=col:return
    proposed=tl.load(D+slot*sd+col*td).to(tl.int32)
    if proposed<0:return
    pred=tl.load(rec+1)
    prev=tl.load(rec+2)
    phase=tl.load(rec+3)
    target=tl.load(Y+r*sy+col*ty).to(tl.int32)
    cnt=S+slot*32+(phase*2+col)*8
    tl.store(cnt+3,tl.load(cnt+3)+1)
    tl.store(cnt+4,tl.load(cnt+4)+(target==pred).to(tl.int32))
    tl.store(cnt+5,tl.load(cnt+5)+((pred==proposed)&(target==pred)).to(tl.int32))
    tl.store(cnt+6,tl.load(cnt+6)+((prev>=0)&(prev==target)).to(tl.int32))


@triton.jit
def _kb_pick(Index, Counts, Length, Pf, Hist, Flags, Types, M, Options, hs, N:tl.constexpr):
    r=tl.program_id(0)
    slot=tl.load(Index+r).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(Flags+slot*8)!=1:return
    m=M+slot*8
    tl.store(m,-1)
    tl.store(m+7,0)
    if tl.load(Counts+r)<=0:return
    n=tl.load(Length+slot).to(tl.int64)
    count=n-tl.load(Pf+slot)
    if (count<5)|(tl.load(Flags+slot*8+2)==0):return
    p=Hist+slot*hs+n-1
    extent=tl.load(Options).to(tl.int32)
    span=tl.where(extent>=2,4096,1024)
    i=tl.arange(0,4096)
    cur=tl.load(p-i,mask=(i<count)&(i<span),other=-1).to(tl.int32)
    # Do not learn from a prompt, reasoning, another slot, or an unverified draft.
    end=tl.min(tl.where(cur==248069,i,span),axis=0)
    available=tl.minimum(count,end)
    anchor=tl.load(p).to(tl.int32)
    allowed=tl.load(Types+cur,mask=(cur>=0)&(cur<248320),other=1)==0
    eligible=(cur>0)&(cur<248000)&(cur!=anchor)&allowed
    length=tl.zeros((4096,),tl.int32)
    for j in tl.static_range(8):
        valid=(i+1+j<available)&(i>=j)&((extent>=2)|(j<6))
        left=tl.load(p-(i+1+j),mask=valid,other=-1).to(tl.int32)
        right=tl.load(p-j,mask=j<count,other=-2).to(tl.int32)
        length+=((left==right)&(length==j)&valid).to(tl.int32)
    best=tl.max(tl.where(eligible,length,0),axis=0)
    limit=tl.load(Options+2).to(tl.int32)
    if best<limit:return
    same=eligible&(length==best)
    nearest=tl.min(tl.where(same,i,4096),axis=0)
    pred=tl.load(p-nearest,mask=nearest<available,other=-1).to(tl.int32)
    support=tl.sum((same&(cur==pred)).to(tl.int32),0)
    total=tl.sum(same.to(tl.int32),0)
    if (best<=2)&(support*2<total):return
    if (best==1)&((extent<3)|(support<3)|(3*support<2*total)):return
    tl.store(m,pred)
    tl.store(m+1,anchor)
    tl.store(m+2,best)
    tl.store(m+3,support)
    tl.store(m+4,total)

@triton.jit
def _kb_supply(C,U,I,A,X,W,Gain,M,F,Opts,sx,sa,nv,N:tl.constexpr,Steps:tl.constexpr):
    req=tl.program_id(0)
    row=req*Steps
    slot=tl.load(I+row).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(F+slot*8)!=1:return
    m=M+slot*8
    pred=tl.load(m).to(tl.int64)
    if (pred<=0)|(pred>=nv):return
    if tl.load(A+req*sa)!=tl.load(m+1):return
    insert=tl.load(Opts)>0
    bonus=tl.load(Opts+1)
    span=tl.load(m+2)
    supp=tl.load(m+3)
    total=tl.load(m+4)
    q=tl.arange(0,16)
    ids=tl.load(C+row*16+q).to(tl.int32)
    old=tl.load(U+row*16+q).to(tl.float32)
    # One extra candidate, scored from the same 2048 BF16 head features.
    k=tl.arange(0,2048)
    w=tl.load(W+pred*2048+k).to(tl.float32)
    x=tl.load(X+row*sx+k).to(tl.float32)
    extra=tl.sum(w*x,0)*tl.load(Gain)
    prior=tl.max((ids==pred).to(tl.int32),0)>0
    replace=(~prior)&insert
    use=tl.where(replace&(q==15),pred.to(tl.int32),ids)
    base=tl.where(replace&(q==15),extra,old)
    conf=tl.minimum(1.5,0.6+0.20*(span-2)+0.15*tl.minimum(supp,3))*supp/tl.maximum(total,1)
    score=tl.where(use==pred,base+bonus*conf,base)
    tl.store(C+row*16+q,use)
    tl.store(U+row*16+q,score)
    # Keep the reference top token and replaced tail ID for post-verification coverage.
    tl.store(m+4,tl.max(tl.where(q==0,ids,-1),0))
    tl.store(m+5,tl.max(tl.where(q==15,ids,-1),0))
    tl.store(m+6,tl.max(tl.where(q==tl.argmax(score,0),use,-1),0))
    tl.store(m+7,1+prior.to(tl.int32)+2*replace.to(tl.int32))

def kb_prepare(batch,counts,state):
    if flags is None or not cfg or not batch.num_reqs:return
    h=state.all_token_ids.gpu
    _kg_pick[(batch.num_reqs,)](batch.idx_mapping,counts,state.total_len.gpu,state.prefill_len.gpu,h,flags,classes,kg_meta,kg_ctrl,h.stride(0),N=flags.shape[0],num_warps=4)

def kb_supply(ids,u,mapping,anchor,hidden,head,gain):
    if flags is None or not ids.numel():return
    n,steps,k=ids.shape
    assert k==16 and ids.is_contiguous() and u.is_contiguous() and hidden.stride(-1)==1 and hidden.shape[-1]==2048
    assert head.is_contiguous() and head.shape[1]==2048 and hidden.stride(0)==steps*hidden.stride(1)
    _kg_supply[(n*2,)](ids,u,mapping,anchor,hidden,head,gain,kg_meta,flags,kg_ctrl,classes,kp_hist,kg_count,hidden.stride(1),anchor.stride(0),head.shape[0],N=flags.shape[0],Steps=steps,num_warps=4)

kp_bins=None
kp_copy=None
kp_hist=None
kp_mix=None
ks_data=None
ks_mode=None
kf_obs=None
kf_mix=None
kp_edits=None
"""Score all 32 hot candidates before final compression. First transition only."""
import triton
import triton.language as tl

@triton.jit
def _ks_pool(C,U,Raw,Logits,Order,Pred,Succ,H,A,I,F,Mode,Data,as_,N:tl.constexpr,Steps:tl.constexpr,R:tl.constexpr,V:tl.constexpr):
    req=tl.program_id(0)
    row=req*Steps
    slot=tl.load(I+row).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(F+slot*8)!=1:return
    q=Data+slot*112
    j=tl.arange(0,16)
    t=tl.arange(0,32)
    old=tl.load(C+row*16+j).to(tl.int32)
    ids=tl.load(Raw+row*32+t).to(tl.int32)
    orig=tl.load(Order+row*16+j).to(tl.int32)
    tl.store(q+t,ids)
    tl.store(q+32+j,old)
    tl.store(q+48+j,tl.load(Raw+row*32+orig).to(tl.int32))
    tl.store(q+64,-1)
    tl.store(q+65,-1)
    tl.store(q+66,0)
    a=tl.load(A+req*as_).to(tl.int64)
    body=(tl.load(F+slot*8+2)>0)|(a==248069)
    if (~body)|(tl.load(Mode)==0):return
    # The native first edge uses the same projected hidden, anchor codebook and BF16 multiply.
    a=tl.maximum(0,tl.minimum(V-1,a))
    k=tl.arange(0,R)
    hidden=tl.load(H+row*R+k).to(tl.float32)
    pre=tl.load(Pred+a*R+k)
    w=(pre.to(tl.float32)*hidden).to(pre.dtype)
    aa=tl.broadcast_to(w[None,:],(16,R))
    safe=tl.maximum(0,tl.minimum(V-1,old))
    sx=tl.load(Succ+safe[:,None].to(tl.int64)*R+k[None,:])
    olddot=tl.dot(aa,tl.trans(sx),input_precision="ieee")
    base=tl.load(U+row*16+j).to(tl.float32)+tl.max(olddot,0)
    mx=tl.max(base,0)
    prev=tl.max(tl.where(j==tl.argmax(base,0),old,-1),0)
    safe2=tl.maximum(0,tl.minimum(V-1,ids))
    sy=tl.load(Succ+safe2[:,None].to(tl.int64)*R+k[None,:])
    fulldot=tl.dot(aa,tl.trans(sy),input_precision="ieee")
    u=tl.load(Logits+row*32+t).to(tl.float32)*1.16
    val=u+tl.max(fulldot,0)
    present=tl.max((ids[:,None]==old[None,:]).to(tl.int32),1)>0
    extra=tl.where((~present)&(ids>=0)&(ids<V)&(tl.abs(val)<1.e5),val,-float("inf"))
    pick=tl.argmax(extra,0)
    bestid=tl.max(tl.where(t==pick,ids,-1),0)
    bestscore=tl.sum(tl.where(t==pick,u,0.),0)
    tl.store(q+64,prev)
    tl.store(q+65,bestid)
    tl.store(q+66,1)
    # Keep KGWideB's inserted candidate and the original winner. Inject the best
    # outsider only if it beats the actual adjusted shortlist. All downstream
    # edges, sampler caches and the target verifier are recomputed as usual.
    if tl.max(extra,0)>mx+0.0001:
        drop=tl.argmin(tl.where((j==15)|(old==prev),float("inf"),base),0)
        tl.store(C+row*16+drop,bestid)
        tl.store(U+row*16+drop,bestscore)
        tl.store(q+66,2)

@triton.jit
def _ks_count(q,w0,d0,take,phase):
    t=tl.arange(0,32)
    j=tl.arange(0,16)
    raw=tl.max((tl.load(q+t)==w0).to(tl.int32),0)
    base=tl.max((tl.load(q+32+j)==w0).to(tl.int32),0)
    pure=tl.max((tl.load(q+48+j)==w0).to(tl.int32),0)
    prev=tl.load(q+64)
    cand=tl.load(q+65)
    status=tl.load(q+66)
    z=q+80+phase*16
    tl.store(z,tl.load(z)+1)
    tl.store(z+1,tl.load(z+1)+raw)
    tl.store(z+2,tl.load(z+2)+base)
    tl.store(z+3,tl.load(z+3)+pure)
    tl.store(z+4,tl.load(z+4)+((base==0)&(raw==1)).to(tl.int32))
    tl.store(z+5,tl.load(z+5)+((base==0)&(raw==0)).to(tl.int32))
    tl.store(z+6,tl.load(z+6)+(status>0).to(tl.int32))
    tl.store(z+7,tl.load(z+7)+(status==2).to(tl.int32))
    tl.store(z+8,tl.load(z+8)+((status==2)&(d0==w0)&(prev!=w0)).to(tl.int32))
    tl.store(z+9,tl.load(z+9)+((status==2)&(prev==w0)&(d0!=w0)).to(tl.int32))
    tl.store(z+10,tl.load(z+10)+((status==2)&(d0!=cand)).to(tl.int32))
    tl.store(z+11,tl.load(z+11)+((status==1)&(d0!=prev)).to(tl.int32))
    tl.store(z+12,tl.load(z+12)+((pure==0)&(raw==1)).to(tl.int32))
    tl.store(z+13,tl.load(z+13)+(take>0).to(tl.int32))
    tl.store(z+14,tl.load(z+14)+((status==2)&(d0==w0)&(pure==0)).to(tl.int32))
    tl.store(z+15,tl.load(z+15)+((pure==1)&(raw==0)).to(tl.int32))

@triton.jit
def _kp_measure(I, CU, N, Y, D, C, F, Copy, Table, Bins, H, Meta, CountsKB,
                SY, TY, SD, TD, K:tl.constexpr, TOP:tl.constexpr, KF=None, KS=None):
    r=tl.program_id(0)
    slot=tl.load(I+r).to(tl.int64)
    if slot<0:return
    if tl.load(F+slot*8)!=1:return
    cnt=tl.load(N+r)
    lim=tl.minimum(tl.load(CU+r+1)-tl.load(CU+r)-1,K)
    if (cnt<=0)|(lim<=0):return
    i=tl.arange(0,8)
    v=tl.load(D+slot*SD+i*TD,mask=i<lim,other=-1).to(tl.int32)
    a=tl.load(Y+r*SY+i*TY,mask=i<cnt,other=-1).to(tl.int32)
    take=cnt-1
    kept=tl.sum((v>=0).to(tl.int32),0)
    if (kept<=0)&(take==0):return
    bad=tl.max(((i<take)&(v!=a)).to(tl.int32),0)
    star=tl.min(tl.where((i<take)&(a==248069),i,8),0)
    was_body=tl.load(F+slot*8+2)>0
    phase=(i>star)|was_body
    cpy=tl.load(Copy+slot)>0
    pos=tl.minimum(tl.maximum(take,0),K-1)
    reject=take<kept
    proposed=tl.load(D+slot*SD+pos*TD).to(tl.int32)
    winner=tl.load(Y+r*SY+take*TY).to(tl.int32)
    # Cached candidate IDs are in slot order. Copy overwrites them, so treat copies separately.
    j=tl.arange(0,TOP)
    ids=tl.load(C+(slot*K+pos)*TOP+j).to(tl.int32)
    found=tl.max((ids==winner).to(tl.int32),0)
    if KF is not None:
        ob=KF+slot*32
        if tl.load(ob+28)>0:
            # Only score a first prediction against the next committed target.
            w0=tl.load(Y+r*SY).to(tl.int32)
            d0=tl.load(D+slot*SD).to(tl.int32)
            first=tl.load(C+slot*K*TOP+j).to(tl.int32)
            hit=tl.max((first==w0).to(tl.int32),0)
            was=tl.load(ob+24)
            now=tl.load(ob+25)
            phase0=tl.load(ob+27)
            width=tl.load(ob+26)
            rec=ob+phase0*12
            focus=(width>0)&(~cpy)&(d0>=0)
            miss=focus&(d0!=w0)
            tl.store(rec,tl.load(rec)+1)
            tl.store(rec+1,tl.load(rec+1)+(take>0).to(tl.int32))
            tl.store(rec+2,tl.load(rec+2)+focus.to(tl.int32))
            tl.store(rec+3,tl.load(rec+3)+(focus&(take>0)).to(tl.int32))
            tl.store(rec+4,tl.load(rec+4)+(miss&(hit==0)).to(tl.int32))
            tl.store(rec+5,tl.load(rec+5)+(miss&(hit==1)).to(tl.int32))
            tl.store(rec+6,tl.load(rec+6)+(focus&(was!=now)).to(tl.int32))
            tl.store(rec+7,tl.load(rec+7)+(focus&(was!=now)&(now==w0)).to(tl.int32))
            tl.store(rec+8,tl.load(rec+8)+(focus&(was!=now)&(was==w0)).to(tl.int32))
            tl.store(rec+9,tl.load(rec+9)+(focus&(d0!=now)).to(tl.int32))
            tl.store(rec+10,tl.load(rec+10)+((width>0)&cpy).to(tl.int32))
            tl.store(rec+11,tl.load(rec+11)+(focus&(tl.max((first==d0).to(tl.int32),0)==0)).to(tl.int32))
            if KS is not None:
                if focus:
                    _ks_count(KS+slot*112,w0,d0,take,phase0)
            tl.store(ob+28,0)
    ty=tl.load(Table+proposed,mask=(proposed>=0)&(proposed<248320),other=0)
    wy=tl.load(Table+winner,mask=(winner>=0)&(winner<248320),other=0)
    # First position only. Exclude copied rows and compare against the actual target winner.
    info=Meta+slot*8
    rc=tl.load(info+7)
    if was_body&(~cpy)&(rc>0):
        stats=CountsKB+slot*16
        suggestion=tl.load(info)
        ref=tl.load(info+4)
        tailid=tl.load(info+5)
        changed=tl.load(info+6)
        refwin=tl.load(Y+r*SY).to(tl.int32)
        seen0=tl.load(C+slot*K*TOP+j).to(tl.int32)
        inserted=rc==3
        inside=rc==2
        covered=tl.max((seen0==refwin).to(tl.int32),0)>0
        original=(covered&(~(inserted&(suggestion==refwin))))|(inserted&(tailid==refwin))
        a0=tl.load(D+slot*SD).to(tl.int32)
        tl.store(stats,tl.load(stats)+1)
        tl.store(stats+1,tl.load(stats+1)+(suggestion==refwin).to(tl.int32))
        tl.store(stats+2,tl.load(stats+2)+inside.to(tl.int32))
        tl.store(stats+3,tl.load(stats+3)+inserted.to(tl.int32))
        tl.store(stats+4,tl.load(stats+4)+(inserted&(suggestion==refwin)).to(tl.int32))
        tl.store(stats+5,tl.load(stats+5)+(inserted&(tailid==refwin)).to(tl.int32))
        tl.store(stats+6,tl.load(stats+6)+original.to(tl.int32))
        tl.store(stats+7,tl.load(stats+7)+covered.to(tl.int32))
        tl.store(stats+8,tl.load(stats+8)+(ref==refwin).to(tl.int32))
        tl.store(stats+9,tl.load(stats+9)+(changed==refwin).to(tl.int32))
        tl.store(stats+10,tl.load(stats+10)+(a0==refwin).to(tl.int32))
        tl.store(stats+11,tl.load(stats+11)+(changed!=ref).to(tl.int32))
        tl.store(stats+12,tl.load(stats+12)+((a0==suggestion)&inserted).to(tl.int32))
        tl.store(stats+13,tl.load(stats+13)+((a0==suggestion)&inserted&(take>0)).to(tl.int32))
        tl.store(stats+14,tl.load(stats+14)+(take>0).to(tl.int32))
        tl.store(stats+15,tl.load(stats+15)+((~inside)&(suggestion==refwin)).to(tl.int32))
    for h in tl.static_range(2):
        b=Bins+(slot*2+h)*32
        mask=(phase.to(tl.int32)==h)
        valid=(i<kept)&mask
        pn=tl.sum(valid.to(tl.int32),0)
        an=tl.sum(((i<take)&mask).to(tl.int32),0)
        fail=tl.sum(((i==take)&valid).to(tl.int32),0)
        on=fail>0
        used=pn>0
        tl.store(b,tl.load(b)+used.to(tl.int32))
        tl.store(b+1,tl.load(b+1)+pn)
        tl.store(b+2,tl.load(b+2)+an)
        tl.store(b+3,tl.load(b+3)+fail)
        tl.store(b+4,tl.load(b+4)+pn-an-fail)
        tl.store(b+5,tl.load(b+5)+(on&(take==0)).to(tl.int32))
        tl.store(b+6,tl.load(b+6)+(on&cpy).to(tl.int32))
        tl.store(b+7,tl.load(b+7)+(on&(~cpy)&(found==1)).to(tl.int32))
        tl.store(b+8,tl.load(b+8)+(on&(~cpy)&(found==0)).to(tl.int32))
        tl.store(b+9,tl.load(b+9)+(on&(ty!=0)).to(tl.int32))
        tl.store(b+10,tl.load(b+10)+(on&(wy!=0)).to(tl.int32))
        tl.store(b+11,tl.load(b+11)+tl.where(cpy,pn,0))
        tl.store(b+12,tl.load(b+12)+tl.where(cpy,an,0))
        tl.store(b+13,tl.load(b+13)+(used&((bad!=0)|(take>kept)|(on&(proposed==winner)))).to(tl.int32))
        tl.store(b+14,tl.load(b+14)+((was_body.to(tl.int32)==h)&(star<7)&(kept>star+1)).to(tl.int32))
        tl.store(b+15,tl.load(b+15)+(used&(an==0)).to(tl.int32))
        tl.store(b+16+i,tl.load(b+16+i)+valid.to(tl.int32))
        tl.store(b+24+i,tl.load(b+24+i)+((i<take)&valid).to(tl.int32))
        if on&(~cpy):
            # Ring contents never leave this request. Store only observed mismatches.
            t=H+(slot*2+h)*128
            idx=tl.load(b+3)%64
            tl.store(t+idx,proposed)
            tl.store(t+idx+64,winner)

def kp_verify(batch,state,spec,output,counts):
    if flags is None or not cfg or not batch.num_draft_tokens or not batch.num_reqs:return
    d=state.draft_tokens
    c=spec.candidate_sampler.cached_candidate_ids
    y=output.sampled_token_ids
    assert d.ndim==2 and y.ndim==2 and c.is_contiguous() and spec.candidate_sampler.top_k==16
    _kp_measure[(batch.num_reqs,)](batch.idx_mapping,batch.cu_num_logits,counts,y,d,c,flags,kp_copy,classes,kp_bins,kp_hist,kb_meta,kb_count,y.stride(0),y.stride(1),d.stride(0),d.stride(1),K=d.shape[1],TOP=16,KF=kf_obs,KS=ks_data,num_warps=1)
    _kg_verify[(batch.num_reqs*2,)](batch.idx_mapping,batch.cu_num_logits,counts,y,d,flags,kp_copy,kg_meta,kg_count,y.stride(0),y.stride(1),d.stride(0),d.stride(1),N=flags.shape[0],num_warps=1)

@triton.jit
def _gx_candidates(C, U, Mapping, Anchor, F, Class, H, Mix, D, Feedback, Edits, Roles, Lex, NumSlots, AS, K:tl.constexpr, Steps:tl.constexpr):
    r=tl.program_id(0)
    slot=tl.load(Mapping+r).to(tl.int64)
    if (slot<0)|(slot>=NumSlots):
        return
    pos=r%Steps
    c=tl.arange(0,K)
    eight=(tl.num_programs(0)==8*Steps)
    if tl.load(F+8*slot)!=1:
        if eight & (tl.load(Roles+slot)==1):
            eg=tl.load(Lex+4+(pos>0).to(tl.int32))
            if eg!=1.0:
                vals=tl.load(U+r*K+c).to(tl.float32)
                tl.store(U+r*K+c,vals*eg)
        return
    ids=tl.load(C+r*K+c).to(tl.int32)
    original=tl.load(U+r*K+c).to(tl.float32)
    foreign=tl.load(Class+ids,mask=(ids>=0)&(ids<248320),other=0).to(tl.float32)
    t=tl.arange(0,64)
    anchor=tl.load(Anchor+(r//Steps)*AS).to(tl.int32)
    body=(tl.load(F+8*slot+2)>0)|(anchor==248069)
    phase=body.to(tl.int32)
    mix=Mix+phase*4
    strength=tl.load(mix)
    coeff=tl.load(mix+1)
    scale=tl.load(mix+2)
    scale=scale*tl.where(eight,tl.load(Lex+(pos>0).to(tl.int32)),1.0)
    adapt=tl.load(mix+3)
    last=tl.load(H+slot*64+t)
    left=tl.load(H+slot*64+t+1,mask=t<63,other=-1)
    matches=(ids[:,None]==last[None,:])&(last[None,:]>=0)&(left[None,:]==anchor)
    hits=tl.sum(matches.to(tl.int32),axis=1)
    memory=tl.where(pos==0,tl.minimum(hits.to(tl.float32),2.)*0.56,0.)
    # Proposal correction with a bounded, per-request record of observed mismatches.
    off=Feedback+(2*slot+phase)*128
    wrong=tl.load(off+t)
    right=tl.load(off+t+64)
    old=tl.argmax(original,0)
    predicted=tl.load(C+r*K+old).to(tl.int32)
    prior=(wrong==predicted)&(right>=0)
    wins=tl.sum((prior[None,:]&(ids[:,None]==right[None,:])).to(tl.int32),axis=1)
    evidence=tl.minimum(wins.to(tl.float32),3.0)
    proposal=original*scale+strength*memory-foreign*coeff+adapt*tl.where(pos==0,1.0,0.55)*evidence
    fixed=tl.where((strength==0.0)&(coeff==0.0)&(scale==1.0)&(adapt==0.0),original,proposal)
    tl.store(U+r*K+c,fixed)
    if pos==0:
        addr=D+slot*4
        new=tl.argmax(fixed,0)
        tl.store(addr,tl.load(addr)+1)
        tl.store(addr+1,tl.load(addr+1)+(old!=new).to(tl.int32))
        tl.store(addr+2,tl.load(addr+2)+(tl.max(hits,0)>0).to(tl.int32))
        tl.store(addr+3,tl.load(addr+3)+phase)
        obs=Edits+(2*slot+phase)*4
        tl.store(obs,tl.load(obs)+1)
        tl.store(obs+1,tl.load(obs+1)+(old!=new).to(tl.int32))
        tl.store(obs+2,tl.load(obs+2)+(tl.max(wins,0)>0).to(tl.int32))
        tl.store(obs+3,tl.load(obs+3)+(tl.max(hits,0)>0).to(tl.int32))

def refine_proposals(ids,unary,mapping,anchor):
    global ko_seen
    if flags is None or not ids.numel():return
    n,steps,k=ids.shape
    assert ids.is_contiguous() and unary.is_contiguous() and k==16 and mapping.stride(0)==1
    _gx_candidates[(n*steps,)](ids,unary,mapping,anchor,flags,classes,recent_ids,kp_mix,ko_measures,kp_hist,kp_edits,lx_role,lx_control,flags.shape[0],anchor.stride(0),K=k,Steps=steps,num_warps=1)
    if not ko_seen:
        ko_seen=True
        print('[GX-KO] candidate adjustment ready',flush=True)

flags=None
early_counts=None
stats=None
classes=None
cfg={}
tag=None
trace=False
def init(n,device):
    global flags,stats,classes,early_counts,tri,sort_device,recent_ids,ko_device,ko_measures
    global kb_count,kb_meta,kb_config,lx_role,lx_control,kg_meta,kg_ctrl,kg_count
    kg_meta=torch.zeros((n,16),dtype=torch.int32,device=device)
    kg_count=torch.zeros((n,32),dtype=torch.int32,device=device)
    kg_ctrl=torch.zeros((6,),dtype=torch.float32,device=device)
    lx_role=torch.full((n,),-1,dtype=torch.int32,device=device)
    lx_control=torch.ones(8,dtype=torch.float32,device=device)
    kb_meta=torch.zeros((n,8),dtype=torch.int32,device=device)
    kb_count=torch.zeros((n,16),dtype=torch.int32,device=device)
    kb_config=torch.tensor([0.,0.,2.,1.,1.,1.,1.,0.],device=device)
    global kp_bins,kp_hist,kp_copy,kp_mix,kp_edits
    global kf_mix,kf_obs,ks_mode,ks_data
    ks_mode=torch.zeros(1,device=device,dtype=torch.int32)
    ks_data=torch.zeros((n,112),device=device,dtype=torch.int32)
    kf_mix=torch.zeros(8,device=device,dtype=torch.float32)
    kf_obs=torch.zeros((n,32),device=device,dtype=torch.int32)
    kp_bins=torch.zeros((n,2,32),dtype=torch.int32,device=device)
    kp_hist=torch.full((n,2,128),-1,dtype=torch.int32,device=device)
    kp_edits=torch.zeros((n,2,4),dtype=torch.int32,device=device)
    kp_copy=torch.zeros(n,dtype=torch.int32,device=device)
    kp_mix=torch.tensor([0.,0.,1.,0.]*2,dtype=torch.float32,device=device)
    sort_device=torch.ones(1,dtype=torch.int32,device=device)
    recent_ids=torch.full((n,64),-1,dtype=torch.int32,device=device)
    ko_device=torch.tensor([0.,0.,1.],dtype=torch.float32,device=device)
    ko_measures=torch.zeros((n,4),dtype=torch.int32,device=device)
    early_counts=torch.zeros((n,8),dtype=torch.int32,device=device)
    tri=torch.zeros_like(early_counts)
    b=open('/bench/script.tbl','rb').read()
    assert len(b)==248320 and hashlib.sha256(b).hexdigest()=='7ab4940e538033ac716153f43708b8a5813e7b6e3087a8418d5bd5ff959678f0'
    flags=torch.zeros((n,8),dtype=torch.int32,device=device)
    stats=torch.zeros((n,12),dtype=torch.int32,device=device)
    classes=torch.frombuffer(bytearray(b),dtype=torch.uint8).to(device)
    _gx_synthetic(device)
    import runpy
    runpy.run_path('/bench/tri-test.py')['run'](device,_after)
    print('[GT-init]',n,len(b),flush=True)
def add(idx,params):
    kw=params.extra_args or {}
    sd_add(idx,params,kw)
    lx_role[idx]=_sd_roles[int(idx)]
    kf_obs[idx,24:].zero_()
    ks_data[idx,:80].zero_()
    kp_hist[idx].fill_(-1)
    kp_copy[idx]=0
    kb_meta[idx].zero_()
    kg_meta[idx].zero_()
    recent_ids[idx].fill_(-1)
    flags[idx].zero_()
    early_counts[idx,2:].zero_()
    tri[idx,3:].zero_()
    if kw.get('gx_ko')==1:flags[idx,0]=1
    if kw.get('gx_track'):flags[idx,1]=int(kw['gx_track'])
def live(x):
    global cfg,trace,tag
    vf_flush()
    sd_clear()
    sd_set(x)
    ft_emit()
    ns_emit()
    moe_save()
    if tag and stats is not None:
        v=stats.sum(0).tolist()
        print('[GT-count]',json.dumps(dict(tag=tag,c=v)),flush=True)
        stats.zero_()
        a=early_counts.tolist()
        print('[T18-early]',json.dumps(dict(tag=tag,slots=[r for r in a if r[0]or r[1]])),flush=True)
        early_counts.zero_()
    if tag and stats is not None:
        print('[GX-triples] '+json.dumps(dict(tag=tag,counts=tri[:,:3].sum(0).tolist())),flush=True)
        tri.zero_()
    if tag and ko_measures is not None:
        print('[GX-aux] '+json.dumps(dict(tag=tag,values=ko_measures.sum(0).tolist(),lx=lx_control.tolist(),kg=kg_ctrl.tolist(),kg_counts=kg_count.sum(0).tolist(),kp=kp_bins.sum(0).tolist(),edits=kp_edits.sum(0).tolist(),profile=kp_mix.tolist(),gf=kf_mix.tolist(),gf26=False,ks=int(ks_mode.item()),ks32={i:a for i,a in enumerate(ks_data[:,80:].tolist()) if any(a)},kfirst={i:a for i,a in enumerate(kf_obs[:,:24].tolist()) if any(a)},kb=kb_count.sum(0).tolist(),body=kb_config[:3].tolist(),first_scale=float(kb_config[3].item()),scales=kb_config[4:].tolist(),hm=cfg.get('hm','base'),nsfix=cfg.get('nsfix','normal'),finite=cfg.get('finite',0),sort=int(sort_device.item()),predict=ko_device.tolist())),flush=True)
        ko_measures.zero_()
        kf_obs.zero_()
        ks_data.zero_()
        kp_bins.zero_()
        kp_edits.zero_()
        kb_count.zero_()
        kg_count.zero_()
    kr=x.get("kg",[0]*6)
    assert len(kr)==6 and 0<=kr[0]<=3 and 0<=kr[1]<=6 and all(0<=a<=12 for a in kr)
    kg_ctrl.copy_(torch.tensor(kr,device=kg_ctrl.device,dtype=torch.float32))
    lex=x.get("lx",[1.]*8)
    assert len(lex)==8 and all(.30<=a<=1.5 for a in lex)
    lx_control.copy_(torch.tensor(lex,device=lx_control.device,dtype=torch.float32))
    kb_config.copy_(torch.tensor(list(x.get('body',[0.,0.,2.]))+[x.get('first_scale',1.),x.get('lf_scale',1.),x.get('reason_cut',1.),x.get('answer_cut',1.),x.get('confidence',0.)],device=kb_config.device,dtype=torch.float32))
    assert x.get('ks',0) in (0,1)
    ks_mode.fill_(x.get('ks',0))
    gf=x.get('gf',[0.]*8)
    assert len(gf)==8 and all(-2.0<=v<=6.0 for v in gf)
    kf_mix.copy_(torch.tensor(gf,device=kf_mix.device,dtype=torch.float32))
    kp_mix.copy_(torch.tensor(x.get('profile',[0.,0.,1.,0.]*2),device=kp_mix.device,dtype=torch.float32))
    sort_device.fill_(int(x.get('sorted512',1)))
    ko_device.copy_(torch.tensor(x.get('predict',[0.,0.,1.]),device=ko_device.device,dtype=torch.float32))
    tag=str(x['stamp'])
    assert tag.replace('-','').isalnum()
    cfg=x
    trace=bool(x.get('trace')and os.environ.get('GX_GDN_PHASE')=='probe')
    if tag.startswith(('Match','Lab')):
        path='/scratch/public/accepted.json'
        with open(path+'.part','w') as fh:json.dump(x,fh)
        os.replace(path+'.part',path)
    print('[GT-live]',tag,int(trace),x['guard'],x['ko_tau'],x['ko_bias'],flush=True)

@triton.jit
def _after(index,ns,length,pf,hist,hs,ds,ds0,ds1,F,S,E,T3,mode,H,K:tl.constexpr):
    row=tl.program_id(0)
    slot=tl.load(index+row).to(tl.int64)
    if slot<0:
        return
    cnt=tl.load(ns+row)
    if cnt<=0:
        return
    f=F+slot*8
    s=S+slot*12
    ko=tl.load(f)
    n=tl.load(length+slot)
    emitted=n-tl.load(pf+slot)
    h=hist+slot*hs
    k=tl.arange(0,64)
    end=tl.load(h+n-1-k,mask=(k<n)&(k<emitted),other=-3)
    if ko==1:
        tl.store(H+slot*64+k,end)
    finished=tl.max(((end==248069)&(k<cnt)).to(tl.int32),0)
    tl.store(f+2,tl.maximum(tl.load(f+2),finished))
    # Compare all suffix periods 1..16 in one reduction. Only the opt-in prose route
    # suppresses a target ID. No user-provided prefix IDs enter detection.
    periods=tl.arange(0,16)+1
    j=tl.arange(0,64)
    back=j[None,:]+periods[:,None]
    prev=tl.load(h+n-1-back,mask=(back<n)&(back<emitted),other=-4)
    diff=tl.where(end[None,:]==prev,64,j[None,:])
    lengths=tl.min(diff,axis=1)+periods
    min_ko=tl.where(periods==1,7,tl.where(periods==2,12,tl.maximum(18,periods*4)))
    active=(mode>=2)&(ko==1)
    limits=tl.where(active,min_ko,tl.maximum(24,periods*4))
    p=tl.min(tl.where((lengths>=limits)&(emitted>=limits),periods,17),axis=0)
    period=tl.where(p<=16,p,0)
    # Also check a four-cycle suffix at periods 17..64. First select
    # the shortest candidate with aligned boundary tokens, then verify in full.
    if (period==0)&(emitted>=68)&(mode>=1):
        shifts=17+tl.arange(0,64)
        viable=(shifts<=64)&(4*shifts<=emitted)&(4*shifts<=n)
        for back_index in tl.static_range(0,4):
            recent=tl.load(h+n-1-back_index)
            prev1=tl.load(h+n-1-back_index-shifts,mask=viable,other=-1)
            prev2=tl.load(h+n-1-back_index-shifts*2,mask=viable,other=-1)
            viable=viable&(prev1==recent)&(prev2==recent)
        candidate=tl.min(tl.where(viable,shifts,65),axis=0)
        if candidate<=64:
            u=tl.arange(0,256)
            exact=u<3*candidate
            late=tl.load(h+n-1-u,mask=exact,other=-1)
            earlier=tl.load(h+n-1-u-candidate,mask=exact,other=-1)
            confirmed=tl.sum((late!=earlier).to(tl.int32),axis=0)==0
            period=tl.where(confirmed,candidate,0)
    # Extra branch for Korean prose only. Do not reuse prompt IDs or another request's window.
    ee=E+slot*8
    boundary=tl.load(ee+2)
    if (finished>0)&(ko==1):
        boundary=emitted
        tl.store(ee+2,boundary)
    seen=emitted-boundary
    inbody=boundary>0
    gap=tl.where(inbody,64,44)
    history=tl.where(inbody,1024,320)
    last=tl.load(ee+3)
    hits=tl.load(ee+4)
    if active&(period==0)&(seen>=132)&(emitted>=last+96)&(hits<4):
        # Shortlist by four suffix IDs, verify the entire 44/64 ID suffix.
        shift=tl.arange(0,1024)
        eligible=(shift>=gap)&(shift+gap<=seen)&(shift+gap<=history)
        for j0 in tl.static_range(4):
            fresh=tl.load(h+n-1-j0)
            past=tl.load(h+n-1-j0-shift,mask=eligible,other=-7)
            eligible=eligible&(fresh==past)
        g1=tl.min(tl.where(eligible,shift,1024),axis=0)
        g2=tl.min(tl.where(eligible&(shift>=g1+gap),shift,1024),axis=0)
        enough=(g1<1024)&(inbody|(g2<1024))
        if enough:
            # A more recent four-ID match may hide an older full match.
            # Refine every surviving offset, then pick non-overlapping blocks.
            for jj in tl.range(4,gap):
                fwd=tl.load(h+n-1-jj)
                oldval=tl.load(h+n-1-jj-shift,mask=eligible,other=-7)
                eligible=eligible&(fwd==oldval)
            g1=tl.min(tl.where(eligible,shift,1024),axis=0)
            g2=tl.min(tl.where(eligible&(shift>=g1+gap),shift,1024),axis=0)
            exact0=(g1<1024)&(inbody|(g2<1024))
            if exact0:
                period=g1
                off=inbody.to(tl.int32)
                tl.store(ee+off,tl.load(ee+off)+1)
                tl.store(ee+3,emitted)
                tl.store(ee+4,hits+1)
                first=tl.load(ee+5+off)
                tl.store(ee+5+off,tl.where(first==0,emitted,first))
                tl.store(ee+7,g1)
    # Only opt-in Korean prose after the thinking boundary. Never ban on three alone.
    tr=T3+slot*8
    tr_until=tl.load(tr+3)
    tr_next=tl.load(tr+4)
    tr_num=tl.load(tr+5)
    tri_enabled=(mode==3)&(ko==1)&inbody
    tri_new=tl.full((),0,tl.int32)
    if tri_enabled&(seen>=51)&(period==0)&(emitted>=tr_next)&(tr_num<4):
        shifts3=17+tl.arange(0,64)
        ok3=(shifts3<=64)&(3*shifts3<=seen)&(3*shifts3<=n)
        for j3 in tl.static_range(4):
            y3=tl.load(h+n-1-j3)
            y1=tl.load(h+n-1-j3-shifts3,mask=ok3,other=-11)
            y2=tl.load(h+n-1-j3-2*shifts3,mask=ok3,other=-12)
            ok3=ok3&(y1==y3)&(y2==y3)
        # Refine every viable candidate to avoid a spurious shorter period.
        if tl.min(tl.where(ok3,shifts3,65),axis=0)<=64:
            for jref in range(4,64):
                valid3=ok3&(jref<shifts3)
                r3=tl.load(h+n-1-jref,mask=jref<seen,other=-10)
                r1=tl.load(h+n-1-jref-shifts3,mask=valid3,other=-11)
                r2=tl.load(h+n-1-jref-2*shifts3,mask=valid3,other=-12)
                ok3=ok3&((jref>=shifts3)|((r1==r3)&(r2==r3)))
            tri_new=(tl.min(tl.where(ok3,shifts3,65),axis=0)<=64).to(tl.int32)
    tr_until=tl.where(tri_new==1,emitted+16,tr_until)
    tl.store(tr+3,tr_until)
    tl.store(tr+4,tl.where(tri_new==1,emitted+96,tr_next))
    tl.store(tr+5,tr_num+tri_new)
    tl.store(tr,tl.load(tr)+tri_new)
    expected=tl.load(h+n-period,mask=(period>0)&(n>=period),other=-1)
    hit=(period>0).to(tl.int32)
    target=active&(hit==1)&(expected>=0)&(expected<248044)
    old=tl.load(f+4)
    # Start or refresh a request-local ban. Keep the last two distinct IDs.
    until=tl.load(f+5)
    prior=tl.where(until>emitted,tl.load(f+3),-1)
    older_until=tl.load(f+7)
    older=tl.where(older_until>emitted,tl.load(f+6),-1)
    second=tl.where(target,prior,older)
    ban=tl.where(target,expected,prior)
    protect=target.to(tl.int32)
    pause=((mode>=1)&((hit>0)|(active&(ban>=0)))).to(tl.int32)
    extra=(tri_enabled&(emitted<tr_until)&(pause==0)).to(tl.int32)
    pause=tl.maximum(pause,extra)
    tl.store(tr+1,tl.load(tr+1)+extra)
    tl.store(f+3,ban)
    tl.store(f+4,pause)
    tl.store(f+5,tl.where(target,emitted+16,until))
    tl.store(f+6,second)
    tl.store(f+7,tl.where(target,until,older_until))
    d=tl.arange(0,8)
    ptr=ds+row*ds0+d*ds1
    vals=tl.load(ptr,mask=d<K,other=-1)
    num=tl.sum((vals>=0).to(tl.int32),0)
    if pause==1:
        tl.store(ptr,-1,mask=d<K)
    tl.store(s,tl.load(s)+1)
    tl.store(s+1,tl.load(s+1)+ko)
    tl.store(s+2,tl.load(s+2)+hit)
    tl.store(s+3,tl.load(s+3)+pause)
    tl.store(tr+2,tl.load(tr+2)+extra*num)
    tl.store(s+4,tl.load(s+4)+pause*num)
    tl.store(s+5,tl.load(s+5)+protect)
    tl.store(s+6,tl.load(s+6)+pause*(1-old))
    tl.store(s+7,tl.load(s+7)+old*(cnt-1))
    tl.store(s+8,tl.load(s+8)+old)
    tl.store(s+9,tl.load(s+9)+old*(1-pause))
def after(batch,counts,state,drafts):
    if flags is None or not cfg or not batch.num_reqs:return
    h=state.all_token_ids.gpu
    _after[(batch.num_reqs,)](batch.idx_mapping,counts,state.total_len.gpu,state.prefill_len.gpu,h,h.stride(0),
        drafts,drafts.stride(0),drafts.stride(1),flags,stats,early_counts,tri,int(cfg['guard']),recent_ids,K=drafts.shape[1],num_warps=2)

@triton.jit
def _assist(ids,vals,idx,local,F,S,T,beta,si,sv,W:tl.constexpr):
    row=tl.program_id(0)
    slot=tl.load(idx+row).to(tl.int64)
    if slot<0:return
    f=F+slot*8
    ko=tl.load(f)
    if ko==1:
        body=tl.load(f+2)
        ban=tl.load(f+3)
        ban_prev=tl.load(f+6)
        first=(tl.load(local+row)==0)
        hold=(ban>=0)&(tl.load(f+4)==1)&first
        if hold|((body>0)&(beta>0.0)):
            k=tl.arange(0,W)
            v=tl.load(ids+row*si+k)
            z=tl.load(vals+row*sv+k)
            foreign=tl.load(T+v,mask=(v>=0)&(v<248320),other=0).to(tl.float32)
            banned=(v==ban)|((v==ban_prev)&(ban_prev>=0))
            alt=tl.max(tl.where(~banned,z,-float("inf")),axis=0)
            use=hold&(alt>-float("inf"))
            masked=tl.where(use&banned,-float("inf"),z-foreign*beta*body)
            tl.store(vals+row*sv+k,masked)
            if first:
                s=S+slot*12
                picked=tl.argmax(z,axis=0)
                chosen=tl.argmax(masked,axis=0)
                best=tl.load(ids+row*si+picked)
                tl.store(s+10,tl.load(s+10)+(use&((best==ban)|(best==ban_prev))).to(tl.int32))
                tl.store(s+11,tl.load(s+11)+((picked!=chosen)&(~use)).to(tl.int32))
def assist(batch,ids,vals):
    if cfg and (cfg['guard']>=2 or cfg['ko_bias']>0):
        _assist[(ids.shape[0],)](ids,vals,batch.expanded_idx_mapping,batch.expanded_local_pos,flags,stats,classes,float(cfg['ko_bias']),
            ids.stride(0),vals.stride(0),W=ids.shape[1],num_warps=4)

# GX10. Each output sees the same BF16 products, FP32 reduction tree, and
# rounding point irrespective of token count, neighbours, or TP scheduling.
@triton.jit
def _gx_gemm(X, W, P, M, XS, WS, N:tl.constexpr, K:tl.constexpr,
             BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr, PARTS:tl.constexpr):
    idx=tl.program_id(0)
    part=tl.program_id(1)
    tiles=tl.cdiv(N,BN)
    r=(idx//tiles)*BM+tl.arange(0,BM)
    c=(idx%tiles)*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for i in range(K//(PARTS*BK)):
        a=part*(K//PARTS)+i*BK+tl.arange(0,BK)
        x=tl.load(X+r[:,None]*XS+a[None,:], r[:,None]<M, other=0.)
        w=tl.load(W+c[:,None]*WS+a[None,:], c[:,None]<N, other=0.)
        acc=tl.dot(x,tl.trans(w),acc)
    tl.store(P+(part*M+r[:,None])*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N))

@triton.jit
def _gx_combine(P,Y,I,M,N:tl.constexpr,HC:tl.constexpr,PARTS:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    j=tl.arange(0,B)
    acc=tl.full((B,),0.,tl.float32)
    for p in tl.static_range(PARTS):
        acc+=tl.load(P+(p*M+r)*N+j, j<N, other=0.)
    y=acc.to(tl.bfloat16)
    if HC:
        x=y.to(tl.float32)*0.25
        tl.store(Y+r*256+j,x*tl.sigmoid(x),j<256)
        if N>256:
            tl.store(I+r*4+(j-256),y,(j>=256)&(j<260))
    else:
        tl.store(Y+r*N+j,y,j<N)

def _gx_project(x,w,hc,combined):
    m,k=x.shape
    assert x.dtype==torch.bfloat16 and w.dtype==x.dtype and w.ndim==2
    assert k==w.shape[1] and w.stride(1)==x.stride(1)==1
    if hc:
        n=260 if combined else 256
        assert k==8192 and w.shape[0] in ((260,272) if combined else (256,))
        bm,bn,parts=32,32,8
    else:
        n=w.shape[0]
        assert k==2048 and n in (16,32,64,128)
        bm,bn,parts=16,16,4
    y=x.new_empty((m,256 if hc else n))
    inj=x.new_empty((m,4)) if combined else None
    if m:
        tmp=torch.empty((parts,m,n),device=x.device,dtype=torch.float32)
        _gx_gemm[(triton.cdiv(m,bm)*triton.cdiv(n,bn),parts)](
            x,w,tmp,m,x.stride(0),w.stride(0),n,k,bm,bn,64,parts,num_warps=2 if hc else 1,num_stages=3)
        _gx_combine[(m,)](tmp,y,inj if combined else y,m,n,hc,parts,triton.next_power_of_2(n),num_warps=4 if hc else 1)
    return y,inj

def hc_fixed(x,w,combined):
    return _gx_project(x,w,True,combined)

def ba_fixed(x,w):
    return _gx_project(x,w,False,False)

@torch.inference_mode()
def certify(model):
    # Only before serving, with real per-rank loaded weights and a private RNG.
    from pathlib import Path
    hc=[a for a in model.modules() if hasattr(a,'input_mix_weight_up') and hasattr(a,'_down_and_inject')]
    ba=[a for a in model.modules() if hasattr(a,'in_proj_ba') and hasattr(a,'split_ba')]
    phase=os.environ['GX_GDN_PHASE']
    def down(a):
        return (a.input_mix_weight_down_block_inject if a.use_combine else a.input_mix_weight_down).weight
    def weights(a):
        return down(a) if a in hc else a.in_proj_ba.weight
    shapes=sorted(set(str((tuple(weights(a).shape),str(weights(a).dtype),tuple(weights(a).stride()))) for a in hc+ba))
    print('GX invariant layers',phase,len(hc),len(ba),shapes,flush=True)
    assert len(hc)==81 and len(ba)==30 and sum(int(a.use_combine) for a in hc)==80
    assert all(getattr(a.in_proj_ba,'bias',None) is None for a in ba)
    device=down(hc[0]).device
    import runpy
    runpy.run_path('/bench/sorttest.py')['run'](device,phase,_gx_candidates,_kp_measure,_kb_pick,_kb_supply)
    runpy.run_path('/bench/kg_gpu_test.py')['check'](device,_kg_pick,_kg_supply,_kg_verify)
    rand=torch.Generator(device=device).manual_seed(20261228)
    sizes=[1,2,4,8,16,17,31,32,33,64,128,129,340,394,512,1024,1025,2357,2752,2949]
    reps=[next(a for a in hc if a.use_combine),next(a for a in hc if not a.use_combine),ba[0]]
    checks=0
    errors={}
    bad=[]
    for no,a in enumerate(hc+ba):
        w=weights(a)
        is_hc=a in hc
        def run(x):
            if is_hc:
                y,inj=a._down_and_inject(x)
                v={'low':y,'mixed':a._up_gate_mix(y,x)}
                if inj is not None:v['inj']=inj
                return v
            return {'ba':ba_fixed(x,w)[0]}
        def noise(m):
            return torch.randn((m,w.shape[1]),generator=rand,device=device,dtype=torch.bfloat16)
        u=noise(1)
        expected=run(u)
        # FP64 matrix-vector products for all layers, explicit model rounding.
        z=(u.double()@w.double().T).bfloat16()
        if is_hc:
            target={'low':torch.nn.functional.silu(z[:,:256].float()/4).bfloat16()}
            if a.use_combine:target['inj']=z[:,256:260]
            gate=(expected['low'].double()@a.input_mix_weight_up.weight.double().T).bfloat16().float().sigmoid()
            target['mixed']=(u.float()*gate).view(1,4,-1).mean(1).bfloat16()
        else:target={'ba':z}
        for name,v in expected.items():
            ref=target[name].float()
            err=(v.float()-ref).norm()/ref.norm().clamp(min=1e-8)
            errors.setdefault(name,[]).append(err)
        for m in (sizes if a in reps else [17]):
            idx=sorted(set((0,m//2,m-1)))
            rows=torch.tensor(idx,device=device,dtype=torch.long)
            x=noise(m)
            x.index_copy_(0,rows,u.expand(len(idx),-1))
            for name,v in run(x).items():
                bad.append((v.index_select(0,rows).view(torch.int16)!=expected[name].view(torch.int16)).sum())
                checks+=len(idx)
    mx={k:float(torch.stack(v).amax()) for k,v in errors.items()}
    mismatch=int(torch.stack(bad).sum())
    report=dict(phase=phase,rank=int(os.environ['GX_RANK']),shapes=shapes,hc=len(hc),ba=len(ba),checks=checks,sizes=sizes,
                mismatched_values=mismatch,relative_l2_vs_fp64=mx,passed=(mismatch==0 and all(v<.015 for v in mx.values())))
    print('GX invariant result',json.dumps(report),flush=True)
    dest=Path('/scratch/public/linear-'+phase+'.json')
    dest.write_text(json.dumps(report))
    assert report['passed'],report
    test_router(model)

# GX10 2026-12-28. Keep the decode configuration for small numbers of rows.
_POST_MIN=256
def post_use(which,m):
    return m>=_POST_MIN or (which in ("s","g") and 0<m<_POST_MIN)

def pg_config(layer,indexed):
    from humming.layer import HummingLayerMethod as H
    k='_gx_index_fixed' if indexed else '_gx_shared_fixed'
    saved=getattr(layer,k,None)
    if saved is not None:return saved
    opt={'gemm_type':'indexed'} if indexed else {}
    candidates=H.get_default_tuning_configs(layer,use_batch_invariant=True,**opt)
    n=8192 if indexed else 2048
    valid=[(lo,hi,c) for lo,hi,c in candidates if c['warp_shape'][2]==c['block_shape'][2]]
    assert valid
    best=next((c for lo,hi,c in valid if lo<n<=hi),valid[-1][-1])
    cfg=dict(best,use_stream_k=False,use_f16_accum=False)
    setattr(layer,k,cfg)
    return cfg

def pg_dense(method,x):
    if x.shape[0]<_POST_MIN:
        from humming.layer import HummingLayerMethod as H
        c=getattr(method.lay,'_gx_shared_small',None)
        if c is None:
            opts=H.get_default_tuning_configs(method.lay,gemm_type='dense')
            c=next(c for a,b,c in opts if a<8<=b)
            c=dict(c,use_stream_k=False)
            method.lay._gx_shared_small=c
        return method.lay(x,tuning_config=c)
    return method.lay(x,compute_config={'use_batch_invariant':True},tuning_config=pg_config(method.lay,False))

@triton.jit
def _pg_router_mm(X,W,O,M,SX,SW,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    pid=tl.program_id(0)
    r=(pid//tl.cdiv(N,BN))*BM+tl.arange(0,BM)
    c=(pid%tl.cdiv(N,BN))*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for i in range(32):
        j=i*64+tl.arange(0,64)
        a=tl.load(X+r[:,None]*SX+j[None,:],r[:,None]<M,other=0.)
        b=tl.load(W+c[:,None]*SW+j[None,:],c[:,None]<N,other=0.)
        acc=tl.dot(a,tl.trans(b),acc)
    tl.store(O+r[:,None]*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N))

def route_fixed(x,w,dt=None):
    m,k=x.shape;n=w.shape[0]
    assert k==2048 and n in (256,257) and w.shape[1]==k
    assert x.stride(-1)==w.stride(-1)==1 and x.dtype==w.dtype==torch.bfloat16
    y=torch.empty((m,n),device=x.device,dtype=dt or x.dtype)
    _pg_router_mm[(triton.cdiv(m,32)*triton.cdiv(n,64),)](x,w,y,m,x.stride(0),w.stride(0),n,32,64,num_warps=4,num_stages=3)
    return y

_pg_announced=set()
def pg_note(feature,text):
    if feature not in _pg_announced:
        print('[GX-PG]',feature,text,flush=True)
        _pg_announced.add(feature)

def test_router(model):
    from pathlib import Path
    gates=[a for a in model.modules()if type(a).__name__=='GateLinear' and tuple(a.weight.shape)==(256,2048)]
    assert len(gates)>=40,len(gates)
    shapes=[1,17,255,256,340,394,1597,2357,3183]
    checks=[];errors=[];rng=torch.Generator(device=gates[0].weight.device).manual_seed(980311)
    for j,a in enumerate(gates):
        assert a.bias is None
        w=a.weight;dt=getattr(a,'out_dtype',None) or w.dtype
        def noise(m):return torch.randn((m,2048),generator=rng,device=w.device,dtype=w.dtype)
        x=noise(1)
        v=route_fixed(x,w,dt)
        ref=(x.double()@w.double().T).to(dt)
        errors.append((v.float()-ref.float()).norm()/ref.float().norm().clamp(min=1.e-7))
        for m in (shapes if j in (0,20,39)else [17]):
            q=noise(m);idx=sorted(set([0,m//2,m-1]));q[idx]=x
            checks.append((route_fixed(q,w,dt)[idx]!=v).sum())
    result=dict(gates=len(gates),groups=len(checks),sizes=shapes,mismatched=int(torch.stack(checks).sum()),max_relative_l2=float(torch.stack(errors).max()),weight_dtype=str(gates[0].weight.dtype),out_dtype=str(getattr(gates[0],'out_dtype',None)))
    assert not result['mismatched'] and result['max_relative_l2']<0.015,result
    print('[GX-PG] router-test',result,flush=True)
    Path('/scratch/public/router-'+os.environ['GX_GDN_PHASE']+'.json').write_text(json.dumps(result))

def _gx_synthetic(device):
    # All data and counters are temporary and distinct from the engine state.
    n=9
    h=torch.arange(n*512,dtype=torch.int32,device=device).view(n,512)+500
    def compact(x):return torch.as_tensor(x,dtype=torch.int32,device=device)
    for i in (0,1,2,3,4,5,6,7):
        w=64 if i in (3,4) else 44
        for off in ([166] if w==64 else [116,216]):
            h[i,512-off-w:512-off].copy_(h[i,-w:])
        h[i,428:432].copy_(h[i,-4:])
    h[1,512-216-14]=7500
    h[4,512-166-30]=6500
    f=torch.zeros((n,8),dtype=torch.int32,device=device)
    f[:,0]=1
    f[2,0]=0
    e=torch.zeros_like(f)
    e[3:5,2]=100
    e[6,3]=480
    e[7,4]=4
    count=torch.zeros((n,12),dtype=torch.int32,device=device)
    d=torch.full((n,7),60,dtype=torch.int32,device=device)
    _after[(n,)](compact(range(n)),compact([1]*n),compact([512]*n),compact([0]*5+[402,0,0,0]),h,512,d,7,1,f,count,e,torch.zeros_like(e),2,torch.full((n,64),-1,dtype=torch.int32,device=device),K=7,num_warps=2)
    a=e[:,0:2].tolist()
    b=f[:,4].tolist()
    ok=[u==([1,0]if i==0 else [0,1]if i==3 else [0,0]) and b[i]==int(i in (0,3)) and bool((d[i]==(-1 if i in (0,3)else 60)).all().item())for i,u in enumerate(a)]
    assert all(ok),ok
    with open('/scratch/public/detector.json','w')as fh:
        json.dump(dict(gpu=h.is_cuda,passed=sum(ok),n=n,positive=2,negative=7,offsets=[e[0,7].item(),e[3,7].item()]),fh)
# Isolated measurement. Clone only relevant rows, transfer to CPU at the next policy boundary.
_ft_pending=[]
_ft_wall=None
_ft_layers=[]
_ft_active=False
# NXS only. Sidecar state owns prior segments, no global per-slot history.
_slice_probe=False
_slice_key=None
_slice_idx=-1
def slice_index(i):
    global _slice_idx
    _slice_idx=i
def slice_row(label,x):
    if not _slice_probe or x is None:return
    if not torch.is_tensor(x):
        import dataclasses
        if dataclasses.is_dataclass(x):
            for f in dataclasses.fields(x):
                v=getattr(x,f.name)
                if torch.is_tensor(v):slice_row(label+'.'+f.name,v)
        elif isinstance(x,(tuple,list)):
            for j,y in enumerate(x):
                if torch.is_tensor(y):slice_row(label+'.'+str(j),y)
        return
    if x.ndim<1 or not x.shape[0]:return
    if label in ('initial','final_state'):
        # Recurrent state rows are request-indexed and much larger than hidden rows.
        a,b=torch.aminmax(x.flatten(1),dim=1)
        x=torch.stack((a,b),1)
    q=_ft_layers[0][1]
    at=q[1:]-1
    if x.shape[0]==at.numel():part=x.detach().clone()
    else:part=x.detach().index_select(0,at.clamp(0,x.shape[0]-1).long())
    _ft_layers.append((str(_slice_idx)+'.'+label,part))
    if tag.startswith(('NXSD','NXSQ')) and x.ndim>=2 and x.shape[0]>at.numel() and x.dtype in (torch.float32,torch.bfloat16,torch.float16):
        # Distinguish damage in earlier prompt positions from the selected last row.
        v=x.detach().flatten(1)
        lo,hi=torch.aminmax(v,dim=1)
        _ft_layers.append(('@'+str(_slice_idx)+'.'+label,torch.isfinite(lo)&torch.isfinite(hi)))
def slice_begin(st,lo,h,bo,inj):
    global _slice_probe
    _slice_probe=_slice_key is not None
    cached=st.pop('_nxs_history',None)
    if lo:
        if cached is None or cached[:2]!=(_slice_key,lo):
            _slice_probe=False
            return
        _ft_layers.extend(cached[2])
    slice_index(lo)
    for name,x in [('h',h),('bo',bo),('inj',inj)]:slice_row('resume.'+name,x)
def slice_end(st,hi,h,bo,inj):
    slice_index(hi-1)
    for name,v in [('h',h),('bo',bo),('inj',inj)]:
        slice_row('before.'+name,v)
        slice_row('saved.'+name,st.get(name))
    st['_nxs_history']=(_slice_key,hi,tuple(_ft_layers[1:]))

def ft_layers_start(b):
    global pf_check
    pf_check=bool(getattr(b,"has_prefill",False))
    global _ft_active,_ft_layers,_slice_probe,_slice_key
    _slice_probe=False
    _slice_key=None
    _ft_layers=[]
    _ft_active=bool(tag and tag.startswith(('FX','NX')) and getattr(b,'has_prefill',False))
    if _ft_active:
        if tag.startswith('NXS'):
            _slice_key=(tag,tuple(b.req_ids[:b.num_reqs]),tuple(map(int,b.idx_mapping_np[:b.num_reqs])))
        _ft_layers.append(('q', b.query_start_loc[:b.num_reqs+1].detach().clone()))
def ft_layer(i,h,bo):
    if not _ft_active:return
    q=_ft_layers[0][1]
    for label,x in (('h',h),('b',bo)):
        if not torch.is_tensor(x) or x.ndim<2:continue
        if x.shape[0]==q.shape[0]-1: part=x
        else:part=x.index_select(0,torch.clamp(q[1:]-1,0,x.shape[0]-1).long())
        _ft_layers.append((str(i)+label,part.detach().clone()))
def ft_stop():
    global pf_check
    pf_check=False
    global _ft_active,_slice_probe,_slice_key
    _slice_key=None
    _slice_probe=False
    _ft_active=False
def ft_pre(b,h,logits,compact):
    global _ft_wall,_ft_layers
    _ft_wall=None
    if not tag or not tag.startswith(('FX','NX','NSCan','C1-','C16','B16','D16','GC16','R16','G8','GC8','C8-','R8','D8','B8-')) or not getattr(b,'has_prefill',False):return
    if len(_ft_pending)>96:return
    pp=[int(j) for j,x in enumerate(b.is_prefilling_np[:b.num_reqs]) if x]
    if not pp:return
    def take(x):return None if x is None else x.detach().clone()
    def take_np(x):return list(map(int,x[:b.num_reqs]))
    cu=b.cu_num_logits[:b.num_reqs+1]
    js=torch.tensor(pp,device=h.device,dtype=torch.long)
    at=cu[js].long().clamp(0,h.shape[0]-1)
    scores=compact.vals if compact.ids is not None else logits
    if scores is None or scores.ndim!=2 or not scores.shape[0]:return
    ix=at.clamp(0,scores.shape[0]-1)
    l=scores.index_select(0,ix)
    # Full or compressed target values, before any verifier/budget overwrite.
    values,order=l.float().topk(min(2,l.shape[-1]),dim=-1)
    who=compact.ids.index_select(0,ix).gather(1,order) if compact.ids is not None else order
    _ft_wall=dict(pp=pp,n=int(b.num_reqs),rank=int(os.environ['GX_RANK']),tag=tag,
        step=len(_ft_pending),prefilled=take_np(b.num_computed_prefill_tokens_np),pf=take_np(b.prefill_len_np),
        ninput=int(b.num_tokens),ndraft=int(b.num_draft_tokens),slots=take_np(b.idx_mapping_np),
        state=take(b.idx_mapping[:b.num_reqs]),cu=take(cu),q=take(b.query_start_loc[:b.num_reqs+1]),
        inp=take(b.input_ids[:b.num_tokens]),pos=take(b.positions[:b.num_tokens]),idx=take(b.logits_indices),
        hidden=h.index_select(0,at),values=values,who=who,nan=l.isnan().sum(-1),inf=l.isinf().sum(-1),width=int(l.shape[-1]),
        src='short' if compact.ids is not None else 'full',
        layers=_ft_layers)
    _ft_layers=[]
def ft_post(o):
    global _ft_wall
    if _ft_wall is None:return
    x=_ft_wall
    x['picked']=o.sampled_token_ids[:,0].detach().clone()
    x['ns']=o.num_sampled.detach().clone()
    _ft_pending.append(x)
    _ft_wall=None
def ft_emit():
    global _ft_pending
    if not _ft_pending:return
    import math
    manifest=json.load(open('/bench/orig-ids.json'))
    cases={x['sha']:k for k,x in manifest.items()}
    def desc(a):
        y=a.detach().cpu().contiguous().reshape(-1)
        return [hashlib.sha256(y.view(torch.uint8).numpy().tobytes()).hexdigest()[:24],int((~y.isfinite()).sum()),int(y.count_nonzero())]
    def finite(x):return round(x,6) if math.isfinite(x) else None
    out=[]
    for b in _ft_pending:
        z={k:v.cpu().tolist() for k,v in b.items() if torch.is_tensor(v) and k!='hidden'}
        layers=[(i,t.detach().cpu())for i,t in b['layers'] if i!='q']
        for v,i in enumerate(b['pp']):
            start,end=z['q'][i:i+2]
            a=z['inp'][start:end]
            digest=hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()
            top=z['who'][v]
            values=z['values'][v]
            row=z['cu'][i]
            rec={k:b[k] for k in ('rank','tag','n','step','ninput','ndraft','src','width')}
            rec.update(case=cases.get(digest,'other'),piece=digest[:16],row=row,slot=b['slots'][i],gpu_slot=z['state'][i],i=i,lo=start,hi=end,
               size=b['pf'][i],pre=b['prefilled'][i],pos_ok=z['pos'][start:end]==list(range(b['prefilled'][i],b['prefilled'][i]+end-start)),
               last=z['idx'][row] if row<len(z['idx']) else -1,used=z['ns'][i],selected=z['picked'][i] if z['ns'][i] else None,
               winner=top[0],second=top[-1],score=finite(values[0]),margin=finite(values[0]-values[-1]),nan=z['nan'][v],inf=z['inf'][v],
               hidden=desc(b['hidden'][v]),layers={k:desc(t[i]) for k,t in layers if not k.startswith('@') and i<t.shape[0]},
               upstream={k[1:]:int((~t[start:end]).sum()) for k,t in layers if k.startswith('@') and end<=t.shape[0] and not t[start:end].all()},
               badpos={k[1:]:[int(v)for v in (~t[start:end]).nonzero().reshape(-1)[:4]] for k,t in layers if k.startswith('@') and end<=t.shape[0] and not t[start:end].all()})
            out.append(rec)
    path='/scratch/private/ft-'+_ft_pending[0]['tag']+'.json'
    with open(path+'.new','w') as f:json.dump(out,f,allow_nan=False)
    os.replace(path+'.new',path)
    _ft_pending=[]
# GX10 diagnostic flags are read from the sealed, per-run policy.
_ns_log=[]
_ns_count=0
_ns_injected=False
def ns_enabled(k):
    return (cfg or {}).get('nsfix','normal')==k
def ns_scan(kind,x):
    # Last query row plus optional whole-sequence extrema. No readback between layers.
    if not _slice_probe or not torch.is_tensor(x) or x.ndim<2:return
    if x.ndim>=3 and x.shape[0]==1 and x.shape[1]>1:x=x[0]
    slice_row(kind,x)
def ns_emit():
    global _ns_log,_ns_count,_ns_injected
    if tag and _ns_log:
        rows=[]
        for p in _ns_log:
            rows.append({k:(e.detach().cpu().tolist()if torch.is_tensor(e)else e) for k,e in p.items()})
        path='/scratch/public/numeric-'+tag+'.json'
        with open(path+'.tmp','w')as f:json.dump(dict(tag=tag,entries=rows,executions=_ns_count),f)
        os.replace(path+'.tmp',path)
    _ns_log=[];_ns_count=0;_ns_injected=False
def ns_pre(batch,h,logits,compact):
    # EOS before any unsafe content. A separate buffered caller may retry the original, uncommitted request once.
    global _ns_injected,_ns_count
    if not cfg or not cfg.get('finite') or not getattr(batch,'has_prefill',False):return
    pp=[i for i,k in enumerate(batch.is_prefilling_np[:batch.num_reqs]) if k]
    if not pp:return
    assert compact.ids is None and logits is not None and logits.ndim==2 and logits.size(1)>248044
    at=batch.cu_num_logits[:batch.num_reqs+1][torch.tensor(pp,device=h.device,dtype=torch.long)].long()
    v=logits.index_select(0,at)
    z=h.index_select(0,at)
    inject=tag in ('NSCan0','NSCan1') and not _ns_injected
    rank=int(os.environ['GX_RANK'])
    if inject:
        _ns_injected=True
        # Synthetic tests use only the isolated service. Fail one copy of a selected row.
        if tag=='NSCan0'and rank==0:
            z[0,0]=float('nan')
        if tag=='NSCan1'and rank==1:
            v[0,0]=float('nan')
    nonfinite=~z.isfinite().all(-1)
    bad_vocab=~torch.isfinite(v.amax(-1))
    bad=(nonfinite | bad_vocab).to(torch.float32)
    from vllm.distributed import get_tp_group
    joint=get_tp_group().all_reduce(bad.clone())
    flagged=joint>0
    v.masked_fill_(flagged.unsqueeze(-1),float('-inf'))
    v[:,248044]=torch.where(flagged,torch.zeros_like(v[:,248044]),v[:,248044])
    logits.index_copy_(0,at,v)
    _ns_count+=len(pp)
    if len(_ns_log)<600:_ns_log.append(dict(local=bad,global_bad=flagged,h=nonfinite,v=bad_vocab,prefill=len(pp),inject=inject,slots=[int(batch.idx_mapping_np[i])for i in pp]))
# TP=2 prefill MoE. Filter only after both partial results have returned.
pf_check=False
moe_log=[]
moe_calls=0
def moe_save():
    global moe_calls,moe_log
    if tag and hm_count:
        path='/scratch/public/hm-'+tag+'.json'
        with open(path+'.tmp','w')as fh:json.dump(dict(mode=cfg.get('hm','base'),counts=hm_count,shadow=hm_compare),fh)
        os.replace(path+'.tmp',path)
    hm_count.clear()
    hm_compare.clear()
    if tag and (moe_log or moe_calls):
        path='/scratch/public/moefix-'+tag+'.json'
        with open(path+'.tmp','w')as fh:json.dump(dict(n=moe_calls,events=moe_log),fh)
        os.replace(path+'.tmp',path)
    if tag and diag_events:
        path='/scratch/public/gemm-'+tag+'.json'
        with open(path+'.tmp','w')as fh:json.dump(dict(events=diag_events),fh)
        os.replace(path+'.tmp',path)
    diag_events.clear()
    moe_calls=0
    moe_log=[]
def ns_rows(y):
    lo,hi=torch.aminmax(y.reshape(y.shape[0],-1),dim=-1)
    return torch.isfinite(lo)&torch.isfinite(hi)
def checked_mlp(mlp,x,idx):
    global _slice_probe,moe_calls
    from vllm.distributed import get_tp_group
    # The original module can recycle the input. A clean copy is mandatory before any retry.
    clean=x.clone()
    out=mlp(x)
    if not torch.is_tensor(out):
        raise RuntimeError('unexpected prefill MoE result on TP2')
    if _slice_probe:ns_scan('original_moe',out)
    before=ns_rows(out)
    injected=bool(tag in ('NXSDQB00','NXSQC01') and idx==7 and moe_calls<39)
    if injected:
        # Only the marked test batch is modified. The reported replay sets exclude these two waves.
        out=out.clone()
        if int(os.environ['GX_RANK'])==int(tag[-1]):out[0,0]=float('nan')
        before=ns_rows(out)
    moe_calls+=1
    bad=get_tp_group().all_reduce((~before).float())
    at=(bad>0).nonzero(as_tuple=True)[0]
    if not at.numel():return out
    a=clean.index_select(0,at)
    # Do not turn invalid inputs into seemingly valid outputs. Let the pre-sampling guard stop those.
    valid=ns_rows(a)
    check=_slice_probe
    _slice_probe=False
    try:
        again=torch.cat([mlp(z) for z in a.split(32)],dim=0)
    finally:
        _slice_probe=check
    ok=valid & ns_rows(again)
    ok=get_tp_group().all_reduce(ok.float())==2
    where=at[ok]
    out.index_copy_(0,where,again[ok])
    moe_log.append(dict(layer=idx,m=int(x.shape[0]),n=int(at.numel()),positions=at[:12].tolist(),invalid_input=int((~valid).sum()),corrected=int(where.numel()),injected=injected,remaining=int((~ns_rows(out)).sum())))
    if _slice_probe:ns_scan('retried_moe',out)
    return out

hm_count={}
hm_compare=[]
def hm_note(mode,c,m,active):
    key=str((mode,m,tuple(c['block_shape']),tuple(c['warp_shape']),str(c.get('mma_type','auto')),c.get('num_stages'),str(c.get('use_pdl','auto')),str(c.get('smem_reuse_mode','auto')),active))
    hm_count[key]=hm_count.get(key,0)+1
def hm_shadow(act,ref,m,mode):
    clean=ns_rows(act)&ns_rows(ref)
    diff=torch.where(clean[:,None],(act.float()-ref.float()).abs(),0.)
    hm_compare.append(dict(layer=_slice_idx,m=m,mode=mode,rank=int(os.environ['GX_RANK']),invalid=int((~ns_rows(act)).sum()),reference_bad=int((~ns_rows(ref)).sum()),neq=int((diff>0).sum()),n=act.numel(),maximum=float(diff.max()),l1=float(diff.sum())))
diag_events=[]
def _hm_overlap(base, changed_same, changed_new, bad2):
    # Numbers of routed expert rows, not token counts.
    return dict(w13_shared_replay=len(changed_same & changed_new),
                w13_replay_xor=len(changed_same ^ changed_new),
                original_also_w2=len(base & bad2),
                same_also_w2=len(changed_same & bad2),
                fresh_also_w2=len(changed_new & bad2),
                w2_unexplained=len(bad2 - (base | changed_same | changed_new)),
                same_set_matches=(base | changed_same)==bad2,
                fresh_set_matches=(base | changed_new)==bad2)

def ns_gemm_check(tensor,source,idx,align,op,conf,repeat,bad_src,upstream=None):
    # A side replay, only for diagnostics, never used in the served result.
    if not _slice_probe or not tag.startswith(('NXSDQ','NXSQ')):return
    if tensor.ndim!=2 or idx.shape[0]<256 or len(diag_events)>=12:return
    state=ns_rows(tensor)
    if bool(state.all()) and upstream is None:return
    failed=torch.where(~state)[0]
    chunk=tensor.index_select(0,failed)
    n=state.shape[0]
    sort=align['sorted_ids'];nb=int(align['num_tokens_padded'].reshape(-1)[0])
    perm=sort[:nb].long()
    valid=perm[(perm>=0)&(perm<n)]
    fields=dict(layer=_slice_idx,operation=op,m=int(idx.shape[0]),topk=int(idx.shape[1]),block=list(conf['block_shape']),rank=int(os.environ['GX_RANK']),nan=int(chunk.isnan().sum()),inf=int(chunk.isinf().sum()),bad_rows=int(failed.numel()),affected_tokens=int((failed//idx.shape[1]).unique().numel()),fully_bad=int((~chunk.isfinite()).all(1).sum()),missing=int((torch.bincount(valid,minlength=n)==0).sum()),duplicates=int((torch.bincount(valid,minlength=n)>1).sum()),padded=nb,allocated=sort.numel(),source_bad=int((~ns_rows(source)).sum()),padded_probe=ns_enabled('aux2'))
    # Synchronized replay, same row map and destination. Restore all original bits before W2.
    torch.cuda.current_stream().synchronize()
    original=tensor.clone()
    try:
        same=repeat(True)
        torch.cuda.current_stream().synchronize()
        assert same.data_ptr()==tensor.data_ptr()
        same_ok=ns_rows(same)
        if op=='w13_swiglu':
            changed_same=((same!=original).any(1)&state)
        fields.update(at_original_bad=int((~same_ok).sum()),same_changed_good=int(((same!=original).any(1)&state).sum()),same_recovered=int(same_ok[failed].sum()))
    finally:
        tensor.copy_(original)
    temp=repeat()
    torch.cuda.current_stream().synchronize()
    ok=ns_rows(temp)
    fields.update(mode=cfg.get('hm','base'),different_buffer=temp.data_ptr()!=tensor.data_ptr(),changed_good=int(((temp!=original).any(1)&state).sum()),bad_columns=(~chunk.isfinite()).nonzero()[:12,1].tolist(),bad_indices=failed[:12].tolist())
    fields.update(same_bad=int((~ok&~state).sum()),retry_bad=int((~ok).sum()),retry_finite=int(ok[failed].sum()))
    pair=None
    if op=='w13_swiglu':
        changed_new=(temp!=original).any(1)&state
        pair=(set(failed.tolist()),set(torch.where(changed_same)[0].tolist()),set(torch.where(changed_new)[0].tolist()),temp,state)
        # Match by original routed row id. Both kernels scatter back to [token * topk + slot].
        # Count every lane. A partially skipped tile and an entirely stale row have distinct footprints.
        dirty=(temp!=original) & original.isfinite() & temp.isfinite()
        changed=((temp!=original).any(1)|~state)
        subset=original[changed].contiguous()
        bits=subset.view(torch.float32) if subset.dtype==torch.bfloat16 else None
        cols=dirty[changed].sum(0)
        ntile=(int(conf['block_shape'][1])//2)
        mask=((temp!=original)|~original.isfinite())[changed]
        blocks=mask.reshape(mask.shape[0],-1,ntile).any(2) if mask.shape[1]%ntile==0 else mask
        # A routing vector is stable in the replay. Distinct affected M and N tiles are useful evidence.
        loc=torch.where(changed[perm.clamp(0,n-1)] & (perm>=0)&(perm<n))[0]
        group=loc//int(conf['block_shape'][0])
        fields.update(changed_rows=int(changed.sum()), changed_even=int(cols[::2].sum()), changed_odd=int(cols[1::2].sum()),
                      extreme_even=int((subset[:,::2].abs()>1.e4).sum()),extreme_odd=int((subset[:,1::2].abs()>1.e4).sum()),
                      packed_f32_finite=int(bits.isfinite().sum()) if bits is not None else 0,packed_f32_n=bits.numel() if bits is not None else 0,
                      tile_width=ntile, affected_m_blocks=int(group.unique().numel()),affected_n_blocks=int(blocks.any(0).sum()),
                      affected_n_by_block=blocks.sum(0).tolist(),changed_min=int(mask.sum(1).min()),changed_max=int(mask.sum(1).max()),
                      replay_disagreed=int((changed_same^changed_new).sum()))
        fields.update(nonfinite_even=int((~chunk[:,::2].isfinite()).sum()),
                      nonfinite_odd=int((~chunk[:,1::2].isfinite()).sum()))
    elif op=='w2' and upstream is not None:
        fields.update(_hm_overlap(*upstream[:3],set(failed.tolist())))
        fresh,original_ok=upstream[3:]
        assert fresh.shape==source.shape and original_ok.shape==state.shape
        def replay2(repaired,key):
            z=repeat(False,repaired)
            assert z.data_ptr()!=tensor.data_ptr()
            good=ns_rows(z)
            fields[key]=int((~good).sum())
            fields[key+'_same_bad']=int((~good & ~state).sum())
            fields[key+'_changed_finite']=int(((z!=original).any(1)&good&state).sum())
        replay2(torch.where(original_ok[:,None],source,fresh),'w2_after_invalid_only')
        replay2(torch.where(original_ok[:,None],fresh,source),'w2_after_finite_only')
        replay2(fresh,'w2_after_full')
        fields['w2_input_replayed_finite']=bool(ns_rows(fresh).all())
        fields['restored_bits']=bool(torch.equal(tensor.view(torch.int16),original.view(torch.int16)))
        assert fields['restored_bits']
    diag_events.append(fields)
    return pair

# Same instrumentation for every arm. Only the main stream is timed.
# Never synchronize a timed iteration. Resolve the events after a wave has returned.
_vf_records=[]
_vf_slot=None
_vf_seen=0
_vf_batches={}
def vf_start(batch, fullgraph):
    global _vf_slot,_vf_seen
    _vf_slot=None
    if not tag or not tag.startswith(('C1-', 'C4-', 'C8-', 'B8-', 'C16','B16','Match','LA','LB','KO')):return
    n=int(batch.num_reqs)
    if (n not in (1,4,5,6,7,8,16,32) or int(batch.num_tokens)>8*n or batch.is_prefilling_np is None
            or batch.is_prefilling_np.any()):return
    shape=(n,int(batch.num_tokens),int(batch.num_tokens_after_padding),int(fullgraph))
    _vf_batches[shape]=_vf_batches.get(shape,0)+1
    _vf_seen+=1
    if (_vf_seen%13)!=7 or len(_vf_records)>=1200:return
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    _vf_slot=(shape,ev,_vf_seen)
    ev[0].record()
def vf_mark(i):
    if _vf_slot is not None:
        _vf_slot[1][i].record()
        if i==4:_vf_records.append(_vf_slot)
def vf_flush():
    global _vf_seen,_vf_slot
    if tag and _vf_records:
        from statistics import median
        import collections
        _vf_records[-1][1][-1].synchronize()
        groups=collections.defaultdict(list)
        for shape,e,j in _vf_records:
            a,b,c,d,f=e
            groups[shape].append([a.elapsed_time(b),b.elapsed_time(c),a.elapsed_time(c),d.elapsed_time(f),a.elapsed_time(f)])
        res=[]
        for shape,vals in sorted(groups.items()):
            cols=list(zip(*vals))
            res.append(dict(shape=shape,steps=_vf_batches[shape],samples=len(vals),median=[round(median(c),5)for c in cols],p90=[round(sorted(c)[int((len(c)-1)*.90)],5)for c in cols]))
        obj=dict(rank=int(os.environ['GX_RANK']),key=tag,split=sd_measure(),ceiling=os.environ.get('MBX_DEPTH_CEIL'),unit='ms',metrics=['target','sample_and_gap','verify','proposal_policy','target_through_draft'],groups=res)
        path='/scratch/public/verify-'+tag+'.json'
        with open(path+'.tmp','w')as fp:json.dump(obj,fp,allow_nan=False)
        os.replace(path+'.tmp',path)
    _vf_seen=0
    _vf_records.clear()
    _vf_batches.clear()
    _vf_slot=None


# Per-request CPU caps on an already scheduled speculative decode.
# This never creates speculative rows or alters a prompt / partial prefill.
_sd_roles={}
_sd_caps=None
_sd_trace={}
_rd_before={}
_rd_after={}
_sd_counts=[0,0,0,0]
def sd_add(idx,params,kw):
    is_code=kw.get('gx_compact_budget')==1
    is_ko=kw.get('gx_ko')==1
    # Korean, generic (English and unmarked tools), Python budget, TS budget.
    _sd_roles[int(idx)] = (0 if is_ko else (3 if getattr(params,'thinking_token_budget',0)==1280 else 2) if is_code else 1)

def sd_set(x):
    global _sd_caps
    caps=x.get('per_request_caps')
    if caps is not None:
        assert len(caps)==4 and all(type(i) is int and 1<=i<=7 for i in caps)
    _sd_caps=tuple(caps) if caps else None

def sd_measure():
    a=dict(pre_trim=[[*k,v]for k,v in sorted(_rd_before.items())],candidate_width=[[*k,v]for k,v in sorted(_rd_after.items())],caps=_sd_caps,counts=list(_sd_counts),by_width=[dict(width=k[0],roles=k[1],actual=k[2],rows=k[3],steps=v) for k,v in sorted(_sd_trace.items())])
    return a

def sd_clear():
    _sd_trace.clear()
    _rd_before.clear()
    _rd_after.clear()
    _sd_counts[:]=[0,0,0,0]

def rd_width(batch,n):
    if _sd_caps and 5<=batch.num_reqs<=8 and isinstance(n,int):
        k=(int(batch.num_reqs),n)
        _rd_after[k]=_rd_after.get(k,0)+1
def sd_trim(s,state):
    caps=_sd_caps
    if caps is None:return
    counts=s.num_scheduled_tokens
    width=len(counts)
    if not 5<=width<=8:return
    drafts=s.scheduled_spec_decode_tokens
    if not drafts:return
    mapping=state.req_id_to_index
    # Requests may be finishing or arriving. Only change a decode when
    # its base is exactly one token with no unfinished prefill in that row.
    indices=[]
    for rid,nt in counts.items():
        d=drafts.get(rid)
        if not d or nt!=len(d)+1:continue
        idx=mapping[rid]
        if state.num_computed_prefill_tokens[idx]<state.prefill_len.np[idx]:continue
        role=_sd_roles.get(idx,1)
        indices.append((rid,role,d))
    if not indices:return
    if len(indices)==width:
        key=(width,sum(len(d) for _,_,d in indices))
        _rd_before[key]=_rd_before.get(key,0)+1
    # Alternate two static verified layouts deterministically. Count only
    # full decode steps. No step-to-step state is transferred across waves.
    duty=cfg.get('sd_duty',0)
    schedule=cfg.get('sd_pattern')
    if schedule and 5<=width<=7:
        caps=tuple(cfg.get("rd_tail",(2,2,2,2)))
        plans=cfg.get("core7" if width==7 else "core56")
        if plans and len(indices)==width:
            mix=tuple(sum(z[1]==r for z in indices) for r in range(4))
            if mix[0]==1 and max(mix[1:])<=2 and min(mix[1:])>=1:
                caps=tuple(plans[_sd_counts[0]%len(plans)])
    elif schedule and width==8 and len(indices)==8:
        j=_sd_counts[0]%len(schedule)
        caps=tuple(schedule[j])
        if cfg.get("kt_mixed") and tuple(sum(z[1]==r for z in indices)for r in range(4))!=(2,2,2,2):
            caps=((3,2,1,2),(3,1,2,2),(3,2,2,1),(3,1,2,2))[_sd_counts[0]%4]
        # Optional extra changes apply only to complete 8-request forward steps.
        shift=cfg.get('rd_shift')
        if shift:
            k,e,p,t=caps
            if shift=='short':caps=(k,e,min(2,p),min(2,t))
            elif shift=='ko':caps=(3 if j in (2,5) else k,e,p,t)
            elif shift=='guard':caps=(k,2,1 if j in (0,3) else 2,1 if j in (2,5) else 2)
            elif shift=='shift':caps=(k,e,1 if j in (0,2,3,5) else p,1 if j in (0,2,3,5) else t)
            elif shift=='equal':caps=(k,2,1,1)
            elif shift=='light':caps=(k,e,1,1)
            elif shift=='priority':caps=(k+(j in (2,5)),2,1,1)
    elif duty and width==8 and len(indices)==8:
        j=_sd_counts[0]
        focus=cfg.get('sd_boost',3)
        if (j%duty)==0:
            caps=(2,2,2,2)
        elif cfg.get('sd_rotate') and j%2==0:
            caps=(caps[0],caps[1],caps[3],caps[2])
    removed=0
    roles=[0,0,0,0];actual=[0,0,0,0]
    for rid,role,t in indices:
        old=len(t);k=min(old,caps[role])
        if k<old:
            drafts[rid]=t[:k]
            counts[rid]-=old-k
            removed+=old-k
        roles[role]+=1
        actual[role]+=k
    if removed:
        s.total_num_scheduled_tokens-=removed
        assert s.total_num_scheduled_tokens==sum(counts.values())
    _sd_counts[0]+=1
    _sd_counts[1]+=removed
    _sd_counts[2]+=int(len(indices)!=width)
    if len(indices)==width:
        key=(width,tuple(roles),tuple(actual),s.total_num_scheduled_tokens)
        _sd_trace[key]=_sd_trace.get(key,0)+1
        _sd_counts[3]+=int(len(set(min(len(t),caps[r]) for _,r,t in indices))>1)

# Capture only concrete sorted shapes used in the 8-request profile. Descriptors
# are separate from the generic varlen dispatch path and never pad a prefill.
def sd_register(manager):
    from vllm.config.compilation import CUDAGraphMode as Mode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Descriptor
    manager.gx_exact={}
    pool=manager._capture_descs.get(Mode.FULL)
    if not pool or manager.dp_size!=1 or manager.ubatch_runner is not None:return
    for caps in ((2,2,3,3),(2,2,4,4),(2,2,5,5),(2,2,7,7),(3,2,3,3),(3,2,4,4),
                 (1,2,3,3),(2,1,3,2),(2,1,2,3),(2,1,3,3),(2,1,4,4),(1,1,3,3),
                 (2,2,2,3),(2,2,3,2),(3,1,3,3),(2,3,3,3),(1,2,2,3),(2,1,2,2)):
        sig=tuple(sorted([c+1 for c in caps]*2,key=lambda q:(q!=8,q)))
        if sig in manager.gx_exact:continue
        d=Descriptor(cg_mode=Mode.FULL,num_tokens=sum(sig),num_reqs=8,
                     max_query_len=max(sig),sd_rows=sig)
        manager.gx_exact[sig]=d
        pool.append(d)
    # Specialize a limited set of pure-decode shapes, without widening existing graphs.
    signatures={(2,2,2,2,3,3,3,3),(2,2,2,2,2,2,3,3),
                (2,2,3,3,3,3,3,3),(2,2,2,2,3,3,4,4)}
    # Complete C8 with two roles of each type. No padding in the active query.
    signatures.update({(2,2,2,2,2,2,4,4),(2,2,2,2,2,2,5,5),(2,2,2,2,3,3,5,5)})
    for n in (5,6,7):
        for q in (3,4,5,8):
            signatures.add((q,)*n)
        for nc in ({5:(2,3),6:(3,4),7:(4,)}[n]):
            signatures.add((3,)*(n-nc)+(6,)*nc)
    signatures.update([(2, 2, 2, 2, 2, 2, 4), (2, 2, 2, 2, 2, 2, 5), (2, 2, 2, 2, 2, 2, 6), (2, 2, 2, 2, 3, 3, 4), (2, 2, 2, 2, 3, 3, 5), (2, 2, 2, 2, 3, 3, 6), (2, 2, 2, 2, 3, 4), (2, 2, 2, 2, 3, 5), (2, 2, 2, 2, 4, 4, 4), (2, 2, 2, 2, 4, 4, 5), (2, 2, 2, 3, 3, 4), (2, 2, 2, 3, 3, 5), (2, 2, 2, 3, 4), (2, 2, 2, 3, 5), (2, 2, 3, 3, 3, 3, 4), (2, 2, 3, 3, 3, 3, 5), (2, 2, 3, 3, 3, 5), (2, 2, 3, 3, 4), (2, 2, 3, 3, 5), (2, 3, 3, 3, 3, 5), (2, 3, 3, 3, 5), (3, 3, 3, 3, 3, 3, 5)])
    signatures.update([(2, 2, 2, 2, 2, 2, 4, 4), (2, 2, 2, 2, 2, 2, 5, 5), (2, 2, 2, 2, 3, 3, 4, 4), (2, 2, 2, 2, 3, 3, 5, 5)])
    for sig in sorted(signatures):
        if sig in manager.gx_exact:continue
        desc=Descriptor(cg_mode=Mode.FULL,num_tokens=sum(sig),num_reqs=len(sig),
                        max_query_len=max(sig),sd_rows=sig)
        manager.gx_exact[sig]=desc
        pool.append(desc)
    pool.sort(key=lambda d:d.num_tokens,reverse=True)
    print('[SD-exact] added',len(manager.gx_exact),flush=True)

def sd_resolve(mgr,state,batch_desc):
    if (not mgr.gx_exact or state is None or state.has_prefill or
        not state.decode_graph_eligible or state.num_draft_tokens_np is None or
        not 5<=len(state.req_ids)<=8 or not mgr._graphs_captured):return batch_desc
    if len(state.req_ids)!=8 and not cfg.get('rd_exact',False):return batch_desc
    sig=tuple(state.num_scheduled_tokens.tolist())
    if not getattr(mgr,'gx_logged',False):
        print('[SD-exact] incoming',str(batch_desc.cg_mode),sig,len(mgr.graphs),sig in mgr.gx_exact,flush=True)
        mgr.gx_logged=True
    desc=mgr.gx_exact.get(sig)
    if desc is None or desc not in mgr.graphs or desc.num_reqs!=len(state.req_ids):return batch_desc
    if (state.num_tokens!=desc.num_tokens or
        tuple(state.num_draft_tokens_np.tolist())!=tuple(q-1 for q in sig)):
        return batch_desc
    if not getattr(mgr,'gx_hit',False):
        print('[SD-exact] replay',sig,flush=True)
        mgr.gx_hit=True
    return desc


import triton
import triton.language as tl
@triton.jit
def _kf_first(Edges, Unary, Ids, Mapping, Anchors, Flags, Classes, Recent, Mix, Obs,
              AS, N:tl.constexpr, Steps:tl.constexpr):
    # Operate before sampling, on the first transition of Korean drafts only.
    r=tl.program_id(0)
    slot=tl.load(Mapping+r*Steps).to(tl.int64)
    if (slot<0)|(slot>=N):return
    if tl.load(Flags+slot*8)!=1:return
    obs=Obs+slot*32
    anchor=tl.load(Anchors+r*AS)
    answer=((tl.load(Flags+slot*8+2)>0)|(anchor==248069)).to(tl.int32)
    j=tl.arange(0,16)
    p=Edges+r*Steps*256
    ids=tl.load(Ids+r*Steps*16+j).to(tl.int32)
    s=tl.load(p+j).to(tl.float32)
    top=tl.max(s,0)
    k=tl.argmax(s,0)
    b=tl.load(Ids+r*Steps*16+k)
    post=s
    if (tl.num_programs(0)==8)&(tl.load(Mix+7)>0.):
        u=tl.load(Unary+r*Steps*16+j).to(tl.float32)
        # Contrast the unary head and conditional scores, using bounded deviations.
        gap=tl.load(Mix+7)
        active=(s>=top-gap)&(ids>0)&(ids<248000)
        raw=u-tl.max(u,0)
        adjust=tl.load(Mix)*tl.maximum(raw,-5.)
        if Steps>1:
            # Conditional fit of next-step alternatives. Scores are pre-sampling.
            nxt=tl.load(p+256+j[:,None]*16+j[None,:]).to(tl.float32)
            hi=tl.max(nxt,axis=1)
            sharp=-tl.log(tl.sum(tl.exp(nxt-hi[:,None]),axis=1))
            adjust+=tl.load(Mix+1)*sharp
            adjust+=tl.load(Mix+2)*tl.maximum(hi-tl.max(hi,0),-4.)
        t=tl.arange(0,64)
        h=tl.load(Recent+slot*64+t)
        f=tl.sum((h[None,:]==ids[:,None]).to(tl.int32),1).to(tl.float32)
        adjust+=tl.load(Mix+3)*tl.minimum(f,3.)
        foreign=tl.load(Classes+ids,mask=(ids>=0)&(ids<248320),other=0).to(tl.float32)
        adjust-=tl.load(Mix+4)*foreign
        weight=tl.load(Mix+5+answer)
        center=tl.sum(tl.where(j==k,adjust,0.),0)
        delta=tl.maximum(-2.,tl.minimum(2.,(adjust-center)*weight))
        post=tl.where(active,s+delta,s)
        tl.store(p+j,post)
    new=tl.argmax(post,0)
    tl.store(obs+24,b)
    tl.store(obs+25,tl.load(Ids+r*Steps*16+new))
    tl.store(obs+26,(tl.num_programs(0)==8).to(tl.int32))
    tl.store(obs+27,answer)
    tl.store(obs+28,1)

def kf_first(scores,unary,ids,mapping,anchors):
    if flags is None or not ids.numel():return
    n,k,c=ids.shape
    assert c==16 and scores.is_contiguous() and ids.is_contiguous() and unary.is_contiguous()
    _kf_first[(n,)](scores,unary,ids,mapping,anchors,flags,classes,recent_ids,kf_mix,kf_obs,anchors.stride(0),N=flags.shape[0],Steps=k,num_warps=1)

def ks_expand(C,U,raw,logits,order,selector,projected,anchors,mapping):
    if flags is None:return
    n,k,t=C.shape
    pre=selector.predecessor_codebook
    suc=selector.successor_codebook
    assert pre.shape==suc.shape and pre.shape[1]==256 and t==16 and n==8
    assert pre.is_contiguous() and suc.is_contiguous() and projected.is_contiguous()
    assert raw.shape==logits.shape==(n*k,32) and order.shape==(n*k,16)
    assert all(x.is_contiguous()for x in (C,U,raw,logits,order))
    _ks_pool[(n,)](C,U,raw,logits,order,pre,suc,projected,anchors,mapping,flags,ks_mode,ks_data,anchors.stride(0),N=flags.shape[0],Steps=k,R=256,V=pre.shape[0],num_warps=4)
