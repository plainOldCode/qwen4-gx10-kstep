"""Temporary two-node TP loader for the packed Alssndr0 checkpoint. Keep LM and hot heads replicated."""
import os
import torch
_seen=set()
def ranks():
    from vllm.distributed import get_tensor_model_parallel_rank,get_tensor_model_parallel_world_size
    r=get_tensor_model_parallel_rank()
    assert get_tensor_model_parallel_world_size()==2 and r==int(os.environ["GX_RANK"])
    return r

def partial(t,axis,r):
    assert t.size(axis)%2==0
    size=t.size(axis)//2
    return t.narrow(axis,r*size,size).contiguous()

def columns(tensors,axis,r):
    # The original tensors are packed in integer multiples of 32 consecutive K columns.
    return {k:(v if k=="weight_scale_2" else partial(v,axis,r)) for k,v in tensors.items()}

def rows(tensors,axis,r,parts,replicated=0):
    # Split each member of a fused projection separately. Keep the QSA index projection on both ranks.
    cuts=[];base=0
    for size in parts:
        assert size%2==0
        cuts.append((base+r*(size//2),size//2))
        base+=size
    if replicated: cuts.append((base,replicated))
    out={}
    for k,x in tensors.items():
        assert x.size(axis)==base+replicated,(k,x.shape,base,replicated)
        pieces=[x.narrow(axis,a,n) for a,n in cuts]
        out[k]=torch.cat([w.view(torch.uint8) for w in pieces],dim=axis).view(x.dtype).contiguous() if x.dtype==torch.float8_e4m3fn else torch.cat(pieces,dim=axis).contiguous()
    return out

def dense_shard(t,mod,name,n,k):
    r=ranks()
    dims=tuple(t["weight_scale"].shape);orig=(dims[0],32*dims[1])
    key=".".join(name.split(".")[-2:])
    if orig==(n,k):
        assert name.endswith(("lm_head","ple.kv_proj","mlp.shared_expert.gate_up_proj","mlp.shared_expert.down_proj")),(name,orig)
        if name.endswith("lm_head"):assert mod.tp_size==1 and n==248320
        z=t
    elif name.endswith(("out_proj","o_proj","down_proj")):
        assert orig==(n,2*k) and k%32==0,(name,orig,n,k)
        z=columns(t,1,r)
    elif name.endswith("linear_attn.in_proj_qkvz"):
        parts=tuple(mod.output_sizes)
        assert sum(parts)==orig[0] and sum(parts)==2*n,(orig,n,k,parts)
        z=rows(t,0,r,parts)
    elif name.endswith("mlp.shared_expert.gate_up_proj"):
        z=rows(t,0,r,(512,512))
    elif name.endswith("self_attn.qkv_proj"):
        assert orig==(9856,2048) and n==5248,(name,orig,n,k,mod.output_sizes)
        z=rows(t,0,r,(8192,512,512),640)
    else:
        raise RuntimeError((name,orig,n,k))
    assert z["weight_scale"].shape==(n,k//32),(name,orig,n,k)
    if key not in _seen:
        print(f"[GXTP] rank={r} {name} {orig} -> {(n,k)}",flush=True)
        _seen.add(key)
    return z

def expert_shard(t1,t2,mod,i):
    r=ranks()
    assert tuple(t1["weight_scale"].shape)==(256,1024,64) and tuple(t2["weight_scale"].shape)==(256,2048,16)
    assert getattr(mod,"tp_size",2)==2 and getattr(mod,"ep_size",1)==1
    if int(i)==0:
        print(f"[GXTP] rank={r} routed experts: 256 per layer, 512 -> 256 intermediate columns, W13 gate/up split, W2 row parallel, packed shapes {tuple(mod.w13_weight.shape)} {tuple(mod.w2_weight.shape)}",flush=True)
    return rows(t1,1,r,(512,512)),columns(t2,2,r)
