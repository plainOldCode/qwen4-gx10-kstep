"""For an isolated, greedy Qwen4 TP=2 test only. No optimizer or sampling changes.
Collect equal-size digests over TP CPU group. Never log prompts, IDs or scores.
Both workers must load the same hooks. Strict equality on decisions & positions;
warn separately on the candidate set and only examine committed hidden states.
"""
import os
import hashlib
import json
import torch
import torch.distributed as dist

_STAGE = ("input", "verify", "proposal", "policy")
_step = 0
_seen = set()

def _digest(value):
    h = hashlib.sha256()
    if torch.is_tensor(value):
        a = value.detach().contiguous().cpu()
        h.update(str((a.dtype, tuple(a.shape))).encode())
        h.update(a.view(torch.uint8).numpy().tobytes())
    else:
        h.update(json.dumps(value, separators=(",", ":")).encode())
    return h.digest()

@torch.inference_mode(False)
def _compare(stage, fields, *, group=None, rank=None, warn=()):
    global _step
    if group is None:
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        group, rank = tp.cpu_group, tp.rank_in_group
    if dist.get_world_size(group) != 2:
        raise RuntimeError("GX check needs exactly two TP workers")
    if stage == "input":
        _step += 1
    # Pack all stages to the same message size so a stage mismatch can be diagnosed.
    columns = [("phase", [stage, _step, list(fields)])] + list(fields.items())
    if len(columns) > 16:
        raise RuntimeError("Too many GX diagnostic fields")
    payload = b"".join(_digest(v) for _, v in columns).ljust(16*32, b"\0")
    packet = torch.tensor(list(payload), dtype=torch.uint8, device="cpu")
    peers = [torch.empty_like(packet) for _ in range(2)]
    dist.all_gather(peers, packet, group=group)
    diff = (peers[0] != peers[1]).reshape(16,32).any(1).tolist()
    if diff[0]:
        raise RuntimeError(f"GX step={_step} stage={stage} phase mismatch")
    miss = [name for (name, _), differs in zip(columns, diff) if differs]
    fatal = [name for name in miss if name not in warn]
    if rank == 0 and (fatal or any(key not in _seen for key in miss)):
        print(f"[GX-check] step={_step} stage={stage} fields={','.join(miss)}", flush=True)
    _seen.update(miss)
    if fatal and not (os.getenv("GX_TRACE")=="repair" and ((stage=="verify" and set(fatal)<= {"picked","accepted_and_bonus","rejected"}) or (stage in ("proposal","policy") and set(fatal)<={"proposals"}))):
        raise RuntimeError(f"GX step={_step} stage={stage} mismatched {','.join(fatal)}")
    if rank == 0 and stage == "verify" and (_step <= 3 or _step % 32 == 0):
        print(f"[GX-check] compared step={_step}",flush=True)

def check_input(batch, hidden, compact):
    n = int(batch.num_tokens)
    fields = dict(order=batch.req_ids, logits=batch.cu_num_logits,
                  queries=batch.query_start_loc[:batch.num_reqs+1],
                  tokens=batch.input_ids[:n], positions=batch.positions[:n],
                  lengths=batch.seq_lens[:batch.num_reqs], compact=compact.ids is not None)
    if compact.ids is not None:
        # Compare sets by global ID, ignoring the arbitrary order of an unsorted top-k.
        ids, vals = compact.ids.detach().cpu(), compact.vals.detach().cpu()
        valid = (batch.input_ids[batch.logits_indices].detach().cpu() >= 0).view(-1)
        ids, vals = ids[valid], vals[valid]
        fields["shortlist"] = ids.sort(1).values
        fields["winner"] = ids.gather(1, vals.argmax(1, keepdim=True))
        fields["ties"] = (vals == vals.amax(1,keepdim=True)).sum(1)
        fields["nonfinite"] = (~torch.isfinite(vals)).sum(1)
    _compare("input",fields,warn=("shortlist","winner","ties","nonfinite"))

def check_verified(batch, hidden, output, counts, rejected):
    tokens = output.sampled_token_ids
    valid = torch.arange(tokens.size(1), device=tokens.device)[None,:] < counts[:,None]
    fields = dict(accepted_and_bonus=counts, rejected=rejected, picked=tokens[valid])
    # Compare only the contributing rows. Never read the unused tail of sampled_token_ids.
    cu = batch.cu_num_logits.detach().cpu().tolist()
    nums = counts.detach().cpu().tolist()
    used = [i for start,n in zip(cu,nums) for i in range(start,start+n)]
    h = hidden[batch.logits_indices[used]]
    fields["committed_hidden"] = h
    fields["bad_hidden"] = (~torch.isfinite(h)).any(1)
    _compare("verify",fields,warn=("committed_hidden","bad_hidden"))

def check_drafts(stage, batch, states, drafts, depth, counts):
    rows = counts > 0
    # Ignore uncommitted chunked prefill positions.
    slots = batch.idx_mapping[rows].long()
    _compare(stage, dict(depth=int(depth), proposals=drafts[rows,:depth],
                          computed=states.num_computed_tokens.gpu[slots],
                          totals=states.total_len.gpu[slots],
                          last=states.last_sampled_tokens[slots]))


def broadcast_verified(output,counts,rejected,group=None):
    if group is None:
        from vllm.distributed import get_tp_group
        group=get_tp_group()
    tokens=output.sampled_token_ids
    idx=torch.arange(tokens.shape[1],device=tokens.device)
    payload=torch.cat((counts[:,None],rejected[:,None],torch.where(idx[None,:]<counts[:,None],tokens,0)),dim=1).to(torch.int32).contiguous()
    group.broadcast(payload,src=0)
    counts.copy_(payload[:,0])
    rejected.copy_(payload[:,1])
    tokens.copy_(payload[:,2:])

def broadcast_proposals(drafts,group=None):
    if group is None:
        from vllm.distributed import get_tp_group
        group=get_tp_group()
    msg=drafts.contiguous()
    group.broadcast(msg,src=0)
    if msg.data_ptr()!=drafts.data_ptr(): drafts.copy_(msg)

_trace=os.getenv("GX_TRACE","off")!="off"
_verify=os.getenv("GX_SYNC","none") in ("verify","both")
_draft=os.getenv("GX_SYNC","none") in ("draft","both")
