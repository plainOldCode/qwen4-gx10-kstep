"""Exercise the built scheduler and block table on CPU, in the pinned image."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys


def launch():
    import kstep as k

    k.verify_image()
    files = k.read(k.PLAN / "manifest.json")
    runtime = {row["file"]: row["sha"] for row in k.read(k.PLAN / "runtime.json")["files"]}
    k.require(len(files) == 45 and set(files) == set(runtime), "Incomplete overlay")
    args = k.cpu() + ["--network=none", "--memory=3g",
                      "--tmpfs", "/tmp:mode=1777,size=256m", "--env", "VLLM_LOGGING_LEVEL=ERROR"]
    for name, row in files.items():
        k.require(runtime[name] == row["expected"], "Mismatched release files")
        source = k.check(k.path_at(k.ART / "engine", name), row["expected"])
        args += k.mount(source, k.ENGINE["overlay_root"] + "/" + name)
    for key in ("VP_RR", "VP_RR_SPARES", "VP_RR_MAXLEN"):
        args += ["--env", f"{key}={k.ENGINE['env'][key]}"]
    args += k.mount(Path(__file__), "/check_gdn.py")
    k.run(args + [k.IMAGE, "-IB", "/check_gdn.py", "--inside"])


class Pool:
    """Minimal physical pool. Allocation and row lengths use the real managers."""
    null_block = NS(is_null=True, block_id=0)
    hash_block_size = 64
    num_hash_lookahead_tokens = 0
    last = 0

    def get_new_blocks(self, count):
        self.last += count
        return [NS(is_null=False, block_id=i, block_hash=None)
                for i in range(self.last - count + 1, self.last + 1)]

    def is_block_writable(self, block):
        return not block.is_null


def check():
    import numpy as np
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager, create_single_type_manager
    from vllm.v1.kv_cache_interface import KVCacheGroup
    from vllm.v1.worker.gpu.block_table import BlockTables

    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cfg = MambaManager.config(enable_prefix_caching=True, num_speculative_blocks=0)
    group = KVCacheGroup({}, cfg, 1344)
    manager = create_single_type_manager(group, 16384, 262144, block_pool=Pool(),
                                         kv_cache_group_id=0, scheduler_block_size=1344,
                                         enable_caching=True)
    width = group.block_table_width(None, 262144)
    assert width == 198 and manager._vp_rr_width == 198
    assert manager.num_speculative_blocks == 2
    assert group.max_allocated_blocks_per_request(None) == 4
    table = NS(num_kv_cache_groups=1, num_blocks=NS(np=np.zeros((1, 1), dtype=np.int32)),
               block_tables=[NS(gpu=NS(shape=(1, width)), stage_write=lambda *args: None)],
               redirect_writes_to_null_block=False)
    prior = 0
    for end, expected in [(260731, 196), (260739, 197), (262080, 197), (262081, 198), (262144, 198)]:
        physical = manager.get_num_blocks_to_allocate("row", end, (), prior, 0, end)
        blocks = manager.allocate_new_blocks("row", end, end)
        assert physical == sum(not b.is_null for b in blocks)
        BlockTables.append_block_ids(table, 0, ([b.block_id for b in blocks],), False)
        assert table.num_blocks.np[0, 0] == len(manager.req_to_blocks["row"]) == expected
        prior = end

    scheduler = object.__new__(Scheduler)
    scheduler.max_model_len = 262144
    scheduler._gx_rows = ((0, manager, 198),)
    scheduler._gx_end = 196 * 1344
    scheduler._gx_errors = {}
    assert [scheduler._gx_k(n) for n in (33, 32, 17, 16, 9, 8, 1)] == [7, 3, 3, 1, 1, 0, 0]
    bad = NS(request_id="bad", num_in_flight_tokens=3, is_finished=lambda: False)
    good = NS(request_id="row", num_in_flight_tokens=0, is_finished=lambda: False)
    scheduler.requests = {"bad": bad, "row": good}
    assert not scheduler._gx_guard(good, 262144)
    manager.req_to_blocks["bad"] = [None] * 199
    block = KVCacheBlocks(([1],))
    assert scheduler._gx_guard(bad, 262080, block)
    assert not scheduler._gx_guard(good, 262080, block)
    errors = {}
    scheduler._gx_flush_errors(errors)
    assert not errors
    bad.num_in_flight_tokens = 0
    scheduler._gx_flush_errors(errors)
    assert list(errors) == ["bad"] and errors["bad"].code == "gdn_capacity"
    print("PASS: GDN boundary, DFlash taper and request isolation")


if __name__ == "__main__":
    if sys.argv[1:] == ["--inside"]:
        check()
    elif len(sys.argv) == 1:
        launch()
    else:
        raise SystemExit("Usage: python3 -B verify_gdn.py")
