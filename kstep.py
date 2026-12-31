"""KStep S52 + KShort. One process per host. No daemon manager or TLS changes."""
import argparse
import ipaddress
import json
import os
import shlex
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from assemble import CFG, ROOT, PLAN, check, digest, path_at, read, require, verify_upstream

ENGINE = read(CFG / "engine.json")
ASSETS = ENGINE["assets"]
IMAGE = ENGINE["image_config_id"]
DATA = Path(os.environ.get("KSTEP_DATA", ROOT / ".local")).expanduser().resolve()
UP = DATA / "upstream"
ART = DATA / "prepared"
MODEL = DATA / "models"
TARGET = "Qwen4-35B-A3B-NVFP4"
DRAFT = "Qwen4-35B-A3B-Dflash2"
ALS = "https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm"
LANGFIX = "https://media.githubusercontent.com/media/yi-sudo/qwen4-langfix/main/langfix_v4.pt"


def run(argv):
    subprocess.run([str(s) for s in argv], check=True)


def verify_image():
    found = subprocess.check_output(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True)
    require(found.strip() == IMAGE, "Different image config ID")


def sources():
    model_urls = {
        TARGET: "https://huggingface.co/{target}/resolve/{target_revision}/".format(**ASSETS),
        DRAFT: "https://huggingface.co/{drafter}/resolve/{drafter_revision}/".format(**ASSETS),
        "spark-weights": ALS + "/releases/download/weights-1/",
    }
    for key, checksum in read(CFG / "weights.json").items():
        top, folder, relative = key.split("/", 2)
        require(top == "models", "Unexpected model directory")
        yield key, model_urls[folder] + urllib.parse.quote(relative), checksum
    yield "langfix_v4.pt", LANGFIX, ASSETS["langfix_sha256"]


def fetch():
    DATA.mkdir(exist_ok=True, parents=True)
    if not UP.exists():
        run(["git", "init", "-q", UP])
    run(["git", "-C", UP, "fetch", "--depth=1", ALS + ".git", ENGINE["upstream"]])
    run(["git", "-C", UP, "checkout", "--detach", ENGINE["upstream"]])
    verify_upstream(UP)
    for key, url, checksum in sources():
        path = path_at(DATA, key)
        if path.exists():
            check(path, checksum)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        require(not part.is_symlink(), "Unexpected download link")
        print("Downloading", key, flush=True)
        run(["curl", "--fail", "--proto", "=https", "--proto-redir", "=https",
             "--location", "--retry", "4", "--continue-at", "-", "--output", part, url])
        check(part, checksum).rename(path)
    print("Verified downloads")


def mount(path, target, writable=False):
    value = str(path.resolve())
    require("," not in value and path.exists(), f"Invalid mount {path}")
    return ["--mount", f"type=bind,src={value},dst={target}" + ("" if writable else ",readonly")]


def docker():
    require(os.getuid() != 0, "Use a non-root user with Docker access")
    return ["docker", "run", "--rm", "--init", "--pull=never", "--user", f"{os.getuid()}:{os.getgid()}",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--ulimit", "core=0"]


def cpu():
    return docker() + ["--runtime=runc", "--read-only", "--pids-limit=192", "--cpus=2",
                       "--env", "NVIDIA_VISIBLE_DEVICES=void", "--env", "CUDA_VISIBLE_DEVICES=",
                       "--env", "HOME=/tmp", "--entrypoint", "python3"]


def fingerprints():
    for name, _, sha in sources():
        path = path_at(DATA, name)
        require(path.is_file() and not path.is_symlink(), f"Missing file {name}")
        info = path.stat()
        yield name, [sha, info.st_size, info.st_ctime_ns, info.st_ino]


def prepare():
    verify_image()
    verify_upstream(UP)
    before = dict(fingerprints())
    for name, _, sha in sources():
        check(path_at(DATA, name), sha)
    require(before == dict(fingerprints()), "Inputs changed during verification")
    require(not ART.exists(), "Move the old prepared directory aside before rebuilding")
    dest = DATA / ("build-" + str(time.time_ns()))
    dest.mkdir()
    args = cpu() + ["--network=none", "--memory=6g", "--tmpfs", "/tmp:mode=1777,size=2g",
                    "--env", "MAX_JOBS=1", "--env", "TORCH_CUDA_ARCH_LIST=12.0", "--env", "PF_QSA_BUILD=/tmp/pfqsa"]
    args += mount(ROOT / "assemble.py", "/src/assemble.py")
    for sub in ("overlay", "checks", "config"):
        args += mount(ROOT / sub, "/src/" + sub)
    args += mount(UP / "files/kernels/pf-qsa", "/k")
    args += mount(UP, "/upstream") + mount(MODEL / TARGET, "/target") + mount(dest, "/out", True)
    run(args + [IMAGE, "-IB", "/src/assemble.py"])
    files = {str(f.relative_to(dest)): digest(f) for f in dest.rglob("*") if f.is_file()}
    (dest / "lock.json").write_text(json.dumps({"inputs": before, "files": files}, indent=2))
    dest.rename(ART)
    run(api_command(True))
    print("Ready for a local rank")


def network(rank):
    require(rank in (0, 1), "Unknown rank")
    master = ipaddress.IPv4Address(os.environ["KSTEP_MASTER"])
    local = ipaddress.IPv4Address(os.environ["KSTEP_IP"])
    for addr in (master, local):
        require(addr.is_private and not (addr.is_loopback or addr.is_multicast or addr.is_unspecified or addr.is_reserved),
                "Use a private IPv4 address on the trusted interconnect")
    require((local == master) == (rank == 0), "Rank 0 must own the master address")
    port = os.environ["KSTEP_IFACE"]
    hca = os.environ["KSTEP_HCA"].lstrip("=")
    require(port and hca, "Choose the interconnect and HCA ports")
    env = {**ENGINE["env"], "GX_RANK": str(rank), "VLLM_HOST_IP": str(local),
           "GLOO_SOCKET_IFNAME": port, "NCCL_SOCKET_IFNAME": "=" + port,
           "NCCL_IB_HCA": "=" + hca, "NCCL_IB_GID_INDEX": str(int(os.environ["KSTEP_GID_INDEX"]))}
    flags = [{"{RANK}": str(rank), "{MASTER_IP}": str(master)}.get(v, v) for v in ENGINE["flags"]]
    if rank == 1:
        flags.append("--headless")
    require(flags[flags.index("--max-num-seqs")+1] == "16", "Only C16 is supported")
    return env, flags


def engine_command(rank):
    env, flags = network(rank)
    verify_upstream(UP)
    lock = read(ART / "lock.json")
    require(lock["inputs"] == dict(fingerprints()), "Input metadata changed. Verify and rebuild.")
    for key, sha in lock["files"].items():
        check(path_at(ART, key), sha)
    cache, scratch = DATA / "cache", DATA / "scratch"
    for path in (cache, cache / "home", scratch / "private", scratch / "public"):
        path.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(UP / "files/mbx-smooth.json", cache / "mbx-smooth.json")
    args = docker() + ["--name", "kstep-c16-r" + str(rank), "--network=host",
                       "--gpus=all", "--shm-size=8g", "--pids-limit=1536", "--workdir=/scratch",
                       "--ulimit", "stack=67108864", "--ulimit", "memlock=-1:-1",
                       "--cpuset-cpus", os.environ.get("KSTEP_CPUS", "5-9,15-19")]
    for dev in os.environ.get("KSTEP_RDMA", "uverbs0,uverbs1,rdma_cm").split(","):
        require(dev == "rdma_cm" or (dev.startswith("uverbs") and dev[6:].isdigit()), "Unexpected RDMA device")
        args += ["--device", "/dev/infiniband/" + dev]
    for k, v in env.items():
        args += ["--env", k + "=" + v]
    mounts = {
        "/pfk": ART / "pfk", "/opt/ko-policy": CFG, "/opt/langfix_v4.pt": DATA / "langfix_v4.pt",
        "/draftvocab/hot.pt": ART / "enko57344.pt", "/recipe/files": UP / "files",
        "/bench": ART / "checks", "/configs": CFG, "/overlay.json": PLAN / "runtime.json",
        "/models/" + TARGET: MODEL / TARGET, "/models/" + DRAFT: MODEL / DRAFT,
        "/spark-weights": MODEL / "spark-weights",
    }
    for path, row in read(PLAN / "manifest.json").items():
        p = check(path_at(ART / "engine", path), row["expected"])
        mounts[ENGINE["overlay_root"] + "/" + path] = p
    require(len(mounts) == 56, "Mount count changed")
    for target, path in mounts.items():
        args += mount(path, target)
    args += mount(cache, "/cache", True) + mount(scratch, "/scratch", True)
    return args + ["--entrypoint", "vllm", IMAGE] + flags


def api_command(test=False):
    args = cpu() + ["--memory=2g", "--tmpfs", "/tmp:mode=1777,size=128m"]
    args += ["--network=none"] if test else ["--network=host", "--name", "kstep-c16-api"]
    for key, value in read(CFG / "gateway.json").items():
        args += ["--env", f"{key}={value}"]
    args += mount(ROOT / "adapter", "/adapter") + mount(ROOT / "adapter/bench", "/bench")
    args += mount(CFG, "/configs") + mount(CFG, "/spec")
    return args + [IMAGE, "-IB", "/adapter/gateway.py"] + (["--selftest"] if test else [])


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "prepare", "preflight", "plan", "serve", "api"))
    p.add_argument("--rank", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.action == "fetch":
        return fetch()
    if args.action == "prepare":
        return prepare()
    verify_image()
    if args.action == "preflight":
        return run(api_command(True))
    if args.action == "api":
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:18059/v1/models", timeout=5) as resp:
            models = json.load(resp)["data"]
        require(len(models) == 1 and models[0]["id"] == "dgx-local" and models[0]["max_model_len"] == 262144,
                "Local rank 0 backend did not match")
        return run(api_command())
    command = engine_command(args.rank)
    if args.action == "plan":
        print(shlex.join(command))
    else:
        run(command)


if __name__ == "__main__":
    main()
