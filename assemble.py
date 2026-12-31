"""Build the KStep overlay from locally acquired sources, without changing them."""
import argparse
import base64
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "overlay"
CFG = ROOT / "config"


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path, wanted):
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), f"Missing regular file {p}")
    require(digest(p) == wanted, f"Unexpected SHA-256 for {p}")
    return p


def path_at(base, name):
    p = Path(base) / name
    require(p.resolve().is_relative_to(Path(base).resolve()), f"Invalid path {p}")
    return p


def verify_upstream(root):
    for path, sha in read(CFG / "upstream.json").items():
        check(path_at(root, path), sha)


def materialize(image, upstream, dest):
    """Only literal additions travel in this repo. The other lines come from checked inputs."""
    verify_upstream(upstream)
    manifest = read(PLAN / "manifest.json")
    expected = {f["file"]: f["sha"] for f in read(PLAN / "runtime.json")["files"]}
    require(len(manifest) == 45 and set(expected) == set(manifest), "Incomplete plan")
    for name, row in manifest.items():
        output = path_at(dest, name)
        output.parent.mkdir(exist_ok=True, parents=True)
        require(not output.is_symlink(), "Unsafe output path")
        kind = row["source"]
        root = {"local": PLAN / "new", "image": image, "upstream": upstream / "files/modules"}[kind]
        src = check(path_at(root, name), row.get("source_sha256", row["expected"]))
        if "edits_sha256" not in row:
            shutil.copyfile(src, output)
        else:
            edits = read(check(path_at(PLAN / "edits", name + ".json"), row["edits_sha256"]))
            require(edits["target"] == name and edits["change_notice"], "Missing change notice")
            lines = src.read_text().splitlines(True)
            diff = []
            if "diff_sha256" in row:
                patch = check(path_at(upstream / "files/edits", name + ".diff"), row["diff_sha256"])
                diff = patch.read_text().splitlines(True)

            def line(item):
                if isinstance(item, str):
                    return item
                op, i = item[:2]
                if op == "base":
                    return lines[i]
                if op == "indent":
                    return item[2] + lines[i].lstrip()
                require(op == "diff" and diff[i].startswith("+"), "Invalid upstream reference")
                return diff[i][1:]

            pos, contents = 0, []
            for start, stop, added in edits["steps"]:
                require(pos <= start <= stop <= len(lines), "Malformed edit")
                contents.extend(lines[pos:start])
                contents.extend(line(s) for s in added)
                pos = stop
            output.write_text("".join(contents + lines[pos:]))
            output.with_name(output.name + ".changes").write_text(edits["change_notice"] + "\n")
        check(output, expected[name])
        if name.endswith(".py"):
            compile(output.read_bytes(), name, "exec")
    print(f"Verified {len(manifest)} engine files")


def vocabulary(target, upstream, dest):
    import torch
    vocab = read(CFG / "vocabulary.json")
    model = check(target / "tiktoken.model", read(CFG / "weights.json")["models/Qwen4-35B-A3B-NVFP4/tiktoken.model"])
    table = {int(i): base64.b64decode(t) for t, i in
             (line.split() for line in model.read_bytes().splitlines() if line)}
    name = "files/data/hot49152_mix.pt"
    original = check(upstream / name, read(CFG / "upstream.json")[name])
    ids = torch.load(original, map_location="cpu", weights_only=True)
    require(ids.dtype == torch.int64 and tuple(ids.shape) == (49152,), "Base vocabulary changed")
    mask = bytearray(248320)
    pattern = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\u0400-\u052f\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f]")
    chosen = set(ids.tolist()) | set(vocab["supplement"])
    for i, raw in table.items():
        text = raw.decode("utf8", "ignore")
        if re.search("[가-힣]", text):
            chosen.add(i)
        mask[i] = int(bool(pattern.search(text)))
    available = sorted(i for i, raw in table.items() if i not in chosen and re.fullmatch(rb" ?[A-Za-z]+", raw))
    chosen.update(available[:57344-len(chosen)])
    final = sorted(chosen)
    require(len(final) == 57344 and 0 <= min(final) < max(final) < len(mask), "Invalid IDs")
    require(hashlib.sha256(struct.pack("<57344q", *final)).hexdigest() == vocab["packed_id_sha256"], "Token ID mismatch")
    require(hashlib.sha256(mask).hexdigest() == vocab["mask_sha256"], "Script mask mismatch")
    torch.save(torch.tensor(final, dtype=torch.int64), dest / "enko57344.pt")
    (dest / "checks/script.tbl").write_bytes(mask)
    print("Verified 57,344 proposal IDs and 248,320 script flags")


def kernels(upstream, output):
    import sys
    source = Path("/k")
    for rel, sha in read(CFG / "upstream.json").items():
        if rel.startswith("files/kernels/pf-qsa/"):
            check(path_at(source, rel.removeprefix("files/kernels/pf-qsa/")), sha)
    sys.path.insert(0, str(source))
    import pfqsa
    target = output / "pfk/pf-qsa"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pfqsa.build(), target / "libpfqsa.so")
    g4 = pfqsa.build(units=pfqsa.UNITS_G4, deps=pfqsa.DEPS_G4, name="libpfqsa_g4.so")
    shutil.copyfile(g4, target / "libpfqsa_g4.so")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, default=Path(read(CFG / "engine.json")["overlay_root"]))
    p.add_argument("--upstream", type=Path, default=Path("/upstream"))
    p.add_argument("--out", type=Path, default=Path("/out"))
    p.add_argument("--target", type=Path, default=Path("/target"))
    p.add_argument("--overlay-only", action="store_true")
    p.add_argument("--skip-kernels", action="store_true")
    args = p.parse_args()
    require(not args.out.resolve().is_relative_to(args.image.resolve()), "Output must be outside source image")
    require(not args.image.resolve().is_relative_to(args.out.resolve()), "Image must be outside output")
    materialize(args.image, args.upstream, args.out / "engine")
    if not args.overlay_only:
        shutil.copytree(ROOT / "checks", args.out / "checks", dirs_exist_ok=True)
        vocabulary(args.target, args.upstream, args.out)
        if not args.skip_kernels:
            kernels(args.upstream, args.out)
