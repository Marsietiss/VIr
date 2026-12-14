#!/usr/bin/env python3
"""A replacements' folder whose two binned reflection programs read each ray's cut-out coordinates from its own buffer.

  python -I tools/lane-index/build.py --from <a shader-replace folder> --to <new folder> [--jobs 3]
  python -I tools/lane-index/build.py --sources <new folder>      the changed sources only, nothing compiled

In 08e50a381bf0a55d and 0fa0a1fcb90a8d21 the candidate bodies of sites 1 and 2 take the UV buffer from the lane's own
record (+16), but index the heap with it as if the whole wave had one buffer: NonUniformResourceIndex is missing. The
console's lanes there stand in one instance and it reads the first lane's buffer; the host's lanes stand at candidates
of their own. D3D12 leaves what such a read returns open, so the cut-out test of a ray may use another ray's leaf
coordinates. Their siblings (381ef16494cc782d, 8e5d070d8d4793ea, 41d9434155880e8a, 6d7fe7745ab9c6d8) mark the index.
Here these two do as well; nothing else changes.

Copies the folder, then compiles every build in it of the two programs again (default, `rq/`, `rq/rt-counts/`, both
heap sizes). First each is compiled from the unchanged source and must equal the folder's file byte for byte; any
difference stops the script (the diagnostics builds, `rq/rt-counts/`, are not strict in every folder: each is compared
with and without -Gis and made again as it was). A folder built from other sources (tools/near-first/build.py --sources <dir>) goes with
--rq-sources <dir> --include <tools/near-first>: those take the place of shaders/replace-rq for the builds in `rq/`.
The flags are apps/larp/build.rs's plus -Gis. LARP_SHADER_REPLACE=<new folder> runs it.
"""
import argparse, concurrent.futures as cf, os, re, shutil, subprocess, sys, tempfile

# The programs: the names of the two sites' buffers, and how many reads of each.
PROGRAMS = {
    "08e50a381bf0a55d": ("_10208", "_4381"),
    "0fa0a1fcb90a8d21": ("_10394", "_4557"),
}
READS = 13


def lane_index(text, where, names):
    if all(f"NonUniformResourceIndex({name})" in text for name in names):
        raise SystemExit(f"{where}: this tree's sources hold the correction already; tools/trace-fixes/build.py makes the folder")
    for name in names:
        made = re.findall(rf"\buint {name} = min\((_\d+), NULL_SLOT\);", text)
        if len(made) != 1:
            raise SystemExit(f"{where}: {name} is made {len(made)} times")
        slot = re.findall(rf"\buint {made[0]} = min\(\((_\d+) >> 5u\), TITLE_LIMIT\);", text)
        if len(slot) != 1:
            raise SystemExit(f"{where}: {made[0]} is not a descriptor's slot")
        text, n = re.subn(rf"\bheap_ByteAddressBuffer\({name}\)", f"heap_ByteAddressBuffer(NonUniformResourceIndex({name}))", text)
        if n != READS:
            raise SystemExit(f"{where}: {n} reads of {name}, {READS} expected")
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src")
    p.add_argument("--to")
    p.add_argument("--sources")
    p.add_argument("--rq-sources", help="the sources the folder's `rq/` builds were made from, if not shaders/replace-rq")
    p.add_argument("--include", action="append", default=[])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    shaders = os.path.join(root, "shaders")
    if bool(o.sources) == bool(o.src and o.to):
        raise SystemExit("either --sources, or --from and --to")
    if o.to and os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    tmp = o.sources or tempfile.mkdtemp(prefix="lane-index-")
    # rt-counts builds come from shaders/replace-rq itself, whatever the `rq/` ones come from.
    groups = {"replace": os.path.join(shaders, "replace"), "counts": os.path.join(shaders, "replace-rq"),
              "rq": o.rq_sources or os.path.join(shaders, "replace-rq")}
    for g, at in groups.items():
        os.makedirs(os.path.join(tmp, g), exist_ok=True)
        for h, names in PROGRAMS.items():
            with open(os.path.join(at, f"{h}.compute.hlsl"), encoding="utf-8", newline="") as f:
                t = lane_index(f.read(), f"{g}/{h}", names)
            with open(os.path.join(tmp, g, f"{h}.compute.hlsl"), "w", encoding="utf-8", newline="") as f:
                f.write(t)
    if o.sources:
        return

    def compile_to(source, group, heap, to, strict=True):
        args = [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"] + ["-Gis"] * strict
        for i in o.include if group == "rq" else []:
            args += ["-I", i]
        if group == "replace":
            args += ["-I", os.path.join(shaders, "replace")]
        else:
            args += ["-enable-16bit-types", "-I", os.path.join(shaders, "replace-rq"), "-I", os.path.join(shaders, "replace")]
        if group == "counts":
            args.append("-DLARP_RT_COUNTS")
        r = subprocess.run(args + [f"-DLARP_VIEW_HEAP_SIZE={heap}u", source, "-Fo", to], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            raise RuntimeError(r.stderr[:1500])
        with open(to, "rb") as f:
            return f.read()

    def one(w):
        rel, h, group, heap = w
        with open(os.path.join(o.src, rel), "rb") as f:
            shipped = f.read()
        part = os.path.join(tmp, rel.replace(os.sep, "-"))
        try:
            for strict in (True, False) if group == "counts" else (True,):
                if compile_to(os.path.join(groups[group], f"{h}.compute.hlsl"), group, heap, part, strict) == shipped:
                    break
            else:
                return rel, None, "FAILED: the unchanged source does not give the folder's file"
            new = compile_to(os.path.join(tmp, group, f"{h}.compute.hlsl"), group, heap, part, strict)
        except RuntimeError as e:
            return rel, None, f"FAILED: {e}"
        if new == shipped:
            return rel, None, "FAILED: the change changes nothing"
        return rel, new, f"control the same{'' if strict else ' (not strict)'}, changed, {len(shipped)} -> {len(new)} bytes"

    kinds = {"": "replace", "rq": "rq", "rq/rt-counts": "counts"}
    work = []
    for at, _, names in os.walk(o.src):
        parts = [x for x in os.path.relpath(at, o.src).replace("\\", "/").split("/") if x != "."]
        heap = 1000000
        if parts[-1:] == ["heap-2097152"]:
            heap, parts = 2097152, parts[:-1]
        for name in names:
            h = name.split(".")[0]
            if h in PROGRAMS and name.endswith(".compute.dxil"):
                if "/".join(parts) not in kinds:
                    raise SystemExit(f"{at}: a folder this script does not know")
                work.append((os.path.relpath(os.path.join(at, name), o.src), h, kinds["/".join(parts)], heap))
    with cf.ThreadPoolExecutor(o.jobs) as ex:
        said = list(ex.map(one, sorted(work)))
    for rel, _, s in said:
        print(f"{rel}: {s}")
    bad = sum(new is None for _, new, _ in said)
    if not bad and said:
        shutil.copytree(o.src, o.to)
        for rel, new, _ in said:
            with open(os.path.join(o.to, rel), "wb") as f:
                f.write(new)
    shutil.rmtree(tmp)
    print(f"{len(said) - bad} files changed, {bad} failed" + ("; nothing written" if bad or not said else f"; written to {o.to}"))
    sys.exit(bool(bad or not said))


if __name__ == "__main__":
    main()
