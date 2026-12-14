#!/usr/bin/env python3
"""A replacements' folder whose reflection traces are built from the corrected sources of this tree.

  python -I tools/trace-fixes/build.py --from <a shader-replace folder> --to <new folder> [--jobs 3]

What was wrong in the folders built before, and is right in shaders/replace and shaders/replace-rq now:

- all of PROGRAMS: the hit distance image (+0x240 of table 5, two channels) got the distance in both channels. The
  console loads channels 2 to 4 (image_load dmask:0xe) and stores them back beside it; the title's reflection filter
  63381c3250b287fa weighs a ray by one over the second.
- LANES: the two binned programs read a ray's cut-out coordinates from a buffer whose heap index was not marked as
  different from lane to lane (found by tools/lane-index, whose change this is).

The control: every build in the folder of these programs is first made again from the source with the corrections
undone (the second one only where the folder is from before it: the script says which) and must equal the folder's file byte for byte; any difference stops the script with nothing written. So the new
folder differs from the old by the corrections alone. The builds in `rq/rt-counts/` are not strict (-Gis) in every
folder: each is compared with and without, and made as it was. The flags are apps/larp/build.rs's plus -Gis.
LARP_SHADER_REPLACE=<new folder> runs it.
"""
import argparse, concurrent.futures as cf, os, re, shutil, subprocess, sys, tempfile

PROGRAMS = ["08e50a381bf0a55d", "0fa0a1fcb90a8d21", "381ef16494cc782d", "41d9434155880e8a", "8e5d070d8d4793ea"]
LANES = {"08e50a381bf0a55d": ("_10208", "_4381"), "0fa0a1fcb90a8d21": ("_10394", "_4557")}
READS = 13


def undone(text, h, where, lanes):
    """The source as the folders before were built from; with `lanes`, as before tools/lane-index too."""
    text, n = re.subn(r"(\[uint2\(_\d+, _\d+\)\])\.yzw\);", r"\1.xxxx.yzw).x;", text)
    if n != 1:
        raise SystemExit(f"{where}: {n} stores that keep three channels, 1 expected")
    for name in LANES.get(h, ()) if lanes else ():
        text, n = re.subn(rf"heap_ByteAddressBuffer\(NonUniformResourceIndex\({name}\)\)", f"heap_ByteAddressBuffer({name})", text)
        if n != READS:
            raise SystemExit(f"{where}: {n} marked reads of {name}, {READS} expected")
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = p.parse_args()
    if os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    shaders = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "shaders")
    tmp = tempfile.mkdtemp(prefix="trace-fixes-")
    for d in ("replace", "replace-rq"):
        for h in PROGRAMS:
            with open(os.path.join(shaders, d, f"{h}.compute.hlsl"), encoding="utf-8", newline="") as f:
                now = f.read()
            for lanes in (False, True):
                os.makedirs(os.path.join(tmp, f"{d}-{lanes}"), exist_ok=True)
                with open(os.path.join(tmp, f"{d}-{lanes}", f"{h}.compute.hlsl"), "w", encoding="utf-8", newline="") as f:
                    f.write(undone(now, h, f"{d}/{h}", lanes))

    def compiled(source, group, heap, to, strict):
        args = [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"] + ["-Gis"] * strict
        if group:
            args += ["-enable-16bit-types", "-I", os.path.join(shaders, "replace-rq")]
        args += ["-I", os.path.join(shaders, "replace"), f"-DLARP_VIEW_HEAP_SIZE={heap}u"]
        if group == "rq/rt-counts":
            args.append("-DLARP_RT_COUNTS")
        r = subprocess.run(args + [source, "-Fo", to], capture_output=True, text=True, creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            raise RuntimeError(r.stderr[:1500])
        with open(to, "rb") as f:
            return f.read()

    def one(w):
        rel, h, group, heap = w
        with open(os.path.join(o.src, rel), "rb") as f:
            shipped = f.read()
        part, d = os.path.join(tmp, rel.replace(os.sep, "-")), "replace-rq" if group else "replace"
        try:
            ways = [(s, l) for s in ((True, False) if group == "rq/rt-counts" else (True,)) for l in ((False, True) if h in LANES else (False,))]
            for strict, lanes in ways:
                if compiled(os.path.join(tmp, f"{d}-{lanes}", f"{h}.compute.hlsl"), group, heap, part, strict) == shipped:
                    break
            else:
                return rel, None, "FAILED: the source with the corrections undone does not give the folder's file"
            new = compiled(os.path.join(shaders, d, f"{h}.compute.hlsl"), group, heap, part, strict)
        except RuntimeError as e:
            return rel, None, f"FAILED: {e}"
        if new == shipped:
            return rel, None, "FAILED: the corrections change nothing"
        had = f", {'without' if lanes else 'with'} the lanes' index before" if h in LANES else ""
        return rel, new, f"control the same{'' if strict else ' (not strict)'}{had}, changed, {len(shipped)} -> {len(new)} bytes"

    work = []
    for at, _, names in os.walk(o.src):
        parts = [x for x in os.path.relpath(at, o.src).replace("\\", "/").split("/") if x != "."]
        heap = 1000000
        if parts[-1:] == ["heap-2097152"]:
            heap, parts = 2097152, parts[:-1]
        for name in names:
            if name.split(".")[0] in PROGRAMS and name.endswith(".compute.dxil"):
                if "/".join(parts) not in ("", "rq", "rq/rt-counts"):
                    raise SystemExit(f"{at}: a folder this script does not know")
                work.append((os.path.relpath(os.path.join(at, name), o.src), name.split(".")[0], "/".join(parts), heap))
    with cf.ThreadPoolExecutor(o.jobs) as ex:
        said = list(ex.map(one, sorted(work)))
    for rel, _, s in said:
        print(f"{rel}: {s}")
    bad = sum(new is None for _, new, _ in said)
    if said and not bad:
        shutil.copytree(o.src, o.to)
        for rel, new, _ in said:
            with open(os.path.join(o.to, rel), "wb") as f:
                f.write(new)
    shutil.rmtree(tmp)
    print(f"{len(said) - bad} files changed, {bad} failed" + ("; nothing written" if bad or not said else f"; written to {o.to}"))
    sys.exit(bool(bad or not said))


if __name__ == "__main__":
    main()
