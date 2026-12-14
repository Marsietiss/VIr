#!/usr/bin/env python3
"""A replacements' folder whose programs take from the wave what the console's 64-lane wave gives them.

  python -I tools/console-wave/build.py --from <a shader-replace folder> --to <new folder> --tile --first-lane --left-lane

--tile: LARP_TILE_64, the tile's minimum, sums and tests of 4e816e1ef600ddcf and 07c93bfb77fecebb over the console
wave's 64 lanes, not over each half of 32 (shaders/replace/tile_wave.hlsli).
--first-lane: LARP_FIRST_LANE_UV, the places of the UVs that 96ccb14ef981fd85, 0e64f14fae060d04 and caf96a3229145fa6
read from their wave's first lane. The host's lanes that are in the body together are not the console's for certain.
--left-lane: LARP_LEFT_LANE, what f656e96a62bb116b reads of a quad's lane that has left the shader: its register as it
was then, the pixel's place on the screen. A host read of such a lane is undefined (it gave 0).

Copies the folder and compiles these programs again (default builds, `rq/`, both heap
sizes, `loads3765/`). First each is
compiled with the switch off and must equal the folder's file byte for byte; any difference stops the script.
LARP_SHADER_REPLACE=<new folder> runs it.
The `noise-*/` builds (LARP_RT_NOISE_SHUFFLE) are left as they are: run the folder without that switch.
"""
import argparse, os, shutil, subprocess, sys, tempfile

TILE = {"4e816e1ef600ddcf", "07c93bfb77fecebb"}
FIRST = {"96ccb14ef981fd85", "0e64f14fae060d04", "caf96a3229145fa6"}
LEFT = {"f656e96a62bb116b"}
# caf96a3229145fa6's default build asks no host query: the switch is in its `rq/` source alone.
RQ_ONLY = {"caf96a3229145fa6"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--tile", action="store_true")
    p.add_argument("--first-lane", action="store_true")
    p.add_argument("--left-lane", action="store_true")
    p.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = p.parse_args()
    shaders = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "shaders")
    if not (o.tile or o.first_lane or o.left_lane):
        raise SystemExit("--tile, --first-lane, --left-lane or more of them")
    if os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    switch = {h: "LARP_TILE_64" for h in TILE if o.tile} | {h: "LARP_FIRST_LANE_UV" for h in FIRST if o.first_lane}
    switch |= {h: "LARP_LEFT_LANE" for h in LEFT if o.left_lane}
    made, bad, seen, left = {}, 0, set(), 0
    with tempfile.TemporaryDirectory(prefix="console-wave-") as tmp:
        def build(h, d, heap, defines):
            to = os.path.join(tmp, "x.dxil")
            args = [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug",
                    "-Gis", "-I", os.path.join(shaders, d)]
            if d == "replace-rq":
                args += ["-enable-16bit-types", "-I", os.path.join(shaders, "replace")]
            args += [f"-DLARP_VIEW_HEAP_SIZE={heap}u"] + [f"-D{x}" for x in defines]
            r = subprocess.run(args + [os.path.join(shaders, d, f"{h}.compute.hlsl"), "-Fo", to], capture_output=True, text=True,
                               creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
            if r.returncode:
                raise SystemExit(f"{d}/{h}: {r.stderr[:1500]}")
            with open(to, "rb") as f:
                return f.read()

        for at, _, names in os.walk(o.src):
            parts = [x for x in os.path.relpath(at, o.src).replace("\\", "/").split("/") if x != "."]
            for name in sorted(names):
                h = name.split(".")[0]
                if h not in switch or not name.endswith(".compute.dxil"):
                    continue
                d, rest = ("replace-rq", parts[1:]) if parts[:1] == ["rq"] else ("replace", list(parts))
                if d == "replace" and h in RQ_ONLY:
                    continue
                heap = 1000000
                if rest[-1:] == ["heap-2097152"]:
                    heap, rest = 2097152, rest[:-1]
                rel = os.path.join(*parts, name)
                if any(x.startswith("noise-") for x in rest):
                    left += 1
                    continue
                if rest not in ([], ["loads3765"]):
                    raise SystemExit(f"{rel}: a build this script does not know")
                defines = ["LARP_SHADOW_LOADS=1"] if rest else []
                with open(os.path.join(o.src, rel), "rb") as f:
                    shipped = f.read()
                seen.add(h)
                if build(h, d, heap, defines) != shipped:
                    print(f"{rel}: FAILED: the source with the switch off does not give the folder's file")
                    bad += 1
                    continue
                new = build(h, d, heap, defines + [f"{switch[h]}=1"])
                if new == shipped:
                    print(f"{rel}: FAILED: the switch changes nothing")
                    bad += 1
                    continue
                made[rel] = new
                print(f"{rel}: off the same, changed, {len(shipped)} -> {len(new)} bytes")
    if seen != set(switch):
        raise SystemExit(f"not in the folder: {sorted(set(switch) - seen)}")
    if bad:
        raise SystemExit(f"{bad} failed; nothing written")
    shutil.copytree(o.src, o.to)
    for rel, new in made.items():
        with open(os.path.join(o.to, rel), "wb") as f:
            f.write(new)
    if left:
        print(f"left as they are: {left} builds in noise-* folders (LARP_RT_NOISE_SHUFFLE picks them)")
    print(f"{len(made)} files changed; written to {o.to}")


if __name__ == "__main__":
    main()
