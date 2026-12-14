#!/usr/bin/env python3
"""A replacements' folder with this tree's LARP_SHADOW_HISTORY builds of the four distant sun shadow programs
(shaders/replace/shadow_history.hlsli), all else as in the folder it is made from.

  python -I tools/shadow-history/build.py --from <a shader-replace folder> --to <new folder> [--jobs 3]
      [--near-hit <tools/near-hit/build.py>]   for a folder whose sun shadow rays end at the nearest hit

First each program is compiled without the define and must equal the folder's file byte for byte: so the folder's
programs are this tree's, and the include changes nothing where the switch is off. A difference stops the script.
The flags are apps/larp/build.rs's. LARP_SHADER_REPLACE=<new folder> LARP_SHADOW_HISTORY=careful|strong runs it.
"""
import argparse, concurrent.futures as cf, importlib.util, os, shutil, subprocess, sys, tempfile

PROGRAMS = ("17829ac71aab4e8d", "afeea48bbb9913ad", "a1b20bc47e3c9597", "e8c962358d862e3f")
MODES = {"shadow-history": 1, "shadow-history-strong": 2}
HEAPS = {"": None, "heap-2097152": 2097152}  # (none: the include's own size)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--from", dest="src", required=True)
    a.add_argument("--to", required=True)
    a.add_argument("--near-hit")
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = a.parse_args()
    shaders = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "shaders")
    if os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    sources, tmp = shaders, None
    if o.near_hit:
        spec = importlib.util.spec_from_file_location("near_hit_build", o.near_hit)
        sys.dont_write_bytecode = True
        near = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(near)
        sources = tmp = tempfile.mkdtemp(prefix="shadow-history-")
        for d in ("replace", "replace-rq"):
            os.makedirs(os.path.join(tmp, d))
            for h in PROGRAMS:
                with open(os.path.join(shaders, d, f"{h}.compute.hlsl"), encoding="utf-8", newline="") as f:
                    text, sites = near.near_hit(f.read(), f"{d}/{h}", *near.DISTANT[h], None)
                with open(os.path.join(tmp, d, f"{h}.compute.hlsl"), "w", encoding="utf-8", newline="") as f:
                    f.write(text)
                print(f"{d}/{h}: {len(sites)} queries end at the nearest hit")

    def compiled(h, rq, heap, mode, to):
        args = [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Gis", "-Qstrip_reflect", "-Qstrip_debug"]
        if rq:
            args += ["-enable-16bit-types", "-I", os.path.join(shaders, "replace-rq")]
        args += ["-I", os.path.join(shaders, "replace")]
        if heap:
            args.append(f"-DLARP_VIEW_HEAP_SIZE={heap}u")
        if mode:
            args.append(f"-DLARP_SHADOW_HISTORY={mode}")
        source = os.path.join(sources, "replace-rq" if rq else "replace", f"{h}.compute.hlsl")
        r = subprocess.run(args + [source, "-Fo", to], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            raise SystemExit(f"{h} rq={rq} heap={heap} mode={mode}: {r.stderr[:2000]}")
        with open(to, "rb") as f:
            return f.read()

    part = o.to + ".part"
    shutil.copytree(o.src, part)
    try:
        def off(w):
            h, rq, sub = w
            name = os.path.join("rq" if rq else "", sub, f"{h}.compute.dxil")
            with open(os.path.join(part, name), "rb") as f:
                was = f.read()
            to = os.path.join(part, name + ".off")
            same = compiled(h, rq, HEAPS[sub], 0, to) == was
            os.remove(to)
            return name, same

        def on(w):
            h, rq, folder, sub = w
            name = os.path.join("rq" if rq else "", folder, sub, f"{h}.compute.dxil")
            os.makedirs(os.path.dirname(os.path.join(part, name)), exist_ok=True)
            return name, len(compiled(h, rq, HEAPS[sub], MODES[folder], os.path.join(part, name)))

        with cf.ThreadPoolExecutor(o.jobs) as pool:
            ok = True
            for name, same in pool.map(off, [(h, rq, s) for h in PROGRAMS for rq in (True, False) for s in HEAPS]):
                print(f"without the define {name}: {'the same bytes' if same else 'DIFFERENT'}")
                ok &= same
            if not ok:
                raise SystemExit("the folder's programs are not this tree's: nothing made")
            for name, size in pool.map(on, [(h, rq, m, s) for h in PROGRAMS for rq in (True, False) for m in MODES for s in HEAPS]):
                print(f"made {name}: {size} bytes")
        os.rename(part, o.to)
    finally:
        if os.path.exists(part):
            shutil.rmtree(part)
        if tmp:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
