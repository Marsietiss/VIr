#!/usr/bin/env python3
"""A replacements' folder whose sun shadow rays take the nearest accepted hit, not any accepted hit.

  python -I tools/near-hit/build.py --from <a shader-replace folder> --to <new folder> [--jobs 3] [--only record|light]
  python -I tools/near-hit/build.py --local --from <a folder, also one this script made> --to <new folder>
  python -I tools/near-hit/build.py --lights --from <a folder, also one this script made> --to <new folder>
  python -I tools/near-hit/build.py --sources <new folder>      the changed sources only, nothing compiled

The title's shadow walks end at the first hit they accept, and they visit the boxes nearest first (the sort bit of the
structure descriptor each builds). After the walk these programs read WHERE that hit is or WHICH record it has:
- the distant sun shadow's far ray: the light is 1 for a hit within 140 of the camera, 0 beyond 200, a ramp between;
- its near ray: a hit whose record says it moved this frame by more than a limit ends the pixel's history;
- RTShadowTrace32*: the record of the hit decides whether the ray goes on behind it.
A host query with ACCEPT_FIRST_HIT may end at any accepted hit, so where a ray crosses two casters the host picks. Here
those queries end at the nearest one. A query of which only "hit or not" is read is left as it is.
--local: the same for two programs of the local lights instead (LOCAL): the distant lights' shadow, which reads the
hit's record, and the checkerboard shadow rays, which read its distance.
--lights: the same for the lights' shadow rays (LIGHTS): TraceShadowRays_Fullres, which reads the distance, and the five
CS_TraceShadowRays, which read the distance, the place in the triangle and the record (their query is in
trace_shadow_rays.hlsli); their `loads3765/` builds (LARP_CUT_SHADOW_LOADS=1) are made again too.
Not the title's own order where boxes overlap: there its walk can accept a hit that is not the nearest.

Copies the folder, then compiles every build in it of PROGRAMS again (the default builds, `rq/`, both heap sizes,
`shadow-history*/`). First each is compiled from the unchanged source and must equal the folder's file byte for byte;
any difference stops the script. The flags are apps/larp/build.rs's plus -Gis. LARP_SHADER_REPLACE=<new folder> runs it.
"""
import argparse, concurrent.futures as cf, os, re, shutil, subprocess, sys, tempfile

# The programs: their number of queries, and those of which only "hit or not" is read (from 0, in the source's order).
DISTANT = {
    "17829ac71aab4e8d": (2, ()),
    "afeea48bbb9913ad": (3, (0,)),
    "a1b20bc47e3c9597": (4, ()),
    "e8c962358d862e3f": (5, (0,)),
}
# In DISTANT the queries left come in turn: near structure (its record is read), far structure (its distance is).
NEAR_SUN = {
    "1250dc0656b3c091": 36, "221925bf9ed4e06e": 6, "22f3f0f74693bff9": 6, "43ce3255529b200a": 12,
    "534b3645dd344ab2": 12, "693d1d787d4a22eb": 18, "7ec122fc9eedf367": 18, "813783478ebb80e6": 12,
    "881646f629ed5b13": 4, "9701445db7a7e2f9": 2, "9ad3577822ed8af2": 6, "a41f0b553a07e79d": 12,
    "a96bb7e19625fc8d": 4, "b1e1f8b58b12a8bb": 4, "c2d3fdeffa839418": 12, "d50c03da6d935d87": 6,
    "e9c39e7efe3c508d": 12, "f656e96a62bb116b": 2, "fb515ca95d694c18": 36, "ffd9788ba9fec033": 36,
}
LOCAL = {
    "b0f711280e298008": (4, ()),
    "559d9f0184e15fe3": (1, ()),
}
LIGHTS = ("4e816e1ef600ddcf", "07c93bfb77fecebb", "96ccb14ef981fd85", "0e64f14fae060d04", "002e93a6cc2aa355", "dbdbf36298727135")
SHARED = "trace_shadow_rays.hlsli"
# The folders of --lights and what each is compiled with (apps/larp/build.rs LOADS_DEFINES).
SWITCHED = {
    "loads3765": ["LARP_SHADOW_LOADS=1"],
}
ACCEPT = "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH"
HISTORY = {"": None, "shadow-history": 1, "shadow-history-strong": 2}


def bare(line):
    return re.sub(r"//.*", "", line)


def near_hit(text, where, count, skip, only, planted=False):
    """The source with its queries ending at the nearest accepted hit, and the lines of the queries changed."""
    L = text.split("\n")
    asked = [i for i, l in enumerate(L) if re.search(r"\bRayQuery<", bare(l))]
    if len(asked) != count:
        raise SystemExit(f"{where}: {len(asked)} queries, {count} expected")
    sites = []
    for n, i in enumerate(asked):
        if n in skip:
            continue
        if only and ("record", "light")[(n - len(skip)) % 2] != only:
            continue
        here = f"{where}:{i + 1}"
        q = re.match(r"\s*RayQuery<([A-Z_| ]+)> (\w+);\s*$", bare(L[i]))
        if not q or q.group(1).split(" | ").count(ACCEPT) != 1:
            raise SystemExit(f"{here}: not an accept-first query")
        kept = [f for f in q.group(1).split(" | ") if f != ACCEPT]
        L[i] = L[i].replace(q.group(1), " | ".join(kept) or "RAY_FLAG_NONE", 1)
        name = q.group(2)
        end = asked[n + 1] if n + 1 < len(asked) else len(L)
        cast = [k for k in range(i, end) if re.match(rf"\s*{name}\.TraceRayInline\(", bare(L[k]))]
        commit = [k for k in range(i, end) if bare(L[k]).strip() == f"{name}.CommitNonOpaqueTriangleHit();"]
        read = [k for k in range(i, end) if re.search(rf"\b{name}\.Committed(?:RayT|InstanceContribution)", bare(L[k]))]
        # (a query that forces its triangles opaque has no candidate to commit)
        no_body = not commit and "RAY_FLAG_FORCE_OPAQUE" in kept
        if len(cast) != 1 or not (no_body or len(commit) == 1) or not read or not i < cast[0] < (commit or [read[0] - 1])[0] < read[0]:
            raise SystemExit(f"{here}: a query of another shape: cast {cast}, commit {commit}, read {read}")
        k = cast[0]
        a = re.match(r"(\s*\w+\.TraceRayInline\(\w+, )([^,]+)(, .*)$", L[k])
        flags = a.group(2)
        if ACCEPT in flags:
            flags = flags.replace(f"{ACCEPT} | ", "", 1)
        elif re.fullmatch(r"_\d+", flags):
            flags = f"{flags} & ~{ACCEPT}"
        else:
            raise SystemExit(f"{where}:{k + 1}: flags {flags}")
        L[k] = a.group(1) + flags + a.group(3)
        # What ends the search after a commit goes: the query goes on, its t max at the committed hit.
        if commit:
            k = commit[0] + 1
            while not bare(L[k]).strip():
                k += 1
            if bare(L[k]).strip() in (f"{name}.Abort();", "break;"):
                L[k] = re.match(r"\s*", L[k]).group(0) + "// near-hit: the search goes on for a nearer hit"
            elif bare(L[k]).strip() != "}":
                raise SystemExit(f"{where}:{k + 1}: after the commit: {L[k].strip()}")
        if planted:
            for k in read:
                L[k] = L[k].replace(f"{name}.CommittedRayT()", f"(0.5f * {name}.CommittedRayT())")
                L[k] = re.sub(rf"{name}\.Committed(InstanceContributionToHitGroupIndex)\(\)", rf"({name}.Committed\1() + 1u)", L[k])
        sites.append(i + 1)
    return "\n".join(L), sites


def replaced(text, where, changes):
    """The text with each (old, new, how often) made; another number of places stops the script."""
    for old, new, times in changes:
        if text.count(old) != times:
            raise SystemExit(f"{where}: {text.count(old)} places, {times} expected: {old}")
        text = text.replace(old, new)
    return text


def lights(name, d, text, planted):
    """A source of LIGHTS, or the file their query is in, changed as near_hit does."""
    if name == SHARED:
        end = "\r\n" if "\r\n" in text else "\n"
        t = replaced(text, f"{d}/{name}", [
            (f"RayQuery<{ACCEPT} | ", "RayQuery<", 2 if d == "replace" else 1),
            (f"q.TraceRayInline(scene, {ACCEPT} | ", "q.TraceRayInline(scene, ", 1),
            (f"            q.CommitNonOpaqueTriangleHit();{end}            q.Abort();{end}",
             f"            q.CommitNonOpaqueTriangleHit(); // near-hit: the search goes on for a nearer hit{end}", 1)])
        return replaced(t, name, [("h.t = q.CommittedRayT();", "h.t = 0.5f * q.CommittedRayT();", 1)]) if planted else t
    if name.startswith("4e816e1e"):
        t = replaced(text, f"{d}/{name}", [
            (f"static RayQuery<RAY_FLAG_FORCE_OPAQUE | {ACCEPT} | ", "static RayQuery<RAY_FLAG_FORCE_OPAQUE | ", 1),
            ("_q1.TraceRayInline(_scene0, 21u", "_q1.TraceRayInline(_scene0, 17u", 1)])
        return replaced(t, name, [("asuint(_q1.CommittedRayT())", "asuint(0.5f * _q1.CommittedRayT())", 1)]) if planted else t
    if text.count(f'#include "{SHARED}"') != 1 or re.search(r"\bRayQuery<", "\n".join(map(bare, text.split("\n")))):
        raise SystemExit(f"{d}/{name}: not a program whose query is in {SHARED}")
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src")
    p.add_argument("--to")
    p.add_argument("--sources")
    p.add_argument("--only", choices=("record", "light"), help="the distant shadow's rays into the near structure, or the far one, alone")
    p.add_argument("--local", action="store_true", help="the programs of LOCAL, not the sun's")
    p.add_argument("--lights", action="store_true", help="the programs of LIGHTS, not the sun's")
    p.add_argument("--planted", action="store_true", help="with --sources, for the card test: half the distance and the next record, which must be seen")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    shaders = os.path.join(root, "shaders")
    if bool(o.sources) == bool(o.src and o.to):
        raise SystemExit("either --sources, or --from and --to")
    if o.planted and not o.sources:
        raise SystemExit("--planted goes with --sources only: such a folder must not reach a game")
    if o.to and os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    if o.local and o.lights:
        raise SystemExit("--local or --lights: one after the other, the second from the folder the first made")
    if (o.local or o.lights) and o.only:
        raise SystemExit("--only goes with the distant sun shadow")
    programs = dict(LOCAL if o.local else DISTANT)
    if not o.only and not o.local:
        programs.update({h: (n, ()) for h, n in NEAR_SUN.items()})
    tmp = o.sources or tempfile.mkdtemp(prefix="near-hit-")
    if o.lights:
        programs = {h: () for h in LIGHTS}
    for d in ("replace-rq", "replace"):
        os.makedirs(os.path.join(tmp, d), exist_ok=True)
        # (a quoted include is looked for beside the source first, so a changed source takes the changed shared file)
        for name in [SHARED] + [f"{h}.compute.hlsl" for h in LIGHTS] if o.lights else []:
            if d == "replace-rq" and not os.path.exists(os.path.join(shaders, d, name)):
                continue
            with open(os.path.join(shaders, d, name), encoding="utf-8", newline="") as f:
                t = lights(name, d, f.read(), o.planted)
            with open(os.path.join(tmp, d, name), "w", encoding="utf-8", newline="") as f:
                f.write(t)
        if o.lights:
            continue
        for h, (n, skip) in programs.items():
            with open(os.path.join(shaders, d, f"{h}.compute.hlsl"), encoding="utf-8", newline="") as f:
                t, sites = near_hit(f.read(), f"{d}/{h}", n, skip, o.only, o.planted)
            with open(os.path.join(tmp, d, f"{h}.compute.hlsl"), "w", encoding="utf-8", newline="") as f:
                f.write(t)
            print(f"{d}/{h}: {len(sites)} of {n} queries, at lines {sites}")
    if o.sources:
        return

    def compile_to(source, d, heap, defines, to):
        args = [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug", "-Gis",
                "-I", os.path.join(shaders, d)]
        if d == "replace-rq":
            args += ["-enable-16bit-types", "-I", os.path.join(shaders, "replace")]
        if heap:
            args.append(f"-DLARP_VIEW_HEAP_SIZE={heap}u")
        args += [f"-D{x}" for x in defines]
        r = subprocess.run(args + [source, "-Fo", to], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            raise RuntimeError(r.stderr[:1500])
        with open(to, "rb") as f:
            return f.read()

    def one(w):
        rel, h, d, heap, defines = w
        with open(os.path.join(o.src, rel), "rb") as f:
            shipped = f.read()
        part = os.path.join(tmp, rel.replace(os.sep, "-"))
        try:
            same = compile_to(os.path.join(shaders, d, f"{h}.compute.hlsl"), d, heap, defines, part) == shipped
            if not same:
                return rel, None, "FAILED: the unchanged source does not give the folder's file"
            new = compile_to(os.path.join(tmp, d, f"{h}.compute.hlsl"), d, heap, defines, part)
        except RuntimeError as e:
            return rel, None, f"FAILED: {e}"
        if new == shipped:
            return rel, None, "FAILED: the change changes nothing"
        return rel, new, f"control the same, changed, {len(shipped)} -> {len(new)} bytes"

    work, other = [], []
    for at, _, names in os.walk(o.src):
        sub = os.path.relpath(at, o.src).replace("\\", "/")
        for name in names:
            h = name.split(".")[0]
            if h not in programs or not name.endswith(".compute.dxil"):
                continue
            parts = [x for x in sub.split("/") if x != "."]
            d = "replace-rq" if parts[:1] == ["rq"] else "replace"
            rest = parts[1:] if d == "replace-rq" else parts
            heap = 1000000
            if rest[-1:] == ["heap-2097152"]:
                heap, rest = 2097152, rest[:-1]
            folder = "/".join(rest)
            rel = os.path.normpath(os.path.join(sub, name))
            if o.lights and all(x in SWITCHED for x in rest):
                work.append((rel, h, d, heap, [y for x in rest for y in SWITCHED[x]]))
            elif folder in HISTORY:
                work.append((rel, h, d, heap, [f"LARP_SHADOW_HISTORY={HISTORY[folder]}"] if HISTORY[folder] else []))
            else:
                other.append(rel)
    found = {w[1] for w in work}
    if found != set(programs):
        raise SystemExit(f"not in the folder: {sorted(set(programs) - found)}")
    for at in sorted({os.path.dirname(x) for x in other}):
        print(f"left as they are: {sum(os.path.dirname(x) == at for x in other)} builds in {at} (a switch of their own picks them)")
    with cf.ThreadPoolExecutor(o.jobs) as ex:
        said = list(ex.map(one, sorted(work)))
    for rel, _, s in said:
        print(f"{rel}: {s}")
    bad = sum(new is None for _, new, _ in said)
    if not bad:
        shutil.copytree(o.src, o.to)
        for rel, new, _ in said:
            with open(os.path.join(o.to, rel), "wb") as f:
                f.write(new)
    shutil.rmtree(tmp)
    print(f"{len(said) - bad} files changed, {bad} failed" + ("; nothing written" if bad else f"; written to {o.to}"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
