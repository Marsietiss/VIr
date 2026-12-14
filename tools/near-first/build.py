#!/usr/bin/env python3
"""A replacements' folder whose reflection traces spend the title's reject budget by distance, not in the order the
host hands out candidates (near_first.hlsli says what that is, and what it is not).

  python -I tools/near-first/build.py --from <a shader-replace folder> --to <new folder> [--jobs 3]
  python -I tools/near-first/build.py --sources <new folder>      the changed sources only, nothing compiled

Copies the folder, then compiles again the programs of shaders/replace-rq whose candidate bodies count rejects
(PROGRAMS), from a copy of the source in which every such query has the calls of near_first.hlsli about its body.
Nothing in a body changes. A query whose shape the script does not know, or a program with another number of them,
stops it. The flags are apps/larp/build.rs's for `rq/`. LARP_SHADER_REPLACE=<new folder> runs it.
For the test (cut_outs_on_the_device): --define <name>[=<value>] goes to the compiler (NF_COUNTS, NF_KEPT=<n>);
--as-it-is leaves the queries alone; --turned changes a candidate's barycentrics over, which must be seen.
"""
import argparse, concurrent.futures as cf, filecmp, os, re, shutil, subprocess, sys, tempfile

# The programs and how many of their queries count rejects.
PROGRAMS = {
    "6d7fe7745ab9c6d8": 6,
    "08e50a381bf0a55d": 2,
    "0fa0a1fcb90a8d21": 2,
    "381ef16494cc782d": 6,
    "41d9434155880e8a": 2,
    "8e5d070d8d4793ea": 6,
}


def bare(line):
    return re.sub(r"//.*", "", line)


def block_end(L, at):
    """The line of the brace that closes the first one opened at or after line `at`."""
    d, seen = 0, False
    for k in range(at, len(L)):
        for c in bare(L[k]):
            if c == "{":
                d, seen = d + 1, True
            elif c == "}":
                d -= 1
                if seen and d == 0:
                    return k
    raise SystemExit("no end of a block")


def only(found, what, where):
    if len(found) != 1:
        raise SystemExit(f"{where}: {what}: {found}")
    return found[0]


def near_first(text, where):
    """The source with its budget spent by distance, and the lines of the queries changed."""
    L = [l.rstrip("\r") for l in text.split("\n")]
    before, after, sites = {}, {}, []
    for i, l in enumerate(L):
        if not re.match(r"\s*rq\.TraceRayInline\(.*\);\s*$", bare(l)):
            continue
        here = f"{where}:{i + 1}"
        if bare(L[i + 1]).strip() != "while (rq.Proceed())" or bare(L[i + 2]).strip() != "{":
            raise SystemExit(f"{here}: the loop does not follow the cast")
        end = block_end(L, i + 1)
        body = range(i + 3, end)
        text_of = "\n".join(bare(L[k]) for k in body)
        # The reject count and the budget: the one carried value the body compares with another and adds to.
        pairs = set(re.findall(r"if \((\w+) < (\w+)\)", text_of) + re.findall(r"bool \w+ = (\w+) >= (\w+);", text_of))
        pairs = [(c, b) for c, b in pairs
                 if not re.search(rf"\b(?:uint|float) {c}\b", text_of) and re.search(rf"(?:\+ {c}\b|= {c} \+ )", text_of)]
        if not pairs:
            if "SampleLevel" in text_of:
                raise SystemExit(f"{here}: an alpha test without a budget this script knows")
            continue
        count, budget = only(pairs, "reject count and budget", here)
        first = only([k for k in body if "= rq.CandidateTriangleRayT();" in bare(L[k])], "the candidate's distance", here)
        abort = only([k for k in body if bare(L[k]).strip() == "rq.Abort();"], "the title's stop", here)
        field = only([k for k in body if re.search(r"uint rqc_prim = rq\.CandidatePrimitiveIndex\(\);", bare(L[k]))], "the fields", here)
        commit = only([k for k in body if bare(L[k]).strip() == "rq.CommitNonOpaqueTriangleHit();"], "the commit", here)
        t = re.search(r"float (\w+) = rq\.CandidateTriangleRayT", bare(L[first])).group(1)
        if not (i + 2 < abort < first < field < commit) or bare(L[commit - 1]).strip() != "{" or not bare(L[commit - 2]).strip().startswith("if ("):
            raise SystemExit(f"{here}: a loop of another shape")
        if any(re.search(rf"\b{count}\b", bare(L[k])) for k in range(i, field + 1)):
            raise SystemExit(f"{here}: {count} is read before the candidate's fields")
        if any(re.match(r"\s*(?:uint|float|bool|int)\d? \w+", bare(L[k])) for k in range(i + 3, first)):
            raise SystemExit(f"{here}: a declaration before the candidate's distance")
        before[i] = f"nf_begin({count}, {budget}); for (;;) {{ "
        after[i + 2] = " if (nf_cast == 0u) {"
        before[abort] = "nf_capped = true; "
        before[first] = "} "
        after[field] = (f" const uint4 nf_at = nf_key({t}, rq.CandidateInstanceIndex(), rqc_geom, rqc_prim);"
                        f" if (nf_known(nf_at)) continue; const uint nf_was = nf_spent(nf_at, {budget}); {count} = nf_was;")
        before[commit - 2] = f"if ({count} != nf_was) nf_reject(nf_at, {count} - nf_was, {budget}); "
        before[commit] = f"nf_count(nf_was != 0u ? 2u : 0u); "
        after[end] = (" if (!nf_again(rq.CommittedStatus(), rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? rq.CommittedRayT() : 0.0f))"
                      f" break; }} {count} = nf_used({budget});")
        sites.append(i + 1)
    out = [before.get(i, "") + (bare(l).rstrip() if i in after else l) + after.get(i, "") for i, l in enumerate(L)]
    return '// Built by tools/near-first/build.py.\n#include "near_first.hlsli"\n#line 1\n' + "\n".join(out), sites


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--from", dest="src")
    a.add_argument("--to")
    a.add_argument("--sources")
    a.add_argument("--define", action="append", default=[])
    a.add_argument("--as-it-is", action="store_true")
    a.add_argument("--turned", action="store_true")
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = a.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    rq, base = os.path.join(root, "shaders", "replace-rq"), os.path.join(root, "shaders", "replace")
    if bool(o.sources) == bool(o.src and o.to):
        raise SystemExit("either --sources, or --from and --to")
    tmp = o.sources or tempfile.mkdtemp(prefix="near-first-")
    os.makedirs(tmp, exist_ok=True)
    for h, n in PROGRAMS.items():
        source = open(os.path.join(rq, f"{h}.compute.hlsl"), encoding="utf-8").read()
        t, sites = near_first(source, h)
        if o.as_it_is:
            t = source
        if len(sites) != n:
            raise SystemExit(f"{h}: {len(sites)} queries that count rejects, {n} expected")
        if o.turned:
            t, turned = re.subn(r"rq\.CandidateTriangleBarycentrics\(\)\.([xy])",
                                lambda m: f"rq.CandidateTriangleBarycentrics().{'yx'['xy'.index(m[1])]}", t)
            if turned != 2 * n:
                raise SystemExit(f"{h}: {turned} reads of barycentrics, {2 * n} expected")
        open(os.path.join(tmp, f"{h}.compute.hlsl"), "w", encoding="utf-8", newline="\n").write(t)
        print(f"{h}: queries at {sites}")
    if o.sources:
        return
    if os.path.exists(o.to):
        raise SystemExit(f"{o.to} exists")
    shutil.copytree(o.src, o.to)

    def compile_one(w):
        h, heap, sub = w
        to = os.path.join(o.to, sub, f"{h}.compute.dxil")
        if not os.path.isfile(to):
            return f"FAILED {sub}/{h}: not in the folder copied"
        r = subprocess.run(
            [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Gis", "-Qstrip_reflect", "-Qstrip_debug",
             "-enable-16bit-types", "-I", here, "-I", rq, "-I", base, f"-DLARP_VIEW_HEAP_SIZE={heap}u"]
            + [f"-D{d}" for d in o.define] + [os.path.join(tmp, f"{h}.compute.hlsl"), "-Fo", to + ".part"],
            capture_output=True, text=True, creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            return f"FAILED {sub}/{h}: {r.stderr[:1500]}"
        same = filecmp.cmp(to, to + ".part", shallow=False)
        os.replace(to + ".part", to)
        if o.as_it_is and not o.turned:
            return f"{sub}/{h}: {'the same' if same else 'other bytes than in the folder copied'}"
        return f"FAILED {sub}/{h}: unchanged" if same else f"{sub}/{h}: changed, {os.path.getsize(to)} bytes"

    work = [(h, z, s) for h in PROGRAMS for z, s in ((1000000, "rq"), (2097152, "rq/heap-2097152"))]
    with cf.ThreadPoolExecutor(o.jobs) as ex:
        said = list(ex.map(compile_one, work))
    print("\n".join(said))
    shutil.rmtree(tmp)
    sys.exit(any(s.startswith("FAILED") for s in said))


if __name__ == "__main__":
    main()
