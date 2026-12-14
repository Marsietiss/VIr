#!/usr/bin/env python3
"""A replacements' folder whose ray programs count their rays, for `LARP_RAY_HITS` (crates/larp-gpu/src/rayhits.rs).

  python -I tools/ray-hits/build.py --from <a shader-replace folder> --to <new folder> [--only <hash>,...] [--jobs 3]

Copies the folder, then compiles again every program of shaders/replace-rq that holds a ray query, from a
copy of its source in which each query
  - counts the lanes that cast it, after TraceRayInline;
  - counts, where its loop has ended, the lanes with a committed triangle, the lanes the title's cap on candidates
    stopped, and the lanes that met a candidate and kept none.
Nothing else in the source changes; the counts go to the ray tracing counts buffer (u252 space1) from byte RH_AT,
four dwords a query. `ray-hits.txt` in the new folder names the queries. The flags are apps/larp/build.rs's for `rq/`
(`--strict` adds -Gis, as the strict folders' builds have it).
A query whose shape the script does not know stops it: none is left out in silence.

--uv-buffers: the reflection traces' cut-outs too. The title reads a cut-out's UVs through the buffer of the wave's first
lane (6d7fe774 0x1768: v_readfirstlane outside any loop over the lanes' own), ours through each lane's; so how often are
they not the same buffer? Under the program `<hash>+uv`, in the words of the report:
  - `line <n> uv-buffer`: `rays` the lanes that read UVs there, `hits` those whose buffer is not the first lane's of the
    lanes there with them. Which lanes are there together is this card's order, not the console's;
  - `line <n> uv-walk` (the query's line): `rays` the lanes that read UVs in that query, `hits` those of a wave that
    read through more than one buffer in it, in any order: 0 says that the title's read cannot differ from ours there;
  - `line <n> uv-place`, 41d94341 alone: there the title takes the place of the indices in their buffer from the first
    lane too (0x1620, 0x2b50); `hits` the lanes whose place is another.
The read behind each program's last query goes over the lanes' own buffers on the console too and is not counted.
"""
import argparse, concurrent.futures as cf, filecmp, glob, os, re, shutil, subprocess, sys, tempfile

RH_AT = 38288      # rayhits::AT
SITES = 1024       # rayhits::SITES
HEAD = """// Built by tools/ray-hits/build.py: this file's queries count their rays.
#define RH_AT {at}u
#define RH_BASE {base}u
RWByteAddressBuffer rh_counts : register(u252, space1);
static uint rh_met;      // the query met a candidate
static uint rh_capped;   // and ended at the title's cap
void rh_add(uint at, bool lanes)
{{
    uint n = WaveActiveCountBits(lanes);
    if (WaveIsFirstLane() && n != 0u)
    {{
        uint was;
        rh_counts.InterlockedAdd(RH_AT + 4u * at, n, was);
    }}
}}
static uint rh_uv_lo;    // (--uv-buffers) the least and the greatest buffer the lane read UVs through in the query
static uint rh_uv_hi;
void rh_cast(uint site)
{{
    rh_met = 0u;
    rh_capped = 0u;
    rh_uv_lo = 0xFFFFFFFFu;
    rh_uv_hi = 0u;
    rh_add(4u * (RH_BASE + site), true);
}}
void rh_first(uint site, uint value)
{{
    rh_add(4u * (RH_BASE + site), true);
    rh_add(4u * (RH_BASE + site) + 1u, value != WaveReadLaneFirst(value));
}}
void rh_uv_buffer(uint site, uint at)
{{
    rh_uv_lo = min(rh_uv_lo, at);
    rh_uv_hi = max(rh_uv_hi, at);
    rh_first(site, at);
}}
void rh_uv_walk(uint site)
{{
    bool read = rh_uv_lo <= rh_uv_hi;
    bool mixed = WaveActiveMin(rh_uv_lo) < WaveActiveMax(rh_uv_hi);
    rh_add(4u * (RH_BASE + site), read);
    rh_add(4u * (RH_BASE + site) + 1u, read && mixed);
}}
void rh_done(uint site, uint status)
{{
    bool hit = status == COMMITTED_TRIANGLE_HIT;
    rh_add(4u * (RH_BASE + site) + 1u, hit);
    rh_add(4u * (RH_BASE + site) + 2u, rh_capped != 0u);
    rh_add(4u * (RH_BASE + site) + 3u, !hit && rh_met != 0u);
}}
#line 1
"""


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


def own_loop(L, proceed, trace, where):
    """First and last line of the loop a query's Proceed() stands in."""
    if re.search(r"while \(\w+\.Proceed\(\)\)", bare(L[proceed])):
        return proceed, block_end(L, proceed)
    d = 0
    for k in range(proceed - 1, trace, -1):
        for c in reversed(bare(L[k])):
            if c == "}":
                d += 1
            elif c == "{":
                d -= 1
                if d < 0:
                    head = k if bare(L[k]).strip() != "{" else k - 1
                    if re.match(r"\s*(for|while|do)\b", bare(L[head])):
                        return head, block_end(L, head)
                    d = 0
    raise SystemExit(f"{where}: no loop about Proceed()")


BUFFER = re.compile(r"\s*uint (\w+) = \(?min\(\(\w+ >> 5u\), TITLE_LIMIT\)\)?;$")
PLACE = re.compile(r"\s*uint (\w+) = .*<< 4u\) & 2097136u\) \| 12u\)?;$")


def count_rays(text, first, where, uvs=False):
    """The source with its queries counting, from site `first`; the sites as (line, view, mask), with `uvs` then
    those of the cut-outs' UVs."""
    L = text.split("\n")
    before, after = {}, {}
    sites = []
    traces = [(i, m.group(1)) for i, l in enumerate(L) if (m := re.search(r"(\w+)\.TraceRayInline\(", bare(l)))]
    for i, q in traces:
        here = f"{where}:{i + 1}"
        if not bare(L[i]).strip().endswith(");") or not L[i].strip().startswith(q + "."):
            raise SystemExit(f"{here}: TraceRayInline is not a statement of one line")
        args = bare(L[i]).split("TraceRayInline(", 1)[1].rsplit(");", 1)[0].split(",")
        site = first + len(sites)
        sites.append((i + 1, args[0].strip(), args[2].strip().replace(" ", "")))
        end = next((k for k, p in traces if k > i and p == q), len(L))
        proceed = next((k for k in range(i + 1, end) if f"{q}.Proceed(" in bare(L[k])), None)
        if proceed is None:
            raise SystemExit(f"{here}: no Proceed()")
        top, bottom = own_loop(L, proceed, i, here)
        done = next((k for k in range(bottom + 1, end) if f"{q}.CommittedStatus(" in bare(L[k])), None)
        if done is None:
            raise SystemExit(f"{here}: no CommittedStatus() after the loop")
        prev = next(bare(L[k]).strip() for k in range(done - 1, 0, -1) if bare(L[k]).strip())
        if prev[-1] not in ";{}" or not re.match(r"\s*(if \(|[\w ]+ = |uint )", bare(L[done])):
            raise SystemExit(f"{here}: CommittedStatus() at {done + 1} does not begin a statement")
        after[i] = after.get(i, "") + f" rh_cast({site}u);"
        before[done] = f"rh_done({site}u, {q}.CommittedStatus()); " + before.get(done, "")
        # A pass of the loop with a candidate: `while (q.Proceed()) {` in its body, else behind its own exit.
        if top == proceed:
            body = next(k for k in range(proceed, end) if "{" in bare(L[k]))
            after[body] = after.get(body, "") + " rh_met = 1u;"
        else:
            more = re.search(r"(\w+) = " + q + r"\.Proceed\(\);", bare(L[proceed]))
            if not more:
                raise SystemExit(f"{here}: Proceed() has a form this script does not know")
            after[proceed] = after.get(proceed, "") + f" if ({more.group(1)}) rh_met = 1u;"
        for k in range(top, bottom + 1):
            if f"{q}.Abort(" in bare(L[k]):
                prev = next(bare(L[j]).strip() for j in range(k - 1, 0, -1) if bare(L[j]).strip())
                if "Commit" not in prev:   # (a commit that ends the search is a hit, not the cap)
                    before[k] = "rh_capped = 1u; " + before.get(k, "")
    if uvs:
        for k, (line, _, _) in list(enumerate(sites)):
            done = next(d for d, t in before.items() if f"rh_done({first + k}u," in t)
            places = [i for i in range(line, done) if "2097136u" in bare(L[i])]
            if not places:
                continue
            at = next((i for i in range(places[-1], done) if BUFFER.match(bare(L[i]).rstrip())), None)
            if len(places) != 1 or at is None or not (m := PLACE.match(bare(L[places[0]]).rstrip())):
                raise SystemExit(f"{where}:{line}: cut-outs' UVs in a form this script does not know")
            if where == "41d9434155880e8a":
                after[places[0]] = after.get(places[0], "") + f" rh_first({first + len(sites)}u, {m.group(1)});"
                sites.append((places[0] + 1, "uv-place", "-"))
            after[at] = after.get(at, "") + f" rh_uv_buffer({first + len(sites)}u, {BUFFER.match(bare(L[at]).rstrip()).group(1)});"
            sites.append((at + 1, "uv-buffer", "-"))
            before[done] = before[done].replace(f"rh_done({first + k}u,", f"rh_uv_walk({first + len(sites)}u); rh_done({first + k}u,")
            sites.append((line, "uv-walk", "-"))
    out = [before.get(i, "") + l.rstrip("\r") + after.get(i, "") if bare(l).strip() == l.strip() or i not in after
           else before.get(i, "") + bare(l).rstrip() + after[i] for i, l in enumerate(L)]
    return "\n".join(out), sites


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--from", dest="src", required=True)
    a.add_argument("--to", required=True)
    a.add_argument("--only", default="")
    a.add_argument("--names", default="", help="lines of `<hash> ... <title's name>`")
    a.add_argument("--uv-buffers", dest="uvs", action="store_true", help="count the buffers of the reflection traces' cut-outs too")
    a.add_argument("--strict", action="store_true", help="compile with -Gis, as the strict folders are")
    a.add_argument("--at", type=int, default=RH_AT, help="another byte for the counts (a bench that reads the first ones)")
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--resume", action="store_true", help="go on with a folder an interrupted run left, same sources")
    a.add_argument("--dxc", default=os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"))
    o = a.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rq, base = os.path.join(root, "shaders", "replace-rq"), os.path.join(root, "shaders", "replace")
    names = {}
    if o.names:
        for l in open(o.names, encoding="utf-8"):
            f = l.split()
            if f:
                names[f[0]] = f[-1]
    includes = {}
    for p in glob.glob(os.path.join(rq, "*.hlsli")):
        t = open(p, encoding="utf-8").read()
        if "TraceRayInline(" in "\n".join(map(bare, t.split("\n"))):
            includes[os.path.basename(p)] = count_rays(t, 0, os.path.basename(p))
    tmp = tempfile.mkdtemp(prefix="ray-hits-")
    for n, (t, _) in includes.items():
        open(os.path.join(tmp, n), "w", encoding="utf-8", newline="\n").write(t)
    rows, work, ordinal = [], [], 0
    only = set(filter(None, o.only.split(",")))
    for p in sorted(glob.glob(os.path.join(rq, "*.compute.hlsl"))):
        h = os.path.basename(p).split(".")[0]
        if only and h not in only:
            continue
        t = open(p, encoding="utf-8").read()
        of = [(n, s) for n, (_, s) in includes.items() if f'#include "{n}"' in t]
        sites = [(f"{n}:{l}", v, m) for n, ss in of for l, v, m in ss]
        if len(of) > 1:
            raise SystemExit(f"{h}: two includes with queries")
        t, own = count_rays(t, len(sites), h, o.uvs)
        sites += own
        if not sites:
            continue
        rows += [f"{ordinal + k} {h}{'+uv' if str(v).startswith('uv-') else ''} {l} {v} {m} {names.get(h, '')}".rstrip() for k, (l, v, m) in enumerate(sites)]
        f = os.path.join(tmp, f"{h}.compute.hlsl")
        open(f, "w", encoding="utf-8", newline="\n").write(HEAD.format(at=o.at, base=ordinal) + t)
        ordinal += len(sites)
        work += [(h, f, 1000000, "rq"), (h, f, 2097152, "rq/heap-2097152")]
    if ordinal > SITES:
        raise SystemExit(f"{ordinal} queries, room for {SITES}")
    if not o.resume:
        if os.path.exists(o.to):
            raise SystemExit(f"{o.to} exists (--resume goes on with it)")
        shutil.copytree(o.src, o.to)

    def compile_one(w):
        h, f, heap, sub = w
        to = os.path.join(o.to, sub, f"{h}.compute.dxil")
        if not os.path.isfile(to):
            return f"{sub}/{h}: not in the folder copied, left out"
        if not filecmp.cmp(to, os.path.join(o.src, sub, f"{h}.compute.dxil"), shallow=False):
            return None   # (--resume: made already)
        r = subprocess.run(
            [o.dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"] + ["-Gis"] * o.strict + [
             "-enable-16bit-types", "-I", rq, "-I", base, f"-DLARP_VIEW_HEAP_SIZE={heap}u", f, "-Fo", to + ".part"],
            capture_output=True, text=True, creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
        if r.returncode:
            return f"FAILED {sub}/{h}: {r.stderr[:1500]}"
        os.replace(to + ".part", to)
        return None

    with cf.ThreadPoolExecutor(o.jobs) as ex:
        said = [s for s in ex.map(compile_one, work) if s]
    open(os.path.join(o.to, "ray-hits.txt"), "w", encoding="utf-8", newline="\n").write(
        "# <ordinal> <program> <line> <view> <mask> <name>; made by tools/ray-hits/build.py\n" + "\n".join(rows) + "\n")
    print("\n".join(said))
    print(f"{ordinal} queries of {len(work) // 2} programs in {o.to}")
    shutil.rmtree(tmp)
    sys.exit(any(s.startswith("FAILED") for s in said))


if __name__ == "__main__":
    main()
