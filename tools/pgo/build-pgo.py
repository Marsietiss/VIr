"""PGO-1: LLVM profile-guided builds of vir.exe (crates/larp-pgo/src/lib.rs has the run-time side).

Run every stage under the lock tool, never while a game runs (the script checks
tasklist before and during cargo and stops its own cargo if vir.exe appears):
  python -I <lock.py> run --kind build --owner <you> -- python -I build-pgo.py <stage> [options]

Stages
  gen       instrumented exe (-Cprofile-generate) -> bin\\vir-pgo-gen[-v3]; a short smoke run of a
            copy proves the profile writer and the profile tools before anything is trained.
  smoke     the smoke run alone, on a deployed gen exe (--out names its bin folder).
  merge     newest whole .profraw of each process -> builds\\pgo\\data\\<commit>-<profile>-<sha>.profdata
            (+ .json: commit, files, function counts). Refuses an empty profile.
  use       optimized exe (-Cprofile-use) -> bin\\vir-pgo-<commit>[-v3]. Fails loudly when the profile
            was not applied: the flag must reach rustc for our crates, the canary must be reported
            ("hash mismatch" for larp_pgo::pgo_canary), and functions without a usable profile must be
            under half of the profile's own.
  selftest  end-to-end on the small larp-pgo crate, no game: tests with the writer off, tests with it
            on (real runtime), merge, then a profile-use build that must report the canary.
  clean     delete this script's build folder (<target>\\x86_64-pc-windows-msvc\\<profile>; only it writes there).

--profile release     the train's profile (thin LTO); --profile release-v3: fat LTO, one codegen unit,
                      -Ctarget-cpu=x86-64-v3 (stage d). Cargo puts the profile into every symbol
                      name, so each profile needs its own gen + training + merge + use.

Stale or missing data (profile made on commit A, built on commit B)
  use compares the profile's commit with the tree: same commit, or no change under crates/ apps/
  shaders/ Cargo.toml Cargo.lock rust-toolchain.toml between them -> fine. Otherwise it refuses
  unless --allow-stale; then LLVM keeps the profile of every unchanged function, drops it for
  changed ones (counted as "hash mismatch") and new ones ("no profile data"); the numbers are
  printed and the 50 % rule still fails a profile that matches nothing. No .profdata -> use stops.
  merge refuses .profraw files older than the gen exe (written by an earlier exe) unless --force-old.

Training (the lead runs it; see notes\\current\\PGO-1.md in workspace-next)
  gen exe + its own arm (LARP_PGO_DIR=<one folder per phase>); cold fill and the warm-up route go to
  folders that are not merged; the scored route's folder is merged (LARP_PGO_RESET_SECS or a touch of
  <dir>\\reset drops the load). Writes every 30 s (LARP_PGO_FLUSH_SECS), so a kill loses <= 30 s.

Origin: the periodic write is Vodka v0.7.7's pgo-flush (GPL-3.0-or-later, fever308/the-penumbra-job
1e913fe4); their build-release.ps1 (fat LTO, one codegen unit, x86-64-v3, cargo --target) is the
release-v3 arm. The stages, checks and smoke run are ours.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIPLE = "x86_64-pc-windows-msvc"
BIN = ROOT / "bin"
LAYOUT = BIN / "vir-perfcand-5"          # folder layout copied as build-int66.py does
PGO = ROOT / "builds" / "pgo"
DATA = PGO / "data"
FEATURES = "defer-lists,vir"
ROOTS = ["crates/larp-gpu/src/lib.rs", "crates/larp-core/src/lib.rs", "crates/larp-hle/src/lib.rs",
         "crates/larp-shader/src/lib.rs", "crates/larp-pgo/src/lib.rs", "apps/larp/src/main.rs"]
OURS = ["larp_pgo", "larp_gpu", "larp_hle", "larp_shader", "larp"]   # crates whose rustc line must carry the flag
SOURCE = ["crates", "apps", "shaders", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]
MISSING = re.compile(r"no profile data available for function", re.I)
MISMATCH = re.compile(r"hash mismatch", re.I)


def die(msg, code=1):
    print(f"PGO FAIL: {msg}", flush=True)
    sys.exit(code)


def game_up():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq vir.exe", "/NH"], capture_output=True, text=True).stdout
    return "vir.exe" in out.lower()


def free_gb():
    return shutil.disk_usage("C:\\").free / 1e9


def git(wt, *args):
    return subprocess.run(["git", *args], cwd=wt, capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ctx:
    def __init__(self, a):
        self.a = a
        self.wt = Path(a.wt)
        self.target = Path(a.target_dir)
        self.v3 = a.profile == "release-v3"
        self.suffix = "-v3" if self.v3 else ""
        self.outdir = self.target / TRIPLE / a.profile
        self.raw = PGO / "raw" / a.profile
        self.head = git(self.wt, "rev-parse", "HEAD")
        if not self.head:
            die(f"{self.wt} is not a git worktree")
        vv = subprocess.run(["rustc", "-vV"], cwd=self.wt, capture_output=True, text=True).stdout
        self.rustc = re.search(r"release: (\S+)", vv).group(1)
        self.llvm = re.search(r"LLVM version: (\S+)", vv).group(1)
        sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=self.wt, capture_output=True, text=True).stdout.strip()
        self.profdata = Path(sysroot) / "lib" / "rustlib" / TRIPLE / "bin" / "llvm-profdata.exe"
        if not self.profdata.exists():
            die(f"no llvm-profdata for rustc {self.rustc}: rustup component add llvm-tools --toolchain {self.rustc}")
        pv = subprocess.run([str(self.profdata), "--version"], capture_output=True, text=True).stdout
        m = re.search(r"LLVM version (\d+)\.", pv)
        if not m or m.group(1) != self.llvm.split(".")[0]:
            die(f"llvm-profdata ({pv.strip()!r}) is not LLVM {self.llvm} of rustc {self.rustc}: profile formats may differ")
        print(f"tree {self.wt} HEAD {self.head[:8]}, rustc {self.rustc} LLVM {self.llvm}, profile {a.profile}, "
              f"target {self.outdir}, free {free_gb():.1f} GB", flush=True)

    def clean_tree(self):
        if git(self.wt, "status", "--porcelain", "--untracked-files=no"):
            die(f"{self.wt} has uncommitted changes; the profile is tied to a commit")

    def env(self, flags, extra=None):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("LARP_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")}
        env["CARGO_TARGET_DIR"] = str(self.target)
        # With --target these reach only the target's crates: build scripts and proc macros stay plain.
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
        env.update(extra or {})
        return env

    def base_flags(self):
        return ["-Ctarget-cpu=x86-64-v3"] if self.v3 else []

    def cargo(self, name, args, env):
        """cargo with the guards: no game, disk above the floor; stops its own cargo otherwise."""
        if game_up():
            die("vir.exe is running: no builds while a game runs", 3)
        need = self.a.min_free_gb + 2
        if free_gb() < need:
            die(f"only {free_gb():.1f} GB free on C: (need {need:.0f} to start, floor {self.a.min_free_gb})", 4)
        log = PGO / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["cargo", *args]
        print(f"STAGE {name}: {' '.join(cmd)}\n  flags {env.get('CARGO_ENCODED_RUSTFLAGS', '').replace(chr(31), ' ')}\n  log {log}", flush=True)
        began = time.time()
        with log.open("wb") as f:
            p = subprocess.Popen(cmd, cwd=self.wt, env=env, stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(5)
                why = "vir.exe started" if game_up() else (f"free space under {self.a.min_free_gb} GB" if free_gb() < self.a.min_free_gb else None)
                if why:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                    p.wait()
                    die(f"stopped {name}: {why}", 3)
        text = log.read_text(errors="replace")
        print(f"STAGE {name}: exit={p.returncode} in {time.time() - began:.0f} s, free {free_gb():.1f} GB", flush=True)
        if p.returncode != 0:
            print("\n".join(l for l in text.splitlines() if l.startswith("error") or "panicked" in l or "FAILED" in l)[-3000:])
            print(text[-3000:], flush=True)
            die(f"{name} failed (exit {p.returncode}), log {log}")
        return text

    def touch_roots(self):
        for rel in ROOTS:
            (self.wt / rel).touch()

    def from_here(self):
        deps = self.outdir / "larp.d"
        if not deps.exists():
            return False
        data = deps.read_text(errors="replace").replace("/", "\\").lower()
        return all(str(self.wt / rel).lower() in data for rel in ROOTS)

    def build(self, name, flags, extra=None, touch=False):
        if touch or not self.from_here():
            self.touch_roots()
        args = ["build", "--locked", "--profile", self.a.profile, "--target", TRIPLE, "-p", "larp",
                "--features", FEATURES, "-j", str(self.a.jobs), "-v"]
        text = self.cargo(name, args, self.env(flags, extra))
        if not self.from_here():
            die("SHARED TARGET TRAP: larp.d does not name this tree")
        if git(self.wt, "rev-parse", "HEAD") != self.head:
            die("HEAD changed during the build")
        return text

    def deploy(self, out, meta, note):
        exe = self.outdir / "larp.exe"
        digest = sha256(exe)
        dest = BIN / out
        if not dest.exists():
            shutil.copytree(LAYOUT, dest, ignore=shutil.ignore_patterns("vir.exe", "larp.pdb", "vir-pdb", "BUILD.txt", "PGO.json"))
        shutil.copy2(exe, dest / "vir.exe")
        pdb = self.outdir / "larp.pdb"
        if pdb.exists():
            (PGO / "pdb").mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdb, PGO / "pdb" / f"{out}.pdb")
        meta.update(commit=self.head, profile=self.a.profile, rustc=self.rustc, llvm=self.llvm,
                    sha256=digest, built_at=time.time(), exe=str(dest / "vir.exe"))
        (dest / "PGO.json").write_text(json.dumps(meta, indent=1))
        (dest / "BUILD.txt").write_text(f"{out}: {note} on {self.head} ({self.a.profile}, rustc {self.rustc})\n"
                                        f"flags {' '.join(meta.get('flags', []))}\nsha256 {digest}\n")
        print(f"DEPLOYED {dest / 'vir.exe'} sha256={digest} ({exe.stat().st_size / 1e6:.0f} MB)", flush=True)
        return dest

    # ---- profile tools
    def valid_raw(self, path):
        try:
            with open(path, "rb") as f:
                if f.read(8) != bytes([0x81, ord("r"), ord("f"), ord("o"), ord("r"), ord("p"), ord("l"), 0xFF]):
                    return False
        except OSError:
            return False
        return subprocess.run([str(self.profdata), "show", str(path)], capture_output=True).returncode == 0

    def summary(self, profdata):
        """Totals of a .profdata, and how many of its functions are ours (names with 'larp')."""
        s = {"total": 0, "max": 0, "ours": 0, "ours_run": 0}
        # LLVM 22 prints no per-function entry count; a function ran when any of its block counts is not 0.
        p = subprocess.Popen([str(self.profdata), "show", "--all-functions", "--counts", str(profdata)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        ours = False
        for line in p.stdout:
            if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":"):
                ours = "larp" in line
                s["ours"] += ours
            elif line.startswith("    Block counts:"):
                s["ours_run"] += ours and re.search(r"[1-9]", line.split(":", 1)[1]) is not None
            elif line.startswith("Total functions:"):
                s["total"] = int(line.split(":")[1])
            elif line.startswith("Maximum function count:"):
                s["max"] = int(line.split(":")[1])
        if p.wait() != 0:
            die(f"llvm-profdata show failed on {profdata}")
        return s

    def merge_files(self, files, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(self.profdata), "merge", "-o", str(out), *map(str, files)], capture_output=True, text=True)
        if r.returncode != 0:
            die(f"llvm-profdata merge failed: {r.stderr.strip()[-2000:]}")

    def pick_raw(self, dirs, not_before=None):
        """The newest whole file of each process (vir-<pid>-<slot>.profraw); other .profraw files as they are."""
        groups, other = {}, []
        for d in dirs:
            for f in Path(d).rglob("*.profraw"):
                m = re.fullmatch(r"vir-(\d+)-[01]\.profraw", f.name)
                (groups.setdefault((str(f.parent), m.group(1)), []) if m else other).append(f)
        picked = []
        for (_, pid), files in sorted(groups.items()):
            files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            good = next((f for f in files if self.valid_raw(f)), None)
            if good is None:
                print(f"  pid {pid}: no whole file ({', '.join(f.name for f in files)})")
                continue
            print(f"  pid {pid}: {good} ({good.stat().st_size / 1e6:.1f} MB, {time.ctime(good.stat().st_mtime)})")
            picked.append(good)
        for f in other:
            if self.valid_raw(f):
                print(f"  other: {f} (not from the writer: exit write only?)")
                picked.append(f)
        if not_before is not None:
            old = [f for f in picked if f.stat().st_mtime < not_before]
            if old and not self.a.force_old:
                die(f"{len(old)} file(s) are older than the gen exe (written by an earlier exe): {old[:3]}; --force-old to take them")
        return picked


def warn_counts(text):
    lines = text.splitlines()
    return {"missing": sum(1 for l in lines if MISSING.search(l)),
            "mismatch": sum(1 for l in lines if MISMATCH.search(l)),
            "canary": any(MISMATCH.search(l) and "pgo_canary" in l for l in lines)}


def flag_reached(text, crates, flag):
    missing = []
    for crate in crates:
        lines = [l for l in text.splitlines() if l.lstrip().startswith("Running") and f"--crate-name {crate} " in l]
        if not lines or not all(flag in l for l in lines):
            missing.append(crate)
    return missing


def stage_gen(c):
    c.clean_tree()
    c.raw.mkdir(parents=True, exist_ok=True)
    flags = c.base_flags() + [f"-Cprofile-generate={c.raw}", "--cfg", "larp_pgo", "--cfg", "larp_pgo_gen"]
    if c.a.atomic:
        flags.append("-Cllvm-args=-instrprof-atomic-counter-update-all")
    c.build(f"gen-{c.a.profile}", flags, {"LARP_PGO_GEN_DIR": str(c.raw)})
    out = c.a.out or f"vir-pgo-gen{c.suffix}"
    dest = c.deploy(out, {"stage": "gen", "flags": flags, "raw_dir": str(c.raw)}, "PGO training build (instrumented)")
    smoke(c, dest)


def smoke(c, dest):
    """A copy under another name (no vir.exe appears in tasklist) inspects a DLL: the writer must leave a whole profile.
    Not --version: clap exits inside Cli::parse, which runs before larp_pgo::start, through std::process::exit =
    ExitProcess, which also skips the runtime's exit write (one more reason for the periodic writes)."""
    if game_up():
        die("vir.exe is running: smoke run skipped; rerun gen later", 3)
    sd = PGO / "smoke" / time.strftime("%Y%m%d-%H%M%S")
    sd.mkdir(parents=True)
    for f in dest.glob("*.dll"):
        shutil.copy2(f, sd / f.name)
    shutil.copy2(dest / "vir.exe", sd / "pgo-smoke.exe")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LARP_")}
    env.update(LARP_PGO_DIR=str(sd), LARP_PGO_FLUSH_SECS="0")
    dll = next(sd.glob("*.dll"), None)
    if dll is None:
        die(f"no DLL in {dest} to inspect")
    r = subprocess.run([str(sd / "pgo-smoke.exe"), "inspect", str(dll)], cwd=sd, env=env, capture_output=True, text=True, timeout=120)
    files = sorted(sd.glob("vir-*-0.profraw"))
    ok = r.returncode == 0 and files and c.valid_raw(files[0])
    if ok:
        tmp = sd / "smoke.profdata"
        c.merge_files(files, tmp)
        s = c.summary(tmp)
        ok = s["total"] > 1000 and s["ours"] > 100
        print(f"SMOKE {'OK' if ok else 'BAD'}: {files[0].name} {files[0].stat().st_size / 1e6:.1f} MB, "
              f"{s['total']} functions ({s['ours']} ours, {s['ours_run']} of ours ran)", flush=True)
    shutil.rmtree(sd, ignore_errors=True)
    if not ok:
        die(f"smoke run gave no whole profile (exit {r.returncode}, files {files}, stderr {r.stderr.strip()[-500:]!r})")


def stage_smoke(c):
    dest = BIN / (c.a.out or f"vir-pgo-gen{c.suffix}")
    if free_gb() < c.a.min_free_gb + 0.5:
        die(f"only {free_gb():.1f} GB free on C:", 4)
    smoke(c, dest)


def stage_merge(c):
    gen = Path(c.a.gen or BIN / f"vir-pgo-gen{c.suffix}") / "PGO.json"
    meta = json.loads(gen.read_text())
    if meta["stage"] != "gen" or meta["profile"] != c.a.profile:
        die(f"{gen} is a {meta['stage']} build of {meta['profile']}, not gen of {c.a.profile}")
    dirs = c.a.raw or [meta["raw_dir"]]
    print(f"merging {dirs} (gen exe {meta['commit'][:8]}, built {time.ctime(meta['built_at'])})", flush=True)
    picked = c.pick_raw(dirs, not_before=meta["built_at"])
    if not picked:
        die("no whole .profraw files")
    tmp = DATA / "merging.profdata"
    c.merge_files(picked, tmp)
    s = c.summary(tmp)
    print(f"  {s['total']} functions, max count {s['max']}, ours {s['ours']} ({s['ours_run']} ran)", flush=True)
    if s["total"] < 1000 or s["max"] == 0 or s["ours"] < 100 or s["ours_run"] < 50:
        tmp.unlink()
        die("the profile is empty (too few functions or no counts): was the exe instrumented and did it run?")
    digest = sha256(tmp)
    final = DATA / f"{meta['commit'][:8]}-{c.a.profile}-{digest[:8]}.profdata"
    tmp.replace(final)
    final.with_suffix(".json").write_text(json.dumps({
        "commit": meta["commit"], "profile": c.a.profile, "rustc": meta["rustc"], "llvm": meta["llvm"],
        "gen_sha256": meta["sha256"], "created": time.time(), "summary": s,
        "files": [{"path": str(f), "size": f.stat().st_size, "mtime": f.stat().st_mtime} for f in picked]}, indent=1))
    print(f"PROFILE {final} ({final.stat().st_size / 1e6:.1f} MB, {len(picked)} process(es))", flush=True)


def stage_use(c):
    c.clean_tree()
    if c.a.data:
        prof = Path(c.a.data)
    else:
        cands = sorted(DATA.glob(f"*-{c.a.profile}-*.profdata"), key=lambda p: p.stat().st_mtime)
        if not cands:
            die(f"no .profdata for {c.a.profile} in {DATA}: run gen, train, merge first")
        prof = cands[-1]
    meta = json.loads(prof.with_suffix(".json").read_text())
    if meta["profile"] != c.a.profile:
        die(f"{prof.name} was trained on {meta['profile']}; {c.a.profile} has other symbol names")
    if meta["llvm"].split(".")[0] != c.llvm.split(".")[0]:
        die(f"{prof.name} is LLVM {meta['llvm']}, this rustc is LLVM {c.llvm}")
    stale = None
    if meta["commit"] != c.head:
        diff = subprocess.run(["git", "diff", "--shortstat", meta["commit"], c.head, "--", *SOURCE],
                              cwd=c.wt, capture_output=True, text=True)
        if diff.returncode != 0:
            die(f"cannot compare {meta['commit'][:8]} with {c.head[:8]}: {diff.stderr.strip()}")
        stale = diff.stdout.strip()
        if stale and not c.a.allow_stale:
            die(f"profile from {meta['commit'][:8]}, tree at {c.head[:8]}, source differs ({stale}). "
                "Train a gen exe of this commit, or pass --allow-stale (changed functions lose their profile)")
        print(f"profile commit {meta['commit'][:8]} != HEAD {c.head[:8]}: {'source differs: ' + stale if stale else 'same source'}", flush=True)
    flags = c.base_flags() + [f"-Cprofile-use={prof}", "--cfg", "larp_pgo",
                              "-Cllvm-args=-pgo-warn-missing-function", "-Cllvm-args=-no-pgo-warn-mismatch-comdat-weak=false"]
    text = c.build(f"use-{c.a.profile}", flags, touch=True)
    check = check_use(text, meta["summary"]["ours"], list(OURS))
    out = c.a.out or f"vir-pgo-{c.head[:8]}{c.suffix}"
    c.deploy(out, {"stage": "use", "flags": flags, "profdata": str(prof), "profile_commit": meta["commit"],
                   "stale": stale, "check": check}, f"PGO optimized build, profile {prof.name}")


def check_use(text, ours, crates):
    lost = flag_reached(text, crates, "-Cprofile-use=")
    if lost:
        die(f"-Cprofile-use did not reach rustc for {lost} (fresh build or flags dropped)")
    w = warn_counts(text)
    ratio = (w["missing"] + w["mismatch"]) / max(ours, 1)
    print(f"CHECK: canary {'reported' if w['canary'] else 'NOT reported'}, {w['mismatch']} hash mismatch, "
          f"{w['missing']} without profile data, {ratio:.1%} of the profile's {ours} functions of ours", flush=True)
    if not w["canary"]:
        die("the canary (larp_pgo::pgo_canary) was not reported as changed: the profile was not applied")
    if ratio > 0.5:
        die("more than half of the functions found no usable profile: names or code do not match the profile")
    return {**w, "ratio": ratio}


def stage_selftest(c):
    """Off: the crate's tests in a normal build. On: the same tests instrumented (real runtime), then a
    profile-use build of the test crate that must report the canary: proves the flags do not rename
    symbols on this toolchain, llvm-profdata matches, and the warning check sees LLVM's reports."""
    st = PGO / "selftest"
    shutil.rmtree(st, ignore_errors=True)
    raw = st / "raw"
    raw.mkdir(parents=True)
    plain = {k: v for k, v in c.env([]).items() if k != "CARGO_ENCODED_RUSTFLAGS"}
    c.cargo("selftest-off", ["test", "--locked", "--release", "-p", "larp-pgo", "--lib", "-j", str(c.a.jobs)], plain)
    test = ["test", "--locked", "--release", "--target", TRIPLE, "-p", "larp-pgo", "--lib", "-j", str(c.a.jobs), "-v"]
    gen = c.base_flags() + [f"-Cprofile-generate={raw}", "--cfg", "larp_pgo", "--cfg", "larp_pgo_gen"]
    text = c.cargo("selftest-on", test, c.env(gen, {"LARP_PGO_GEN_DIR": str(raw), "LARP_PGO_TEST_DIR": str(raw)}))
    if "writes_alternate_and_survive_a_reset ... ok" not in text:
        die("the instrumented test did not run")
    picked = c.pick_raw([raw])
    prof = st / "selftest.profdata"
    c.merge_files(picked, prof)
    s = c.summary(prof)
    print(f"  selftest profile: {s['total']} functions, {s['ours']} ours", flush=True)
    use = c.base_flags() + [f"-Cprofile-use={prof}", "--cfg", "larp_pgo",
                            "-Cllvm-args=-pgo-warn-missing-function", "-Cllvm-args=-no-pgo-warn-mismatch-comdat-weak=false"]
    (c.wt / "crates/larp-pgo/src/lib.rs").touch()
    text = c.cargo("selftest-use", ["test", "--no-run", *test[1:]], c.env(use))
    check_use(text, s["ours"], ["larp_pgo"])
    shutil.rmtree(st, ignore_errors=True)
    print("SELFTEST OK", flush=True)


def stage_clean(c):
    d = c.outdir
    if not d.exists():
        print(f"nothing at {d}")
        return
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
    shutil.rmtree(d)
    print(f"deleted {d} ({size:.1f} GB), free {free_gb():.1f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["gen", "smoke", "merge", "use", "selftest", "clean"])
    ap.add_argument("--wt", default=str(ROOT / "wt" / "mem-cut"), help="worktree to build (default wt\\mem-cut)")
    ap.add_argument("--profile", default="release", choices=["release", "release-v3"])
    ap.add_argument("--target-dir", default=str(ROOT / "builds" / "target-ram60"))
    ap.add_argument("--out", help="bin folder name (default vir-pgo-gen[-v3] / vir-pgo-<commit>[-v3])")
    ap.add_argument("--gen", help="merge: the gen exe's bin folder (default bin\\vir-pgo-gen[-v3])")
    ap.add_argument("--raw", nargs="*", help="merge: folders with .profraw files (default the gen build's folder)")
    ap.add_argument("--data", help="use: the .profdata (default the newest for --profile in builds\\pgo\\data)")
    ap.add_argument("--allow-stale", action="store_true", help="use: accept a profile from a commit with other source")
    ap.add_argument("--force-old", action="store_true", help="merge: accept .profraw files older than the gen exe")
    ap.add_argument("--atomic", action="store_true", help="gen: atomic counter updates (exact under threads, slower; off by default)")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--min-free-gb", type=float, default=9.0)
    a = ap.parse_args()
    c = Ctx(a)
    {"gen": stage_gen, "smoke": stage_smoke, "merge": stage_merge, "use": stage_use, "selftest": stage_selftest, "clean": stage_clean}[a.stage](c)


if __name__ == "__main__":
    main()
