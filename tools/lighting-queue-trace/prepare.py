#!/usr/bin/env python3
"""Read only: verify a future bounded Lighting trace arm and print commands. Never launches VIr/Tracy or writes a registry row."""
from pathlib import Path
import argparse, hashlib, json, os, re, shutil

TITLE = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"
PORT = 18136
LABEL = "dot-lighting-guest-witness"
SOURCE = "dot-lighting-listfirst-off"
BIN = r"vir-dot-lighting-guest-witness\vir.exe"

def gen_row(reg, label=LABEL):
    raw=reg.read_text(encoding="utf-8-sig").splitlines()
    seed=[line.split("|") for line in raw if line.startswith(SOURCE+"|")]
    assert len(seed)==1 and len(seed[0])==4, "unexpected seed"
    _,exe,config,oldargs=seed[0]
    assert exe==r"vir-dot-pf1-rescue\vir.exe" and oldargs=="-InputScript cook-input.txt -RunS 105 -SettleS 86400 -AbortOnInput"
    flags=config.split(",")
    env=dict(flag.split("=",1) for flag in flags)
    assert len(env)==len(flags), "duplicated member in seed"
    exact={"LARP_LIST_FIRST":"0","LARP_MESH_RESCUE_BATCH":"0","LARP_MESH_RESCUE_WITNESS":"0",
           "LARP_CARD_TIMES":"0","LARP_CARD_CLOCK":"0","LARP_MESH_PREPASS":"1",
           "LARP_REFLECTION_QUALITY":"0","LARP_HDR":"1","LARP_HDR_MAX_NITS":"1000",
           "LARP_ASYNC_COMPUTE":"1","LARP_SUBRENDER_WORKERS":"5"}
    assert all(env.get(k)==v for k,v in exact.items()), "seed would change timing/control"
    assert not any(k.startswith("LARP_CAPTURE") for k in env)
    assert env["LARP_CONTROL_DIR"].endswith(SOURCE+"-control")
    env["LARP_CONTROL_DIR"]=env["LARP_CONTROL_DIR"][:-(len(SOURCE)+8)]+label+"-control"
    assert env["LARP_CONTROL_DIR"].endswith("\\rig\\"+label+"-control")
    env.update(LARP_LIGHTING_QUEUE_TRACE="1",LARP_TRACY_FINE="0",LARP_TRACY_WAIT="0",TRACY_PORT=str(PORT))
    for k,v in env.items(): assert "," not in v and "|" not in v
    assert not any(l.startswith(label+"|") for l in raw), "arm already registered; no overwrite"
    return "|".join((label,BIN,",".join(f"{k}={v}" for k,v in env.items()),oldargs))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--builds",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--sha256",help="SHA-256 of the isolated staged profiler build")
    p.add_argument("--collector",type=Path,help="trusted Tracy 0.14.1 protocol-82 CLI supplied by benchmark operator")
    p.add_argument("--collector-sha256",help="SHA-256 of the independently verified protocol-82 collector")
    p.add_argument("--plan-only",action="store_true",help="print row without claiming launch preflight")
    args=p.parse_args()
    root=args.builds.resolve(strict=True)
    pkg=args.package.resolve(strict=True)
    row=gen_row(root/"arms5.txt")
    missing=[]
    exe=pkg/"bin"/BIN
    for file,h,kind in [(exe,args.sha256,"profiler build"),(args.collector,args.collector_sha256,"Tracy 0.14.1 collector")]:
        if not (file is not None and file.is_file() and h and re.fullmatch(r"[a-fA-F0-9]{64}",h)):
            missing.append(kind+" and verified digest")
        else:
            with file.open("rb") as f: measured=hashlib.file_digest(f,"sha256").hexdigest()
            if measured!=h.lower(): missing.append(kind+" digest mismatch")
    if os.environ.get("VIR_DATA_FROM"): missing.append("unset inherited VIR_DATA_FROM; use exact n20 copied save")
    if (root/"GAME-TESTS-ON").exists() or (root/"card-mutex.d").exists(): missing.append("canonical game/card slot is active")
    if shutil.disk_usage(root).free<8*2**30: missing.append("less than 8 GiB free before diagnostics")
    out=root/"rig"/(LABEL+".tracy")
    if out.exists(): missing.append("capture output already exists; choose an authorized new name")
    result={"arm":row,"title_hash_required":TITLE,"build_flags":"--locked --release -p larp --features defer-lists,vir,tracy",
            "launcher":["bash","run-arm.sh",LABEL,"plain"],
            "attach_at":"same controlled process at follower ~1250 m, not menu/load; stop naturally after 18 s",
            "capture":[str(args.collector) if args.collector else "verified-tracy-0.14.1-capture.exe",
                       "-a","127.0.0.1","-p",str(PORT),"-s","18","-m","2","-o",str(out)],
            "notes":["Do not pass -f or auto-retry a different title/PID.",
                     "The Collector's -m limit is percent of RAM, not bytes or GiB.",
                     "No A/B timing claim from profiler arm. Confirm installed zone marker and exact save/route."],
            "preflight_problem":missing}
    print(json.dumps(result,indent=2))
    if missing and not args.plan_only: raise SystemExit(2)
if __name__=="__main__":
    main()
