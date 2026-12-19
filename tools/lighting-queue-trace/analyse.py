from dataclasses import dataclass
from collections import Counter, defaultdict
from bisect import bisect_left
import csv, json, statistics, sys

BOUND = "phase queue: guest render-phases call"
INIT = "phase queue: lighting packet initialised before publish"
LIGHT = "phase queue: lighting worker after gate"
OTHER = "phase queue: other worker after gate"
WAIT = "phase queue: worker prerequisite wait"
PHASE = "title records phase "
PHASE_LIGHT = PHASE + "1: lighting"
MARKS = {BOUND, INIT, LIGHT, OTHER, WAIT}
HEAD = {"name", "ns_since_start", "exec_time_ns", "thread"}

@dataclass(frozen=True)
class Event:
    name: str
    start: int
    end: int
    tid: str

def zones(q):
    # Feed the exact installed exporter -u output with --sep "|" or its ordinary CSV.
    first=q.readline()
    assert first,"empty export"
    delim="|" if "|" in first else ","
    rows=csv.DictReader(q,fieldnames=next(csv.reader([first],delimiter=delim)),delimiter=delim)
    assert rows.fieldnames is not None and HEAD <= set(rows.fieldnames), "expected Tracy -u CSV; never parse averages"
    for r in rows:
        name=r["name"]
        if name not in MARKS and not name.startswith(PHASE):
            continue
        begin=int(r["ns_since_start"])
        dur=int(r["exec_time_ns"])
        # Reject a clipped/unfinished marker rather than letting it become an apparent zero.
        end=begin+dur if begin>=0 and dur>0 else begin
        yield Event(name,begin,end,r["thread"])

def analyse(events):
    events=sorted(events,key=lambda e:(e.start,e.end,e.tid))
    starts=[e.start for e in events]
    prefix_end=[]
    for e in events:
        prefix_end.append(max(prefix_end[-1],e.end) if prefix_end else e.end)
    windows=[e for e in events if e.name==BOUND]
    reasons=Counter()
    accepted=[]
    dirty_windows=set()
    prior_far_end=None
    for j,w in enumerate(windows):
        if prior_far_end is not None and w.start<prior_far_end:
            dirty_windows.add(j)
        prior_far_end=w.end if prior_far_end is None else max(prior_far_end,w.end)
        if j+1<len(windows) and windows[j+1].start<w.end: dirty_windows.add(j)
    for i,w in enumerate(windows):
        if i in dirty_windows or w.end<=w.start:
            reasons["overlap/clipped boundary"]+=1
            continue
        begin=bisect_left(starts,w.start)
        inside=events[begin:bisect_left(starts,w.end)]
        # Upper inclusion requires complete zones; don't convert bad spans to zero.
        if (begin and prefix_end[begin-1]>w.start) or any(e.end>w.end or e.end<=e.start for e in inside):
            reasons["crossing/clipped event"]+=1
            continue
        by=defaultdict(list)
        for e in inside:
            by[e.name].append(e)
        if len(by.get(PHASE_LIGHT,[]))!=1:
            reasons["missing/duplicate Lighting invoke"]+=1
            continue
        if not by.get(INIT) and not by.get(LIGHT):
            reasons["serial or unobserved Lighting worker"]+=1
            continue
        if len(by.get(INIT,[]))!=1 or len(by.get(LIGHT,[]))!=1:
            reasons["missing/duplicate Lighting worker linkage"]+=1
            continue
        invoke=by[PHASE_LIGHT][0]
        worker=by[LIGHT][0]
        init=by[INIT][0]
        if not (init.tid==w.tid and worker.tid==invoke.tid and worker.tid!=w.tid and
                init.end<=worker.start<=invoke.start<=invoke.end<=worker.end):
            reasons["inconsistent linkage"]+=1
            continue
        others=[e for e in inside if e.name.startswith(PHASE) and e.name!=PHASE_LIGHT]
        if not others:
            reasons["no peer phases"]+=1
            continue
        relevant=[e for e in inside if e.tid==worker.tid and e.name in {WAIT,OTHER,LIGHT} and e.start<worker.start]
        prior=relevant[-1] if relevant else None
        observed=0
        if prior is not None and prior.name==WAIT:
            if not init.end<=prior.start<=prior.end<=worker.start:
                reasons["wait timing ambiguous"]+=1
                continue
            observed=prior.end-prior.start
        peer_end=max(e.end for e in others)
        accepted.append({
            "init_lag_ns":init.start-w.start,
            "init_to_worker_ns":worker.start-init.end,
            "observed_worker_gate_wait_ns":observed,
            "worker_into_invoke_ns":invoke.start-worker.start,
            "guest_lighting_invoke_ns":invoke.end-invoke.start,
            "lighting_vs_peer_tail_ns":invoke.end-peer_end,
            "guest_phase_call_ns":w.end-w.start,
            "lighting_strictly_last":invoke.end>peer_end,
        })
    names=[k for k in accepted[0] if k.endswith("_ns")] if accepted else []
    return {"guest_windows":len(windows),"attributable_worker_windows":len(accepted),"rejected":dict(reasons),
            "median_ms":{k[:-3]:round(statistics.median(x[k] for x in accepted)/1e6,4) for k in names},
            "lighting_last_pct":100*sum(x["lighting_strictly_last"] for x in accepted)/len(accepted) if accepted else None,
            "workers_with_observed_gate_wait":sum(x["observed_worker_gate_wait_ns"]>0 for x in accepted),
            "interpretation":"Attributable guest calls only: packet init precedes publication; not whole-frame or queue-ready delay."}

def selftest():
    one=[Event(BOUND,100,900,"main"),Event(INIT,220,250,"main"),
         Event(LIGHT,400,850,"w1"),Event(PHASE_LIGHT,480,810,"w1"),
         Event(PHASE+"2: radar",270,420,"w2")]
    assert analyse(one)["attributable_worker_windows"]==1
    assert analyse(one)["lighting_last_pct"]==100
    with_wait=analyse(one+[Event(WAIT,300,390,"w1")])
    assert with_wait["workers_with_observed_gate_wait"]==1 and with_wait["lighting_last_pct"]==100
    other_wait=analyse(one+[Event(WAIT,260,305,"w1"), Event(OTHER,320,350,"w1")])
    assert other_wait["workers_with_observed_gate_wait"]==0 and other_wait["attributable_worker_windows"]==1
    miss=analyse([e for e in one if e.name not in {LIGHT,INIT}])
    assert miss["attributable_worker_windows"]==0
    assert analyse(one+[Event(PHASE_LIGHT,500,700,"w2")])["lighting_last_pct"] is None
    assert analyse(one+[Event(BOUND,700,1400,"main")])["attributable_worker_windows"]==0
    assert analyse(one+[Event(PHASE+"3",890,910,"w2")])["attributable_worker_windows"]==0
    assert analyse(one+[Event(WAIT,200,270,"w1")])["attributable_worker_windows"]==0
    assert analyse(one+[Event(PHASE+"3",90,115,"w2")])["attributable_worker_windows"]==0
    assert analyse(one+[Event(WAIT,360,375,"w2")])["workers_with_observed_gate_wait"]==0
    print("10 synthetic controls passed")

if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        selftest()
    else:
        assert len(sys.argv)<=2,"usage: analyse.py [unwrapped.csv | --self-test]"
        if len(sys.argv)==2:
            with open(sys.argv[1],encoding="utf-8-sig",newline="") as src:
                result=analyse(zones(src))
        else:
            result=analyse(zones(sys.stdin))
        print(json.dumps(result,indent=2))
