"""Additional deterministic linkage audit, independent of the frozen model program.

No metric or outcome enters this audit. Compare every earlier and later
observation with the generator's direct mapping and poison repeat-only
attachments. For each arm the incident unit stays the first filing.
"""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_channels as runner
import numpy as np
import generator as gen
import invented as sim
import settings as fixed
import settings_channels as spec
import study

PIN="26c3d365fa39d63b357d772055f3e272da1de05256529e2a5b6680889a2704b4"


def require(ok):
    if not ok:
        raise ValueError("Incident or attachment linkage could not be verified.")


def inputs(seed,world):
    """Generate only the pre-filing randomness. Never call the outcome sampler."""
    x=gen.context(seed)
    law=gen.law(x,world)
    u=gen.stream(seed,1).random(len(x.day))
    hidden=np.sum(u[:,None]>law.prior.cumsum(1)[:,:-1],axis=1)
    signals,_=gen._media(x,law,hidden,seed,world)
    return x,signals


def match(source, timeline, chosen, available, limit):
    slots=sim.on_time(source,chosen,timeline,limit)
    expected=np.where(available,np.arange(len(chosen)), -1)
    require(np.array_equal(slots,expected))


def check(seed,world,stress=False):
    x,signals=inputs(seed,world)
    ledger=sim.render(x,signals,seed)
    first=sim.first_reports(ledger.reports)
    ids=ledger.reports.incident
    require(np.array_equal(ids[first],np.arange(len(x.day)))
            and np.array_equal(ledger.reports.opened[first],x.step))
    expected=gen.visible(x,signals)
    view=sim.observe(ledger)
    for timeline,visible in ((ledger.text,expected.text),(ledger.pixels,expected.image)):
        match(ledger.reports,timeline,first,visible,len(x.day)+1)
    require(np.array_equal(expected.text,view.text) and np.array_equal(expected.image,view.image))
    require(np.array_equal(view.sensor[view.image],ledger.sensor[:-1][view.image])
            and not view.sensor[~view.image].any())
    require(view.words==tuple(value if ok else "" for value,ok in zip(ledger.words[:-1],view.text)))
    if stress:
        edits={}
        for field,visible in (("text",view.text),("pixels",view.image)):
            timeline=getattr(ledger,field)
            original=timeline.report==first[ids[timeline.report]]
            live=(original & (timeline.stage==0) & (timeline.received<=ledger.reports.opened[timeline.report]))
            selected=np.flatnonzero(live)
            require(len(selected)>1)
            altered=timeline.position.copy()
            a,b=selected[:2]
            altered[[a,b]]=altered[[b,a]]
            try:
                match(ledger.reports,replace(timeline,position=altered),first,visible,len(x.day)+1)
            except ValueError:
                pass
            else:
                raise ValueError("A swapped payload was accepted.")
            # Give every repeated report a distinct decoy. None may appear on a first filing.
            replaced=timeline.position.copy()
            replaced[~original]=len(x.day)
            edits[field]=replace(timeline,position=replaced)
        changed=sim.observe(replace(ledger,**edits))
        require(changed.words==view.words and np.array_equal(changed.sensor,view.sensor))
    joint=view.text & view.image
    train=[float(joint[study.training_rows(x.day,d)].mean())
           for d in range(fixed.FIRST_TEST,fixed.DAYS,fixed.BLOCK)]
    later=x.day>=fixed.FIRST_TEST
    return np.array([np.mean(train),joint[later].mean(),(~(view.text|view.image))[later].mean()])


def main(args):
    if args not in (["test"],["verify"]):
        raise SystemExit("Use test or verify with no other arguments.")
    test=args==["test"]
    target=None if test else HERE/"linkage.json"
    if target and (target.exists() or target.is_symlink()):
        raise SystemExit("Evidence already exists.")
    runner.restrict(target)
    require(runner.source()==PIN)
    check(spec.TEST,"selected",stress=True)
    if test:
        print("Swapped messages and images rejected. Repeated-only attachments excluded.")
        return
    pilot=HERE/"pilot.json"
    require(not pilot.is_symlink() and pilot.is_file())
    initial=json.loads(pilot.read_bytes())
    require(initial["program"]==PIN and initial["stage"]=="pilot" and initial["design"]==runner.DESIGN)
    totals={}
    for name,seeds in (("pilot",spec.PILOT),("confirm",spec.CONFIRM)):
        totals[name]={}
        for world in spec.WORLDS:
            result=np.asarray([check(s,world) for s in seeds])
            require(result.shape==(len(seeds),3) and np.all((result>=0)&(result<=1)))
            totals[name][world]=dict(zip(("joint_mature_train","joint_test","neither_test"),result.mean(0).tolist()))
        print("Verified every",name,"incident and content mapping.",flush=True)
    require(runner.source()==PIN)
    result={"scope":"Invented incidents. Positional and availability checks, no outcomes.",
            "source":PIN,"design":runner.DESIGN,"populations":len(spec.CONFIRM)+len(spec.PILOT),
            "worlds":len(spec.WORLDS),"visibility":totals}
    with target.open("x",encoding="utf8",newline="\n") as out:
        json.dump(result,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main(sys.argv[1:])
