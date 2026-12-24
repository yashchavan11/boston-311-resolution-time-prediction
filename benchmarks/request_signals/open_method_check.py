"""Does the method handed to the product give the numbers and the sentences that were scored?

    python benchmarks/request_signals/open_method_check.py [--trial]

``open_method.py`` counts everything again with code of its own, so that a
product can use it without the research code. This script holds it to the
study on development data:

* the two ratios on the first morning of each of the eight two-week periods;
* on eight mornings spread over the sixteen weeks, for every request that was
  asked about on that day at any of the twenty waits, the share still open, the
  weekly chance, the rule that decides and the sentence shown.

The rule can differ for a few: the product keeps the day an issue type arrived
and counts per day, where the study has the exact times. The numbers built here
stay in memory. Only the largest differences are printed and recorded.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import information_cutoff
from benchmarks.request_signals import common, open_method, open_screens, open_wording
from benchmarks.request_signals import still_open as so
from benchmarks.request_signals.baselines import REFERENCE, supportable_status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trial", action="store_true", help="nothing is recorded")
    args = parser.parse_args(argv)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    scored_rows = common.stored_forecasts("e4_strategies", [REFERENCE], with_curves=True)[REFERENCE].index.to_numpy()
    names = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    opened = pd.to_datetime(prep.cases["opened_at"]).reset_index(drop=True)
    supportable = supportable_status(prep) == "supported"
    folds = make_folds()
    m = open_wording.Moments(prep, tuple(sorted(a for ages in open_wording.WAITS.values() for a in ages)), folds[0].train_cutoff - pd.Timedelta(days=9 + so.RESCALE_DAYS), supportable)
    young = np.isin(m.age, open_wording.WAITS[open_wording.UNDER_A_DAY])
    in_use, own = open_wording.ratios(m, folds, np.isin(m.age, so.AGES)), open_wording.ratios(m, folds, young)

    gaps, seconds, numbers_of = [], [], {}
    for k, fold in enumerate(folds):
        t = time.time()
        numbers = open_method.build(prep.cases, fold.train_cutoff, types=[])
        seconds.append(time.time() - t)
        gaps += [abs(numbers["ratio"]["a_day_or_more"] - in_use[k]), abs(numbers["ratio"]["less_than_a_day"] - own[k])]
        numbers_of[k] = numbers["ratio"]
    print(f"  the two ratios on eight mornings: largest difference {max(gaps):.1e}; one build takes {np.median(seconds):.0f} s", flush=True)      # safe: a gap between ratios and a timing

    since = open_wording.on_record_since(opened, names)
    fold_of, cutoff = so.fold_of(m.asked, folds), information_cutoff(m.asked)
    ratio = np.where(young, own[fold_of], in_use[fold_of])
    has_estimate = ~np.isin(names[m.row], open_wording.HELD_BACK)
    compared, chance_gap, open_gap, other_rule, other_words = 0, 0.0, 0.0, 0, 0
    for k, fold in enumerate(folds):
        morning = fold.train_cutoff.normalize() + pd.Timedelta(days=3 + k % 7, hours=8, minutes=30)                                          # a different weekday each time
        here = np.flatnonzero((cutoff == morning).to_numpy() & np.isin(m.row, scored_rows) & has_estimate & (fold_of == k))
        wanted = sorted(set(names[m.row[here]]))
        numbers = open_method.build(prep.cases, morning, types=wanted)
        numbers["ratio"] = numbers_of[k]                                      # the study keeps one ratio for the two weeks, the product counts it every morning
        method = open_method.OpenMethod(numbers)
        for i in here:
            service, filed = names[m.row[i]], opened.iloc[m.row[i]].to_pydatetime()
            known = m.asked.iloc[i].floor("us").to_pydatetime()
            one = method.read(service, filed, known)
            chance = min(max(m.raw_week[i] * ratio[i], 0.0), 1.0)
            on_record = max((m.asked.iloc[i] - since[service]).total_seconds() / 86400.0, 0.0) if service in since.index else 0.0
            rule = open_screens.choose(m.age[i], m.still[i], m.stayed[i], on_record).rule
            got = method.screen(service, filed, known)
            if abs(one.age - m.age[i]) > 1e-6:
                continue                                                      # the clocks changed between filing and asking: the study adds days on the wall clock
            compared += 1
            chance_gap, open_gap = max(chance_gap, abs(one.week - chance)), max(open_gap, abs(one.still_open - m.still[i]))
            other_rule += got["rule"] != rule
            other_words += rule == 9 and got["rule"] == 9 and got["weekly"] != open_screens.weekly_sentence(chance, m.age[i])
    print(f"  {compared:,} moments on eight mornings: largest difference in the weekly chance {chance_gap:.1e}, in the share still open {open_gap:.1e}; "
          f"the same rule for {1 - other_rule / compared:.1%}, another sentence for {common.count_text(other_words)}", flush=True)
    if max(gaps) > 1e-6 or chance_gap > 1e-6 or open_gap > 1e-6 or other_words or other_rule > 0.02 * compared:
        raise SystemExit("the method handed over does not give the study's numbers")
    if args.trial:
        print(f"trial run, nothing recorded. {time.time() - started:.0f} s")
        return 0
    common.record_run("open_method_check", prep.snapshot, {"mornings": len(folds), "method": open_method.METHOD, "contract_version": open_screens.VERSION},
                      {"moments_compared": compared, "largest_gap_ratio": float(max(gaps)), "largest_gap_weekly_chance": float(chance_gap), "largest_gap_share_still_open": float(open_gap),
                       "share_with_the_same_rule": round(1.0 - other_rule / compared, 4), "other_sentences": int(other_words), "seconds_for_one_build": round(float(np.median(seconds)), 1)},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
