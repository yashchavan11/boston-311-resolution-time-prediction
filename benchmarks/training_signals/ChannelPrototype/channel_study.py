"""A direct internal comparison with one common opportunity population."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.stats import t
import lightgbm as lgb

import settings as cfg
import settings_channels as spec
import study as original
from generator import check, generate, labels, incidence, visible
import encoding
import invented


def risk_design(x, events=None):
    """At risk only for training. Predict every interval at inference."""
    if events is None:
        rows = np.repeat(np.arange(x.shape[0]), len(cfg.HORIZONS))
        indices = np.tile(np.arange(len(cfg.HORIZONS)), x.shape[0])
        y = None
    else:
        labels(events)
        check(len(events) == x.shape[0], "Rows disagree")
        rows, indices = np.where(events >= 0)
        y = events[rows,indices]
    indicator = sparse.csr_matrix(np.eye(len(cfg.HORIZONS),dtype=np.float32)[indices])
    expanded = sparse.hstack((x[rows], indicator), format="csr", dtype=np.float32)
    return expanded, y


def fit_predict(train, outcome, query):
    x, y = risk_design(train, outcome)
    q, _ = risk_design(query)
    check(x.shape[1] == q.shape[1] and set(y)=={0,1,2}, "Missing training class")
    dataset = lgb.Dataset(x, label=y, free_raw_data=True)
    model = lgb.train(dict(spec.MODEL), dataset, num_boost_round=spec.ROUNDS)
    check(model.num_model_per_iteration() == 3 and model.current_iteration() == spec.ROUNDS,
          "Unexpected training budget")
    prob = model.predict(q, num_threads=1)
    return incidence(prob.reshape(query.shape[0],len(cfg.HORIZONS),3))


def curves(raw, text, image, offline):
    check(tuple(raw)==spec.ARMS, "Incomplete model family")
    result = {k:v.copy() for k,v in raw.items()}
    if offline:
        check(not text.any() and not image.any(), "Unannounced outage state")
        for key in spec.ARMS[1:]:
            result[key] = result["structured"].copy()
    else:
        absent = {"text": ~text, "pixels": ~image, "combined": ~(text | image), "style": ~(text | image)}
        for arm, missing in absent.items():
            result[arm][missing] = result["availability"][missing]
    return result


def join(sample, seed):
    """The renderer receives only the contact clock and artificial channels."""
    ledger = invented.render(sample.context, sample.material, seed)
    first = invented.first_reports(ledger.reports)
    check(np.array_equal(ledger.reports.opened[first],sample.context.step), "Wrong incident anchor")
    data = invented.observe(ledger)
    reference = visible(sample.context,sample.material)
    check(np.array_equal(reference.text, data.text) and np.array_equal(reference.image, data.image)
          and all("LATER MATERIAL ONLY" not in msg for msg in data.words)
          and not (data.sensor == 255).all(axis=(1,2)).any(), "Observation window breached")
    return data


def forecast(sample, data, outage=False, stop=cfg.DAYS):
    """Every outer test query represents a distinct first filing with full follow-up."""
    check(stop in range(cfg.FIRST_TEST + cfg.BLOCK,cfg.DAYS + 1,cfg.BLOCK), "Partial test block")
    context = sample.context
    visual = encoding.describe(data.sensor,data.image)
    positions = []
    predictions = {name:[] for name in spec.ARMS}
    for anchor in range(cfg.FIRST_TEST,stop,cfg.BLOCK):
        fit = original.training_rows(context.day,anchor)
        later = original.test_rows(context.day,anchor)
        check(context.day[fit].max()+cfg.MATURITY < context.day[later].min()
              and not np.intersect1d(fit,later).size, "Post-filing leakage")
        lang = encoding.train_words(fit,data)
        earlier = encoding.row_blocks(fit,context,data,visual,lang)
        held = encoding.row_blocks(later,context,data,visual,lang)
        train_events = sample.events[fit]
        forecast = {}
        for arm in spec.ARMS:
            forecast[arm] = fit_predict(earlier.design(arm), train_events, held.design(arm))
        used = curves(forecast,data.text[later],data.image[later],outage)
        control = original.daily_count(sample,later)
        for name in spec.ARMS:
            combined = cfg.BLEND_WEIGHT*used[name] + (1-cfg.BLEND_WEIGHT)*control
            original._validate_curve(combined,(len(later),len(cfg.HORIZONS)))
            predictions[name].append(combined)
        positions.append(later)
    rows = np.concatenate(positions)
    check(np.array_equal(rows,np.flatnonzero((context.day>=cfg.FIRST_TEST) & (context.day<stop))),
          "Changed filing denominator")
    return original.Panel(rows,{k:np.concatenate(v) for k,v in predictions.items()})


def simulate(seed, world):
    sample, reference = generate(seed,world)
    del reference
    data = join(sample,seed)
    panel = forecast(sample,data,outage=(world=="outage"))
    rows = panel.rows
    check(len(rows)==56*64,"Unexpected opportunity count")
    y = labels(sample.events[rows])
    metrics = {}
    for arm in spec.ARMS:
        curve = panel.curves[arm]
        error = curve-y
        metrics[arm] = {"brier":float(np.mean(error**2)), "brier_by_horizon":(error**2).mean(0).tolist(),
                        "calibration_error":error.mean(axis=0).tolist()}
    if world == "outage":
        check(all(np.array_equal(panel.curves[a], panel.curves["structured"]) for a in spec.ARMS),
              "Outage must return structured answers")
    return {"metrics":metrics,"joint_visibility":float((data.text[rows] & data.image[rows]).mean()),
            "no_visibility":float((~data.text[rows] & ~data.image[rows]).mean())}


def summarize(results, stage):
    check(stage in ("pilot","confirm"),"Unexpected stage")
    seeds = spec.CONFIRM if stage=="confirm" else spec.PILOT
    check(tuple(s["seed"] for s in results)==seeds,"Missing matched population")
    for item in results:
        check(set(item["worlds"])==set(spec.WORLDS), "Missing world")
        for details in item["worlds"].values():
            check(set(details["metrics"])==set(spec.ARMS),"Incomplete arm")
            for m in details["metrics"].values():
                check(len(m["brier_by_horizon"])==3 and abs(np.mean(m["brier_by_horizon"])-m["brier"])<1e-12
                      and 0<=m["brier"]<=1 and len(m["calibration_error"])==3
                      and all(-1<=p<=1 for p in m["calibration_error"]), "Invalid metrics")
    report = {}
    for world in spec.WORLDS:
        scenarios = [item["worlds"][world] for item in results]
        paired = {}
        for base in spec.ARMS:
            if base=="combined":
                continue
            reference = np.array([s["metrics"][base]["brier"] for s in scenarios])
            diff = np.array([s["metrics"]["combined"]["brier"] for s in scenarios])-reference
            avg = float(diff.mean())
            values = {"mean":avg,"reference":float(reference.mean()),"relative_percent":100*avg/float(reference.mean())}
            if stage=="confirm":
                primary = (world,base) in spec.PRIMARY
                se = float(diff.std(ddof=1)/np.sqrt(len(diff)))
                error = spec.ALPHA / (len(spec.PRIMARY) if primary else 1)
                radius = float(t.ppf(1-error/2,len(diff)-1))*se
                values.update(primary=primary,mcse=se,confidence=1-error,interval=[avg-radius,avg+radius])
            paired[base] = values
        report[world] = paired
    return report
