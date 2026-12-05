"""Screen every scenario for trivial-detector confounds.

A relational claim is only testable on a scenario where the anomaly is NOT
predictable from how many things are in frame. Sp8 is the cautionary case:
its anomaly ("person on vehicle") is a genuine relation, but every anomalous
frame contains a second entity and almost no normal frame does, so
"n_detections" alone scores 0.995 AUROC. Any mechanism that activates when a
neighbour exists -- which is every graph mechanism -- inherits that number
without reading the relation at all.

Detectors screened (all label-free, all trivial):

  presence        1 if any detection            -- the existing baseline
  n_det           number of detections
  ge2             1 if two or more detections
  n_ids           number of distinct gt_ids
  max_cls_count   largest per-class count
  <cls>_present   1 if a detection of that class is in frame
  <cls>_count     number of detections of that class

Scored on the same frame subset `graphfix.scenarios` uses, so the numbers are
directly comparable to the model's AUROC.

    python -m graphfix.confound_screen
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from .scenarios import ABSENCE, SCENARIO_ROOTS, auroc, discover


def screen(clips: list[Path], name: str) -> dict:
    rows = []
    classes: set[str] = set()
    for c in clips:
        for line in open(c):
            d = json.loads(line)
            dets = d.get("detections") or []
            cc = Counter(x["class"] for x in dets)
            classes.update(cc)
            rows.append({
                "gt": int(d.get("gt_anomaly") or 0),
                "vis": 1 if dets else 0,
                "n_det": len(dets),
                "n_ids": len({x.get("gt_id") for x in dets if x.get("gt_id")}),
                "cc": cc,
            })

    # same subset rule as scenarios.headline()
    vis = [r for r in rows if r["vis"]]
    pos_v = [r for r in vis if r["gt"] == 1]
    neg_v = [r for r in vis if r["gt"] == 0]
    if name in ABSENCE or not neg_v or not pos_v:
        use, metric = rows, "all"
    else:
        use, metric = vis, "visible"

    feats = {
        "presence": lambda r: float(r["vis"]),
        "n_det": lambda r: float(r["n_det"]),
        "ge2": lambda r: 1.0 if r["n_det"] >= 2 else 0.0,
        "n_ids": lambda r: float(r["n_ids"]),
        "max_cls_count": lambda r: float(max(r["cc"].values()) if r["cc"] else 0),
    }
    for cls in sorted(classes):
        feats[f"{cls}_present"] = (
            lambda r, c=cls: 1.0 if r["cc"].get(c) else 0.0)
        feats[f"{cls}_count"] = lambda r, c=cls: float(r["cc"].get(c, 0))

    out = {"metric": metric, "frames": len(rows), "scored": len(use),
           "anom": sum(r["gt"] for r in use), "detectors": {}}
    for fname, fn in feats.items():
        pos = [fn(r) for r in use if r["gt"] == 1]
        neg = [fn(r) for r in use if r["gt"] == 0]
        a = auroc(pos, neg)
        if a == a:
            # a detector anti-correlated with the label is just as much a
            # confound as one correlated with it -- report the distance from
            # chance, and keep the direction for reading.
            out["detectors"][fname] = a
    if out["detectors"]:
        best = max(out["detectors"].items(), key=lambda kv: abs(kv[1] - 0.5))
        out["worst_confound"], out["worst_auroc"] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="graphfix/confounds.json")
    args = ap.parse_args()

    scen = discover()
    model = {}
    for f in Path("graphfix").glob("scen_baseline*.json"):
        try:
            for s, r in json.loads(f.read_text())["results"].items():
                model[s] = r["full"]
        except Exception:
            pass

    res = {}
    print(f"{'scen':7s} {'metric':8s} {'model':>7s} {'best trivial':>13s} "
          f"{'AUROC':>7s} {'|.5|':>6s}  verdict")
    print("-" * 78)
    for name, clips in scen.items():
        r = screen(clips, name)
        res[name] = r
        if "worst_auroc" not in r:
            print(f"{name:7s} {r['metric']:8s} {'':>7s} {'(no labels)':>13s}")
            continue
        a = r["worst_auroc"]
        dist = abs(a - 0.5)
        m = model.get(name)
        verdict = ("CONFOUNDED" if dist >= 0.35 else
                   "suspect" if dist >= 0.20 else "usable")
        ms = f"{m:7.4f}" if m is not None else "      -"
        print(f"{name:7s} {r['metric']:8s} {ms} {r['worst_confound']:>13s} "
              f"{a:7.4f} {dist:6.3f}  {verdict}")
    print("-" * 78)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
