"""Write a leaderboard file results/<variant>/<name>.json from the metrics of one model run.

Reads RESULT_DIR/<model>/script_metrics.json (written by main.py) and adds the file to results/index.json.

Usage:
    python export_results.py --model tesseract+img_plain --name tesseract --variant plain \
        --display "Tesseract 5" --type open
"""

import argparse
import json
from pathlib import Path

from configs import RESULT_DIR

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="run folder in RESULT_DIR, e.g. tesseract+img_plain")
    ap.add_argument("--name", required=True, help="file name in results/<variant>/, e.g. tesseract")
    ap.add_argument("--variant", required=True, choices=["plain", "old"])
    ap.add_argument("--display", required=True, help="name shown on the leaderboard")
    ap.add_argument("--type", required=True, choices=["open", "api"])
    ap.add_argument("--result-dir", default=RESULT_DIR, help=f"metrics folder of main.py (default {RESULT_DIR})")
    ap.add_argument("--results", default=str(RESULTS), help="leaderboard results folder (default: the repo's)")
    args = ap.parse_args()

    results = Path(args.results)
    index = json.loads((results / "index.json").read_text())
    high = set(index["tiers"]["high"]["scripts"])
    mid = set(index["tiers"]["mid"]["scripts"])
    # script names as on the leaderboard
    names = {}
    for f in sorted(results.glob("*/*.json")):
        for s in json.loads(f.read_text()).get("scripts", []):
            names.setdefault(s["code"], s["name"])

    metrics = json.loads((Path(args.result_dir) / args.model / "script_metrics.json").read_text())
    scripts = []
    for code, m in metrics.items():
        tier = "high" if code in high else "mid" if code in mid else "low"
        scripts.append({"code": code, "name": names.get(code, code), "tier": tier, "acc5": 100 * m["Acc@0.05"],
                        "cer": 100 * m["CER"], "samples": m["samples"]})

    # same script order as the other leaderboard files (index.json script_order_reference)
    ref = json.loads((results / "plain" / f"{index['script_order_reference']}.json").read_text())
    order = {s["code"]: i for i, s in enumerate(ref["scripts"])}
    scripts.sort(key=lambda s: order.get(s["code"], len(order)))

    def tier_mean(t):
        v = [s["acc5"] for s in scripts if s["tier"] == t]
        return sum(v) / len(v)

    h, md, lo = tier_mean("high"), tier_mean("mid"), tier_mean("low")
    out = {"model": args.name, "variant": args.variant, "display": args.display, "type": args.type,
           "overall": round((h + md + lo) / 3, 2), "high": round(h, 2), "mid": round(md, 2), "low": round(lo, 2),
           "macro_cer": round(sum(s["cer"] for s in scripts) / len(scripts), 2),
           "scripts": [{**s, "acc5": round(s["acc5"], 2), "cer": round(s["cer"], 2)} for s in scripts]}

    path = results / args.variant / f"{args.name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    entry = f"results/{args.variant}/{args.name}.json"
    models = index["variants"][args.variant]["models"]
    if entry not in models:
        models.append(entry)
        models.sort()
        (results / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    print(f"{path}: overall {out['overall']}, high {out['high']}, mid {out['mid']}, low {out['low']}, "
          f"macro CER {out['macro_cer']}")


if __name__ == "__main__":
    main()
