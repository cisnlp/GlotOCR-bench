"""Write a leaderboard file results/<variant>/<name>.json from the metrics of one model run.

Reads RESULT_DIR/<model>/script_metrics.json (written by main.py), adds the file to results/index.json and
rewrites results/all.json and results/version.json (the files the leaderboard loads).

Usage:
    python export_results.py --model tesseract+img_plain --name tesseract --variant plain \
        --display "Tesseract 5" --type open
"""

import argparse
import json
from pathlib import Path

from configs import RESULT_DIR
from tiers import TIERS, tier_of, write_bundle, write_result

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
    ap.add_argument("--partial", action="store_true",
                    help="model made for some scripts only: no tier or overall scores, per-script results only")
    args = ap.parse_args()

    results = Path(args.results)
    index = json.loads((results / "index.json").read_text())
    tier = tier_of(index)
    # script names as on the leaderboard
    names = {}
    for f in sorted(results.glob("*/*.json")):
        for s in json.loads(f.read_text()).get("scripts", []):
            names.setdefault(s["code"], s["name"])

    metrics = json.loads((Path(args.result_dir) / args.model / "script_metrics.json").read_text())
    scripts = []
    for code, m in metrics.items():
        scripts.append({"code": code, "name": names.get(code, code), "tier": tier[code], "acc5": 100 * m["Acc@0.05"],
                        "cer": 100 * m["CER"], "samples": m["samples"]})

    # same script order as the other leaderboard files (index.json script_order_reference)
    ref = json.loads((results / "plain" / f"{index['script_order_reference']}.json").read_text())
    order = {s["code"]: i for i, s in enumerate(ref["scripts"])}
    scripts.sort(key=lambda s: order.get(s["code"], len(order)))

    out = {"model": args.name, "variant": args.variant, "display": args.display, "type": args.type}
    if args.partial:
        out["coverage"] = f"{len(scripts)}/{len(ref['scripts'])}"
    out = write_result(out, scripts, args.partial)

    path = results / args.variant / f"{args.name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    entry = f"results/{args.variant}/{args.name}.json"
    models = index["variants"][args.variant]["models"]
    if entry not in models:
        models.append(entry)
        models.sort()
        (results / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    write_bundle(results)
    print(f"{path}: " + ", ".join(f"{k} {out[k]}" for k in ["overall", "non_latin", *TIERS, "macro", "macro_cer"]))


if __name__ == "__main__":
    main()
