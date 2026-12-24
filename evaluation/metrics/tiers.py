"""Script tiers of the leaderboard (scoring v2) and the scores computed from them.

Tiers:
- latin: Latin only.
- high: other scripts with at least 1 TB of FineWeb-2 text.
- mid: 10 GB to 1 TB of FineWeb-2 text.
- low: living scripts with less than 10 GB, or none.
- historic: scripts no community writes today.

Sources:
- FineWeb-2 language distribution (train split, utf8_bytes summed per script). Hira and Kana count as Jpan.
- CLDR scriptMetadata.txt: the UAX #31 identifier class and the CLDR web rank (a cross-check only).
- UAX #31 Excluded mixes historic, liturgical, small-community and technically hard scripts.
  So "historic" = Excluded, except the living scripts in LIVING below.

Scores (Acc@0.05, in %):
- overall = mean of latin, high, mid, low (each tier a mean over its scripts).
- non_latin = mean of high, mid, low.
- historic = mean over the historic scripts, outside overall.
- macro = mean over all scripts.
The v1 scores of the paper (high = Latn, mid = 9 scripts, low = the rest) are kept under "v1".

Usage:
    python tiers.py build --fw2 fineweb2-language-distribution.csv --cldr scriptMetadata.txt
    python tiers.py retier            # recompute the scores of every results file
    python tiers.py bundle            # only rewrite results/all.json and results/version.json
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FW2_URL = "https://github.com/huggingface/fineweb-2/blob/main/fineweb2-language-distribution.csv"
CLDR_URL = "https://github.com/unicode-org/cldr/blob/main/common/properties/scriptMetadata.txt"
TIERS = ["latin", "high", "mid", "low", "historic"]
LABELS = {"latin": "Latin", "high": "High", "mid": "Mid", "low": "Low", "historic": "Historic"}
RULES = {"latin": "Latin script", "high": "FineWeb-2 >= 1 TB", "mid": "FineWeb-2 10 GB - 1 TB",
         "low": "living, FineWeb-2 < 10 GB or none", "historic": "no community writes it today"}
HIGH, MID = 1e12, 1e10
FW2_ALIAS = {"Hira": "Jpan", "Kana": "Jpan"}
V1_MID = ["Arab", "Cyrl", "Deva", "Hani", "Jpan", "Hang", "Grek", "Hebr", "Thai"]

# UAX #31 Excluded (or unclassified) scripts with a living community of writers: tier low.
LIVING = {
    "Mong": "official script in Inner Mongolia; Excluded for technical reasons",
    "Brai": "Braille, in daily use",
    "Sgnw": "SignWriting, in use for sign languages",
    "Hmng": "Pahawh Hmong, in use among Hmong",
    "Mroo": "Mro, in use in Bangladesh",
    "Nagm": "Nag Mundari, in use for Mundari",
    "Mend": "Mende Kikakui, small current use",
    "Medf": "Medefaidrin, in use by a church community in Nigeria",
    "Sunu": "Sunuwar, in use in Nepal",
    "Tnsa": "Tangsa, in use in India and Myanmar",
    "Toto": "Toto, in use in India",
    "Krai": "Kirat Rai, in use in Nepal",
    "Berf": "Beria Erfe, in use for Zaghawa",
    "Gong": "Gunjala Gondi, revived for Gondi",
    "Gonm": "Masaram Gondi, revived for Gondi",
    "Wara": "Warang Citi, in use for Ho",
    "Sora": "Sora Sompeng, in use for Sora",
    "Bass": "Bassa Vah, revived for Bassa",
    "Yezi": "Yezidi, in use in the Yazidi community",
    "Tglg": "Baybayin, revived in the Philippines",
    "Hano": "Hanunoo, in use in Mindoro",
    "Buhd": "Buhid, in use in Mindoro",
    "Tagb": "Tagbanwa, in use in Palawan",
    "Bugi": "Lontara, in use for Buginese",
}


def build(fw2_path, cldr_path, results=RESULTS):
    index = json.loads((results / "index.json").read_text())
    ref = json.loads((results / "plain" / f"{index['script_order_reference']}.json").read_text())
    scripts = [(s["code"], s["name"]) for s in ref["scripts"]]

    fw2 = defaultdict(int)
    for r in csv.DictReader(open(fw2_path, encoding="utf-8")):
        if r["split"] == "train":
            fw2[FW2_ALIAS.get(r["script"], r["script"])] += int(r["utf8_bytes"])
    cldr = {}
    for line in open(cldr_path, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            f = [x.strip() for x in line.split(";")]
            cldr[f[0]] = {"rank": int(f[1]), "uax31": f[5]}

    rows = []
    for code, name in scripts:
        b, c = fw2.get(code, 0), cldr.get(code, {"rank": None, "uax31": "UNKNOWN"})
        note = ""
        if code == "Latn":
            tier = "latin"
        elif b >= HIGH:
            tier = "high"
        elif b >= MID:
            tier = "mid"
        elif code in LIVING:
            tier, note = "low", LIVING[code]
        elif c["uax31"] in ("RECOMMENDED", "LIMITED_USE"):
            tier = "low"
        else:
            tier = "historic"
        rank = c["rank"] if c["rank"] and c["rank"] <= 32 else ""  # CLDR: ranks above 32 not significant
        rows.append({"code": code, "name": name, "tier": tier, "fw2_bytes": b, "cldr_web_rank": rank,
                     "uax31": c["uax31"], "note": note})

    with open(results / "tiers.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    index["tiers"] = {t: {"label": LABELS[t], "rule": RULES[t],
                          "scripts": [r["code"] for r in rows if r["tier"] == t]} for t in TIERS}
    index["tiers_v1"] = {"high": {"label": "High", "scripts": ["Latn"]},
                         "mid": {"label": "Mid", "scripts": V1_MID},
                         "low": {"label": "Low", "scripts": "all remaining scripts"}}
    index["tier_sources"] = {"fineweb2": FW2_URL, "cldr": CLDR_URL, "table": "results/tiers.tsv"}
    index["metrics"].update({
        "overall": "Overall Acc@5 = (latin + high + mid + low) / 4",
        "non_latin": "Acc@5 = (high + mid + low) / 3",
        "latin": "Acc@5 on Latin",
        "high": "Acc@5 on the high tier (mean over its scripts)",
        "mid": "Acc@5 on the mid tier (mean over its scripts)",
        "low": "Acc@5 on the low tier (mean over its scripts)",
        "historic": "Acc@5 on the historic tier (mean over its scripts); not in overall",
        "macro": "Acc@5, unweighted mean over all scripts",
        "v1": "scores with the tiers of the v1 paper: overall = (high + mid + low) / 3, high = Latn"})
    (results / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    for t in TIERS:
        print(t, len(index["tiers"][t]["scripts"]))


def tier_of(index):
    return {c: t for t in TIERS for c in index["tiers"][t]["scripts"]}


def scores(scripts, partial=False):
    """scripts: [{"code", "tier", "acc5", ...}] with the v2 tier set. Returns the score fields of a results file."""
    def mean(v):
        return sum(v) / len(v) if v else None

    out = {"macro_cer": round(mean([s["cer"] for s in scripts]), 2)}
    if partial:
        return {**out, **{k: None for k in ["overall", "non_latin", "macro", *TIERS]}, "v1": None}
    t = {k: mean([s["acc5"] for s in scripts if s["tier"] == k]) for k in TIERS}
    v1 = {"high": t["latin"], "mid": mean([s["acc5"] for s in scripts if s["code"] in V1_MID]),
          "low": mean([s["acc5"] for s in scripts if s["code"] != "Latn" and s["code"] not in V1_MID])}
    r = lambda x: round(x, 2)
    return {"overall": r((t["latin"] + t["high"] + t["mid"] + t["low"]) / 4),
            "non_latin": r((t["high"] + t["mid"] + t["low"]) / 3),
            **{k: r(t[k]) for k in TIERS},
            "macro": r(mean([s["acc5"] for s in scripts])),
            **out,
            "v1": {"overall": r((v1["high"] + v1["mid"] + v1["low"]) / 3), **{k: r(v) for k, v in v1.items()}}}


def write_result(out, scripts, partial, v1=None):
    """Field order of a results file: names, scores, coverage, scripts (acc5 and cer rounded after scoring)."""
    head = {k: out[k] for k in ["model", "variant", "display", "type"]}
    res = {**head, **scores(scripts, partial)}
    if v1 and not partial:
        res["v1"] = v1
    if "coverage" in out:
        res["coverage"] = out["coverage"]
    res["scripts"] = [{**s, "acc5": round(s["acc5"], 2), "cer": round(s["cer"], 2)} for s in scripts]
    return res


def write_bundle(results=RESULTS):
    """results/all.json: index.json plus every model file it lists, in its order (the leaderboard loads only this).
    results/version.json: a hash of all.json; the page asks for all.json?v=<hash>, so an update is never mixed with cached data."""
    index = json.loads((results / "index.json").read_text())
    models = {v: [json.loads((results.parent / e).read_text()) for e in info["models"]]
              for v, info in index["variants"].items()}
    text = json.dumps({"index": index, "models": models}, ensure_ascii=False, separators=(",", ":")) + "\n"
    (results / "all.json").write_text(text)
    version = hashlib.sha1(text.encode()).hexdigest()[:12]
    (results / "version.json").write_text(json.dumps({"version": version}) + "\n")
    print(f"results/all.json: {sum(map(len, models.values()))} model files, version {version}")


def retier(results=RESULTS):
    index = json.loads((results / "index.json").read_text())
    tier = tier_of(index)
    for variant, info in index["variants"].items():
        for entry in info["models"]:
            p = REPO / entry if (REPO / entry).exists() else results.parent / entry
            out = json.loads(p.read_text())
            scripts = [{**s, "tier": tier[s["code"]]} for s in out["scripts"]]
            # v1 scores as published (computed before per-script rounding), when the file still has them
            v1 = out.get("v1") or ({k: out[k] for k in ["overall", "high", "mid", "low"]}
                                   if "non_latin" not in out and out.get("overall") is not None else None)
            out = write_result(out, scripts, partial="coverage" in out, v1=v1)
            p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
            print(entry, out["overall"], out["non_latin"])
    write_bundle(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write results/tiers.tsv and the tiers of results/index.json")
    b.add_argument("--fw2", required=True, help=f"local copy of {FW2_URL}")
    b.add_argument("--cldr", required=True, help=f"local copy of {CLDR_URL}")
    sub.add_parser("retier", help="recompute the scores of every results file from its per-script numbers")
    sub.add_parser("bundle", help="write results/all.json and results/version.json")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.fw2, a.cldr)
        write_bundle()
    elif a.cmd == "bundle":
        write_bundle()
    else:
        retier()


if __name__ == "__main__":
    main()
