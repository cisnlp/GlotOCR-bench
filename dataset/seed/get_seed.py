"""Sample seed sentences per script from the GlotLID corpus.

Reads the trained text of a GlotLID corpus clone (its data/ folder: data/LABEL/LABEL_source.txt) and writes one
CSV per script (columns: language, text, source) to the output folder.

Not used:
- zxx_* labels (no language: random text, code, HTML, URLs, math, symbols);
- synthetic and random files (source synthetic*, random*);
- machine-made variants of other files, named LABEL_source-variant.txt (-nfd, -plain, -offspell, ...);
  second files of a source (-1, -2) are real text and are used.

Usage:
    python get_seed.py --corpus path/to/glotlid-corpus --out seed_data
"""

import argparse
import random
from pathlib import Path

import pandas as pd
import regex as re

MIN_CHARS = 30
MAX_CHARS = 100
LONG_CHAR_THRESHOLD = 60
LEAST_CHAR_LEN = 2
MAX_PER_FILE_PER_ROUND = 5

# samples per script; scripts not listed get DEFAULT_CAP
CAPS = {"Latn": 4000, "Cyrl": 400, "Arab": 400, "Hani": 400, "Deva": 400}
DEFAULT_CAP = 110

# sources read last (Bibles, lyrics); _jw lines are only a last fallback
LOW_PRIORITY_TAGS = ("_lyrics", "_pbc", "_cbc", "_jw")


# ---------------------------------------------------------
# Corpus files
# ---------------------------------------------------------
def source_of(path):
    """Source tag of LABEL_source.txt, as written (e.g. cbc, cbc-2, googlefonts+aii)."""
    return path.stem.split("_")[-1]


def is_excluded(label, source):
    if label.startswith("zxx_"):
        return True
    if source.startswith(("synthetic", "random")):
        return True
    variant = source.split("-", 1)[1] if "-" in source else ""
    return variant != "" and not variant.isdigit()


def corpus_files(corpus_dir):
    """{script: [(label, path, source), ...]} for the used files of data/, sorted by label and file name."""
    data = Path(corpus_dir) / "data"
    if not data.is_dir():
        raise SystemExit(f"{data} not found: --corpus must be a GlotLID corpus clone with a data/ folder")
    by_script = {}
    excluded = 0
    for folder in sorted(data.iterdir()):
        parts = folder.name.split("_")
        if not folder.is_dir() or len(parts) != 2:
            continue
        for txt_file in sorted(folder.glob("*.txt")):
            source = source_of(txt_file)
            if is_excluded(folder.name, source):
                excluded += 1
            else:
                by_script.setdefault(parts[1], []).append((folder.name, txt_file, source))
    used = sum(len(v) for v in by_script.values())
    print(f"{used} files used, {excluded} excluded (zxx, synthetic, random, machine-made variants)")
    return by_script


class LineReader:
    """Reads a file in turns without keeping it open between turns (a script can have thousands of files)."""

    def __init__(self, path):
        self.path = path
        self.pos = 0
        self.done = False
        self._f = None

    def __enter__(self):
        if not self.done:
            self._f = open(self.path, "r", encoding="utf-8")
            self._f.seek(self.pos)
        return self

    def readline(self):
        if self.done:
            return ""
        line = self._f.readline()
        if not line:
            self.done = True
        return line

    def __exit__(self, *exc):
        if self._f is not None:
            self.pos = self._f.tell()
            self._f.close()
            self._f = None


# ---------------------------------------------------------
# Generate overlapping chunks
# ---------------------------------------------------------
def generate_chunks(text, min_chars, max_chars):

    chunks = []

    if " " in text:
        tokens = text.split()
        joiner = " "
    else:
        tokens = re.findall(r"\X", text)
        joiner = ""

    if len(tokens) < 2:
        return chunks

    avg_len = sum(len(t) for t in tokens[:10]) / min(len(tokens), 10)
    window_size = max(2, int(min_chars / max(avg_len, 1)))
    step_size = max(1, int(window_size * 0.8))

    for i in range(0, len(tokens) - window_size + 1, step_size):

        chunk_tokens = tokens[i:i + window_size]
        chunk = joiner.join(chunk_tokens)

        j = i + window_size
        while len(chunk) < min_chars and j < len(tokens):
            chunk_tokens.append(tokens[j])
            chunk = joiner.join(chunk_tokens)
            j += 1

        if len(chunk) <= max_chars:
            chunks.append(chunk)

    return chunks


# ---------------------------------------------------------
# Sampling
# ---------------------------------------------------------
def sample_script(files, script, seed=42):
    """Sample up to the script's cap of lines from files [(label, path, source), ...].

    Pass 1 reads all files round robin (MAX_PER_FILE_PER_ROUND lines per file and round) and keeps lines of
    MIN_CHARS..MAX_CHARS characters. If the cap is not reached, it adds chunks of long lines (pass 2),
    lines of other lengths, longest first (pass 3), and _jw lines (pass 4).
    """
    if not files:
        return None

    print(f"\nProcessing script: {script}")
    random.seed(seed)
    max_cap = CAPS.get(script, DEFAULT_CAP)

    files = list(files)
    random.shuffle(files)
    is_low = [any(tag in path.name.lower() for tag in LOW_PRIORITY_TAGS) for _, path, _ in files]
    files = [x for x, low in zip(files, is_low) if not low] + [x for x, low in zip(files, is_low) if low]

    collected = []
    seen_texts = set()
    outside_bucket = []
    long_bucket = []
    jw_bucket = []

    def add(label, text, source):
        collected.append({"language": label, "text": text, "source": source})
        seen_texts.add(text)
        return len(collected) >= max_cap

    # PASS 1: round robin
    readers = [(label, path, source, "_jw" in path.name.lower(), LineReader(path)) for label, path, source in files]
    cap_reached = False
    active = True

    while active and len(collected) < max_cap:
        active = False
        for label, path, source, is_jw, reader in readers:
            if reader.done:
                continue
            with reader:
                taken = 0
                while taken < MAX_PER_FILE_PER_ROUND:
                    line = reader.readline()
                    if not line:
                        break
                    active = True
                    text = line.strip()

                    if not text or text in seen_texts:
                        continue
                    char_len = len(text)
                    if char_len < LEAST_CHAR_LEN:
                        continue

                    if MIN_CHARS <= char_len <= MAX_CHARS and not is_jw:
                        taken += 1
                        if add(label, text, source):
                            cap_reached = True
                            break
                    else:
                        if is_jw:
                            jw_bucket.append((label, text, source))
                        else:
                            outside_bucket.append((label, text, char_len, source))
                        if char_len > LONG_CHAR_THRESHOLD and not is_jw:
                            long_bucket.append((label, text, source))
            if cap_reached:
                break

    # PASS 2: chunks of long lines
    if len(collected) < max_cap:
        all_chunks = []
        for label, text, source in long_bucket:
            for chunk in generate_chunks(text, MIN_CHARS, MAX_CHARS):
                if chunk not in seen_texts:
                    all_chunks.append((label, chunk, source))
        random.shuffle(all_chunks)
        for label, chunk, source in all_chunks:
            if chunk not in seen_texts and add(label, chunk, source):
                cap_reached = True
                break

    # PASS 3: lines outside the length range (too long first, longest first; then too short, longest first)
    if len(collected) < max_cap:
        outside_bucket.sort(key=lambda x: (
            0 if x[2] > MAX_CHARS else 2 if x[2] < MIN_CHARS else 1,
            -x[2] if x[2] < MIN_CHARS else x[2],
        ))
        for label, text, _, source in outside_bucket:
            if text not in seen_texts and add(label, text, source):
                cap_reached = True
                break

    # PASS 4: _jw lines
    if len(collected) < max_cap:
        for label, text, source in jw_bucket:
            if text not in seen_texts and add(label, text, source):
                cap_reached = True
                break

    if cap_reached:
        print(f"Cap reached ({max_cap}) for {script}: {len(collected)}.")
    else:
        print(f"Warning: Only {len(collected)} samples collected (cap={max_cap}) for {script}.")

    return pd.DataFrame(collected)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="GlotLID corpus clone (folder with data/)")
    ap.add_argument("--out", default="seed_data", help="output folder (default: seed_data)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scripts", nargs="*", help="only these scripts (default: all)")
    args = ap.parse_args()

    output_dir = Path(args.out)
    output_dir.mkdir(exist_ok=True)
    by_script = corpus_files(args.corpus)
    scripts = args.scripts or sorted(by_script)
    print(f"Detected scripts: {scripts}")

    for script in scripts:
        df = sample_script(by_script.get(script, []), script, seed=args.seed)
        if df is not None:
            output_file = output_dir / f"{script}.csv"
            df.to_csv(output_file, index=False)
            print(f"Saved {output_file}")

    print("\nAll scripts processed.")


if __name__ == "__main__":
    main()
