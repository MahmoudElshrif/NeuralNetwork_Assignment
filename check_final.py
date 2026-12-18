import re
import sys
import numpy as np

RESULTS_FILE = "train results.txt"
CSV_FILE = "OnlineNewsPopularity.csv"
FEATURES = 58
KEEP_FRACTION = 0.5     # only the best half of the runs get a vote
TEMPERATURE = 0.02      # about the noise level of one score; smaller = best runs dominate
THRESHOLD = 0.5         # weighted vote above this -> bit becomes 1

# new format: "<bits> features=N val=X test=Y"
NEW = re.compile(rf"^([01]{{{FEATURES}}})\s+features=\d+\s+val=([\d.eE+-]+)")
# old format: "<bits> <score>"
OLD = re.compile(rf"^([01]{{{FEATURES}}})\s+([\d.eE+-]+)\s*$")


def load_runs(path):
    best = {}  # bitstring -> best (lowest) score, so duplicated masks only vote once
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = NEW.match(line) or OLD.match(line)
            if not m:
                continue
            bits, score = m.group(1), float(m.group(2))
            if set(bits) == {"1"}:          # the all-features baseline is not a GA result
                continue
            if not np.isfinite(score):
                continue
            if bits not in best or score < best[bits]:
                best[bits] = score
    masks = np.array([[int(b) for b in k] for k in best], dtype=int)
    scores = np.array(list(best.values()), dtype=float)
    return masks, scores


def final_mask(path=RESULTS_FILE):
    masks, scores = load_runs(path)
    if len(masks) == 0:
        raise ValueError("no usable runs found in " + path)

    # keep the better runs (lower score is better)
    n_keep = max(1, int(np.ceil(len(scores) * KEEP_FRACTION)))
    order = np.argsort(scores)[:n_keep]
    masks, scores = masks[order], scores[order]

    # weight by closeness to the best score
    w = np.exp(-(scores - scores.min()) / TEMPERATURE)
    freq = (masks * w[:, None]).sum(axis=0) / w.sum()

    final = (freq > THRESHOLD).astype(int)
    if final.sum() == 0:                    # never return an empty mask
        final[np.argmax(freq)] = 1
    return final.tolist()


def feature_names(csv_path=CSV_FILE):
    # same order as prepare_data(): every column except url, timedelta, shares
    with open(csv_path, encoding="utf-8") as f:
        header = [c.strip() for c in f.readline().strip().split(",")]
    return [c for c in header if c not in ("url", "timedelta", "shares")]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else RESULTS_FILE
    mask = final_mask(path)
    names = feature_names()
    assert len(names) == len(mask) == FEATURES

    print("".join(map(str, mask)))
    print(f"\n{sum(mask)} of {FEATURES} features selected:")
    for name, bit in zip(names, mask):
        if bit:
            print(" ", name)