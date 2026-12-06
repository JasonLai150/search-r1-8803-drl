"""Download HotpotQA and 2Wiki, write the fixed question subsets and corpus.

    python scripts/build_corpus.py --data-dir data
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from searchr1.data import build_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n-train", type=int, default=4800)  # 150 steps x 32 questions
    ap.add_argument("--n-dev", type=int, default=1000)
    ap.add_argument("--data-seed", type=int, default=0)
    args = ap.parse_args()
    counts = build_all(args.data_dir, args.n_train, args.n_dev, args.data_seed)
    for name, n in counts.items():
        print(f"{name}: {n}")


if __name__ == "__main__":
    main()
