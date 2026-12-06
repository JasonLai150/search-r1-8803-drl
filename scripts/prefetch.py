"""Run once on a node with internet (e.g. a login node): cache the model and
build the data, so training and evaluation can run offline.

    python scripts/prefetch.py --model Qwen/Qwen2.5-1.5B-Instruct --data-dir data

The model goes to the Hugging Face cache (set HF_HOME to choose where).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from searchr1.data import build_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=None,
                    help="repeatable; default Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n-train", type=int, default=4800)
    ap.add_argument("--n-dev", type=int, default=1000)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    for model in args.model or ["Qwen/Qwen2.5-1.5B-Instruct"]:
        path = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        print(f"model {model} cached at {path}")

    if not args.skip_data:
        if os.path.exists(os.path.join(args.data_dir, "corpus.jsonl")):
            print(f"{args.data_dir}/corpus.jsonl exists; not rebuilding")
        else:
            for name, n in build_all(args.data_dir, args.n_train, args.n_dev, args.data_seed).items():
                print(f"{name}: {n}")


if __name__ == "__main__":
    main()
