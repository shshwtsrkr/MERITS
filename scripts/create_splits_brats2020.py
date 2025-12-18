from __future__ import annotations

import argparse
from pathlib import Path

from data.splits import SplitConfig, create_brats2020_splits_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--survival-csv", type=Path, required=True)
    p.add_argument("--train-root", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-require-seg", action="store_true")
    args = p.parse_args()
    out = create_brats2020_splits_json(
        survival_csv=args.survival_csv,
        train_root=args.train_root,
        out_json=args.out_json,
        split_cfg=SplitConfig(n_splits=args.n_splits, seed=args.seed),
        require_seg=not args.no_require_seg,
    )
    print(str(out))


if __name__ == "__main__":
    main()
