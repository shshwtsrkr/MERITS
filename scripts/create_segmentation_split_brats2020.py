from __future__ import annotations

import argparse
from pathlib import Path

from data.segmentation_split import SegmentationSplitConfig, create_brats2020_segmentation_split_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--brats-root", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--ratio", type=float, default=0.8)
    args = p.parse_args()
    out = create_brats2020_segmentation_split_json(
        brats_root=args.brats_root, out_json=args.out_json, cfg=SegmentationSplitConfig(ratio=args.ratio)
    )
    print(str(out))


if __name__ == "__main__":
    main()
