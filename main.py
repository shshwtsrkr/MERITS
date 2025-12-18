from __future__ import annotations

from config import SegmentationConfig, SurvivalConfig, default_paths
from pipeline import run


def main() -> None:
    paths = default_paths()
    run(paths, SegmentationConfig(), SurvivalConfig())


if __name__ == "__main__":
    main()
