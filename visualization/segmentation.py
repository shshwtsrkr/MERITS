from __future__ import annotations

from pathlib import Path

import numpy as np


def save_slice_png(
    *,
    flair: np.ndarray,
    seg: np.ndarray,
    slice_index: int,
    out_path: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(flair[:, :, slice_index], cmap="gray")
    plt.subplot(1, 2, 2)
    plt.imshow(seg[:, :, slice_index])
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()


def save_3d_surfaces_png(
    *,
    seg: np.ndarray,
    out_path: str | Path,
    labels: tuple[int, ...] = (1, 2, 4),
) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage import measure
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")
    colors = {1: (0, 1, 0), 2: (1, 1, 0), 4: (1, 0, 0)}
    for label_val in labels:
        label_mask = (seg == int(label_val)).astype(np.uint8)
        if int(label_mask.sum()) == 0:
            continue
        verts, faces, _, _ = measure.marching_cubes(volume=label_mask, level=0.5, spacing=(1, 1, 1))
        mesh = Poly3DCollection(verts[faces], alpha=0.6)
        mesh.set_facecolor(colors.get(int(label_val), (0.5, 0.5, 0.5)))
        ax.add_collection3d(mesh)
    H, W, D = seg.shape
    ax.set_xlim(0, H)
    ax.set_ylim(0, W)
    ax.set_zlim(0, D)
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()

