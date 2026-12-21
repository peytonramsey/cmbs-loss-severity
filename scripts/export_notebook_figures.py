"""Save the charts embedded in the notebooks' saved outputs as PNG files.

The models are not re-run: this copies the exact images the notebooks produced.

Usage:
    python scripts/export_notebook_figures.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "figures" / "notebook"

# (notebook, n-th image in the notebook, counting from 0) -> output file name
FIGURES = {
    ("01-office-distress.ipynb", 0): "nb01_severity_by_group.png",
    ("02-severity-modeling.ipynb", 0): "nb02_linear_regression_pred_vs_true.png",
    ("02-severity-modeling.ipynb", 1): "nb02_xgboost_pred_vs_true.png",
}


def main() -> None:
    """Find each listed image in the notebook JSON and write it to disk."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for (nb_name, img_idx), out_name in FIGURES.items():
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text())
        images = [
            o["data"]["image/png"]
            for c in nb["cells"]
            for o in c.get("outputs", [])
            if "image/png" in o.get("data", {})
        ]
        (OUT_DIR / out_name).write_bytes(base64.b64decode(images[img_idx]))
        print(f"{nb_name} image {img_idx} -> {OUT_DIR.relative_to(ROOT) / out_name}")


if __name__ == "__main__":
    main()
