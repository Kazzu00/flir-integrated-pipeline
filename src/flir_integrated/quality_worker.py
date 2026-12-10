"""Run proyecto-FAC's no-reference quality functions inside the vision environment.

Imports metricas_par from the pinned evaluar_denoising script and writes, per frame,
the grain before and after cleaning, edge retention and smoothed colour difference.
The HUD mask excludes HUD pixels, as in the producer's own evaluation.
"""

import json
import sys
from pathlib import Path


def main(request_path):
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    sys.path.insert(0, request["scripts"])
    import cv2

    try:
        import evaluar_denoising as fac
    except ImportError as exc:
        raise SystemExit(f"proyecto-FAC does not expose evaluar_denoising: {exc}")
    if not hasattr(fac, "metricas_par"):
        raise SystemExit("proyecto-FAC does not expose metricas_par")
    rows = []
    for frame in request["frames"]:
        noisy = cv2.imread(frame["nohud"], cv2.IMREAD_COLOR)
        clean = cv2.imread(frame["clean"], cv2.IMREAD_COLOR)
        if noisy is None or clean is None:
            raise SystemExit(f"Cannot read frame pair {frame['name']}")
        mask = cv2.imread(frame["mask"], cv2.IMREAD_GRAYSCALE)
        hud = None if mask is None else mask > 127
        args = (request["frac_bordes"], request["sigma_suave"], hud)
        before = fac.metricas_par(noisy, noisy, *args)
        after = fac.metricas_par(noisy, clean, *args)
        rows.append(
            {
                "name": frame["name"],
                "grano_entrada": before["grano"],
                "grano_salida": after["grano"],
                "retencion_bordes": after["retencion_bordes"],
                "delta_e_suave": after["delta_e_suave"],
            }
        )
    Path(request["output"]).write_text(
        json.dumps({"source": "proyecto-FAC metricas_par", "frames": rows}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv[1])
