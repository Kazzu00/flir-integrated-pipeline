"""Check the clean Overleaf source, both rendered manuscripts and editorial page attribution."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "allocation", type=Path, help="Reviewed direct page blocks for this exact ZIP"
    )
    args = parser.parse_args()
    root = args.bundle
    pdf = pymupdf.open(root / "main.pdf")
    other = pymupdf.open(root / "work-build/main.pdf")
    with zipfile.ZipFile(root / "Overleaf.zip") as z:
        if z.testzip():
            raise ValueError("Invalid ZIP")
        src = "\n".join(
            re.sub(r"(?<!\\)%[^\n]*", "", z.read(n).decode("utf-8-sig"))
            for n in z.namelist()
            if n.endswith(".tex")
        )
        bib = set(
            re.findall(r"@\w+\s*\{\s*([^,]+)", z.read("local.bib").decode("utf-8-sig"))
        )
        members = len(z.namelist())
    refs = set(
        re.findall(r"\\(?:Fref|fref|ref|eqref|pageref|nameref)\{([^{}#\\]+)\}", src)
    )
    labels = set(re.findall(r"\\label\{([^{}#\\]+)\}", src))
    aux = (root / "main.aux").read_text(encoding="utf-8")
    cited = set(re.findall(r"\\abx@aux@cite\{\d+\}\{([^}]+)\}", aux))
    bbl = set(
        re.findall(
            r"\\entry\{([^}]+)\}", (root / "main.bbl").read_text(encoding="utf-8")
        )
    )
    resolved = set(re.findall(r"\\newlabel\{([^}]+)\}", aux))
    if refs - resolved or refs - labels or cited - bib or cited - bbl:
        raise ValueError(
            f"Unresolved source references or citations: {refs - resolved}, {cited - bbl}"
        )
    previews = root / "review"
    previews.mkdir(exist_ok=True)
    identical = []
    for page, twin in zip(pdf, other, strict=True):
        a = page.get_pixmap(matrix=pymupdf.Matrix(0.75, 0.75), alpha=False)
        b = twin.get_pixmap(matrix=pymupdf.Matrix(0.75, 0.75), alpha=False)
        if (
            a.samples != b.samples
            or page.get_text() != twin.get_text()
            or "??" in page.get_text()
        ):
            raise ValueError(f"Page mismatch or unresolved marker: {page.number + 1}")
        identical.append(hashlib.sha256(a.samples).hexdigest())
        idx = page.number % 12
        if idx == 0:
            sheet = Image.new("RGB", (4 * 238, 3 * 322), "#e7e6e1")
        im = Image.frombytes("RGB", (a.width, a.height), a.samples)
        im.thumbnail((226, 293))
        x = idx % 4 * 238 + 6
        y = idx // 4 * 322 + 4
        sheet.paste(im, (x, y))
        ImageDraw.Draw(sheet).text((x, y + 294), str(page.number + 1), fill="black")
        if idx == 11 or page.number == len(pdf) - 1:
            sheet.save(previews / f"sheet-{page.number // 12 + 1}.jpg", quality=85)
    # Historical editorial convention: direct blocks charged in full on shared pages.
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (
        hashlib.sha256((root / "Overleaf.zip").read_bytes()).hexdigest()
        != allocation["zip_sha256"]
    ):
        raise ValueError("The editorial attribution belongs to a different ZIP")
    direct = {k: set(v) for k, v in allocation["physical_pages"].items()}
    if not direct or not all(
        v and min(v) >= 1 and max(v) <= len(pdf) for v in direct.values()
    ):
        raise ValueError("Invalid direct page range")
    common = set(range(1, len(pdf) + 1)) - set.union(*direct.values())
    stats = {
        k: {
            "direct": len(v),
            "physical_pages": sorted(v),
            "attributed": len(v) + len(common) / 3,
        }
        for k, v in direct.items()
    }
    report = {
        "pages": len(pdf),
        "zip_members": members,
        "cited_keys": len(cited),
        "cross_reference_keys": len(refs),
        "page_text_and_raster_identical": True,
        "render_sha256": identical,
        "common_pages": sorted(common),
        "editorial_estimate_this_revision_only": stats,
    }
    (previews / "verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("render_sha256", "editorial_estimate_this_revision_only")
        }
    )
    print({k: round(v["attributed"], 2) for k, v in stats.items()})


if __name__ == "__main__":
    main()
