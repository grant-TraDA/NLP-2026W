"""Pages for hand-drawn headline boxes (detection recall), as a Label Studio project.

Usage: python scripts/make_labelstudio_tasks.py [--per-period 10]
"""
import argparse
import json
import random
import shutil
import zipfile

import pandas as pd
from PIL import Image

from src.harvest.alto import Line, line_headline_candidates, merge_adjacent, page_size, parse_lines
from src.periods import ROOT

WBC_ZOOM = 1.5  # must match scripts/fetch_wbc_pages.py
OUT = ROOT / "data/labelstudio"
CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Headline" background="#d62728"/>
  </RectangleLabels>
  <TextArea name="text" toName="image" perRegion="true" editable="true" required="false"
            placeholder="optional: the headline text as printed"/>
</View>
"""


def polona_pages(period: str, n: int, rng: random.Random) -> list[dict]:
    meta = pd.read_csv(ROOT / "data/raw/harvest.csv").drop_duplicates("object_id")
    images = pd.read_csv(ROOT / "data/raw/images.csv")
    images = images[(images["page"] == 0) & images["object_id"].isin(meta.loc[meta["period"] == period, "object_id"])]
    available = [
        (ROOT / "data/raw/images" / row.file).is_file()
        and (ROOT / "data/raw/alto" / f"{row.object_id}.zip").is_file()
        for row in images.itertuples()
    ]
    images = images.loc[available].drop_duplicates("object_id")
    rows = images.to_dict("records")
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        with zipfile.ZipFile(ROOT / "data/raw/alto" / f"{r['object_id']}.zip") as z:
            xml = z.read("pages/page0.xml")
        aw, ah = page_size(xml)
        sx, sy = r["width"] / aw, r["height"] / ah
        boxes = [(b.hpos * sx, b.vpos * sy, b.width * sx, b.height * sy, b.text)
                 for b in line_headline_candidates(parse_lines(xml))]
        out.append({"id": r["object_id"], "period": period, "src": ROOT / "data/raw/images" / r["file"],
                    "name": r["file"], "boxes": boxes})
    return out


def wbc_pages(n: int, rng: random.Random) -> list[dict]:
    eds = sorted(p.stem for p in (ROOT / "data/raw/wbc_pages").glob("*.jpg")
                 if (ROOT / f"data/raw/wbc/{p.stem}.json").exists())
    rng.shuffle(eds)
    out = []
    for ed in eds[:n]:
        lines = [Line(**d) for d in json.loads((ROOT / f"data/raw/wbc/{ed}.json").read_text(encoding="utf-8"))]
        boxes = [(b.hpos * WBC_ZOOM, b.vpos * WBC_ZOOM, b.width * WBC_ZOOM, b.height * WBC_ZOOM, b.text)
                 for b in merge_adjacent(line_headline_candidates(lines))]
        out.append({"id": f"wbc{ed}", "period": "prl", "src": ROOT / f"data/raw/wbc_pages/{ed}.jpg",
                    "name": f"wbc{ed}_p0.jpg", "boxes": boxes})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-period", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.per_period < 1:
        ap.error("--per-period must be positive")
    rng = random.Random(args.seed)
    pages = (polona_pages("interwar", args.per_period, rng) + polona_pages("occupation", args.per_period, rng)
             + wbc_pages(args.per_period, rng))
    if not pages:
        ap.error("No page images with matching OCR found. See annotation/label-studio-j4.md.")
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    blank, predicted, det = [], [], []
    for p in pages:
        shutil.copy(p["src"], OUT / "images" / p["name"])
        with Image.open(p["src"]) as image:
            W, H = image.size
        data = {"image": f"/data/local-files/?d=images/{p['name']}", "period": p["period"]}
        blank.append({"data": data})
        result = [{"type": "rectanglelabels", "from_name": "label", "to_name": "image",
                   "original_width": W, "original_height": H,
                   "value": {"x": x / W * 100, "y": y / H * 100, "width": w / W * 100,
                             "height": h / H * 100, "rotation": 0, "rectanglelabels": ["Headline"]}}
                  for x, y, w, h, _ in p["boxes"]]
        predicted.append({"data": data, "predictions": [{"model_version": "line-rule", "result": result}]})
        det += [{"object_id": p["id"], "page": 0, "x": round(x, 1), "y": round(y, 1), "w": round(w, 1),
                 "h": round(h, 1), "score": 1.0, "text": t} for x, y, w, h, t in p["boxes"]]
    (OUT / "tasks_blank.json").write_text(json.dumps(blank, ensure_ascii=False, indent=1), encoding="utf-8")
    # PRL pages show the newspaper and date next to headlines the team labels blind:
    # import them only after the team batch is done.
    for name, is_prl in (("tasks_blank_1_1918-45.json", False), ("tasks_blank_2_prl.json", True)):
        part = [t for t in blank if (t["data"]["period"] == "prl") == is_prl]
        (OUT / name).write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "tasks_predicted.json").write_text(json.dumps(predicted, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "label_config.xml").write_text(CONFIG, encoding="utf-8")
    columns = ["object_id", "page", "x", "y", "w", "h", "score", "text"]
    pd.DataFrame(det, columns=columns).to_csv(OUT / "detections_line.csv", index=False, encoding="utf-8-sig")
    counts = pd.Series([p["period"] for p in pages]).value_counts().to_dict()
    print(f"{len(pages)} pages {counts}, {len(det)} detector boxes -> {OUT}")
    for period in ("interwar", "occupation", "prl"):
        if counts.get(period, 0) < args.per_period:
            print(f"{period}: {counts.get(period, 0)}/{args.per_period} pages available")


if __name__ == "__main__":
    main()
