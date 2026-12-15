"""
Build a small YOLO-format training set from UVH-26 (IISc, CC BY 4.0) without
downloading the full 90 GB: pick N train / M val images, download only those,
shrink them to 960 px JPEG, and convert the COCO JSON boxes to YOLO txt.

UVH-26's 14 classes are merged into the 5 this project counts:
    bike  <- Two-wheeler, bicycle
    auto  <- Three-wheeler
    car   <- Hatchback, Sedan, SUV, MUV, Van
    bus   <- Bus, Mini-bus, tempo-traveller
    truck <- Truck, LCV
    (Others is dropped)

Usage (Colab or local; needs: pip install huggingface_hub pillow requests):
    python ai/train/prepare_uvh26.py --train 4000 --val 800 --out datasets/uvh26_5cls
Then train with the data.yaml it writes (see train_nano_colab.ipynb).
"""

import argparse
import io
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from PIL import Image

REPO = "iisc-aim/UVH-26"
CLASSES = ["bike", "auto", "car", "bus", "truck"]
UVH_TO_OURS = {
    "two-wheeler": "bike", "bicycle": "bike",
    "three-wheeler": "auto",
    "hatchback": "car", "sedan": "car", "suv": "car", "muv": "car", "van": "car",
    "bus": "bus", "mini-bus": "bus", "tempo-traveller": "bus",
    "truck": "truck", "lcv": "truck",
}  # fmt: skip
SPLITS = {"train": "UVH-26-Train", "val": "UVH-26-Val"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=4000, help="train images to take")
    p.add_argument("--val", type=int, default=800, help="val images to take")
    p.add_argument("--out", default="datasets/uvh26_5cls")
    p.add_argument("--size", type=int, default=960, help="resize long side to this")
    p.add_argument(
        "--labels", default="MV", choices=["MV", "ST"], help="UVH-26 label variant"
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_coco(split_dir, variant):
    path = hf_hub_download(
        REPO, f"{split_dir}/UVH-26-{variant}-{split_dir.split('-')[-1]}.json",
        repo_type="dataset",
    )  # fmt: skip
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_yolo(coco):
    """image file basename -> (width, height, [yolo label lines])"""
    cat = {}
    for c in coco["categories"]:
        ours = UVH_TO_OURS.get(c["name"].strip().lower())
        cat[c["id"]] = CLASSES.index(ours) if ours else None
    images = {im["id"]: im for im in coco["images"]}
    lines = {im_id: [] for im_id in images}
    for a in coco["annotations"]:
        cls = cat.get(a["category_id"])
        if cls is None:
            continue
        im = images[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        if w <= 1 or h <= 1:
            continue
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        lines[a["image_id"]].append(f"{cls} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
    return {
        Path(images[i]["file_name"]).name: (images[i]["width"], images[i]["height"], ls)
        for i, ls in lines.items()
    }


def main():
    args = parse_args()
    out = Path(args.out)
    rng = random.Random(args.seed)
    api = HfApi()
    all_files = api.list_repo_files(REPO, repo_type="dataset")

    stats = Counter()
    for split, n in (("train", args.train), ("val", args.val)):
        split_dir = SPLITS[split]
        labels = to_yolo(load_coco(split_dir, args.labels))
        remote = {
            Path(f).name: f
            for f in all_files
            if f.startswith(f"{split_dir}/") and f.lower().endswith((".png", ".jpg"))
        }
        names = sorted(k for k in labels if k in remote and labels[k][2])
        rng.shuffle(names)
        names = names[:n]
        print(f"{split}: {len(names)} images (of {len(remote)} available)")

        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        def fetch(name):
            stem = Path(name).stem
            dst = img_dir / f"{stem}.jpg"
            if not dst.exists():
                url = hf_hub_url(REPO, remote[name], repo_type="dataset")
                for attempt in range(3):  # straight to memory: no 3.5 MB PNG on disk
                    try:
                        r = requests.get(url, timeout=60)
                        r.raise_for_status()
                        break
                    except requests.RequestException:
                        if attempt == 2:
                            raise
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                im.thumbnail((args.size, args.size))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=92)
                dst.write_bytes(buf.getvalue())
            (lbl_dir / f"{stem}.txt").write_text("\n".join(labels[name][2]) + "\n")
            return labels[name][2]

        with ThreadPoolExecutor(args.workers) as ex:
            for k, ls in enumerate(ex.map(fetch, names), 1):
                for line in ls:
                    stats[(split, CLASSES[int(line.split()[0])])] += 1
                if k % 200 == 0:
                    print(f"  {k}/{len(names)}")

    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    )
    print("\nBoxes per class:")
    for split in ("train", "val"):
        print(f"  {split}: " + ", ".join(f"{c} {stats[(split, c)]}" for c in CLASSES))
    print(f"\nDone. Dataset config: {yaml}")


if __name__ == "__main__":
    main()
