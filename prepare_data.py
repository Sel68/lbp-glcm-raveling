"""Extract stitched road images and build a balanced, non-overlapping 128x128 patch dataset.

Mask color mapping (visually inferred — no legend file was provided in the archive):
    Black   (  0,   0,   0): background / non-road / padding / occluded pixels (excluded)
    White   (255, 255, 255): intact pavement                      -> no_raveling (0)
    Red     (255,   0,   0): cracks                               -> no_raveling (0)
    Pink    (255, 150, 150): sealed cracks / joints               -> no_raveling (0)
    Magenta (255,   0, 255): painted road markings                -> no_raveling (0)
    Yellow  (255, 255,   0): surface loss / potholes / spalling /
                             severe raveling-like distress (proxy)-> raveling (1)
"""

from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
OUTER_ZIP = BASE_DIR / "drive-download-20261223T144744Z-1-001.zip"
DATA_DIR = BASE_DIR / "data"
PATCH_DIR = BASE_DIR / "patches"
OUT_DIR = BASE_DIR / "outputs"

PATCH_SIZE = 128          # non-overlapping patches (~30x30 cm native resolution)
MIN_YELLOW_FRAC = 0.05    # >= 5% yellow pixels (~819 px) for raveling proxy class
CRACK_FRAC_THR = 0.01     # >= 1% red/pink pixels labels a crack negative subtype
MARK_FRAC_THR = 0.05      # >= 5% magenta pixels labels a marking negative subtype
SEED = 42


def extract_if_needed() -> None:
    """Unzip nested section archives into data/ if not already extracted."""
    if DATA_DIR.exists() and any(DATA_DIR.glob("section*/stichedHR/images/*.png")):
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTER_ZIP) as outer:
        for name in sorted(outer.namelist()):
            sec = name.replace("_stichedHR.zip", "")
            tmp_zip = DATA_DIR / name
            tmp_zip.write_bytes(outer.read(name))
            with zipfile.ZipFile(tmp_zip) as inner:
                inner.extractall(DATA_DIR / sec)
            tmp_zip.unlink()
            print(f"Extracted {sec}")


def parse_mask_colors(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Classify each RGB mask pixel into semantic regions."""
    r, g, b = mask[:, :, 0].astype(np.int16), mask[:, :, 1].astype(np.int16), mask[:, :, 2].astype(np.int16)
    return {
        "black": (r < 40) & (g < 40) & (b < 40),
        "yellow": (r > 200) & (g > 200) & (b < 80),
        "crack": ((r > 200) & (g < 80) & (b < 80)) | ((r > 200) & (g > 80) & (g < 200) & (b > 80) & (b < 200)),
        "marking": (r > 200) & (g < 80) & (b > 200),
    }


def sample_section_negatives(candidates: list[dict], target: int, rng: np.random.Generator) -> list[dict]:
    """Sample negatives matching the paper's diversity (intact, cracks, markings)."""
    by_type = {"intact": [], "crack": [], "marking": []}
    for row in candidates:
        by_type[row["subtype"]].append(row)
    for rows in by_type.values():
        rng.shuffle(rows)

    quotas = {
        "crack": round(target * 0.30),
        "marking": round(target * 0.10),
        "intact": target,  # filled after crack & marking
    }
    chosen: list[dict] = []
    for key in ("crack", "marking"):
        take = min(quotas[key], len(by_type[key]))
        chosen.extend(by_type[key][:take])
        by_type[key] = by_type[key][take:]

    remaining = target - len(chosen)
    chosen.extend(by_type["intact"][:remaining])
    if len(chosen) < target:
        leftover = by_type["crack"] + by_type["marking"] + by_type["intact"][remaining:]
        chosen.extend(leftover[: target - len(chosen)])
    return chosen


def save_sample_grid(df: pd.DataFrame, out_path: Path) -> None:
    """Save a quick visual audit grid of raveling vs no-raveling subtypes."""
    rng = np.random.default_rng(SEED)
    rows_spec = [
        ("raveling (yellow mask)", df[df["label"] == 1]),
        ("no_raveling: intact", df[df["subtype"] == "intact"]),
        ("no_raveling: crack/sealed", df[df["subtype"] == "crack"]),
        ("no_raveling: marking", df[df["subtype"] == "marking"]),
    ]
    n_cols, pad, top = 8, 6, 22
    canvas = Image.new("RGB", (n_cols * (PATCH_SIZE + pad) + pad, len(rows_spec) * (PATCH_SIZE + top + pad) + pad), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (title, sub) in enumerate(rows_spec):
        y0 = pad + r_idx * (PATCH_SIZE + top + pad)
        draw.text((pad, y0), f"{title} (n={len(sub)})", fill=(255, 255, 255))
        sample_idx = rng.choice(len(sub), size=min(n_cols, len(sub)), replace=False)
        for c_idx, idx in enumerate(sample_idx):
            rec = sub.iloc[idx]
            patch = Image.open(BASE_DIR / rec["rel_path"])
            x0 = pad + c_idx * (PATCH_SIZE + pad)
            canvas.paste(patch, (x0, y0 + top))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    extract_if_needed()
    rng = np.random.default_rng(SEED)

    # Clear previous patches if re-running so counts stay exact
    for sub in ("raveling", "no_raveling"):
        d = PATCH_DIR / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    records: list[dict] = []
    for sec_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir() and p.name.startswith("section")):
        sec = sec_dir.name
        img_dir = sec_dir / "stichedHR" / "images"
        msk_dir = sec_dir / "stichedHR" / "masks"
        pos_cands, neg_cands = [], []

        for msk_path in sorted(msk_dir.glob("*.png")):
            img_path = img_dir / msk_path.name
            if not img_path.exists():
                continue
            img = np.array(Image.open(img_path).convert("RGB"))
            msk = np.array(Image.open(msk_path).convert("RGB"))
            cls = parse_mask_colors(msk)
            invalid = cls["black"] | (img.max(axis=2) == 0)

            h, w = img.shape[:2]
            for y in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
                for x in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
                    if invalid[y : y + PATCH_SIZE, x : x + PATCH_SIZE].any():
                        continue  # skip any patch touching black padding or background
                    yf = float(cls["yellow"][y : y + PATCH_SIZE, x : x + PATCH_SIZE].mean())
                    cf = float(cls["crack"][y : y + PATCH_SIZE, x : x + PATCH_SIZE].mean())
                    mf = float(cls["marking"][y : y + PATCH_SIZE, x : x + PATCH_SIZE].mean())

                    item = {
                        "section": sec,
                        "source_image": msk_path.name,
                        "x": x,
                        "y": y,
                        "yellow_frac": yf,
                        "crack_frac": cf,
                        "mark_frac": mf,
                    }
                    if yf >= MIN_YELLOW_FRAC:
                        item["label"], item["subtype"] = 1, "raveling"
                        pos_cands.append(item)
                    elif yf == 0.0:
                        item["label"] = 0
                        if cf >= CRACK_FRAC_THR:
                            item["subtype"] = "crack"
                        elif mf >= MARK_FRAC_THR:
                            item["subtype"] = "marking"
                        else:
                            item["subtype"] = "intact"
                        neg_cands.append(item)

        # Match negative count 1:1 within each section to prevent section confounding
        neg_sel = sample_section_negatives(neg_cands, len(pos_cands), rng)
        print(
            f"{sec:10s}: pos={len(pos_cands):2d}, neg={len(neg_sel):2d} "
            f"(intact={sum(r['subtype']=='intact' for r in neg_sel)}, "
            f"crack={sum(r['subtype']=='crack' for r in neg_sel)}, "
            f"marking={sum(r['subtype']=='marking' for r in neg_sel)})"
        )

        # Cache source images per filename when saving selected patches
        img_cache: dict[str, np.ndarray] = {}
        for item in pos_cands + neg_sel:
            fn = item["source_image"]
            if fn not in img_cache:
                img_cache[fn] = np.array(Image.open(img_dir / fn).convert("RGB"))
            y, x = item["y"], item["x"]
            patch = img_cache[fn][y : y + PATCH_SIZE, x : x + PATCH_SIZE]
            folder = "raveling" if item["label"] == 1 else "no_raveling"
            out_name = f"{sec}_{Path(fn).stem}_y{y}_x{x}.png"
            rel_path = Path("patches") / folder / out_name
            Image.fromarray(patch).save(BASE_DIR / rel_path)
            item["rel_path"] = str(rel_path)
            records.append(item)

    df = pd.DataFrame(records)
    df.to_csv(PATCH_DIR / "metadata.csv", index=False)
    save_sample_grid(df, OUT_DIR / "sample_patches.png")
    print(f"\nSaved {len(df)} patches ({(df['label']==1).sum()} raveling, {(df['label']==0).sum()} no_raveling) -> {PATCH_DIR}")
    print(f"Metadata -> {PATCH_DIR / 'metadata.csv'}")
    print(f"Sample grid -> {OUT_DIR / 'sample_patches.png'}")


if __name__ == "__main__":
    main()
