import os
import numpy as np
from PIL import Image, ImageChops
import re

MASK_DIR = "./results/251209_pore1_sac_inference/prediction_masks"
OUTPUT_DIR = "./results/251209_pore1_sac_inference/combined"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def trim_border(pil_img):
    """自動去除外匡（白色 padding）"""
    bg = Image.new(pil_img.mode, pil_img.size, pil_img.getpixel((0, 0)))
    diff = ImageChops.difference(pil_img, bg)
    bbox = diff.getbbox()
    if bbox:
        return pil_img.crop(bbox)
    return pil_img  


def get_prefixes(mask_dir):
    """自動抓所有 image_xxxxx prefix（從 prompt 圖抓）"""
    prefixes = set()
    for f in os.listdir(mask_dir):
        m = re.match(r"(image_\d+)_part_\d+_prompt\.png", f)
        if m:
            prefixes.add(m.group(1))
    return sorted(prefixes)


def combine_trimmed(prefix, type_name, mask_dir, output_dir, trim=True):
    """
    type_name: 'prompt' 或 'mask'
    trim = True 表示去邊框（prompt）
    trim = False 表示不去邊框（mask）
    """
    imgs = []

    # 依序讀取 part_01 ~ part_16
    for i in range(1, 17):
        filename = f"{prefix}_part_{i:02d}_{type_name}.png"
        path = os.path.join(mask_dir, filename)

        if not os.path.exists(path):
            print(f"[WARNING] missing {path}")
            return

        img = Image.open(path).convert("RGB")

        if trim:
            img = trim_border(img)  # prompt 去邊框

        imgs.append(np.array(img))

    # 找最大尺寸，確保統一 grid
    max_h = max(im.shape[0] for im in imgs)
    max_w = max(im.shape[1] for im in imgs)
    c = imgs[0].shape[2]

    grid = np.ones((4 * max_h, 4 * max_w, c), dtype=np.uint8) * 255  # 白底
    
    idx = 0
    for r in range(4):
        for col in range(4):
            img = imgs[idx]
            h, w, _ = img.shape
            grid[r * max_h:r * max_h + h, col * max_w:col * max_w + w] = img
            idx += 1

    out_img = Image.fromarray(grid)
    out_path = os.path.join(output_dir, f"{prefix}_{type_name}.png")
    out_img.save(out_path)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    prefixes = get_prefixes(MASK_DIR)
    print("Found prefixes:", prefixes)

    for p in prefixes:
        combine_trimmed(p, "prompt", MASK_DIR, OUTPUT_DIR, trim=True)
        combine_trimmed(p, "mask", MASK_DIR, OUTPUT_DIR, trim=False)
