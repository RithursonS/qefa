"""
Export sample CIFAR-10 test images as PNG files for demo use.
Uses the raw CIFAR-10 pickle files — no torch needed.
Saves 3 examples per class to ./demo_images/cifar10/
"""

import os
import pickle
import struct
import zlib
import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

OUT_DIR  = "./demo_images/cifar10"
DATA_DIR = "./data/cifar-10-batches-py"

os.makedirs(OUT_DIR, exist_ok=True)


def load_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    images = d[b"data"].reshape(-1, 3, 32, 32)   # (N, 3, 32, 32)
    labels = d[b"labels"]
    return images, labels


def save_png(array_chw, path, scale=4):
    """Save a (3,H,W) uint8 numpy array as a PNG (no Pillow needed)."""
    c, h, w = array_chw.shape
    nh, nw = h * scale, w * scale

    # Simple nearest-neighbour upscale
    img = array_chw.transpose(1, 2, 0)            # HWC
    img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)  # NHxNWxC

    # Build PNG manually
    def png_chunk(name, data):
        c = zlib.crc32(name + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", c)

    # IHDR
    ihdr_data = struct.pack(">IIBBBBB", nw, nh, 8, 2, 0, 0, 0)
    ihdr = png_chunk(b"IHDR", ihdr_data)

    # IDAT — raw image data with filter byte 0 per row
    raw_rows = b""
    for row in img:
        raw_rows += b"\x00" + row.astype(np.uint8).tobytes()
    compressed = zlib.compress(raw_rows, 9)
    idat = png_chunk(b"IDAT", compressed)

    # IEND
    iend = png_chunk(b"IEND", b"")

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + ihdr + idat + iend)


# Load test batch
images, labels = load_batch(os.path.join(DATA_DIR, "test_batch"))

# Collect 3 examples per class
found = {c: [] for c in range(10)}
for img, lbl in zip(images, labels):
    if len(found[lbl]) < 3:
        found[lbl].append(img)
    if all(len(v) == 3 for v in found.values()):
        break

# Save
saved = []
for class_idx, imgs in found.items():
    class_name = CLASSES[class_idx]
    for i, img in enumerate(imgs):
        filename = f"{class_name}_{i+1}.png"
        path = os.path.join(OUT_DIR, filename)
        save_png(img, path, scale=4)
        saved.append(filename)
        print(f"  Saved: {filename}")

print(f"\nDone — {len(saved)} images in {OUT_DIR}/")
print("\nDemo picks (one per class, 128x128 px):")
for c in CLASSES:
    print(f"  {c}_1.png")
