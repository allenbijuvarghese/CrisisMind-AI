"""
QCRI MEDIC Dataset Ingestion Pipeline
Fetches authentic disaster imagery and ground-truth annotations from the
official Qatar Computing Research Institute (QCRI) MEDIC benchmark:
https://crisisnlp.qcri.org/medic/
Hosted on Hugging Face: QCRI/MEDIC
"""

import os
import sys
import json
import time
import io
import urllib.request
from typing import Dict, List, Set
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGET_DIR = os.path.join(BASE_DIR, "data", "disaster_vision_dataset")
MANIFEST_PATH = os.path.join(TARGET_DIR, "medic_manifest.json")

# Official QCRI MEDIC label mapping
LABEL_MAP = {
    0: "Earthquake",
    1: "Flood",
    2: "Hurricane",
    3: "Fire",
    4: "Landslide",
    5: "Normal",
    6: "Other"
}

TARGET_CLASSES = ["Flood", "Fire", "Landslide", "Earthquake", "Normal"]
TARGET_COUNT_PER_CLASS = 40  # 40 authentic images per class = 200 genuine MEDIC photos

# Offsets covering diverse natural disaster events (Ecuador/Nepal EQ, Greece/California Fires, Houston Floods, Landslides)
OFFSETS = [
    24800, 25000, 25200, 25400,
    29800, 30000, 30200, 30400,
    20000, 20200, 20400,
    0, 200, 500, 1000, 2000,
    35000, 35200, 35400
]

def fetch_medic_data():
    print("=" * 75, flush=True)
    print("  QCRI MEDIC DISASTER DATASET INGESTION", flush=True)
    print("  Source: https://crisisnlp.qcri.org/medic/", flush=True)
    print("  Host  : Hugging Face Official Benchmark (QCRI/MEDIC)", flush=True)
    print("=" * 75, flush=True)

    for cat in TARGET_CLASSES:
        os.makedirs(os.path.join(TARGET_DIR, cat), exist_ok=True)

    manifest_records = []
    seen_paths: Set[str] = set()
    collected = {cat: 0 for cat in TARGET_CLASSES}

    # Count existing MEDIC images
    for cat in TARGET_CLASSES:
        cat_dir = os.path.join(TARGET_DIR, cat)
        existing = [f for f in os.listdir(cat_dir) if f.startswith("medic_") and f.endswith(".jpg")]
        collected[cat] = len(existing)
        for f in existing:
            seen_paths.add(f)

    print(f"Current initial counts: {collected}", flush=True)

    for off in OFFSETS:
        all_done = all(collected[c] >= TARGET_COUNT_PER_CLASS for c in TARGET_CLASSES)
        if all_done:
            print("All class quotas met!", flush=True)
            break

        url = f"https://datasets-server.huggingface.co/rows?dataset=QCRI%2FMEDIC&config=default&split=train&offset={off}&length=100"
        print(f"\n[Scanning Offset {off}]: Requesting rows...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  Warning: Offset {off} request failed ({e}), skipping...", flush=True)
            time.sleep(1)
            continue

        rows = data.get("rows", [])
        print(f"  --> Received {len(rows)} candidate rows from offset {off}", flush=True)

        for r in rows:
            row_idx = r.get("row_idx")
            row_data = r.get("row", {})
            raw_type = row_data.get("disaster_types")
            cat = LABEL_MAP.get(raw_type)

            if not cat or cat not in TARGET_CLASSES:
                continue

            if collected[cat] >= TARGET_COUNT_PER_CLASS:
                continue

            img_path = str(row_data.get("image_path", ""))
            safe_id = f"{row_idx}_{os.path.basename(img_path)}"
            if safe_id in seen_paths:
                continue

            img_src = row_data.get("image", {}).get("src")
            if not img_src:
                continue

            event_name = row_data.get("event_name", "disaster_event")
            damage_sev = row_data.get("damage_severity", "unknown")

            # Download actual disaster image
            try:
                img_req = urllib.request.Request(img_src, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(img_req, timeout=12) as img_resp:
                    img_bytes = img_resp.read()

                with Image.open(io.BytesIO(img_bytes)) as pil_img:
                    if pil_img.width < 120 or pil_img.height < 120:
                        continue
                    clean_rgb = pil_img.convert("RGB")
                    save_name = f"medic_{safe_id}.jpg" if not safe_id.endswith(".jpg") else f"medic_{safe_id}"
                    save_path = os.path.join(TARGET_DIR, cat, save_name)
                    clean_rgb.save(save_path, "JPEG", quality=90)

                seen_paths.add(safe_id)
                collected[cat] += 1
                manifest_records.append({
                    "row_idx": row_idx,
                    "category": cat,
                    "event_name": event_name,
                    "damage_severity": damage_sev,
                    "source": "QCRI MEDIC (crisisnlp.qcri.org/medic)",
                    "file_name": save_name
                })
                print(f"    [+] Saved {cat} #{collected[cat]}/{TARGET_COUNT_PER_CLASS} ({event_name})", flush=True)

            except Exception as e:
                continue

    # Update manifest
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_name": "QCRI MEDIC Benchmark (Multimodal Emergency Dataset for Disaster Response)",
            "official_url": "https://crisisnlp.qcri.org/medic/",
            "huggingface_repo": "https://huggingface.co/datasets/QCRI/MEDIC",
            "classes": TARGET_CLASSES,
            "counts": collected,
            "images": manifest_records
        }, f, indent=2)

    print("\n" + "=" * 75, flush=True)
    print("  QCRI MEDIC INGESTION COMPLETED", flush=True)
    print(f"  Final Image Counts: {collected}", flush=True)
    print(f"  Manifest Created: {MANIFEST_PATH}", flush=True)
    print("=" * 75, flush=True)

if __name__ == "__main__":
    fetch_medic_data()
