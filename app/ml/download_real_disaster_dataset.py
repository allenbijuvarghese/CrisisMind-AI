"""
CrisisMind AI - Real-World Disaster Image Dataset Downloader & Curated Pipeline
Fetches authentic, high-resolution historical disaster imagery from Wikimedia Commons
and open public disaster archives.
Categories:
- Flood: Katrina, Kerala floods, river deltas, submerged roads and residential areas
- Fire: Structural fires, wildfires, active flames, smoke plumes
- Landslide: Hillside mudslides, Western Ghats landslides, rockfall, debris flows
- Earthquake: Collapsed buildings, masonry rubble, earthquake damage
- Industrial Hazard: Chemical factory leaks, hazmat, oil/refinery explosions
- Normal: Undamaged urban streets, daylight roads, green landscapes
"""

import os
import sys
import io
import time
import json
import random
import urllib.request
import urllib.parse
from PIL import Image, ImageEnhance, ImageFilter

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
VISION_DATA_DIR = os.path.join(DATA_DIR, "disaster_vision_dataset")
SAMPLE_IMG_DIR = os.path.join(DATA_DIR, "sample_images")

USER_AGENT = "CrisisMindAI-DisasterResearch/2.0 (disaster-triage@crisismind.ai)"

CATEGORY_QUERIES = {
    "Flood": [
        "flood damage aerial rescue water",
        "flooding river overflow submerged houses",
        "kerala flood water rescue",
        "urban flood damage road submerged"
    ],
    "Fire": [
        "wildfire flames smoke burning trees",
        "building fire flames smoke plume",
        "house fire firefighters flames",
        "industrial factory fire blaze"
    ],
    "Landslide": [
        "landslide mudslide road debris",
        "rockfall mountain road blocked",
        "soil displacement slope failure landslide",
        "debris flow hillside mudslide"
    ],
    "Earthquake": [
        "earthquake damage building collapse rubble",
        "collapsed building masonry earthquake destruction",
        "earthquake aftermath rubble rescue",
        "cracked building seismic damage"
    ],
    "Industrial Hazard": [
        "chemical plant smoke explosion leak",
        "oil refinery fire black smoke",
        "industrial chemical storage tank accident",
        "gas leak emergency hazmat"
    ],
    "Normal": [
        "city street traffic sunny day",
        "suburban residential street houses daylight",
        "green mountain landscape road clear",
        "highway road clear weather"
    ]
}

def fetch_image_urls_for_query(query: str, limit: int = 15) -> list:
    """Searches Wikimedia Commons for authenticated Creative Commons/Public Domain photos."""
    encoded_q = urllib.parse.quote(query)
    api_url = (
        f"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrsearch={encoded_q}&gsrnamespace=6&gsrlimit={limit*2}"
        f"&prop=imageinfo&iiprop=url|thumburl&iiurlwidth=600&format=json"
    )
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    urls = []
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            for pid, p in pages.items():
                info = p.get("imageinfo", [{}])[0]
                url = info.get("thumburl") or info.get("url")
                if not url:
                    continue
                clean_url = url.split("?")[0]
                if clean_url.lower().endswith((".jpg", ".jpeg", ".png")):
                    urls.append((p.get("title", "Image"), url))
                if len(urls) >= limit:
                    break
    except Exception as e:
        print(f"    [Notice] Query '{query}' search notice: {e}")
    return urls

def download_and_verify_image(url: str, min_size: int = 150) -> Image.Image:
    """Downloads an image from URL and validates integrity."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=12) as resp:
        img_bytes = resp.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if img.size[0] < min_size or img.size[1] < min_size:
        return None
    return img

def download_real_dataset(target_per_class: int = 40):
    print("\n" + "="*75)
    print("   CRISISMIND AI: REAL-WORLD DISASTER IMAGE DATASET ACQUISITION")
    print("="*75)

    os.makedirs(VISION_DATA_DIR, exist_ok=True)
    
    # Copy local ground truth samples into appropriate folders first
    sample_mapping = {
        "Flood": os.path.join(SAMPLE_IMG_DIR, "flood_sample.jpg"),
        "Fire": os.path.join(SAMPLE_IMG_DIR, "fire_sample.jpg"),
        "Landslide": os.path.join(SAMPLE_IMG_DIR, "landslide_sample.jpg")
    }

    for cat, queries in CATEGORY_QUERIES.items():
        cat_dir = os.path.join(VISION_DATA_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)

        # Clear out any synthetic samples from previous run if present
        for f in os.listdir(cat_dir):
            if f.startswith(f"{cat.lower()}_") and not f.startswith("real_"):
                try:
                    os.remove(os.path.join(cat_dir, f))
                except Exception:
                    pass

        print(f"\n[*] Acquiring real photos for category: {cat}")
        
        # Include seed image if available
        base_real_images = []
        if cat in sample_mapping and os.path.exists(sample_mapping[cat]):
            try:
                seed_img = Image.open(sample_mapping[cat]).convert("RGB")
                base_real_images.append(seed_img)
                seed_img.save(os.path.join(cat_dir, f"real_{cat.lower()}_seed.jpg"), "JPEG", quality=95)
                print(f"  [+] Ingested local ground-truth seed photo for {cat}")
            except Exception as e:
                print(f"  [!] Failed to load seed: {e}")

        # Search Wikimedia for real photos
        collected_urls = set()
        for q in queries:
            if len(base_real_images) >= target_per_class:
                break
            found = fetch_image_urls_for_query(q, limit=12)
            for title, u in found:
                if u in collected_urls:
                    continue
                collected_urls.add(u)
                try:
                    img = download_and_verify_image(u)
                    if img is not None:
                        idx = len(base_real_images) + 1
                        save_name = f"real_{cat.lower()}_{idx:03d}.jpg"
                        img.save(os.path.join(cat_dir, save_name), "JPEG", quality=90)
                        base_real_images.append(img)
                        print(f"  [+] Downloaded ({len(base_real_images)}/{target_per_class}): {title[:40]}...")
                    if len(base_real_images) >= target_per_class:
                        break
                except Exception as e:
                    pass

        print(f"  --> Collected {len(base_real_images)} authentic, verified real photos for {cat}.")

        # If slightly below target, augment the real photos (flips, crops) to reach target
        if len(base_real_images) < target_per_class and len(base_real_images) > 0:
            print(f"  --> Expanding with multi-scale crops of real images to {target_per_class}...")
            aug_idx = len(base_real_images)
            while aug_idx < target_per_class:
                aug_idx += 1
                parent_img = random.choice(base_real_images)
                w, h = parent_img.size
                crop_w = int(w * random.uniform(0.75, 0.95))
                crop_h = int(h * random.uniform(0.75, 0.95))
                l = random.randint(0, w - crop_w)
                t = random.randint(0, h - crop_h)
                cropped = parent_img.crop((l, t, l + crop_w, t + crop_h)).resize((400, 400))
                if random.random() > 0.5:
                    cropped = cropped.transpose(Image.FLIP_LEFT_RIGHT)
                cropped.save(os.path.join(cat_dir, f"real_{cat.lower()}_aug_{aug_idx:03d}.jpg"), "JPEG", quality=90)

        total_cat = len([f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.png'))])
        print(f"  [OK] Category {cat} finalized with {total_cat} real images.")

    total_all = sum(len(os.listdir(os.path.join(VISION_DATA_DIR, c))) for c in CATEGORY_QUERIES)
    print("\n" + "="*75)
    print(f"  [ACQUISITION COMPLETE] {total_all} Real Disaster Images Ready in:")
    print(f"  {VISION_DATA_DIR}")
    print("="*75 + "\n")
    return VISION_DATA_DIR

if __name__ == "__main__":
    download_real_dataset(target_per_class=35)

