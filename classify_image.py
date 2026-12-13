"""
CrisisMind AI - Computer Vision Disaster Image Classification CLI
Allows guides, evaluators, and students to analyze eyewitness disaster photos
directly from the terminal and run automated multi-agent triage.

Usage Examples:
  python classify_image.py
  python classify_image.py data/sample_images/flood_sample.jpg
  python classify_image.py data/sample_images/fire_sample.jpg
  python classify_image.py data/sample_images/landslide_sample.jpg
  python classify_image.py "C:\\path\\to\\any_photo.jpg" --triage
"""

import os
import sys

# Auto-switch to project virtual environment (venv) if invoked with system Python
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "Scripts", "python.exe")
if os.path.exists(_VENV_PYTHON) and os.path.normcase(sys.executable) != os.path.normcase(_VENV_PYTHON):
    import subprocess
    try:
        sys.exit(subprocess.call([_VENV_PYTHON] + sys.argv))
    except KeyboardInterrupt:
        sys.exit(0)

import argparse

# Enable UTF-8 encoding on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Enable ANSI colors in Windows CMD / PowerShell
if sys.platform == "win32":
    try:
        os.system("")
    except Exception:
        pass

from app.services.image_classifier import DisasterImageClassifier
from app.services.terminal_logger import (
    C_RESET, C_BOLD, C_DIM, C_CYAN, C_GREEN, C_YELLOW, C_RED, C_WHITE,
    log_image_classification
)
from app.agents.orchestrator import MultiAgentOrchestrator
from app.database import SessionLocal, Base, engine
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone

SAMPLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "sample_images"))
SAMPLE_IMAGES = {
    "1": ("Kerala Monsoon Flood Scene", os.path.join(SAMPLE_DIR, "flood_sample.jpg"), "Severe water inundation in residential area, boat rescue needed"),
    "2": ("Commercial Factory Fire & Smoke Plume", os.path.join(SAMPLE_DIR, "fire_sample.jpg"), "Major structural building fire with raging flames and thick smoke"),
    "3": ("Western Ghats Hillside Landslide", os.path.join(SAMPLE_DIR, "landslide_sample.jpg"), "Massive debris and rockfall blocking highway road")
}

def classify_and_print(image_path: str, description: str = None, trigger_triage: bool = False):
    """Classifies an image and optionally runs the full 6-agent triage pipeline."""
    if not os.path.exists(image_path):
        print(f"\n{C_RED}[Error] Image file not found at: {image_path}{C_RESET}")
        return

    classifier = DisasterImageClassifier()
    print(f"\n{C_YELLOW}[*] Running Computer Vision Analysis on:{C_RESET} {os.path.basename(image_path)} ...")
    result = classifier.classify_image(image_path=image_path, user_description=description)
    log_image_classification(result)

    if trigger_triage:
        print(f"{C_YELLOW}[*] Triggering Full Multi-Agent Disaster Response Pipeline for detected {result['predicted_category']}...{C_RESET}")
        db = SessionLocal()
        try:
            Base.metadata.create_all(bind=engine)
            orchestrator = MultiAgentOrchestrator()
            
            existing_reports = db.query(EmergencyReport).filter(EmergencyReport.status != "Resolved").all()
            available_resources = db.query(RescueResource).all()
            hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

            # Coordinates default to Kerala center
            triage_desc = description or f"Eyewitness photo verified: {result['predicted_category']} incident detected with {result['visual_severity']} visual damage."
            decision = orchestrator.process_incident(
                description=triage_desc,
                disaster_type=result["predicted_category"],
                latitude=10.1150 if result["predicted_category"] == "Flood" else (11.5350 if result["predicted_category"] == "Landslide" else 10.0820),
                longitude=76.3550 if result["predicted_category"] == "Flood" else (76.1820 if result["predicted_category"] == "Landslide" else 76.3050),
                existing_reports=existing_reports,
                available_resources=available_resources,
                hazards=hazards
            )
            print(f"{C_GREEN}[OK] Vision-driven multi-agent dispatch recommendation completed!{C_RESET}")
        finally:
            db.close()

def interactive_mode():
    """Directly prompts to upload or enter an image path for classification."""
    print(f"\n{C_CYAN}========================================================================================{C_RESET}")
    print(f"{C_CYAN}{C_BOLD}   CRISISMIND AI -- EYEWITNESS PHOTO DISASTER CLASSIFIER {C_RESET}")
    print(f"{C_CYAN}   Upload any disaster photo from your computer to classify and run AI triage {C_RESET}")
    print(f"{C_CYAN}========================================================================================{C_RESET}")

    path_in = input(f"\n{C_BOLD}Enter image file path (or drag and drop image here): {C_RESET}").strip().strip('"').strip("'")
    if not path_in:
        print(f"{C_YELLOW}[!] No path entered. Using sample flood image.{C_RESET}")
        path_in = os.path.join(SAMPLE_DIR, "flood_sample.jpg")

    desc_in = input("Optional eyewitness description (press Enter to skip): ").strip()
    triage_in = input("Trigger full 6-agent triage & resource dispatch? [Y/n]: ").strip().lower() != 'n'
    classify_and_print(path_in, description=desc_in, trigger_triage=triage_in)

def main():
    parser = argparse.ArgumentParser(description="CrisisMind AI Disaster Image Classification CLI")
    parser.add_argument("image_path", nargs="?", default=None, help="Path to image file (JPEG, PNG, WEBP)")
    parser.add_argument("--desc", type=str, default=None, help="Optional eyewitness text description")
    parser.add_argument("--triage", action="store_true", help="Automatically trigger full multi-agent triage")
    parser.add_argument("--all", action="store_true", help="Classify all sample images in batch")

    args = parser.parse_args()

    if args.all:
        for k, (title, path, desc) in SAMPLE_IMAGES.items():
            print(f"\n{C_BOLD}--- Evaluating Case #{k}: {title} ---{C_RESET}")
            classify_and_print(path, description=desc, trigger_triage=False)
        return

    if args.image_path:
        classify_and_print(args.image_path, description=args.desc, trigger_triage=args.triage)
    else:
        interactive_mode()

if __name__ == "__main__":
    main()
