"""
CrisisMind AI - Individual Agent & Model Demonstration Suite
Allows students, guides, and evaluators to inspect and test each of the
6 AI agents, 3 production ML models, and the Computer Vision pipeline
completely independently in isolation with custom inputs.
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

import math
import joblib
import numpy as np

# Ensure Windows terminal ANSI escape handling
if sys.platform == "win32":
    try:
        os.system("")
    except Exception:
        pass

# ANSI Color Codes
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_RED = "\033[91m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_BLUE = "\033[94m"
C_MAGENTA = "\033[95m"
C_CYAN = "\033[96m"
C_WHITE = "\033[97m"

from app.database import SessionLocal, Base, engine
from app.models.resource import RescueResource, HazardZone
from app.models.report import EmergencyReport
from app.agents.classification_agent import ClassificationAgent
from app.agents.verification_agent import VerificationAgent, haversine_km
from app.agents.severity_agent import SeverityAgent
from app.agents.priority_agent import PriorityAgent
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.route_agent import RoutePlanningAgent
from app.services.image_classifier import DisasterImageClassifier
from app.services.seed_data import seed_database_defaults


def get_coordinates_input(default_lat: float = 10.1150, default_lon: float = 76.3550):
    """Safely prompts for latitude and longitude, parsing combined 'lat, lon', single floats, or defaults."""
    raw = input(f"Coordinates (enter 'lat, lon' or press Enter for default {default_lat}, {default_lon}): ").strip().strip('"').strip("'")
    if not raw:
        return default_lat, default_lon
    try:
        if "," in raw:
            parts = raw.split(",")
            return float(parts[0].strip()), float(parts[1].strip())
        elif " " in raw:
            parts = raw.split()
            return float(parts[0].strip()), float(parts[1].strip())
        else:
            lat = float(raw)
            lon_in = input(f"Longitude [Enter for {default_lon}]: ").strip()
            lon = float(lon_in) if lon_in else default_lon
            return lat, lon
    except Exception:
        print(f"{C_YELLOW}[!] Could not parse '{raw}', using default ({default_lat}, {default_lon}).{C_RESET}")
        return default_lat, default_lon


def header(title: str, subtitle: str = ""):
    print(f"\n{C_CYAN}========================================================================================{C_RESET}")
    print(f"{C_BOLD}{C_WHITE} >>> {title.upper()} <<<{C_RESET}")
    if subtitle:
        print(f"{C_DIM}{subtitle}{C_RESET}")
    print(f"{C_CYAN}========================================================================================{C_RESET}")


def demo_classification():
    header("Agent 1: Incident Classification Agent", "Model: CalibratedLinearSVC + Sublinear TF-IDF (8 Disaster Categories)")
    agent = ClassificationAgent()
    
    print("\nPreset Samples:")
    print("  [1] Flood (English)  : 'Periyar river embankment breached, water flooding inside residential houses'")
    print("  [2] Landslide (Manglish): 'Urulpottal in Wayanad hill slope, houses buried under mud and rockfall'")
    print("  [3] Fire (Malayalam): 'Major godown thee piduthom, massive black smoke and flames'")
    print("  [4] Industrial       : 'Ammonia gas cylinder pipeline ruptured, toxic fumes leaking'")
    print("  [5] Custom Input     : (Type your own custom text)")
    
    choice = input("\nSelect [1-5] (or type description directly) (Default: 1): ").strip()
    if choice == "2":
        text = "Urulpottal in Wayanad hill slope, houses buried under mud and rockfall"
    elif choice == "3":
        text = "Major godown thee piduthom, massive black smoke and flames kathunnu"
    elif choice == "4":
        text = "Ammonia gas cylinder pipeline ruptured, toxic fumes leaking causing choking"
    elif choice == "5":
        text = input("Enter custom disaster description: ").strip()
        if not text:
            text = "Water levels rising near bridge, families stranded"
    elif choice == "1" or choice == "":
        text = "Periyar river embankment breached, water flooding inside residential houses"
    else:
        text = choice

    print(f"\n{C_YELLOW}[Running Classification Agent on input...]{C_RESET}")
    result = agent.run({"description": text, "disaster_type": "Other"})
    out = result["output"]

    print(f"\n{C_GREEN}=== CLASSIFICATION RESULT ==={C_RESET}")
    print(f"Predicted Disaster Category : {C_BOLD}{C_GREEN}{out['predicted_disaster_type']}{C_RESET}")
    print(f"Confidence Score            : {C_BOLD}{int(out['confidence'] * 100)}%{C_RESET}")
    print(f"Underlying Model            : {out['model_type']}")
    print(f"Matched Eyewitness Keywords : {out.get('matched_indicators', [])}")
    if out.get("compound_hazards"):
        print(f"Compound Secondary Hazards  : {C_RED}{out['compound_hazards']}{C_RESET}")

    if out.get("class_probabilities"):
        print(f"\n{C_BOLD}Calibrated Class Probability Distribution:{C_RESET}")
        for cat, prob in sorted(out["class_probabilities"].items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(prob * 30)
            print(f"  {cat:18} : {prob * 100:5.1f}%  {C_CYAN}{bar}{C_RESET}")


def demo_verification_fake():
    header("Agent 2 (Part A): Fake & Spam Verification Agent", "Model: Balanced Logistic Regression + N-Gram TF-IDF")
    agent = VerificationAgent()

    print("\nPreset Samples:")
    print("  [1] Genuine Distress : '3 people trapped on roof near Aluva bridge, water 6 feet high'")
    print("  [2] WhatsApp Spam    : 'forward this message to 10 groups to win free cash bonus lottery 99999999'")
    print("  [3] Gibberish / Bot  : 'asdfghjk 1234 test test'")
    print("  [4] Custom Input     : (Type your own text)")

    choice = input("\nSelect [1-4] (or type text directly) (Default: 2): ").strip()
    if choice == "1":
        text = "3 people trapped on roof near Aluva bridge, water 6 feet high, urgent boat rescue"
        lat, lon = 10.1150, 76.3550
    elif choice == "2" or choice == "":
        text = "forward this message to 10 groups to win free cash bonus lottery 99999999"
        lat, lon = 0.0, 0.0
    elif choice == "3":
        text = "asdfghjk 1234"
        lat, lon = 0.0, 0.0
    elif choice == "4":
        text = input("Enter description to verify: ").strip()
        lat, lon = get_coordinates_input(10.1150, 76.3550)
    else:
        text = choice
        lat, lon = 10.1150, 76.3550
        print(f"{C_DIM}[Testing custom input: '{text}' at coordinates ({lat}, {lon})]{C_RESET}")

    result = agent.run({"description": text, "latitude": lat, "longitude": lon, "existing_reports": []})
    out = result["output"]

    print(f"\n{C_GREEN}=== VERIFICATION RESULT ==={C_RESET}")
    print(f"Report Credibility Score    : {C_BOLD}{int(out['verification_score'] * 100)}/100{C_RESET}")
    print(f"Is Flagged as Fake/Spam     : {C_RED if out['is_fake'] else C_GREEN}{out['is_fake']}{C_RESET}")
    print(f"Verification Status         : {C_BOLD}{out['status']}{C_RESET}")
    if out.get("fake_reasons"):
        print(f"Flagged Reasons             : {C_RED}{out['fake_reasons']}{C_RESET}")


def demo_verification_dedup():
    header("Agent 2 (Part B): Spatial-Semantic Duplicate Detection", "Algorithm: Haversine Window (< 1.5 km) + TF-IDF Cosine Similarity (>= 0.30)")
    agent = VerificationAgent()

    print("\nSimulating Existing Incident #101 already recorded in Aluva:")
    print(f"  {C_DIM}Incident #101: 'Periyar river waters rising near Aluva Bridge, 4 people trapped on roof.' (10.1150, 76.3550){C_RESET}")
    
    existing = [{
        "id": 101,
        "latitude": 10.1150,
        "longitude": 76.3550,
        "description": "Periyar river waters rising near Aluva Bridge, 4 people trapped on roof.",
        "disaster_type": "Flood",
        "status": "Pending"
    }]

    print("\nTest Incoming Citizen Calls:")
    print("  [1] Duplicate Call (Same flood, 80m away): 'Water entering Aluva bridge houses, families stuck on rooftop'")
    print("  [2] Distinct Call (Different disaster, same town): 'Gas cylinder blast fire in Aluva shop' (10.1150, 76.3550)")
    print("  [3] Distinct Call (Same flood, 50 km away in Thrissur): 'River flooding houses' (10.5276, 76.2144)")
    print("  [4] Custom Call")

    choice = input("\nSelect [1-4] (Default: 1): ").strip()
    if choice == "2":
        desc = "Gas cylinder blast fire in Aluva commercial shop, flames rising"
        lat, lon = 10.1150, 76.3550
        dtype = "Fire"
    elif choice == "3":
        desc = "River flooding houses, water level rising in Thrissur"
        lat, lon = 10.5276, 76.2144
        dtype = "Flood"
    elif choice == "4":
        desc = input("Enter description: ").strip()
        lat, lon = get_coordinates_input(10.1150, 76.3550)
        dtype = "Flood"
    elif choice and choice not in ["1", "2", "3", "4"]:
        desc = choice
        lat, lon = get_coordinates_input(10.1155, 76.3555)
        dtype = "Flood"
    else:
        desc = "Water entering Aluva bridge houses, families stuck on rooftop need rescue"
        lat, lon = 10.1155, 76.3555  # ~75m away
        dtype = "Flood"

    result = agent.run({
        "description": desc,
        "latitude": lat,
        "longitude": lon,
        "predicted_disaster_type": dtype,
        "existing_reports": existing
    })
    out = result["output"]

    print(f"\n{C_GREEN}=== DEDUPLICATION RESULT ==={C_RESET}")
    print(f"Is Flagged as Duplicate     : {C_YELLOW if out['is_duplicate'] else C_GREEN}{out['is_duplicate']}{C_RESET}")
    print(f"Status Verdict              : {C_BOLD}{out['status']}{C_RESET}")
    if out.get("is_duplicate"):
        details = out["duplicate_details"]
        print(f"Parent Incident ID          : #{details['original_report_id']}")
        print(f"Haversine Spatial Proximity : {details['distance_km']} km (< 1.5 km threshold)")
        print(f"TF-IDF Cosine Similarity    : {int(details['similarity_score'] * 100)}% (>= 30% threshold)")
        print(f"Action Taken                : Merged into existing queue item; prevents fleet double-dispatch.")
    else:
        print(f"Action Taken                : Registered as a unique, independent incident.")


def demo_severity():
    header("Agent 3: Severity & Casualty Assessment Agent", "Model: CalibratedLinearSVC + Regex Casualty Extraction + Mortal Danger Weights")
    agent = SeverityAgent()

    print("\nPreset Samples:")
    print("  [1] Critical / Trapped : 'Old 3-storey building collapsed, 5 people buried alive under rubble slabs!'")
    print("  [2] High Danger        : 'Rising floodwater entered hospital ground floor, ICU oxygen running out'")
    print("  [3] Medium Disruption  : 'Fallen tree blocking NH-544 highway, minor traffic gridlock'")
    print("  [4] Low Severity       : 'Minor water stagnation on service lane, vehicle moving slowly'")
    print("  [5] Custom Input")

    choice = input("\nSelect [1-5] (or type description directly) (Default: 1): ").strip()
    if choice == "2":
        text = "Rising floodwater entered hospital ground floor, ICU oxygen running out"
    elif choice == "3":
        text = "Fallen tree blocking NH-544 highway, minor traffic gridlock"
    elif choice == "4":
        text = "Minor water stagnation on service lane, vehicle moving slowly"
    elif choice == "5":
        text = input("Enter incident description: ").strip()
    elif choice == "1" or choice == "":
        text = "Old 3-storey building collapsed, 5 people buried alive under rubble slabs!"
    else:
        text = choice

    result = agent.run({"description": text, "predicted_disaster_type": "Other"})
    out = result["output"]

    print(f"\n{C_GREEN}=== SEVERITY EVALUATION RESULT ==={C_RESET}")
    sev_color = C_RED if out["severity"] == "Critical" else (C_YELLOW if out["severity"] == "High" else C_GREEN)
    print(f"Assigned Severity Tier      : {C_BOLD}{sev_color}{out['severity']}{C_RESET}")
    print(f"Continuous Impact Score     : {C_BOLD}{out['severity_score']} / 100{C_RESET}")
    print(f"Estimated Trapped Casualties: {C_BOLD}{out['estimated_trapped']}{C_RESET}")
    print(f"Casualty Danger Level       : {out['casualty_risk']}")
    print(f"Identified Danger Factors   : {out.get('risk_factors', [])}")


def demo_priority():
    header("Agent 4: Dynamic Priority Ranking Agent", "Algorithm: Queue Ranking Function (0 - 1000) & SLA Windows (P1 - P4)")
    agent = PriorityAgent()

    print("\nEnter input parameters:")
    sev = input("Severity Tier [Critical / High / Medium / Low] (Default: Critical): ").strip().title() or "Critical"
    score_in = input("Severity Score (0-100) [Default: 90]: ").strip()
    try:
        score = float(score_in.replace("%", "").strip()) if score_in else 90.0
    except ValueError:
        score = 90.0
    trapped_in = input("Estimated Trapped Casualties [Default: 4]: ").strip()
    try:
        trapped = int(trapped_in) if trapped_in else 4
    except ValueError:
        trapped = 4
    is_dup = input("Is Duplicate? (y/n) [Default: n]: ").strip().lower() == "y"

    result = agent.run({
        "severity": sev,
        "severity_score": score,
        "estimated_trapped": trapped,
        "is_duplicate": is_dup,
        "is_fake": False
    })
    out = result["output"]

    print(f"\n{C_GREEN}=== PRIORITY RANKING RESULT ==={C_RESET}")
    prio_color = C_RED if "P1" in out["priority"] else (C_YELLOW if "P2" in out["priority"] else C_GREEN)
    print(f"Priority Tier Assigned      : {C_BOLD}{prio_color}{out['priority']}{C_RESET}")
    print(f"Dispatch Queue Score        : {C_BOLD}{out['rank_score']} / 1000{C_RESET}")
    print(f"Target SLA Response Window  : {C_CYAN}{out['sla_target']}{C_RESET}")
    print(f"Queue Placement             : {out['queue_status']}")


def demo_resource():
    header("Agent 5: Resource Allocation Agent", "Algorithm: Multi-Criteria Capability Matching across 500 Kerala Fleet Units")
    agent = ResourceAllocationAgent()

    db = SessionLocal()
    try:
        seed_database_defaults(db)
        resources = db.query(RescueResource).all()

        print("\nPreset Disaster Locations:")
        print("  [1] Aluva Flood       : Coordinates (10.1150, 76.3550) - Type: Flood")
        print("  [2] Wayanad Landslide : Coordinates (11.5350, 76.1820) - Type: Landslide")
        print("  [3] Eloor Chemical Fire: Coordinates (10.0820, 76.3050) - Type: Industrial Hazard")
        print("  [4] Custom Location & Type")

        choice = input("\nSelect [1-4] (Default: 1): ").strip()
        if choice == "2":
            lat, lon = 11.5350, 76.1820
            dtype = "Landslide"
            desc = "Mountain hill collapse, boulders blocking road"
        elif choice == "3":
            lat, lon = 10.0820, 76.3050
            dtype = "Industrial Hazard"
            desc = "Chemical fire and toxic fumes in factory"
        elif choice == "4":
            lat, lon = get_coordinates_input(10.1150, 76.3550)
            dtype = input("Disaster Type [Flood/Fire/Landslide/Medical/Industrial Hazard]: ").strip() or "Flood"
            desc = input("Description: ").strip() or "Emergency incident requiring dispatch"
        else:
            lat, lon = 10.1150, 76.3550
            dtype = "Flood"
            desc = "Deep water inundation, rescue boat needed"

        result = agent.run({
            "latitude": lat,
            "longitude": lon,
            "predicted_disaster_type": dtype,
            "description": desc,
            "available_resources": resources
        })
        out = result["output"]
        rec = out["recommended_resource"]

        print(f"\n{C_GREEN}=== RESOURCE ALLOCATION RESULT ==={C_RESET}")
        print(f"Total Fleet Evaluated       : {out['candidates_evaluated']} units across Kerala")
        print(f"Primary Required Equipment  : {out['suitable_resource_types']}")
        if rec:
            print(f"\n{C_BOLD}RECOMMENDED PRIMARY UNIT:{C_RESET}")
            print(f"  Name            : {C_BOLD}{C_GREEN}{rec['name']}{C_RESET}")
            print(f"  Resource Type   : {rec['resource_type']}")
            print(f"  Base Station    : {rec['base_station']}")
            print(f"  Transit Distance: {C_BOLD}{rec['distance_km']} km{C_RESET} (Haversine great-circle)")
            print(f"  Estimated Arrival Time (ETA): {C_BOLD}{rec['eta_minutes']} minutes{C_RESET}")
            print(f"  Readiness Status: {rec['status']}")
            
            if out.get("backup_resources"):
                print(f"\n{C_BOLD}Backup Tier Options:{C_RESET}")
                for idx, b in enumerate(out["backup_resources"], 1):
                    print(f"  #{idx}: {b['name']} ({b['resource_type']}) at {b['distance_km']} km | ETA: {b['eta_minutes']} mins")
    finally:
        db.close()


def demo_route():
    header("Agent 6: Route Planning & Hazard Avoidance Agent", "Algorithm: Spatial Corridor Intersection against 250 GSI/KSDMA Hazard Polygons")
    agent = RoutePlanningAgent()

    db = SessionLocal()
    try:
        seed_database_defaults(db)
        hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

        print(f"Loaded {len(hazards)} active Kerala hazard zones from database.")
        print("\nScenarios:")
        print("  [1] Clear Transit Corridor   : Kozhikode City Center to West Hill Post (Clear Corridor)")
        print("  [2] Obstructed Corridor (Near Wayanad Chooralmala / Debris Zone): Safe Detour generated")
        print("  [3] Custom Route Coordinates")

        choice = input("\nSelect [1-3] (Default: 2): ").strip()
        if choice == "1":
            dest_lat, dest_lon = 11.2850, 75.7720
            origin_coords = {"lat": 11.2588, "lon": 75.7804}
            origin_name = "Kozhikode Central Emergency Base"
        elif choice == "3":
            print("\nEnter Destination (Incident) Coordinates:")
            dest_lat, dest_lon = get_coordinates_input(11.5350, 76.1820)
            print("\nEnter Origin (Base Station) Coordinates:")
            orig_lat, orig_lon = get_coordinates_input(11.4500, 76.1200)
            origin_coords = {"lat": orig_lat, "lon": orig_lon}
            origin_name = input("Origin Station Name [Default: Regional Emergency Station]: ").strip() or "Regional Emergency Station"
        else:
            # Route near Wayanad landslide sector
            dest_lat, dest_lon = 11.5350, 76.1820
            origin_coords = {"lat": 11.4500, "lon": 76.1200}
            origin_name = "Vythiri Rescue Station"

        rec = {"coordinates": origin_coords, "base_station": origin_name}
        result = agent.run({
            "latitude": dest_lat,
            "longitude": dest_lon,
            "recommended_resource": rec,
            "hazards": hazards
        })
        out = result["output"]

        print(f"\n{C_GREEN}=== ROUTE NAVIGATION RESULT ==={C_RESET}")
        print(f"Origin Depot                : {out['origin']}")
        print(f"Destination Incident Site   : ({dest_lat}, {dest_lon})")
        print(f"Route Status                : {C_BOLD}{C_GREEN if 'Direct' in out['route_status'] else C_YELLOW}{out['route_status']}{C_RESET}")
        print(f"Transit Distance            : {C_BOLD}{out['distance_km']} km{C_RESET}")
        print(f"Projected Travel Time (ETA) : {C_BOLD}{out['eta_minutes']} minutes{C_RESET}")
        print(f"Total Navigation Waypoints  : {len(out['waypoints'])} GPS coordinates")
        if out.get("hazards_avoided"):
            print(f"\n{C_RED}Hazard Zones Detected Along Direct Path:{C_RESET}")
            for h in out["hazards_avoided"]:
                print(f"  - {h['hazard_name']} ({h['hazard_type']}) at ~{h['distance_to_corridor_m']}m from corridor")
        print(f"Advisory Notes              : {out['advisory_notes']}")
    finally:
        db.close()


def demo_cv_image():
    header("Computer Vision: Eyewitness Photo Classifier", "Features: RGB/HSV Chromatic Masking, Edge-Gradient Energy, Water/Flame/Debris Indices")
    cv = DisasterImageClassifier()

    sample_dir = os.path.join(os.path.dirname(__file__), "data", "sample_images")
    flood_img = os.path.join(sample_dir, "flood_sample.jpg")
    fire_img = os.path.join(sample_dir, "fire_sample.jpg")
    landslide_img = os.path.join(sample_dir, "landslide_sample.jpg")

    print("\nSelect Sample Photo to Analyze:")
    print(f"  [1] Flood Sample     ({os.path.basename(flood_img)})")
    print(f"  [2] Fire Sample      ({os.path.basename(fire_img)})")
    print(f"  [3] Landslide Sample ({os.path.basename(landslide_img)})")
    print("  [4] Custom Image Filepath")

    choice = input("\nSelect [1-4] (Default: 1): ").strip()
    if choice == "2":
        path = fire_img
    elif choice == "3":
        path = landslide_img
    elif choice == "4":
        path = input("Enter path to image: ").strip().strip('"')
    else:
        path = flood_img

    if not os.path.exists(path):
        print(f"{C_RED}Error: File not found: {path}{C_RESET}")
        return

    print(f"\n{C_YELLOW}[Analyzing chromatic spectrum & edge turbulence...]{C_RESET}")
    res = cv.classify_image(path)

    print(f"\n{C_GREEN}=== COMPUTER VISION ANALYSIS RESULT ==={C_RESET}")
    print(f"Input Image                 : {res['filename']} ({res['resolution']}, {res['image_format']})")
    print(f"Predicted Disaster Category : {C_BOLD}{C_GREEN}{res['predicted_category']}{C_RESET}")
    print(f"Visual Confidence           : {C_BOLD}{res['confidence_pct']}%{C_RESET}")
    print(f"Visual Severity Rating      : {C_BOLD}{res['visual_severity']}{C_RESET} (Score: {res['severity_score']}/100)")
    
    print(f"\n{C_BOLD}Extracted Visual Spectrum Indices:{C_RESET}")
    idx = res["indices"]
    print(f"  Water Inundation Coverage : {idx['water_inundation_pct']}%")
    print(f"  Fire / Flame Core Coverage: {idx['fire_flame_pct']}%")
    print(f"  Earth / Debris Coverage   : {idx['earth_debris_pct']}%")
    print(f"  Smoke / Plume Obscuration : {idx['smoke_plume_pct']}%")
    print(f"  Edge Roughness Energy     : {idx['edge_turbulence_score']}")
    
    print(f"\n{C_BOLD}Corroborated Eyewitness Indicators:{C_RESET}")
    for ind in res["visual_indicators"]:
        print(f"  * {ind}")


def main_menu():
    while True:
        print(f"\n{C_CYAN}========================================================================================{C_RESET}")
        print(f"{C_BOLD}{C_WHITE}   CRISISMIND AI -- INDIVIDUAL AGENT & MODEL DEMONSTRATION MENU {C_RESET}")
        print(f"{C_DIM}   Test and prove the working of each agent / ML model in complete isolation{C_RESET}")
        print(f"{C_CYAN}========================================================================================{C_RESET}")
        print(f"  {C_BOLD}[1]{C_RESET} Test Agent 1: Incident Classification (CalibratedLinearSVC + TF-IDF)")
        print(f"  {C_BOLD}[2]{C_RESET} Test Agent 2A: Fake / Hoax / Spam Filter (Balanced Logistic Regression)")
        print(f"  {C_BOLD}[3]{C_RESET} Test Agent 2B: Spatial-Semantic Deduplication (Haversine + Cosine Sim)")
        print(f"  {C_BOLD}[4]{C_RESET} Test Agent 3: Severity Assessment & Casualty Extraction (Calibrated Linear)")
        print(f"  {C_BOLD}[5]{C_RESET} Test Agent 4: Dynamic Priority Ranking Engine (P1-P4 & 0-1000 Score)")
        print(f"  {C_BOLD}[6]{C_RESET} Test Agent 5: Resource Allocation Fleet Matcher (500 Kerala Units)")
        print(f"  {C_BOLD}[7]{C_RESET} Test Agent 6: Safe Route Navigation & Hazard Avoidance (250 Zones)")
        print(f"  {C_BOLD}[8]{C_RESET} Test Computer Vision: Eyewitness Photo Classifier (HSV / Edge Energy)")
        print(f"  {C_BOLD}[9]{C_RESET} Run Full Automated Multi-Agent Verification Suite (tests/test_multi_agent.py)")
        print(f"  {C_BOLD}[0]{C_RESET} Exit")
        print(f"{C_CYAN}----------------------------------------------------------------------------------------{C_RESET}")

        choice = input("Enter your choice [0-9]: ").strip()
        if choice == "0":
            print("\nExiting. Thank you!")
            break
        elif choice == "1":
            demo_classification()
        elif choice == "2":
            demo_verification_fake()
        elif choice == "3":
            demo_verification_dedup()
        elif choice == "4":
            demo_severity()
        elif choice == "5":
            demo_priority()
        elif choice == "6":
            demo_resource()
        elif choice == "7":
            demo_route()
        elif choice == "8":
            demo_cv_image()
        elif choice == "9":
            from tests.test_multi_agent import run_multi_agent_tests
            run_multi_agent_tests()
        else:
            print(f"{C_RED}Invalid option. Please enter 0-9.{C_RESET}")

        input(f"\n{C_DIM}Press [Enter] to return to menu...{C_RESET}")


if __name__ == "__main__":
    main_menu()
