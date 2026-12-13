"""
CrisisMind AI - Terminal Command & Multi-Agent Execution Center
Allows guides, evaluators, and developers to run, test, and demonstrate
all AI agents, triage workflows, and allocation benchmarks directly from
the terminal without needing to use a web browser.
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
from datetime import datetime

# Reconfigure stdout for UTF-8 compatibility
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure Windows terminal ANSI escape handling
if sys.platform == "win32":
    try:
        os.system("")
    except Exception:
        pass

from app.database import SessionLocal, Base, engine
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.agents.orchestrator import MultiAgentOrchestrator
from app.services.seed_data import seed_database_defaults, seed_statewide_dataset
from app.services.allocation_evaluator import AllocationBenchmarkEvaluator
from app.services.terminal_logger import (
    C_RESET, C_BOLD, C_DIM, C_RED, C_GREEN, C_YELLOW, C_CYAN, C_MAGENTA, C_WHITE,
    log_resource_dispatch, log_benchmark_summary
)

# Preset Disaster Scenarios for Quick 1-Click Terminal Demonstrations
KERALA_SCENARIOS = [
    {
        "title": "Periyar River Flash Flood (Aluva)",
        "disaster_type": "Flood",
        "district": "Ernakulam / Aluva",
        "description": "Periyar river breached banks near Aluva Manappuram. Water level 6 feet inside homes. 6 family members stranded on concrete rooftop, urgent boat rescue needed!",
        "latitude": 10.1150,
        "longitude": 76.3550
    },
    {
        "title": "Catastrophic Hillside Landslide (Meppadi / Wayanad)",
        "disaster_type": "Landslide",
        "district": "Wayanad / Meppadi",
        "description": "Massive debris flow and rockfall crushed 2 residential houses! 5 tea-plantation workers trapped beneath rubble slabs. Immediate heavy equipment and search team needed!",
        "latitude": 11.5350,
        "longitude": 76.1820
    },
    {
        "title": "Petrochemical Gas Leak & Factory Fire (Eloor)",
        "disaster_type": "Industrial Hazard",
        "district": "Ernakulam / Eloor",
        "description": "Severe ammonia gas pipe rupture and chemical fire in industrial belt. Dense pungent fumes causing acute choking and eye burning in nearby residential colony.",
        "latitude": 10.0820,
        "longitude": 76.3050
    },
    {
        "title": "Coastal Sea Surge & Inundation (Chellanam)",
        "disaster_type": "Flood",
        "district": "Ernakulam / Chellanam",
        "description": "High tide waves destroyed sea wall, seawater rapidly flooding into 40 fishing homes. Elderly citizens and infants marooned in waist-deep water.",
        "latitude": 9.7950,
        "longitude": 76.2750
    },
    {
        "title": "Multi-Vehicle Highway Collision (Kakkanad)",
        "disaster_type": "Medical",
        "district": "Ernakulam / Kakkanad",
        "description": "Severe head-on collision between college bus and loaded gravel truck at Seaport-Airport road. 8 passengers trapped with severe trauma injuries requiring immediate extraction.",
        "latitude": 10.0250,
        "longitude": 76.3450
    },
    {
        "title": "Fake / Non-Emergency Spam Test (Spam Verification Filter)",
        "disaster_type": "Other",
        "district": "Unknown",
        "description": "test 123 win free jackpot lottery call 9999999999 fake report spam",
        "latitude": 0.0,
        "longitude": 0.0
    }
]

def print_banner():
    print(f"\n{C_CYAN}========================================================================================{C_RESET}")
    print(f"{C_CYAN}{C_BOLD}   CRISISMIND AI -- TERMINAL COMMAND & MULTI-AGENT EXECUTION CENTER {C_RESET}")
    print(f"{C_CYAN}   Autonomous Multi-Agent Emergency Triage & Resource Allocation System {C_RESET}")
    print(f"{C_CYAN}========================================================================================{C_RESET}")

def run_incident_pipeline(description: str, disaster_type: str, lat: float, lon: float, incident_id: str = None):
    """Executes the full 6-agent triage pipeline on terminal and persists result to SQLite."""
    db = SessionLocal()
    try:
        # Ensure database tables and initial baseline exist
        Base.metadata.create_all(bind=engine)
        seed_database_defaults(db)

        existing_reports = db.query(EmergencyReport).filter(EmergencyReport.status != "Resolved").all()
        available_resources = db.query(RescueResource).all()
        hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

        orchestrator = MultiAgentOrchestrator()
        
        print(f"\n{C_YELLOW}[*] Triggering Multi-Agent Pipeline for incident...{C_RESET}")
        agent_decision = orchestrator.process_incident(
            description=description,
            disaster_type=disaster_type,
            latitude=lat,
            longitude=lon,
            existing_reports=existing_reports,
            available_resources=available_resources,
            hazards=hazards,
            incident_id=incident_id
        )

        # Store to DB
        db_report = EmergencyReport(
            description=description,
            disaster_type=agent_decision["disaster_type"],
            latitude=lat,
            longitude=lon,
            severity=agent_decision["severity"],
            priority=agent_decision["priority"],
            status=agent_decision["status"],
            analysis_notes=agent_decision["analysis_notes"],
            duplicate_of_id=agent_decision["duplicate_of_id"],
            is_fake=agent_decision["is_fake"],
            verification_score=agent_decision["verification_score"],
            assigned_resource_id=agent_decision["recommended_resource_id"],
            agent_logs=agent_decision["agent_logs"],
            route_info=agent_decision["route_info"],
            incident_id=incident_id,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )
        db.add(db_report)
        db.commit()
        db.refresh(db_report)

        if not db_report.incident_id:
            db_report.incident_id = f"INC{db_report.id:05d}"
            db.commit()
            db.refresh(db_report)

        print(f"{C_GREEN}[SUCCESS] Incident registered in SQLite database as #{db_report.id} [{db_report.incident_id}].{C_RESET}")
        return db_report

    finally:
        db.close()

def interactive_submit():
    """Allows guide or user to type an incident description and watch the agents run."""
    print(f"\n{C_BOLD}--- [1] SUBMIT CUSTOM EMERGENCY INCIDENT ---{C_RESET}")
    print("Disaster Types: 1. Flood  2. Landslide  3. Fire  4. Cyclone  5. Medical  6. Industrial Hazard  7. Auto-Detect")
    choice = input("Select Type [1-7] (Default: 7 Auto-Detect): ").strip()
    
    type_map = {
        "1": "Flood",
        "2": "Landslide",
        "3": "Fire",
        "4": "Cyclone",
        "5": "Medical",
        "6": "Industrial Hazard",
        "7": "Unspecified"
    }
    disaster_type = type_map.get(choice, "Unspecified")

    print("\nEnter Incident Description (Describe what is happening, casualties, trapped people, etc.):")
    desc = input("> ").strip()
    if not desc:
        desc = "Periyar river waters rising near Aluva Bridge, 3 people trapped on roof. Urgent boat rescue needed!"
        print(f"{C_DIM}[Using default sample: '{desc}']{C_RESET}")

    print(f"\nCoordinates (Enter as 'lat, lon' or press Enter for default Aluva {C_DIM}10.1150, 76.3550{C_RESET}):")
    coord_in = input("Coordinates [e.g. 10.1150, 76.3550]: ").strip()

    lat, lon = 10.1150, 76.3550
    if coord_in:
        try:
            if "," in coord_in:
                parts = coord_in.split(",")
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
            elif " " in coord_in:
                parts = coord_in.split()
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
            else:
                lat = float(coord_in)
                lon_in = input("Longitude [Enter for 76.3550]: ").strip()
                lon = float(lon_in) if lon_in else 76.3550
        except Exception:
            print(f"{C_YELLOW}[!] Could not parse '{coord_in}', defaulting to Kerala coordinates (10.1150, 76.3550).{C_RESET}")
            lat, lon = 10.1150, 76.3550

    run_incident_pipeline(desc, disaster_type, lat, lon)

def run_preset_scenarios():
    """Menu to run one of the pre-loaded Kerala disaster scenarios."""
    print(f"\n{C_BOLD}--- [2] SELECT PRE-LOADED KERALA DISASTER SCENARIO ---{C_RESET}")
    for idx, sc in enumerate(KERALA_SCENARIOS, 1):
        print(f" [{idx}] {sc['title']} ({sc['district']})")
    print(f" [A] Run ALL scenarios sequentially in batch demonstration")
    print(f" [0] Back to Main Menu")

    sel = input("\nSelect Scenario: ").strip().upper()
    if sel == "0":
        return
    elif sel == "A":
        for idx, sc in enumerate(KERALA_SCENARIOS, 1):
            print(f"\n{C_YELLOW}>>> RUNNING SCENARIO #{idx}: {sc['title']} <<<{C_RESET}")
            run_incident_pipeline(sc["description"], sc["disaster_type"], sc["latitude"], sc["longitude"])
            if idx < len(KERALA_SCENARIOS):
                input(f"{C_DIM}Press [Enter] to run next scenario...{C_RESET}")
    else:
        try:
            val = int(sel)
            if 1 <= val <= len(KERALA_SCENARIOS):
                sc = KERALA_SCENARIOS[val - 1]
                print(f"\n{C_YELLOW}>>> RUNNING SCENARIO: {sc['title']} <<<{C_RESET}")
                run_incident_pipeline(sc["description"], sc["disaster_type"], sc["latitude"], sc["longitude"])
            else:
                print(f"{C_RED}Invalid selection.{C_RESET}")
        except ValueError:
            print(f"{C_RED}Invalid selection.{C_RESET}")

def run_benchmark_console(sample_size: int = None):
    """Runs the AllocationBenchmarkEvaluator and displays results in terminal."""
    print(f"\n{C_BOLD}--- [3] RUN RESOURCE ALLOCATION BENCHMARK ---{C_RESET}")
    print("Evaluates CrisisMind AI's ResourceAllocationAgent against data/allocation_results.csv ground truth.")
    if sample_size is None:
        sample_in = input("Enter sample size [Default: 50 cases]: ").strip()
        try:
            sample_size = int(sample_in) if sample_in else 50
        except ValueError:
            sample_size = 50

    print(f"{C_YELLOW}[*] Evaluating {sample_size} historical disaster allocation cases...{C_RESET}")
    evaluator = AllocationBenchmarkEvaluator()
    results = evaluator.run_benchmark(sample_size=sample_size)
    log_benchmark_summary(results)

def view_fleet_and_hazards():
    """Queries and displays the statewide resource fleet and active hazard zones."""
    db = SessionLocal()
    try:
        resources = db.query(RescueResource).all()
        hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

        print(f"\n{C_CYAN}+--------------------------------------------------------------------------------------+{C_RESET}")
        print(f"{C_CYAN}|{C_RESET} {C_BOLD}STATEWIDE EMERGENCY RESCUE FLEET & ACTIVE HAZARD STATUS{C_RESET}                               {C_CYAN}|{C_RESET}")
        print(f"{C_CYAN}+--------------------------------------------------------------------------------------+{C_RESET}")
        print(f" Total Registered Fleet Resources in DB : {C_BOLD}{len(resources)}{C_RESET}")
        print(f" Total Active Hazard Zones Monitored    : {C_BOLD}{len(hazards)}{C_RESET}\n")

        print(f"{C_BOLD}{'ID':<5} {'Unit Name':<35} {'Type':<18} {'Base Station':<15} {'Status':<12}{C_RESET}")
        print("-" * 88)
        # Show first 15 sample resources
        for r in resources[:15]:
            status_col = f"{C_GREEN}{r.status}{C_RESET}" if r.status == "Available" else f"{C_YELLOW}{r.status}{C_RESET}"
            name_trunc = r.name[:33]
            print(f"{r.id:<5} {name_trunc:<35} {r.resource_type:<18} {r.base_station:<15} {status_col:<12}")
        if len(resources) > 15:
            print(f"{C_DIM}... and {len(resources) - 15} more units registered in SQLite.{C_RESET}")

        print(f"\n{C_BOLD}Active Hazard Zones (Sample):{C_RESET}")
        for h in hazards[:8]:
            risk = getattr(h, "risk_level", "High")
            radius_m = getattr(h, "radius_meters", 500.0)
            print(f" * Zone #{h.id}: {h.name} [{h.hazard_type}] - Risk Level: {risk} (Radius: {int(radius_m)}m)")
        if len(hazards) > 8:
            print(f"{C_DIM}... and {len(hazards) - 8} more active hazard zones tracked.{C_RESET}")

    finally:
        db.close()

def view_recent_incidents():
    """Queries and displays recent emergency incident reports from the database."""
    db = SessionLocal()
    try:
        reports = db.query(EmergencyReport).order_by(EmergencyReport.id.desc()).limit(15).all()
        print(f"\n{C_CYAN}+-----------------------------------------------------------------------------------------------+{C_RESET}")
        print(f"{C_CYAN}|{C_RESET} {C_BOLD}RECENT EMERGENCY INCIDENT TRIAGE LOGS (SQLite: crisismind.db){C_RESET}                             {C_CYAN}|{C_RESET}")
        print(f"{C_CYAN}+-----------------------------------------------------------------------------------------------+{C_RESET}")
        if not reports:
            print(f"{C_YELLOW}No reports currently recorded in database.{C_RESET}")
            return

        print(f"{C_BOLD}{'ID':<5} {'Incident ID':<12} {'Type':<15} {'Severity':<12} {'Priority':<15} {'Status':<12} {'Assigned'}{C_RESET}")
        print("-" * 96)
        for r in reports:
            sev_col = f"{C_RED}{r.severity}{C_RESET}" if r.severity == "Critical" else (f"{C_YELLOW}{r.severity}{C_RESET}" if r.severity == "High" else r.severity)
            prio_col = f"{C_RED}{r.priority}{C_RESET}" if "P1" in (r.priority or "") else (f"{C_YELLOW}{r.priority}{C_RESET}" if "P2" in (r.priority or "") else r.priority)
            inc_label = r.incident_id or f"INC{r.id:05d}"
            assigned = f"Unit #{r.assigned_resource_id}" if r.assigned_resource_id else "None"
            print(f"{r.id:<5} {inc_label:<12} {r.disaster_type:<15} {sev_col:<20} {prio_col:<22} {r.status:<12} {assigned}")
    finally:
        db.close()

def start_web_server():
    """Starts the Uvicorn web server directly so the frontend loads immediately."""
    print(f"\n{C_CYAN}========================================================================================{C_RESET}")
    print(f"{C_GREEN}{C_BOLD}[*] Starting CrisisMind AI Web Server on http://127.0.0.1:8000 ...{C_RESET}")
    print(f"    -> Citizen Emergency Portal:  {C_WHITE}http://127.0.0.1:8000/citizen{C_RESET}")
    print(f"    -> Authority Command Center:   {C_WHITE}http://127.0.0.1:8000/authority{C_RESET}")
    print(f"\n{C_YELLOW}[!] Opening web browser automatically...{C_RESET}")
    print(f"{C_YELLOW}[!] Real-time agent outputs will display LIVE in this console as you use the site.{C_RESET}")
    print(f"{C_YELLOW}[!] Press CTRL+C at any time to stop the server and return to Terminal Menu.{C_RESET}")
    print(f"{C_CYAN}========================================================================================{C_RESET}\n")

    # Automatically launch web browser once server initializes
    import webbrowser
    import threading
    import time

    def _open_frontend():
        time.sleep(1.2)
        try:
            webbrowser.open("http://127.0.0.1:8000/citizen")
        except Exception:
            pass

    threading.Thread(target=_open_frontend, daemon=True).start()

    try:
        import uvicorn
        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
    except ImportError:
        # Fallback to venv python if uvicorn wasn't directly importable
        venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
        if os.path.exists(venv_python):
            import subprocess
            try:
                subprocess.run([venv_python, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"])
            except KeyboardInterrupt:
                print(f"\n{C_YELLOW}[*] Web server stopped. Returning to Terminal Menu...{C_RESET}")
        else:
            print(f"{C_RED}[Error]: uvicorn is not installed in the active environment.{C_RESET}")
    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}[*] Web server stopped. Returning to Terminal Menu...{C_RESET}")
    except Exception as e:
        print(f"{C_RED}[Error starting server]: {e}{C_RESET}")

def run_tests_terminal():
    """Executes the automated multi-agent verification test suites."""
    print(f"\n{C_BOLD}--- [6] AUTOMATED TEST SUITES ---{C_RESET}")
    print(" [1] Multi-Agent AI Verification Suite (tests/test_multi_agent.py)")
    print(" [2] Baseline Workflow Verification Suite (tests/test_workflow.py)")
    print(" [3] Allocation Benchmark Test Suite (tests/test_allocation_benchmark.py)")
    sel = input("Select test suite [1-3]: ").strip()

    if sel == "1":
        from tests.test_multi_agent import run_multi_agent_tests
        run_multi_agent_tests()
    elif sel == "2":
        from tests.test_workflow import run_tests
        run_tests()
    elif sel == "3":
        from tests.test_allocation_benchmark import run_tests as run_alloc_tests
        run_alloc_tests()
    else:
        print(f"{C_RED}Invalid selection.{C_RESET}")

def main():
    parser = argparse.ArgumentParser(description="CrisisMind AI Terminal Command & Execution Center")
    parser.add_argument("--demo", action="store_true", help="Instantly run full end-to-end incident demonstration")
    parser.add_argument("--benchmark", action="store_true", help="Instantly run comparative resource allocation benchmark")
    parser.add_argument("--scenarios", action="store_true", help="Run all pre-loaded Kerala disaster scenarios")
    parser.add_argument("--tests", action="store_true", help="Run automated multi-agent test suite")
    parser.add_argument("--image", type=str, default=None, help="Classify an eyewitness disaster image file")

    args = parser.parse_args()

    if args.image:
        from classify_image import classify_and_print
        classify_and_print(args.image, trigger_triage=True)
        return

    if args.demo:
        print_banner()
        print(f"\n{C_YELLOW}[DEMO MODE] Running live triage on Aluva Flash Flood Scenario...{C_RESET}")
        sc = KERALA_SCENARIOS[0]
        run_incident_pipeline(sc["description"], sc["disaster_type"], sc["latitude"], sc["longitude"])
        return

    if args.benchmark:
        print_banner()
        run_benchmark_console(sample_size=50)
        return

    if args.scenarios:
        print_banner()
        for idx, sc in enumerate(KERALA_SCENARIOS, 1):
            print(f"\n{C_YELLOW}>>> SCENARIO #{idx}: {sc['title']} <<<{C_RESET}")
            run_incident_pipeline(sc["description"], sc["disaster_type"], sc["latitude"], sc["longitude"])
        return

    if args.tests:
        from tests.test_multi_agent import run_multi_agent_tests
        run_multi_agent_tests()
        return

    # Interactive Loop
    while True:
        print_banner()
        print(f" {C_BOLD}[1]{C_RESET} 🚨 Submit Live Emergency Incident (Interactive Prompt)")
        print(f" {C_BOLD}[2]{C_RESET} 🚒 Inspect Emergency Rescue Fleet & Active Hazards")
        print(f" {C_BOLD}[3]{C_RESET} 🌐 Start Web Server & Open Frontend (Runs http://127.0.0.1:8000)")
        print(f" {C_BOLD}[4]{C_RESET} 📷 Upload & Classify Disaster Image (Vision AI)")
        print(f" {C_BOLD}[0]{C_RESET} ❌ Exit Terminal Runner\n")

        choice = input(f"{C_BOLD}Select an option [0-4]: {C_RESET}").strip()

        if choice == "1":
            interactive_submit()
        elif choice == "2":
            view_fleet_and_hazards()
        elif choice in ["3", "7"]:
            start_web_server()
        elif choice in ["4", "8"]:
            from classify_image import interactive_mode as image_interactive
            image_interactive()
        elif choice == "0":
            print(f"\n{C_GREEN}Exiting CrisisMind AI Terminal Center. Goodbye!{C_RESET}\n")
            break
        else:
            print(f"\n{C_RED}Invalid option '{choice}'. Please select between 0 and 4.{C_RESET}")

        input(f"\n{C_DIM}Press [Enter] to continue...{C_RESET}")

if __name__ == "__main__":
    main()
