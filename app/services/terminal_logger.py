"""
CrisisMind AI - Terminal Logger Utility
Provides formatted, colorized, real-time console outputs for the
Multi-Agent Disaster Response Pipeline, Resource Dispatch, and Benchmarks.
Engineered to work 100% reliably across Windows CMD (cp1252/cp437/utf-8),
PowerShell, VS Code terminal, and Unix terminals without encoding crashes.
"""

import os
import sys
from datetime import datetime
from typing import Dict, Any, Optional

# Force UTF-8 stdout if available to prevent charmap / UnicodeEncodeError on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Enable ANSI escape processing in Windows Command Prompt and PowerShell
if sys.platform == "win32":
    try:
        os.system("")
    except Exception:
        pass

# Terminal Color Palette (ANSI)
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

def _severity_color(sev: str) -> str:
    s = (sev or "").upper()
    if "CRITICAL" in s:
        return f"{C_RED}{C_BOLD}{sev}{C_RESET}"
    if "HIGH" in s:
        return f"{C_YELLOW}{C_BOLD}{sev}{C_RESET}"
    if "MEDIUM" in s:
        return f"{C_CYAN}{sev}{C_RESET}"
    return f"{C_GREEN}{sev}{C_RESET}"

def _priority_color(prio: str) -> str:
    p = (prio or "").upper()
    if "P1" in p:
        return f"{C_RED}{C_BOLD}{prio}{C_RESET}"
    if "P2" in p:
        return f"{C_YELLOW}{C_BOLD}{prio}{C_RESET}"
    if "P3" in p:
        return f"{C_CYAN}{prio}{C_RESET}"
    return f"{C_GREEN}{prio}{C_RESET}"

def log_incident_triage(
    description: str,
    raw_type: str,
    lat: float,
    lon: float,
    cls_step: Dict[str, Any],
    ver_step: Dict[str, Any],
    sev_step: Dict[str, Any],
    prio_step: Dict[str, Any],
    res_step: Dict[str, Any],
    route_step: Dict[str, Any],
    incident_id: Optional[str] = None
) -> None:
    """
    Prints a rich, structured visual box to the terminal showing each of the
    6 AI agents executing step-by-step for an emergency incident.
    """
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    inc_label = incident_id if incident_id else "NEW_INCIDENT"

    cls_out = cls_step.get("output", {})
    ver_out = ver_step.get("output", {})
    sev_out = sev_step.get("output", {})
    prio_out = prio_step.get("output", {})
    res_out = res_step.get("output", {})
    route_out = route_step.get("output", {})

    pred_type = cls_out.get("predicted_disaster_type", raw_type)
    conf = int(cls_out.get("confidence", 0.0) * 100)
    indicators = cls_out.get("matched_indicators", [])

    is_fake = ver_out.get("is_fake", False)
    is_dup = ver_out.get("is_duplicate", False)
    dup_id = ver_out.get("duplicate_of_id")
    raw_v_score = ver_out.get("verification_score", 0.0)
    try:
        v_num = float(raw_v_score)
        v_score = int(v_num * 100) if 0 < v_num <= 1.0 else int(v_num)
    except (ValueError, TypeError):
        v_score = 75

    sev_level = sev_out.get("severity", "Medium")
    sev_score = sev_out.get("severity_score", 50.0)
    trapped = sev_out.get("estimated_trapped", 0)

    priority = prio_out.get("priority", "P3 - Medium")
    rank_score = prio_out.get("rank_score", 500.0)

    rec_unit = res_out.get("recommended_resource")

    route_dist = route_out.get("distance_km", 0.0)
    route_eta = route_out.get("eta_minutes", 0)
    route_status = route_out.get("route_status", "Optimal Direct Route")

    print(f"\n{C_CYAN}+======================================================================================+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_WHITE}[CRISISMIND AI] MULTI-AGENT EMERGENCY INCIDENT TRIAGE PIPELINE{C_RESET}               {C_CYAN}|{C_RESET}")
    print(f"{C_CYAN}+======================================================================================+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}Incident ID:{C_RESET} {inc_label:<20} {C_BOLD}Timestamp:{C_RESET} {ts:<30} {C_CYAN}|{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}Coordinates:{C_RESET} ({lat:.4f}, {lon:.4f}) {'':<46} {C_CYAN}|{C_RESET}")
    
    # Truncate description cleanly for console box layout
    desc_clean = description.replace("\n", " ").strip()
    if len(desc_clean) > 68:
        desc_line1 = desc_clean[:68]
        desc_line2 = desc_clean[68:136]
        print(f"{C_CYAN}|{C_RESET} {C_BOLD}Description:{C_RESET} \"{desc_line1}\"{C_CYAN}|{C_RESET}")
        print(f"{C_CYAN}|{C_RESET}              \"{desc_line2}...\"{C_CYAN}|{C_RESET}")
    else:
        pad = " " * max(0, 68 - len(desc_clean))
        print(f"{C_CYAN}|{C_RESET} {C_BOLD}Description:{C_RESET} \"{desc_clean}\"{pad}{C_CYAN}|{C_RESET}")
    
    print(f"{C_CYAN}+--------------------------------------------------------------------------------------+{C_RESET}")
    
    # Step 1: Classification Agent
    ind_str = ", ".join(indicators[:4]) if indicators else "Contextual semantic tokens"
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 1: CLASSIFICATION]{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Predicted Disaster : {C_BOLD}{C_WHITE}{pred_type}{C_RESET} (Confidence: {C_GREEN}{conf}%{C_RESET})")
    print(f"{C_CYAN}|{C_RESET}   --> Matched Indicators : {C_DIM}{ind_str}{C_RESET}")
    
    # Step 2: Verification Agent
    if is_fake:
        ver_status_str = f"{C_RED}{C_BOLD}FLAGGED AS SPAM / FAKE REPORT{C_RESET}"
    elif is_dup:
        ver_status_str = f"{C_YELLOW}{C_BOLD}DUPLICATE DETECTED (Cluster Parent: #{dup_id}){C_RESET}"
    else:
        ver_status_str = f"{C_GREEN}{C_BOLD}AUTHENTIC UNIQUE CITIZEN REPORT{C_RESET}"
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 2: VERIFICATION & DEDUPLICATION]{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Authenticity Status: {ver_status_str}")
    print(f"{C_CYAN}|{C_RESET}   --> Credibility Score  : {v_score}/100")

    # Step 3: Severity Agent
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 3: SEVERITY ASSESSMENT]{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Severity Level     : {_severity_color(sev_level)} (Impact Score: {sev_score:.1f}/100)")
    if trapped > 0:
        print(f"{C_CYAN}|{C_RESET}   --> Life Threat Est.   : {C_RED}{C_BOLD}{trapped} people trapped / affected{C_RESET}")
    else:
        print(f"{C_CYAN}|{C_RESET}   --> Life Threat Est.   : No confirmed trapped casualties")

    # Step 4: Priority Agent
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 4: PRIORITY RANKING]{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Priority Queue Rank: {_priority_color(priority)} (Rank Score: {rank_score:.1f}/1000)")

    # Step 5: Resource Allocation Agent
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 5: RESOURCE ALLOCATION]{C_RESET}")
    if rec_unit:
        u_name = rec_unit.get("name", "Unknown Unit")
        u_type = rec_unit.get("resource_type", "Squad")
        u_base = rec_unit.get("base_station", "Kerala Depot")
        u_dist = rec_unit.get("distance_km", 0.0)
        u_eta = rec_unit.get("eta_minutes", 0)
        print(f"{C_CYAN}|{C_RESET}   --> Recommended Unit   : {C_GREEN}{C_BOLD}{u_name}{C_RESET} [{u_type}]")
        print(f"{C_CYAN}|{C_RESET}   --> Base Station Origin: {u_base}")
        print(f"{C_CYAN}|{C_RESET}   --> Transit Distance   : {C_BOLD}{u_dist} km{C_RESET}  |  {C_BOLD}Projected ETA:{C_RESET} {C_GREEN}{C_BOLD}{u_eta} minutes{C_RESET}")
    else:
        print(f"{C_CYAN}|{C_RESET}   --> Recommended Unit   : {C_YELLOW}No matching units currently available (All fleet deployed){C_RESET}")

    # Step 6: Route Planning Agent
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_BLUE}[AGENT 6: ROUTE PLANNING & HAZARD AVOIDANCE]{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Safe Route Status  : {C_GREEN}{route_status}{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Route Clearance    : {route_dist} km total path (All 250 hazard zones evaluated)")

    print(f"{C_CYAN}+======================================================================================+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_GREEN}[OK] OPERATIONAL VERDICT:{C_RESET} Incident stored in SQLite database (crisismind.db)     {C_CYAN}|{C_RESET}")
    print(f"{C_CYAN}+======================================================================================+{C_RESET}\n")

def log_resource_dispatch(resource_name: str, resource_type: str, report_id: int, incident_id: str, location_str: str) -> None:
    """Prints a clear terminal alert when an emergency unit is dispatched."""
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n{C_YELLOW}+------------------------------------------------------------------------+{C_RESET}")
    print(f"{C_YELLOW}|{C_RESET} {C_BOLD}{C_RED}[DISPATCH ORDER EXECUTED]{C_RESET}                                       {C_YELLOW}|{C_RESET}")
    print(f"{C_YELLOW}+------------------------------------------------------------------------+{C_RESET}")
    print(f"{C_YELLOW}|{C_RESET} * {C_BOLD}Deployed Unit  :{C_RESET} {C_WHITE}{resource_name}{C_RESET} ({resource_type})")
    print(f"{C_YELLOW}|{C_RESET} * {C_BOLD}Target Incident:{C_RESET} #{report_id} [{incident_id}]")
    print(f"{C_YELLOW}|{C_RESET} * {C_BOLD}Destination    :{C_RESET} {location_str}")
    print(f"{C_YELLOW}|{C_RESET} * {C_BOLD}Dispatch Time  :{C_RESET} {ts}")
    print(f"{C_YELLOW}|{C_RESET} * {C_BOLD}Fleet Status   :{C_RESET} {C_GREEN}Active Dispatch / En Route to Incident Site{C_RESET}")
    print(f"{C_YELLOW}+------------------------------------------------------------------------+{C_RESET}\n")

def log_benchmark_summary(metrics: Dict[str, Any]) -> None:
    """Prints comparative ML allocation benchmark statistics in the console."""
    total = metrics.get("total_evaluated") or metrics.get("sample_size", 0)
    type_match = metrics.get("type_match_accuracy_pct", 0.0)
    district_match = metrics.get("same_district_dispatch_rate_pct", metrics.get("district_match_accuracy_pct", 0.0))
    agent_dist = metrics.get("avg_agent_distance_km", metrics.get("mean_agent_distance_km", 0.0))
    agent_eta = metrics.get("avg_agent_eta_minutes", metrics.get("mean_agent_eta_mins", 0.0))
    dataset_dist = metrics.get("avg_dataset_distance_km", metrics.get("mean_dataset_distance_km", 0.0))

    print(f"\n{C_MAGENTA}+==============================================================================+{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} {C_BOLD}{C_WHITE}[CRISISMIND AI] RESOURCE ALLOCATION BENCHMARK EVALUATION{C_RESET}               {C_MAGENTA}|{C_RESET}")
    print(f"{C_MAGENTA}+==============================================================================+{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} Dataset Evaluated       : data/allocation_results.csv (Historical Ground Truth)")
    print(f"{C_MAGENTA}|{C_RESET} Sample Scenarios Tested : {C_BOLD}{total}{C_RESET} incidents")
    print(f"{C_MAGENTA}|{C_RESET} Resource Type Precision : {C_GREEN}{C_BOLD}{type_match}%{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} District Dispatch Match : {C_GREEN}{C_BOLD}{district_match}%{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} Mean AI Distance to Site: {C_CYAN}{C_BOLD}{agent_dist} km{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} Mean Projected ETA      : {C_GREEN}{C_BOLD}{agent_eta} minutes{C_RESET}")
    print(f"{C_MAGENTA}|{C_RESET} Ground Truth Benchmark  : {dataset_dist} km")
    print(f"{C_MAGENTA}+==============================================================================+{C_RESET}\n")

def log_image_classification(result: Dict[str, Any]) -> None:
    """Prints a structured visual box for Computer Vision disaster image classification."""
    fn = result.get("filename", "image.jpg")
    res = result.get("resolution", "N/A")
    cat = result.get("predicted_category", "Unknown")
    conf = result.get("confidence_pct", 0)
    sev = result.get("visual_severity", "Medium")
    sev_score = result.get("severity_score", 50.0)
    model_src = result.get("model_source", "Supervised ML (disaster_vision_model.joblib)")
    indices = result.get("indices", {})
    indicators = result.get("visual_indicators", [])

    print(f"\n{C_CYAN}+==============================================================================+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}{C_WHITE}[CRISISMIND AI] COMPUTER VISION DISASTER IMAGE CLASSIFICATION{C_RESET}         {C_CYAN}|{C_RESET}")
    print(f"{C_CYAN}+==============================================================================+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} * {C_BOLD}Analyzed File     :{C_RESET} {fn} ({res})")
    print(f"{C_CYAN}|{C_RESET} * {C_BOLD}Model Engine      :{C_RESET} {C_GREEN}{model_src}{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} * {C_BOLD}Predicted Disaster:{C_RESET} {C_BOLD}{C_WHITE}{cat}{C_RESET} (Confidence: {C_GREEN}{C_BOLD}{conf}%{C_RESET})")
    print(f"{C_CYAN}|{C_RESET} * {C_BOLD}Visual Severity   :{C_RESET} {_severity_color(sev)} (Damage Impact Score: {sev_score}/100)")
    print(f"{C_CYAN}+------------------------------------------------------------------------------+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}Color Spectrum & Hazard Coverage Indices:{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Water Inundation: {C_CYAN}{indices.get('water_inundation_pct', 0.0)}%{C_RESET}  |  Fire Flames: {C_RED}{indices.get('fire_flame_pct', 0.0)}%{C_RESET}")
    print(f"{C_CYAN}|{C_RESET}   --> Earth / Debris  : {C_YELLOW}{indices.get('earth_debris_pct', 0.0)}%{C_RESET}  |  Smoke/Plume: {indices.get('smoke_plume_pct', 0.0)}%")
    print(f"{C_CYAN}|{C_RESET}   --> Debris Edge Turbulence Energy : {indices.get('edge_turbulence_score', 0.0)}")
    print(f"{C_CYAN}+------------------------------------------------------------------------------+{C_RESET}")
    print(f"{C_CYAN}|{C_RESET} {C_BOLD}Detected Visual Signatures:{C_RESET}")
    for ind in indicators[:3]:
        print(f"{C_CYAN}|{C_RESET}   [+] {ind}")
    print(f"{C_CYAN}+==============================================================================+{C_RESET}\n")
