"""
CrisisMind AI - Baseline Rule Engine
Provides heuristic keyword and disaster-type baseline triage.
Preserved for baseline testing and comparison with the Multi-Agent AI system.
"""

CRITICAL_KEYWORDS = [
    "trapped", "urgent rescue", "collapsing", "casualties", "drowning",
    "buried", "suffocating", "severe explosion", "life threat", "critical"
]

HIGH_KEYWORDS = [
    "injuries", "fire spreading", "rising water", "smoke", "structure damage",
    "electric shock", "gas leak", "bleeding", "unconscious", "landslide blocked"
]

MEDIUM_KEYWORDS = [
    "blocked road", "power outage", "waterlogging", "fallen tree",
    "minor damage", "overflowing", "traffic halted", "cracked wall"
]

def analyze_report_baseline(disaster_type: str, description: str):
    """
    Evaluates incident severity, priority, and diagnostic notes based on keyword heuristics.
    Returns: (severity: str, priority: str, notes: str)
    """
    desc_lower = (description or "").lower()
    d_type = (disaster_type or "").title()

    matched_critical = [k for k in CRITICAL_KEYWORDS if k in desc_lower]
    matched_high = [k for k in HIGH_KEYWORDS if k in desc_lower]
    matched_medium = [k for k in MEDIUM_KEYWORDS if k in desc_lower]

    if matched_critical:
        severity = "Critical"
        priority = "P1 - Critical"
        reason = f"Critical keywords matched: {', '.join([repr(k) for k in matched_critical])}."
    elif matched_high or d_type in ["Earthquake", "Wildfire", "Landslide"]:
        severity = "High"
        priority = "P2 - High"
        matches = matched_high if matched_high else [f"high-risk disaster type '{d_type}'"]
        reason = f"High-urgency keywords matched: {', '.join([repr(k) if isinstance(k, str) and not k.startswith('high-risk') else k for k in matches])}."
    elif matched_medium or d_type in ["Flood", "Cyclone"]:
        severity = "Medium"
        priority = "P3 - Medium"
        matches = matched_medium if matched_medium else [f"moderate-risk disaster type '{d_type}'"]
        reason = f"Moderate-urgency keywords matched: {', '.join([repr(k) if isinstance(k, str) and not k.startswith('moderate-risk') else k for k in matches])}."
    else:
        severity = "Low"
        priority = "P4 - Low"
        reason = "No high-urgency keywords detected; routine observation or minor disruption."

    notes = (
        f"[Preliminary Rule-Based Analysis]\n"
        f"Assigned Severity: {severity} | Priority: {priority}\n"
        f"Reasoning: {reason}\n"
        f"(Notice: Baseline heuristic evaluation. Multi-agent AI assessment will be enabled in Milestone 2.)"
    )

    return severity, priority, notes
