from typing import Dict, Any
from app.agents.base_agent import BaseAgent

PRIORITY_SLA = {
    "P1 - Critical": "Immediate (ETA < 10 mins) - Life at stake",
    "P2 - High": "Urgent (ETA < 25 mins) - Active threat to life/property",
    "P3 - Medium": "Priority (ETA < 60 mins) - Moderate infrastructure disruption",
    "P4 - Low": "Standard (ETA < 120 mins) - Non-critical advisory or minor damage"
}

class PriorityAgent(BaseAgent):
    """
    Priority Agent: Dynamically calculates incident priority tier and numerical ranking score
    to sequence emergency dispatch queues based on severity, trapped casualties, and urgency.
    """
    def __init__(self):
        super().__init__(name="Priority Agent", role="Incident Priority & Dispatch Queue Ranker")

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        severity = context.get("severity", "Medium")
        severity_score = context.get("severity_score", 50.0)
        is_fake = context.get("is_fake", False)
        is_duplicate = context.get("is_duplicate", False)
        trapped = context.get("estimated_trapped", 0)

        # Baseline numerical ranking score (out of 1000)
        rank_score = severity_score * 8.0 # up to 800

        if severity == "Critical":
            priority_tier = "P1 - Critical"
            rank_score += 150.0
        elif severity == "High":
            priority_tier = "P2 - High"
            rank_score += 75.0
        elif severity == "Medium":
            priority_tier = "P3 - Medium"
            rank_score += 25.0
        else:
            priority_tier = "P4 - Low"

        # Trapped casualty multiplier
        if trapped > 0:
            rank_score += min(trapped * 15.0, 50.0)

        # Penalize if fake or duplicate
        if is_fake:
            priority_tier = "P4 - Low"
            rank_score = 10.0
        elif is_duplicate:
            # Merged with existing incident
            rank_score *= 0.7

        rank_score = round(min(rank_score, 1000.0), 1)
        sla = PRIORITY_SLA.get(priority_tier, "Standard Dispatch")

        output = {
            "priority": priority_tier,
            "rank_score": rank_score,
            "sla_target": sla,
            "queue_status": "Top of Dispatch Queue" if "P1" in priority_tier else "Queued"
        }

        reasoning = (
            f"Assigned '{priority_tier}' with dynamic queue score of {rank_score}/1000. "
            f"Dispatch target: {sla}."
        )

        return self.log_step(status="Completed", output=output, reasoning=reasoning)
