import json
from typing import Dict, Any, List
from app.agents.classification_agent import ClassificationAgent
from app.agents.verification_agent import VerificationAgent
from app.agents.severity_agent import SeverityAgent
from app.agents.priority_agent import PriorityAgent
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.route_agent import RoutePlanningAgent
from app.services.terminal_logger import log_incident_triage

class MultiAgentOrchestrator:
    """
    Coordinates CrisisMind AI's specialized multi-agent pipeline:
    Classification -> Verification & Deduplication -> Severity Estimation ->
    Dynamic Prioritization -> Resource Allocation -> Safe Route Planning.
    """
    def __init__(self):
        self.classification_agent = ClassificationAgent()
        self.verification_agent = VerificationAgent()
        self.severity_agent = SeverityAgent()
        self.priority_agent = PriorityAgent()
        self.resource_agent = ResourceAllocationAgent()
        self.route_agent = RoutePlanningAgent()

    def process_incident(
        self,
        description: str,
        disaster_type: str,
        latitude: float,
        longitude: float,
        existing_reports: List[Any] = None,
        available_resources: List[Any] = None,
        hazards: List[Any] = None,
        incident_id: str = None,
        image_url: str = None
    ) -> Dict[str, Any]:
        context: Dict[str, Any] = {
            "description": description,
            "disaster_type": disaster_type,
            "latitude": latitude,
            "longitude": longitude,
            "existing_reports": existing_reports or [],
            "available_resources": available_resources or [],
            "hazards": hazards or [],
            "incident_id": incident_id,
            "image_url": image_url
        }

        agent_logs: List[Dict[str, Any]] = []

        # Step 1: Classification Agent
        cls_step = self.classification_agent.run(context)
        agent_logs.append(cls_step)
        context["predicted_disaster_type"] = cls_step["output"]["predicted_disaster_type"]
        context["classification_confidence"] = cls_step["output"]["confidence"]

        # Step 2: Verification & Duplicate Agent
        ver_step = self.verification_agent.run(context)
        agent_logs.append(ver_step)
        context["is_fake"] = ver_step["output"]["is_fake"]
        context["verification_score"] = ver_step["output"]["verification_score"]
        context["is_duplicate"] = ver_step["output"]["is_duplicate"]
        context["duplicate_of_id"] = ver_step["output"]["duplicate_of_id"]

        # Step 3: Severity Agent
        sev_step = self.severity_agent.run(context)
        agent_logs.append(sev_step)
        context["severity"] = sev_step["output"]["severity"]
        context["severity_score"] = sev_step["output"]["severity_score"]
        context["estimated_trapped"] = sev_step["output"]["estimated_trapped"]

        # Step 4: Priority Agent
        prio_step = self.priority_agent.run(context)
        agent_logs.append(prio_step)
        context["priority"] = prio_step["output"]["priority"]
        context["priority_rank_score"] = prio_step["output"]["rank_score"]

        # Step 5: Resource Allocation Agent
        res_step = self.resource_agent.run(context)
        agent_logs.append(res_step)
        recommended_unit = res_step["output"]["recommended_resource"]
        context["recommended_resource"] = recommended_unit

        # Step 6: Route Planning Agent
        route_step = self.route_agent.run(context)
        agent_logs.append(route_step)
        context["route_output"] = route_step["output"]

        # Synthesize final operational decision
        final_disaster_type = context["predicted_disaster_type"]
        final_severity = context["severity"]
        final_priority = context["priority"]

        # Determine initial report status
        if context["is_fake"]:
            final_status = "Rejected"
        elif context["is_duplicate"]:
            final_status = "Pending"
        else:
            final_status = "Verified"

        # Build comprehensive diagnostic notes
        analysis_notes = (
            f"[CrisisMind Multi-Agent Autonomous Assessment]\n"
            f"• Disaster Type: {final_disaster_type} ({int(context['classification_confidence']*100)}% confidence)\n"
            f"• Severity: {final_severity} (Impact Score: {context['severity_score']}/100)\n"
            f"• Priority: {final_priority} (Queue Rank: {context['priority_rank_score']})\n"
            f"• Credibility: {'Fake/Spam Flagged' if context['is_fake'] else ('Duplicate of #' + str(context['duplicate_of_id']) if context['is_duplicate'] else 'Verified Authentic')}\n"
            f"• Recommended Dispatch: {recommended_unit['name'] if recommended_unit else 'None'} "
            f"({recommended_unit['resource_type'] if recommended_unit else ''} | "
            f"ETA: {recommended_unit['eta_minutes'] if recommended_unit else 'N/A'}m)\n"
            f"• Transit Plan: {route_step['output']['route_status']} ({route_step['output']['distance_km']} km)"
        )

        # Output multi-agent decision directly to the terminal/console in real time
        try:
            log_incident_triage(
                description=description,
                raw_type=disaster_type,
                lat=latitude,
                lon=longitude,
                cls_step=cls_step,
                ver_step=ver_step,
                sev_step=sev_step,
                prio_step=prio_step,
                res_step=res_step,
                route_step=route_step,
                incident_id=context.get("incident_id")
            )
        except Exception as e:
            print(f"[Terminal Logger Notice]: {e}")

        return {
            "disaster_type": final_disaster_type,
            "severity": final_severity,
            "priority": final_priority,
            "status": final_status,
            "analysis_notes": analysis_notes,
            "duplicate_of_id": context["duplicate_of_id"],
            "is_fake": context["is_fake"],
            "verification_score": context["verification_score"],
            "recommended_resource_id": recommended_unit["id"] if recommended_unit else None,
            "agent_logs": json.dumps(agent_logs, indent=2),
            "route_info": json.dumps(route_step["output"], indent=2),
            "summary": {
                "classification": cls_step["output"],
                "verification": ver_step["output"],
                "severity": sev_step["output"],
                "priority": prio_step["output"],
                "resource": res_step["output"],
                "route": route_step["output"]
            }
        }
