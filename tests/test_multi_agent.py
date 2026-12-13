"""
CrisisMind AI - Milestone 2 Multi-Agent Verification Suite
Validates all specialized AI agents:
1. Classification Agent
2. Verification & Deduplication Agent
3. Severity Assessment Agent
4. Priority Ranking Agent
5. Resource Allocation Agent
6. Route Planning & Hazard Avoidance Agent
7. Full MultiAgentOrchestrator Pipeline
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.database import SessionLocal, Base, engine
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.schemas.report import ReportCreate
from app.agents.classification_agent import ClassificationAgent
from app.agents.verification_agent import VerificationAgent
from app.agents.severity_agent import SeverityAgent
from app.agents.priority_agent import PriorityAgent
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.route_agent import RoutePlanningAgent
from app.agents.orchestrator import MultiAgentOrchestrator
from app.services.report_service import submit_emergency_report, dispatch_rescue_unit
from app.services.seed_data import seed_database_defaults

def run_multi_agent_tests():
    print("\n========================================================")
    print(" CrisisMind AI - Milestone 2 Multi-Agent Test Suite ")
    print("========================================================\n")

    db = SessionLocal()
    try:
        # 1. Classification Agent Tests
        print("[Agent 1] Testing Classification Agent...")
        cls_agent = ClassificationAgent()
        res_flood = cls_agent.run({
            "description": "The river embankment collapsed! Water is flooding into ground floor apartments, families are stranded.",
            "disaster_type": "Other"
        })
        assert res_flood["output"]["predicted_disaster_type"] == "Flood"
        assert res_flood["output"]["confidence"] >= 0.60
        print(f"  --> PASS: Classified as '{res_flood['output']['predicted_disaster_type']}' (Confidence: {int(res_flood['output']['confidence']*100)}%)")

        res_fire = cls_agent.run({
            "description": "LPG cylinder blast causing a huge fire and heavy black smoke. Flames spreading fast!",
            "disaster_type": "Fire"
        })
        assert res_fire["output"]["predicted_disaster_type"] == "Fire"
        print(f"  --> PASS: Classified as '{res_fire['output']['predicted_disaster_type']}' with indicators: {res_fire['output']['matched_indicators']}")

        # 2. Verification & Duplicate Agent Tests
        print("\n[Agent 2] Testing Verification & Deduplication Agent...")
        ver_agent = VerificationAgent()
        
        # Test spam / fake detection
        fake_test = ver_agent.run({
            "description": "test fake 123",
            "latitude": 0.0,
            "longitude": 0.0
        })
        assert fake_test["output"]["is_fake"] is True
        print(f"  --> PASS: Fake/Spam accurately flagged. Reasons: {fake_test['output']['fake_reasons']}")

        # Test duplicate clustering
        existing_dummy = [{
            "id": 101,
            "latitude": 10.1150,
            "longitude": 76.3550,
            "description": "Periyar river waters rising near Aluva Bridge, 4 people trapped on roof. Urgent rescue needed!",
            "disaster_type": "Flood",
            "status": "Pending"
        }]
        duplicate_test = ver_agent.run({
            "description": "Water rising at Aluva Bridge, people trapped on roof need rescue!",
            "latitude": 10.1154, # ~50 meters away
            "longitude": 76.3553,
            "predicted_disaster_type": "Flood",
            "existing_reports": existing_dummy
        })
        assert duplicate_test["output"]["is_duplicate"] is True
        assert duplicate_test["output"]["duplicate_of_id"] == 101
        print(f"  --> PASS: Duplicate correctly linked to incident #{duplicate_test['output']['duplicate_of_id']} (Distance: {duplicate_test['output']['duplicate_details']['distance_km']} km)")

        # 3. Severity Agent Tests
        print("\n[Agent 3] Testing Severity Assessment Agent...")
        sev_agent = SeverityAgent()
        sev_crit = sev_agent.run({
            "description": "Old building collapsed, 5 people buried alive under concrete slabs, urgent medical and search team!",
            "predicted_disaster_type": "Earthquake"
        })
        assert sev_crit["output"]["severity"] == "Critical"
        assert sev_crit["output"]["estimated_trapped"] >= 5
        print(f"  --> PASS: Assessed as '{sev_crit['output']['severity']}' (Score: {sev_crit['output']['severity_score']}/100, Trapped: {sev_crit['output']['estimated_trapped']})")

        # 4. Priority Agent Tests
        print("\n[Agent 4] Testing Priority Ranking Agent...")
        prio_agent = PriorityAgent()
        prio_res = prio_agent.run({
            "severity": "Critical",
            "severity_score": 95.0,
            "estimated_trapped": 5
        })
        assert prio_res["output"]["priority"] == "P1 - Critical"
        assert prio_res["output"]["rank_score"] >= 800.0
        print(f"  --> PASS: Assigned '{prio_res['output']['priority']}' (Rank Score: {prio_res['output']['rank_score']}/1000)")

        # 5. Resource Allocation Agent Tests
        print("\n[Agent 5] Testing Resource Allocation Agent...")
        seed_database_defaults(db)
        for r in db.query(RescueResource).all():
            r.status = "Available"
        db.commit()
        resources = db.query(RescueResource).all()
        res_agent = ResourceAllocationAgent()
        alloc_res = res_agent.run({
            "latitude": 10.1150,
            "longitude": 76.3550,
            "predicted_disaster_type": "Flood",
            "available_resources": resources
        })
        rec = alloc_res["output"]["recommended_resource"]
        assert rec is not None
        assert rec["resource_type"] in ["Rescue Boat", "NDRF Squad", "Ambulance"]
        print(f"  --> PASS: Recommended unit '{rec['name']}' ({rec['resource_type']}) - ETA: {rec['eta_minutes']} mins, Distance: {rec['distance_km']} km")

        # 6. Route Planning Agent Tests
        print("\n[Agent 6] Testing Route Planning & Hazard Avoidance Agent...")
        hazards = db.query(HazardZone).all()
        route_agent = RoutePlanningAgent()
        route_res = route_agent.run({
            "latitude": 10.1150,
            "longitude": 76.3550,
            "recommended_resource": rec,
            "hazards": hazards
        })
        assert len(route_res["output"]["waypoints"]) >= 2
        print(f"  --> PASS: Route calculated ({route_res['output']['distance_km']} km, ETA: {route_res['output']['eta_minutes']} mins) - Status: {route_res['output']['route_status']}")

        # 7. End-to-End MultiAgent Orchestrator Test
        print("\n[Orchestrator] Testing Full Multi-Agent Orchestrator Pipeline...")
        orchestrator = MultiAgentOrchestrator()
        full_decision = orchestrator.process_incident(
            description="Periyar river flood water rising near Aluva Manappuram, 4 people trapped in ground floor, water level rapidly rising!",
            disaster_type="Unspecified",
            latitude=10.1120,
            longitude=76.3520,
            existing_reports=db.query(EmergencyReport).all(),
            available_resources=resources,
            hazards=hazards
        )
        assert full_decision["disaster_type"] == "Flood"
        assert full_decision["severity"] in ["Critical", "High"]
        assert full_decision["recommended_resource_id"] is not None
        print(f"  --> PASS: Full Pipeline Output: Type={full_decision['disaster_type']} | Severity={full_decision['severity']} | Priority={full_decision['priority']}")
        print(f"  --> PASS: Agent execution log captured {len(full_decision['summary'])} agent steps.")

        # 8. Dispatch Test (Zero-API Direct Python Call)
        print("\n[Test 8] Testing Resource Dispatch directly in Python...")
        rep = submit_emergency_report(
            description="Aluva hospital basement flooded, power generators failing, urgent evacuation required!",
            disaster_type="Flood",
            latitude=10.1130,
            longitude=76.3510,
            db=db
        )
        
        target_res = db.query(RescueResource).filter(RescueResource.status == "Available").first()
        if target_res:
            disp_res = dispatch_rescue_unit(report_id=rep.id, resource_id=target_res.id, db=db)
            assert disp_res["status"] == "success"
            print(f"  --> PASS: Successfully dispatched unit '{target_res.name}' to incident #{rep.id}")

    finally:
        db.close()

    print("\n========================================================")
    print(" ALL MULTI-AGENT VERIFICATION TESTS PASSED SUCCESSFULLY! ")
    print("========================================================\n")

if __name__ == "__main__":
    run_multi_agent_tests()
