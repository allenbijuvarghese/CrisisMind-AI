"""
CrisisMind AI - Allocation Benchmark & Kerala Dataset Verification Suite
Validates:
1. Integrity and record counts of all 5 CSV datasets in data/
2. Statewide resource and hazard zone ingestion into SQLite database
3. ResourceAllocationAgent multi-type capability matching
4. AllocationBenchmarkEvaluator execution and metrics computation
5. Real Kerala incident simulation pipeline
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.database import SessionLocal, Base, engine
from app.models.resource import RescueResource, HazardZone
from app.services.dataset_importer import (
    get_dataset_summary,
    load_csv_records,
    import_fleet_resources,
    import_hazard_zones,
    get_sample_incidents
)
from app.services.allocation_evaluator import AllocationBenchmarkEvaluator
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.orchestrator import MultiAgentOrchestrator

def run_tests():
    print("\n============================================================")
    print(" CrisisMind AI - Allocation Datasets & Benchmark Test Suite ")
    print("============================================================\n")

    # 1. Verify Dataset Files Presence & Record Counts
    print("[Test 1] Verifying CSV datasets in data/ directory...")
    summary = get_dataset_summary()
    assert "resources.csv" in summary and summary["resources.csv"]["exists"], "resources.csv missing"
    assert "hazard_zones.csv" in summary and summary["hazard_zones.csv"]["exists"], "hazard_zones.csv missing"
    assert "incidents.csv" in summary and summary["incidents.csv"]["exists"], "incidents.csv missing"
    assert "allocation_results.csv" in summary and summary["allocation_results.csv"]["exists"], "allocation_results.csv missing"
    assert "sample_allocations.csv" in summary and summary["sample_allocations.csv"]["exists"], "sample_allocations.csv missing"

    res_count = summary["resources.csv"]["total_records"]
    haz_count = summary["hazard_zones.csv"]["total_records"]
    inc_count = summary["incidents.csv"]["total_records"]
    alloc_count = summary["allocation_results.csv"]["total_records"]

    assert res_count >= 500, f"Expected >= 500 resources, got {res_count}"
    assert haz_count >= 250, f"Expected >= 250 hazard zones, got {haz_count}"
    assert inc_count >= 5000, f"Expected >= 5000 incidents, got {inc_count}"
    assert alloc_count >= 3000, f"Expected >= 3000 allocation results, got {alloc_count}"
    print(f"  --> PASS: Verified 5 datasets ({res_count} resources, {haz_count} hazards, {inc_count} incidents, {alloc_count} allocations)")

    # 2. Database Ingestion Test
    print("\n[Test 2] Testing database persistence and ingestion into SQLite...")
    db = SessionLocal()
    try:
        total_res = db.query(RescueResource).count()
        total_haz = db.query(HazardZone).count()
        assert total_res >= 500, f"Expected >= 500 resources in DB, got {total_res}"
        assert total_haz >= 250, f"Expected >= 250 hazard zones in DB, got {total_haz}"
        print(f"  --> PASS: Database currently holds {total_res} fleet resources and {total_haz} hazard zones.")

        # Sample resource check
        sample_boat = db.query(RescueResource).filter(RescueResource.resource_type == "Rescue Boat").first()
        assert sample_boat is not None, "Expected at least one Rescue Boat in DB"
        print(f"  --> PASS: Verified sample asset: '{sample_boat.name}' at {sample_boat.base_station} (Status: {sample_boat.status})")

    finally:
        db.close()

    # 3. Agent Capability Matching across expanded types
    print("\n[Test 3] Testing ResourceAllocationAgent across expanded disaster types...")
    agent = ResourceAllocationAgent()
    db = SessionLocal()
    try:
        all_fleet = db.query(RescueResource).all()

        # Test Flood in Alappuzha / Kuttanad
        flood_res = agent.run({
            "latitude": 9.498,
            "longitude": 76.338,
            "predicted_disaster_type": "Flood",
            "district_or_town": "Alappuzha",
            "available_resources": all_fleet
        })
        rec_flood = flood_res["output"]["recommended_resource"]
        assert rec_flood is not None
        assert rec_flood["resource_type"] in ["Rescue Boat", "Rescue Team", "Search and Rescue Team", "Civil Defence", "Ambulance"]
        print(f"  --> PASS: Flood in Alappuzha -> Allocated '{rec_flood['name']}' ({rec_flood['resource_type']}) at {rec_flood['distance_km']} km (ETA: {rec_flood['eta_minutes']} mins)")

        # Test Landslide in Wayanad
        slide_res = agent.run({
            "latitude": 11.605,
            "longitude": 76.082,
            "predicted_disaster_type": "Landslide",
            "district_or_town": "Kalpetta",
            "available_resources": all_fleet
        })
        rec_slide = slide_res["output"]["recommended_resource"]
        assert rec_slide is not None
        assert rec_slide["resource_type"] in ["Heavy Equipment", "Search and Rescue Team", "Rescue Team", "NDRF Squad", "Ambulance"]
        print(f"  --> PASS: Landslide in Wayanad -> Allocated '{rec_slide['name']}' ({rec_slide['resource_type']}) at {rec_slide['distance_km']} km (ETA: {rec_slide['eta_minutes']} mins)")

    finally:
        db.close()

    # 4. Allocation Benchmark Evaluator Run
    print("\n[Test 4] Executing comparative AllocationBenchmarkEvaluator (30 cases)...")
    evaluator = AllocationBenchmarkEvaluator()
    bench_results = evaluator.run_benchmark(sample_size=30)
    assert bench_results["status"] == "success"
    assert bench_results["total_evaluated"] == 30
    assert bench_results["avg_agent_distance_km"] > 0
    assert bench_results["same_district_dispatch_rate_pct"] >= 80.0
    print(f"  --> PASS: Benchmark evaluated 30 cases:")
    print(f"            - Mean AI Proximity Distance: {bench_results['avg_agent_distance_km']} km")
    print(f"            - Mean Projected Response ETA: {bench_results['avg_agent_eta_minutes']} mins")
    print(f"            - Same-District Dispatch Sourcing: {bench_results['same_district_dispatch_rate_pct']}%")

    # 5. Full Pipeline Simulation with Real Incident from Dataset
    print("\n[Test 5] Simulating real Kerala incident scenario from data/incidents.csv...")
    sample_inc = get_sample_incidents(limit=1, district="Wayanad", disaster_type="Landslide")
    assert len(sample_inc) > 0
    test_case = sample_inc[0]
    print(f"  --> Selected Incident #{test_case['incident_id']}: '{test_case['description']}' ({test_case['district_or_town']})")

    db = SessionLocal()
    try:
        all_fleet = db.query(RescueResource).all()
        all_hazards = db.query(HazardZone).all()
        orchestrator = MultiAgentOrchestrator()
        decision = orchestrator.process_incident(
            description=test_case["description"],
            disaster_type=test_case["disaster_type"],
            latitude=test_case["latitude"],
            longitude=test_case["longitude"],
            available_resources=all_fleet,
            hazards=all_hazards
        )
        assert decision["severity"] in ["Critical", "High", "Medium", "Low"]
        assert decision["priority"] is not None
        assert decision["recommended_resource_id"] is not None
        print(f"  --> PASS: Full Multi-Agent Decision: Disaster={decision['disaster_type']} | Severity={decision['severity']} | Priority={decision['priority']} | Allocated Resource #{decision['recommended_resource_id']}")
    finally:
        db.close()

    print("\n============================================================")
    print(" ALL ALLOCATION BENCHMARK TESTS PASSED SUCCESSFULLY! ")
    print("============================================================\n")

if __name__ == "__main__":
    run_tests()
