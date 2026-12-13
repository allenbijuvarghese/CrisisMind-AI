"""
CrisisMind AI - Milestone 1 Zero-API Verification Script
Tests database creation, report submission, baseline rule triage, 
status updates, and retrieval workflows using pure Python direct calls.
Uses ZERO APIs, ZERO web servers, and ZERO network requests.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.database import SessionLocal, Base, engine
from app.models.report import EmergencyReport
from app.services.rule_engine import analyze_report_baseline
from app.services.report_service import (
    submit_emergency_report,
    get_all_reports,
    get_report_by_id,
    update_report_status,
    get_system_summary_stats
)

def run_tests():
    print("\n==============================================")
    print(" CrisisMind AI - Zero-API Verification Run ")
    print("==============================================\n")

    # 1. Test Baseline Rule Engine Directly
    print("[Test 1] Testing Preliminary Rule Engine logic...")
    sev1, prio1, note1 = analyze_report_baseline(
        "Flood", 
        "Severe flood, several people trapped in collapsing building, urgent rescue!"
    )
    assert sev1 == "Critical", f"Expected Critical, got {sev1}"
    assert "P1" in prio1, f"Expected P1, got {prio1}"
    assert "trapped" in note1.lower()
    print(f"  --> PASS: Critical incident triage: Severity={sev1}, Priority={prio1}")

    sev2, prio2, note2 = analyze_report_baseline(
        "Other", 
        "Minor rain and small puddle on the sidewalk."
    )
    assert sev2 in ["Low", "Medium"]
    print(f"  --> PASS: Low incident triage: Severity={sev2}, Priority={prio2}")

    # 2. Database & Direct Python Service Tests
    db = SessionLocal()
    try:
        # Create Tables
        Base.metadata.create_all(bind=engine)

        # Submit Critical Report directly (Zero API)
        print("\n[Test 2] Submitting Critical Emergency Report directly to Python Service...")
        saved_1 = submit_emergency_report(
            disaster_type="Flood",
            description="Periyar river waters rising near Aluva Bridge, 3 people trapped on roof. Urgent boat rescue needed!",
            latitude=10.1150,
            longitude=76.3550,
            db=db
        )
        assert saved_1.id is not None
        assert saved_1.incident_id is not None and saved_1.incident_id.startswith("INC")
        assert saved_1.severity in ["Critical", "High"]
        assert "P1" in (saved_1.priority or "") or "P2" in (saved_1.priority or "")
        assert saved_1.status == "Pending"
        print(f"  --> PASS: Report #{saved_1.id} [{saved_1.incident_id}] stored in SQLite DB. Triage: {saved_1.severity} | {saved_1.priority}")

        # Submit Moderate Report directly
        print("\n[Test 3] Submitting Moderate Emergency Report...")
        saved_2 = submit_emergency_report(
            disaster_type="Cyclone",
            description="Blocked road due to fallen branches in Kakkanad. Power outage in local sector.",
            latitude=10.0100,
            longitude=76.3500,
            db=db
        )
        assert saved_2.id is not None
        assert saved_2.incident_id is not None and saved_2.incident_id.startswith("INC")
        print(f"  --> PASS: Report #{saved_2.id} [{saved_2.incident_id}] stored in SQLite DB. Triage: {saved_2.severity} | {saved_2.priority}")

        # Retrieve all reports
        print("\n[Test 4] Retrieving all reports from local database...")
        all_reports = get_all_reports(db=db)
        assert len(all_reports) >= 2
        print(f"  --> PASS: Successfully retrieved {len(all_reports)} reports.")

        # Update status directly
        print(f"\n[Test 5] Updating Report #{saved_1.id} status to 'Dispatched'...")
        updated = update_report_status(
            report_id=saved_1.id,
            new_status="Dispatched",
            db=db
        )
        assert updated.status == "Dispatched"
        print(f"  --> PASS: Status updated to '{updated.status}'.")

        # Check stats summary directly
        print("\n[Test 6] Checking aggregate statistics...")
        stats = get_system_summary_stats(db=db)
        assert stats["total_reports"] >= 2
        assert stats["dispatched_reports"] >= 1
        print(f"  --> PASS: Aggregated stats: {stats}")

    finally:
        db.close()

    print("\n==============================================")
    print(" ALL ZERO-API VERIFICATION TESTS PASSED!      ")
    print("==============================================\n")

if __name__ == "__main__":
    run_tests()
