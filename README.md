# CrisisMind AI: Intelligent Multi-Agent Disaster Response & Resource Allocation System
### Kerala State Emergency Operations Center (KSDMA EOC Edition)

CrisisMind AI is an autonomous, publication- and presentation-grade multi-agent emergency response platform engineered to assist disaster management authorities (KSDMA, NDRF, KFRS, Southern Naval Command) and citizens during large-scale natural disasters (Floods, Landslides, Fires, Industrial Hazards, Cyclones, and Medical Emergencies).

The system automates disaster verification, deduplication, triage, dynamic priority ranking, nearest fleet resource allocation, and hazard-avoiding route planning—specifically optimized for **Kerala** (2018/2019 Great Floods, 2024 Wayanad Chooralmala–Mundakkai landslides, Kuttanad Vembanad backwater inundation, Periyar river surges, and coastal erosion).

---

## 🏗️ System Architecture & Multi-Agent Pipeline

Instead of relying on a slow, monolithic LLM or manual call handling, CrisisMind AI coordinates **6 specialized autonomous AI agents**:

```mermaid
graph TD
    Citizen[Citizen Emergency Report + Photo Evidence] --> Orchestrator[Multi-Agent Orchestrator]
    
    subgraph Multi-Agent AI Core
        Orchestrator --> Agent1[1. Classification Agent]
        Agent1 --> Agent2[2. Verification & Deduplication Agent]
        Agent2 --> Agent3[3. Severity & Casualty Agent]
        Agent3 --> Agent4[4. Priority Ranking Agent]
        Agent4 --> Agent5[5. Resource Allocation Agent]
        Agent5 --> Agent6[6. Route Planning Agent]
    end

    Agent6 --> DB[(SQLite Database crisismind.db)]
    DB --> Dashboard[Real-Time Geospatial EOC Dashboard]
    Dashboard --> Dispatch[Autonomous & Authorized Unit Dispatch]
```

### Specialized Agents & Production ML Models Overview:
1. **Classification Agent**:
   - **ML Model 1: CalibratedLinearSVC + Sublinear TF-IDF** (8 Classes, **95.36% Test Accuracy**, **0.9417 Macro F1**).
   - Generates calibrated multi-class probability distributions across all disaster categories and handles bilingual Malayalam/Manglish accounts (*"vellam keri"*, *"urulpottal"*, *"veedu mungi"*).
2. **Verification & Deduplication Agent**:
   - **ML Model 2: Balanced LogisticRegression + TF-IDF** (Binary Fake Detector, **80.26% Test Accuracy**, **0.7990 Macro F1**, **76.76% Genuine Recall**).
   - Filters hoax/spam/troll broadcasts (e.g. viral WhatsApp dam-break rumors) and uses **TF-IDF Vector Cosine Similarity** ($\ge 0.30$ threshold within a 1.5 km Haversine window) to cluster duplicate citizen calls.
3. **Severity Assessment Agent**:
   - **ML Model 3: CalibratedLinearSVC + TF-IDF** (4 Severity Tiers, **96.16% Test Accuracy**, **0.9233 Macro F1**).
   - Evaluates casualty counts, trapped individuals, and life-threatening markers, assigning severity tiers (`Critical`, `High`, `Medium`, `Low`).
4. **Priority Ranking Agent**:
   - Dynamically calculates global dispatch queue scores (0 to 1000) and priority tiers (`P1 - Critical`, `P2 - High`, `P3 - Medium`, `P4 - Low`).
   - Pairs priority with target SLA response times (P1: < 10 mins).
5. **Resource Allocation Agent**:
   - Evaluates active Kerala emergency fleets (Kerala Fishermen Coastal Flotilla, INS Garuda Naval Diving Team, KFRS tenders, 108 trauma ambulances, NDRF 04 Battalion USAR).
   - Matches equipment requirements, calculates Haversine transit distance, and estimates travel times (ETA).
6. **Route Planning & Hazard Avoidance Agent**:
   - Inspects registered active Kerala hazard zones (Wayanad Chooralmala debris corridor, Periyar Aluva flood basin, Kuttanad overflow belt, Pettimudi/Munnar slope failure).
   - Calculates detour waypoints around hazard corridors and issues safety advisories.

---

## 🤖 Retraining Machine Learning Models

You can benchmark and retrain all 3 production models at any time:
```powershell
.\venv\Scripts\python.exe app\ml\train_all_models.py
```
Evaluation metrics, confusion matrices, and model artifacts are automatically generated in [`app/ml/models_benchmark.json`](file:///c:/Users/ASUS/OneDrive/Desktop/MAIN%20PROJECT/app/ml/models_benchmark.json).

---

## 🚀 How to Run the Application (Zero-API Standalone Architecture)

CrisisMind AI operates as a **100% Standalone Python Application** with **ZERO external cloud APIs, ZERO web servers, and ZERO network dependencies**. All machine learning models, computer vision pipelines, multi-agent reasoning, and database operations execute purely in-memory and offline on your machine.

### Option 1: Native Desktop Operations Center (GUI)
Double-click [`run_desktop.bat`](file:///c:/Users/ASUS/OneDrive/Desktop/MAIN%20PROJECT/run_desktop.bat) or run in terminal:
```powershell
.\venv\Scripts\python.exe main.py
```
- Launches the standalone desktop operations window.
- Provides interactive incident entry, quick Kerala preset buttons, photo upload with computer vision analysis, real-time 6-agent triage explainability cards, live queue management, and fleet dispatch controls.

### Option 2: Interactive Terminal Command Center (CLI)
Double-click [`run_terminal.bat`](file:///c:/Users/ASUS/OneDrive/Desktop/MAIN%20PROJECT/run_terminal.bat) or run in terminal:
```powershell
.\venv\Scripts\python.exe main.py --terminal
```
- Interactive terminal menu to submit incidents, test Malayalam/English disaster triage, run allocations, inspect individual agents, and execute comparative allocation benchmarks.

### Option 3: Standalone Computer Vision Photo Analyzer
```powershell
.\venv\Scripts\python.exe classify_image.py data\sample_images\flood_sample.jpg --triage
```
- Standalone computer vision inspector that analyzes disaster damage patterns, color spectrum distributions, and triggers the 6-agent triage directly.

---

## 🧪 Automated Verification & Test Suites

The project includes two zero-dependency test suites:

### 1. Verification Run (Milestone 1 Baseline)
```powershell
.\venv\Scripts\python.exe test_workflow.py
```
Validates database tables, baseline rule engine, report submissions, status updates, and stats aggregation.

### 2. Multi-Agent Test Suite (Milestone 2 AI Core)
```powershell
.\venv\Scripts\python.exe test_multi_agent.py
```
Validates:
- Classification accuracy and confidence scoring.
- Spam filtering and duplicate proximity clustering.
- Severity scoring and trapped casualty extraction.
- Priority queue ranking.
- Fleet proximity matching and ETA calculation.
- Route waypoint generation and hazard avoidance.
### 3. Allocation Benchmark & Kerala Dataset Test Suite (Milestone 3)
```powershell
.\venv\Scripts\python.exe test_allocation_benchmark.py
```
Validates:
- Integrity of all 5 allocation CSV datasets in `data/`.
- Ingestion of 500 fleet assets and 250 hazard zones into SQLite.
- Multi-capability matching across 12 emergency asset types.
- Comparative benchmarking against ground truth allocations (`allocation_results.csv`).
- Full pipeline simulation with real Kerala incident scenarios.

---

## 📡 REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/reports` | Submit emergency report & trigger autonomous multi-agent pipeline |
| `POST` | `/api/reports/upload-image` | Upload eyewitness incident photo/evidence from phone camera/device |
| `GET` | `/api/reports` | List incidents (filter by status, severity, disaster type) |
| `GET` | `/api/reports/{id}` | Retrieve incident details with full multi-agent trace logs & photo |
| `PATCH`| `/api/reports/{id}/status` | Update lifecycle status (`Pending`, `Verified`, `Dispatched`, `Resolved`) |
| `POST` | `/api/reports/{id}/re-triage` | Re-run multi-agent evaluation on existing incident |
| `GET` | `/api/reports/stats/summary`| Aggregated metrics (totals, by severity, by priority, fleet counts) |
| `GET` | `/api/resources` | List all rescue fleet assets and readiness states |
| `POST` | `/api/dispatch` | Deploy specific rescue resource to an incident |
| `GET` | `/api/hazards` | Retrieve active hazard polygons/zones (floods, landslides) |
| `POST` | `/api/simulation/trigger` | Trigger a live simulated Kerala emergency scenario |
| `POST` | `/api/simulation/reset-fleet`| Reset rescue fleet assets to Available baseline |
| `GET` | `/api/allocation/summary` | Inspect dataset status and row counts across all 5 CSV files |
| `GET` | `/api/allocation/benchmark`| Run comparative allocation benchmark against `allocation_results.csv` |
| `POST` | `/api/allocation/seed` | Re-ingest 500 fleet resources and 250 hazard zones into SQLite |
| `GET` | `/api/allocation/sample-incidents`| Retrieve real incidents from the 5,000 incident dataset |
| `POST` | `/api/allocation/simulate-from-dataset`| Simulate any realistic Kerala incident through the multi-agent core |
| `GET` | `/api/ml/metrics` | Fetch production ML benchmarks, confusion matrices, and dataset stats |
| `POST` | `/api/ml/predict` | Run custom text through all 3 ML models simultaneously in real time |
| `POST` | `/api/ml/retrain` | Retrain and benchmark all 3 ML models with latest dataset |

---

## 📂 Project Directory Structure

```text
MAIN PROJECT/
├── data/                         # Official Real-World Datasets Directory
│   ├── resources.csv             # 500 official Kerala emergency units (KFRS, NDRF, SDRF, KANIV 108)
│   ├── hazard_zones.csv          # 250 official GSI & KSDMA Landslide & Inundation Zones
│   ├── incidents.csv             # 5,000 official historical emergency incident records
│   ├── sample_allocations.csv    # 5,000 multi-agency allocation records (KSDMA ESF)
│   ├── allocation_results.csv    # 3,500 evaluated statewide benchmark allocations
│   ├── disaster_reports_dataset.csv # 1,235 real disaster text reports (Kaggle & KSDMA)
│   ├── kaggle_disaster_tweets.csv # 7,613 official Kaggle / Figure Eight real disaster tweets
│   └── sample_images/            # High-resolution disaster photos for computer vision
├── app/
│   ├── agents/                   # Multi-Agent AI System
│   │   ├── base_agent.py         # Abstract Agent base class with structured logging
│   │   ├── classification_agent.py # Disaster type & compound hazard classification
│   │   ├── verification_agent.py # Spatial duplicate clustering & fake/spam detection
│   │   ├── severity_agent.py     # Casualty estimation & danger scoring (0-100)
│   │   ├── priority_agent.py     # Priority ranking (P1-P4) & dispatch queue scoring
│   │   ├── resource_agent.py     # Fleet matching, proximity & ETA optimization
│   │   ├── route_agent.py        # Safe corridor navigation & hazard avoidance
│   │   └── orchestrator.py       # Pipeline coordinator & trace generator
│   ├── models/                   # SQLAlchemy ORM Models
│   │   ├── report.py             # EmergencyReport entity
│   │   └── resource.py           # RescueResource and HazardZone entities
│   ├── schemas/                  # Pydantic v2 schemas for API validation
│   ├── services/                 # Services
│   │   ├── rule_engine.py        # Milestone 1 baseline heuristic rule engine
│   │   └── seed_data.py          # Baseline fleet and hazard zone seeds
│   ├── routes/                   # FastAPI REST API endpoints
│   │   ├── reports.py            # Incident reporting and triage endpoints
│   │   ├── resources.py          # Fleet management and dispatch endpoints
│   │   └── simulation.py         # Live disaster simulation endpoints
│   └── database.py               # SQLite connection & session management
├── static/                       # Decision Support Dashboard Frontend
│   ├── css/
│   │   └── style.css             # Dark-mode modern design system & glassmorphism
│   ├── js/
│   │   └── app.js                # Leaflet map, audio alerts, modals & live feeds
│   └── index.html                # Single-page command center application
├── crisismind.db                 # SQLite database file
├── main.py                       # FastAPI application entrypoint
├── requirements.txt              # Project dependencies
├── tests/                        # Automated Verification & Benchmark Test Suites
│   ├── test_multi_agent.py       # Multi-Agent AI test suite
│   ├── test_allocation_benchmark.py # Allocation dataset benchmark test suite
│   └── test_workflow.py          # Baseline zero-API test suite
├── run_tests.py                  # Unified automated test runner
├── run_tests.bat                 # One-click automated test launcher
├── run_desktop.bat               # One-click desktop operations launcher
├── run_terminal.bat              # One-click terminal command center launcher
├── start_server.bat              # One-click web server launcher
└── README.md                     # Documentation
```
