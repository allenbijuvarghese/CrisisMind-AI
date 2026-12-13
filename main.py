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

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.database import engine, Base, SessionLocal
from app.routes.reports import router as reports_router
from app.routes.resources import router as resources_router
from app.routes.simulation import router as simulation_router
from app.routes.ml_metrics import router as ml_metrics_router
from app.routes.allocation import router as allocation_router
from app.services.seed_data import seed_database_defaults

# Automatically create database tables for SQLite
Base.metadata.create_all(bind=engine)

# Seed initial emergency fleet and hazard zones if database is new
try:
    with SessionLocal() as db:
        seed_database_defaults(db)
except Exception as e:
    print(f"[CrisisMind AI Init]: {e}")

app = FastAPI(
    title="CrisisMind AI",
    description="Intelligent Multi-Agent Disaster Response and Resource Allocation System",
    version="2.0.0"
)

# Enable Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(reports_router)
app.include_router(resources_router)
app.include_router(simulation_router)
app.include_router(ml_metrics_router)
app.include_router(allocation_router)

# Path to static frontend files
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    css_dir = os.path.join(STATIC_DIR, "css")
    if os.path.exists(css_dir):
        app.mount("/css", StaticFiles(directory=css_dir), name="css")
    js_dir = os.path.join(STATIC_DIR, "js")
    if os.path.exists(js_dir):
        app.mount("/js", StaticFiles(directory=js_dir), name="js")

@app.get("/", summary="Citizen Emergency Reporting Portal")
@app.get("/citizen", summary="Citizen Emergency Reporting Portal")
@app.get("/report", summary="Citizen Emergency Reporting Portal")
def home():
    """Serves the dedicated public Citizen Emergency Reporting Portal."""
    citizen_path = os.path.join(STATIC_DIR, "citizen.html")
    if os.path.exists(citizen_path):
        return FileResponse(citizen_path)
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "project": "CrisisMind AI",
        "status": "running",
        "message": "Backend Server Started Successfully"
    }

@app.get("/authority", summary="Authority EOC Command Center")
@app.get("/command", summary="Authority Command Center")
@app.get("/admin", summary="Authority Command Center")
@app.get("/eoc", summary="State EOC Command Center")
def authority_portal():
    """Serves the interactive CrisisMind AI Authority EOC Command Center."""
    auth_path = os.path.join(STATIC_DIR, "authority.html")
    if os.path.exists(auth_path):
        return FileResponse(auth_path)
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "project": "CrisisMind AI - Authority Command Center",
        "status": "running",
        "message": "Authority Command Center Portal"
    }

@app.get("/health", summary="Health check endpoint")
def health():
    """Health check preserving original baseline status response."""
    return {
        "project": "CrisisMind AI",
        "status": "running",
        "message": "Backend Server Started Successfully"
    }

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Serves the CrisisMind AI browser tab icon."""
    fav_path = os.path.join(STATIC_DIR, "favicon.ico")
    if os.path.exists(fav_path):
        return FileResponse(fav_path, media_type="image/x-icon")
    from fastapi import Response
    return Response(status_code=204)


if __name__ == "__main__":
    if "--gui" in sys.argv:
        from desktop_gui import launch_desktop_app
        launch_desktop_app()
    else:
        import webbrowser
        import threading
        import time
        import uvicorn

        def _open_browser():
            time.sleep(1.2)
            try:
                webbrowser.open("http://127.0.0.1:8000/citizen")
            except Exception:
                pass

        threading.Thread(target=_open_browser, daemon=True).start()

        print("\n========================================================================")
        print(" [CrisisMind AI] Kerala EOC Command Center Starting...")
        print(" [URL] http://127.0.0.1:8000")
        print("   -> Citizen Emergency Portal:  http://127.0.0.1:8000/citizen")
        print("   -> Authority Command Center:   http://127.0.0.1:8000/authority")
        print(" [Live Terminal Logging]: ACTIVE")
        print("   -> All 6 AI agents, severity triage, priority scores, and resource")
        print("      dispatch actions will output directly to this console in real time.")
        print("   -> To run purely from terminal without opening browser:")
        print("      Run: python terminal_runner.py  or double-click run_terminal.bat")
        print("========================================================================\n")
        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)