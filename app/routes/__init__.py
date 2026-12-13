from app.routes.reports import router as reports_router
from app.routes.resources import router as resources_router
from app.routes.simulation import router as simulation_router
from app.routes.ml_metrics import router as ml_metrics_router

__all__ = ["reports_router", "resources_router", "simulation_router", "ml_metrics_router"]
