from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.assessment import router as assessment_router
from backend.app.database.connection import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="HealthRiskAI API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(assessment_router)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "HealthRisk AI Backend",
    }
