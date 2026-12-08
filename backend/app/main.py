from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI

from app.core.config import FRONTEND_ORIGINS
from app.database.session import Base, engine
from app.models import models  # Registers SQLAlchemy models
from app.routes.auth import router as auth_router
from app.routes.api import router as api_router


# Create database tables
Base.metadata.create_all(bind=engine)

# Initialize the FastAPI application FIRST
app = FastAPI(
    title="ReviewGuard AI API",
    version="1.0.0",
    description=(
        "Product review sentiment, authenticity risk "
        "and product intelligence."
    ),
)

# Configure CORS AFTER creating the app
# Allow the Next.js frontend to communicate with FastAPI
allowed_origins = list(
    dict.fromkeys(
        FRONTEND_ORIGINS
        + [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register existing routers
app.include_router(auth_router)
app.include_router(api_router)


# Health-check endpoint
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ReviewGuard AI",
        "docs": "/docs",
    }
# Wrap the complete application so CORS headers
# are also applied to server-error responses.
app = CORSMiddleware(
    app,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)