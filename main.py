from fastapi import FastAPI
from dotenv import load_dotenv


load_dotenv()
from api.ai import router as ai_router


app = FastAPI(title="Finance AI Service", version="0.1.0")


app.include_router(ai_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
