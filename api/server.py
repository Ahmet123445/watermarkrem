from fastapi import FastAPI

from api.routes import router

app = FastAPI(title="Watermark Remover API", version="0.1.0")
app.include_router(router)
