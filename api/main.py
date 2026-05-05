from fastapi import FastAPI
from api.routes import router

app = FastAPI(title="Medical Image Captioning API")

app.include_router(router)

@app.get("/")
def health():
    return {"status": "running"}
