from fastapi import FastAPI
from pydantic import BaseModel
from scalar_fastapi import AgentScalarConfig, add_scalar_reference

from .download import router as download_router
from .search import router as search_router


class HelloResponse(BaseModel):
    message: str


app = FastAPI(title="Astro LC API", version="0.1.0", docs_url=None, redoc_url=None)
app.include_router(search_router)
app.include_router(download_router)
add_scalar_reference(app, route="/docs", agent=AgentScalarConfig(disabled=True))


@app.get("/hello")
async def hello() -> HelloResponse:
    return HelloResponse(message="Hello from Astro LC!")
