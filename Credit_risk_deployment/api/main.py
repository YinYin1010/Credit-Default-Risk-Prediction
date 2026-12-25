"""One-origin FastAPI distribution. The private static site runs the equivalent TS model."""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from .model import FIELDS, ROOT, Predictor

app = FastAPI(
    title="Lending Lens",
    description="Historical UCI research demo. Use synthetic records only.",
    version="1.0",
)
predictor = Predictor()
web = ROOT / "dist"


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: list[StrictInt] = Field(
        min_length=23, max_length=23, description="Ordered as in /api/schema"
    )

    @model_validator(mode="after")
    def check_ranges(self):
        bounds = (
            [(1, 10_000_000), (1, 2), (1, 4), (1, 3), (18, 100)]
            + [(-2, 9)] * 6
            + [(-10_000_000, 10_000_000)] * 6
            + [(0, 10_000_000)] * 6
        )
        for name, v, (lo, hi) in zip(FIELDS, self.values, bounds):
            if not lo <= v <= hi:
                raise ValueError(f"{name} must be in [{lo}, {hi}]")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accounts: list[Account] = Field(min_length=1, max_length=1000)


@app.get("/api/schema")
def schema():
    return dict(
        fields=FIELDS,
        source=predictor.spec["source"],
        threshold=predictor.spec["threshold"] / 100,
        currency="TWD",
        horizon="next month",
        model="Weighted MLP",
    )


def score(accounts):
    return [
        dict(probability=float(p), flagged=bool(p >= predictor.spec["threshold"] / 100))
        for p in predictor.predict([a.values for a in accounts])
    ]


@app.post("/api/predict")
def predict(account: Account):
    return score([account])[0]


@app.post("/api/batch")
def batch(payload: Batch):
    return score(payload.accounts)


@app.get("/", response_class=HTMLResponse)
def index():
    return (
        (web / "index.html")
        .read_text()
        .replace("<head>", '<head><meta name="lens-api" content="enabled">')
    )


app.mount("/", StaticFiles(directory=web, check_dir=False), name="frontend")
