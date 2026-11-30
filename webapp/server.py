"""CasaCast NYC web routes. Start from the repository root with uvicorn."""
import csv
import logging
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from webapp.nyc_service import (
    ArtifactUnavailable, BATCH_MAX_BYTES, BOROUGHS, FIGURES, MARKET_YEARS, REPORTS, ROOT, TYPES, SweepInput, ValuationInput, WebValuation,
    csv_results, evidence, format_error, get_product, records, report_table, template,
)

STATIC = ROOT / "webapp/static"
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    try:
        await run_in_threadpool(get_product)
        app.state.ready = True
    except Exception:
        log.exception("CasaCast could not verify the local serving artifacts")
        app.state.ready = False
    yield


app = FastAPI(title="CasaCast NYC", version="13.0", lifespan=lifespan)


def product():
    try:
        return get_product()
    except Exception as exc:
        raise HTTPException(503, "Required app files are missing or have changed.") from exc


@app.exception_handler(RequestValidationError)
async def request_error(_: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(map(str, err["loc"])), "message": err["msg"]} for err in exc.errors()]
    return JSONResponse({"detail": "Check the submitted fields.", "errors": errors}, status_code=422)


@app.exception_handler(ArtifactUnavailable)
@app.exception_handler(FileNotFoundError)
async def artifact_error(_: Request, exc: Exception):
    log.error("A required local artifact is unavailable", exc_info=exc)
    return JSONResponse({"detail": "Required result files are missing or have changed."}, status_code=503)


@app.middleware("http")
async def safety_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


class BatchBodyLimit:
    """Bound the multipart envelope before parsing, including chunked uploads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/batch":
            return await self.app(scope, receive, send)
        limit = BATCH_MAX_BYTES + 16384
        size = 0
        messages = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > limit:
                response = JSONResponse({"detail": "The upload exceeds the CSV size limit."}, status_code=413)
                return await response(scope, receive, send)
            messages.append(message)
            if not message.get("more_body", False):
                break
        pending = iter(messages)

        async def replay():
            message = next(pending, None)
            return message if message is not None else await receive()

        return await self.app(scope, replay, send)


app.add_middleware(BatchBodyLimit)


@app.get("/health")
def health():
    version = product().lock["lock_sha256"]
    return {"status": "ready", "run_id": version, "verified_schema": True}


@app.get("/api/meta")
def meta():
    return product().metadata()


@app.post("/api/predict", response_model=WebValuation)
def predict(payload: ValuationInput):
    try:
        return product().predict(payload)
    except ValueError as exc:
        raise HTTPException(422, format_error(exc)) from exc


@app.post("/api/whatif")
def sweep(payload: SweepInput):
    try:
        return product().sweep(payload)
    except ValueError as exc:
        raise HTTPException(422, format_error(exc)) from exc


@app.get("/api/market")
def market(year: int | None = Query(None, ge=MARKET_YEARS[0], le=MARKET_YEARS[1]), borough: str | None = None,
           property_type: str | None = None, published_by: date | None = None):
    if borough is not None and borough not in BOROUGHS:
        raise HTTPException(422, "Choose one of the five NYC boroughs.")
    if property_type is not None and property_type not in TYPES:
        raise HTTPException(422, "Choose a supported residential property type.")
    try:
        return product().market(year, borough, property_type, published_by)
    except ValueError as exc:
        raise HTTPException(422, format_error(exc)) from exc


@app.get("/api/benchmark")
def benchmark(view: Literal["final", "development"] = "final", segment: str | None = None):
    if view == "development":
        table = report_table("temporal")
        year = min(column[-4:] for column in table if column.startswith("rmsle_"))
        rows = records(table.rename(columns={
            f"rows_{year}": "rows", f"rmsle_{year}": "rmsle", f"mae_{year}_usd": "mae"}))
        return {"period": f"{year} validation sales", "rows": rows, "currency": "USD"}
    if segment:
        items = report_table("segments")
        chosen = items[items.segment.eq(segment)]
        if chosen.empty:
            raise HTTPException(404, "No verified benchmark for this subgroup.")
        rows = records(chosen)
    else:
        rows = records(report_table("benchmark"))
    segments = report_table("segments")
    options = records(segments.loc[segments.group.isin(["borough", "property_type", "actual_tail"]),
                                  ["group", "segment"]].drop_duplicates())
    return {"period": "2024 independent final test", "rows": rows, "currency": "USD", "segments": options}


@app.get("/api/insights")
def insights():
    importance = report_table("importance")
    efficiency = report_table("efficiency")
    return {
        "coverage": records(report_table("coverage")),
        "anomalies": records(report_table("anomalies")),
        "importance": records(importance.loc[
            importance.scope.eq("domain_group_block") & importance.model.eq("huber_log_stack_top5")
        ].sort_values("mean_delta_rmsle", ascending=False).head(8)),
        "efficiency": records(efficiency[["model", "rmsle", "warm_single_p50_ms", "total_serving_mb",
                                         "pareto_rmsle_vs_latency"]]),
        "figures": [{"url": f"/api/figures/{key}", "alt": alt} for key, (_, alt) in FIGURES.items()],
    }


@app.get("/api/figures/{figure}")
def figure(figure: Literal["prices", "residuals"]):
    evidence()
    return FileResponse(REPORTS / FIGURES[figure][0], media_type="image/png")


@app.get("/api/template.csv")
def batch_template():
    return Response(template(product()), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="casacast-template.csv"'})


@app.get("/api/review.csv")
def review_download():
    evidence()
    return FileResponse(REPORTS / "final_anomalies.csv", media_type="text/csv; charset=utf-8",
                        filename="casacast-2024-aggregate-review.csv")


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), output: Literal["json", "csv"] = "json"):
    try:
        if not file.filename or not file.filename.lower().endswith(".csv") or any(
            c in file.filename for c in ("/", "\\", "\x00")
        ):
            raise HTTPException(422, "Upload a CSV with a plain file name ending in .csv.")
        raw = await file.read(BATCH_MAX_BYTES + 1)
        if len(raw) > BATCH_MAX_BYTES:
            raise HTTPException(413, "The CSV is larger than 256 KiB.")
        rows = await run_in_threadpool(product().batch, raw)
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, "Use a UTF-8 CSV." if isinstance(exc, UnicodeError) else format_error(exc)) from exc
    finally:
        await file.close()
    if output == "csv":
        return Response(csv_results(rows), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="casacast-valuations.csv"'})
    return {"rows": rows, "csv": csv_results(rows), "successful": sum(r["status"] == "ok" for r in rows)}


@app.get("/favicon.ico", include_in_schema=False)
def browser_icon():
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="frontend")
