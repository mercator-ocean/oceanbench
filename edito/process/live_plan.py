# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""What OceanBench Live has to do today, read from the bucket of octo and from our own scores and observations."""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from itertools import takewhile

from edito_job import key_exists
from planning import BUCKET

STORE_URL = "https://s3.waw3-1.cloudferro.com"
OCTO_BUCKET = "moiai-octo-bucket"
MODELS = ("glonet", "wenhai", "xihe", "langya")
# Scored early. Only MODELS are made again for the final scores
EARLY_MODELS = (*MODELS, "glonet3")
OCTO_INPUTS_DAYS = 90
_LEAD_DAYS = 10
# octo keeps 7 forecasts per model: more than 7 days when some are missing
_OCTO_FORECASTS_DAYS = 20
# Copernicus changes the last drifter files 39 days after the day, and the sea level files 21 days after
_OBSERVATIONS_FINAL_AGE = timedelta(days=42)
_SEA_LEVEL_FINAL_AGE = timedelta(days=20)


def exists(url: str) -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def octo_forecast(model: str, start: date) -> str:
    return f"{OCTO_BUCKET}/public/octo/v0/ai-gallery/octo-{model}-p1d/{start}/{start}.zarr"


def live_forecast(start: date, model: str, forecast: str, last_observed_day: date) -> dict:
    return {
        "forecast_date": start.isoformat(),
        "model": model,
        "url": f"{STORE_URL}/{forecast}",
        "last_observed_day": last_observed_day.isoformat(),
    }


def read_json(client, key: str) -> dict:
    return (
        json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()) if key_exists(client, BUCKET, key) else {}
    )


def scores_key(prefix: str, start: date) -> str:
    return f"{prefix}/scores/{start}.json"


def _manifest(client, prefix: str, day: date) -> dict:
    return read_json(client, f"{prefix}/observations/{day:%Y%m%d}.manifest.json")


def _followed_starts(today: date) -> list[date]:
    # Not the oldest one: octo deletes its inputs the next morning
    return [today - timedelta(days=age) for age in range(1, OCTO_INPUTS_DAYS - 1)]


def predicted_days(start: date) -> list[date]:
    return [start + timedelta(days=lead_day) for lead_day in range(1, _LEAD_DAYS + 1)]


def _sea_level_production_day(source: dict) -> date:
    # nrt_global_al_phy_l3_1hz_<day>_<production day>.nc
    return datetime.strptime(source["key"].rsplit("_", 1)[1], "%Y%m%d.nc").date()


def is_final_day(manifest: dict, day: date) -> bool:
    """Tell from the files a day was built from whether Copernicus will still change its observations."""
    sources = manifest.get("source_files", {})
    return (
        manifest.get("status") == "written"
        and date.fromisoformat(manifest["build_timestamp_utc"][:10]) - day >= _OBSERVATIONS_FINAL_AGE
        and all(sources.get(stream) for stream in ("currents", "profiles", "drifter_sst", "sla"))
        and all(_sea_level_production_day(source) - day >= _SEA_LEVEL_FINAL_AGE for source in sources["sla"])
    )


def _starts_octo_keeps(client, prefix: str, today: date) -> dict[date, list[str]]:
    """Return the models of the starts to score early today. A start that lost a scored model at octo stays as it is."""
    recent = [start for start in _followed_starts(today) if (today - start).days <= _OCTO_FORECASTS_DAYS]
    kept = {
        start: [model for model in EARLY_MODELS if exists(f"{STORE_URL}/{octo_forecast(model, start)}/_SUCCESS")]
        for start in recent
    }
    scores = {start: read_json(client, scores_key(prefix, start)) for start, models in kept.items() if models}
    return {
        start: kept[start]
        for start, published in scores.items()
        if published.get("scored_on") != today.isoformat() and set(published.get("models", {})) <= set(kept[start])
    }


def models_without_scores(client, prefix: str, start: date, status: str) -> list[str]:
    published = read_json(client, scores_key(prefix, start))
    scored = published["models"] if published.get("status") == status else {}
    return [model for model in MODELS if model not in scored]


def _has_inputs(model: str, start: date) -> bool:
    folders = ["glo12"] if model == "glonet" else ["glo12", "ifs"]
    return all(_folder_exists(f"public/data_backup/{folder}/{start}/") for folder in folders)


def _folder_exists(folder: str) -> bool:
    with urllib.request.urlopen(
        f"{STORE_URL}/{OCTO_BUCKET}?list-type=2&max-keys=1&prefix={folder}", timeout=60
    ) as page:
        return b"<Contents>" in page.read()


def observation_days(client, prefix: str, today: date) -> list[date]:
    """Return the days whose observations have to be built today."""
    early = [day for start in _starts_octo_keeps(client, prefix, today) for day in predicted_days(start) if day < today]
    old_enough = {
        day
        for start in _followed_starts(today)
        if today - start > _OBSERVATIONS_FINAL_AGE and models_without_scores(client, prefix, start, "final")
        for day in predicted_days(start)
        if today - day >= _OBSERVATIONS_FINAL_AGE
    }
    not_final = {day for day in old_enough if not is_final_day(_manifest(client, prefix, day), day)}
    empty = {day for start in _starts_without_scores(client, prefix, today) for day in predicted_days(start)}
    return sorted({*early, *not_final, *(day for day in empty if not _manifest(client, prefix, day))})


def _starts_without_scores(client, prefix: str, today: date) -> list[date]:
    """Return the starts without any score whose predicted days are all over."""
    over = [start for start in _followed_starts(today) if predicted_days(start)[-1] < today]
    return [start for start in over if not key_exists(client, BUCKET, scores_key(prefix, start))]


def _last_observed_day(client, prefix: str, start: date, today: date) -> date | None:
    days = takewhile(lambda day: day < today and _manifest(client, prefix, day), predicted_days(start))
    return max(days, default=None)


def early_forecasts(client, prefix: str, today: date) -> list[dict]:
    """Return the forecasts to score where octo keeps them, on the days observed so far."""
    starts = _starts_octo_keeps(client, prefix, today)
    observed = {start: _last_observed_day(client, prefix, start, today) for start in starts}
    return [
        live_forecast(start, model, octo_forecast(model, start), last_observed_day)
        for start, last_observed_day in observed.items()
        if last_observed_day
        for model in starts[start]
    ]


def forecasts_to_make_again(client, prefix: str, today: date) -> Iterator[tuple[date, str, list[str]]]:
    """Give one by one the starts to make again, with the status of their scores and the models. First those whose
    observations are all final: the latest, then the oldest first, because octo deletes their inputs first. Then those
    without any score, the latest first."""
    over = [day for day in _followed_starts(today) if today - predicted_days(day)[-1] >= _OBSERVATIONS_FINAL_AGE]
    for start in [*over[:1], *reversed(over[1:])]:
        missing = models_without_scores(client, prefix, start, "final")
        if missing and all(is_final_day(_manifest(client, prefix, day), day) for day in predicted_days(start)):
            # octo's bucket is only asked about the starts that are really made again
            if models := [model for model in missing if _has_inputs(model, start)]:
                yield start, "final", models
    for start in _starts_without_scores(client, prefix, today):
        if all(_manifest(client, prefix, day) for day in predicted_days(start)):
            if models := [model for model in MODELS if _has_inputs(model, start)]:
                yield start, "provisional", models
