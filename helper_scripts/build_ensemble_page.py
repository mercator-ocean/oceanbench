# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build one standalone page from the ensemble scores files of Njord, GLO12 and GLONET.

python helper_scripts/build_ensemble_page.py njord.global.ensemble.scores.json glo12.global.ensemble.scores.json \
glonet.global.ensemble.scores.json --output index.html
"""

import argparse
import json
from pathlib import Path
from string import Template

import pandas

MODEL_NAMES = {"njord": "Njord", "glo12": "GLO12", "glonet": "GLONET"}
ENSEMBLE = "njord"
SHOWN_DAYS = [3, 6, 10]
SCORE_BLOCKS = {
    "CRPS": [("crps_of_variables", model, name, 3) for model, name in MODEL_NAMES.items()],
    "RMSE": [
        ("rmsd_of_ensemble_mean", ENSEMBLE, "Njord mean", 3),
        ("rmsd_of_single_members", ENSEMBLE, "One member (average)", 3),
        ("rmsd_of_ensemble_mean", "glo12", "GLO12", 3),
        ("rmsd_of_ensemble_mean", "glonet", "GLONET", 3),
    ],
    "Spread over error": [
        ("spread_over_error", ENSEMBLE, "Njord", 2),
        ("scored", ENSEMBLE, "Observations on day 1", 0),
    ],
}
VARIABLE_NAMES = {
    "sea level anomaly": "Sea level anomaly",
    "temperature": "Temperature",
    "salinity": "Salinity",
    "zonal current": "Eastward current",
    "meridional current": "Northward current",
}
DEPTH_NAMES = {
    "surface": "surface",
    "0-5m": "0 to 5 m",
    "5-100m": "5 to 100 m",
    "100-300m": "100 to 300 m",
    "300-600m": "300 to 600 m",
    "15m": "15 m",
}
ALL_STARTS = "the 52 Wednesdays from 3 January to 25 December 2024"

PAGE = Template(
    """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>Ensemble scores (development)</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#1c1c1a;background:#fcfcfb;
max-width:1120px;margin:0 auto;padding:20px;-webkit-text-size-adjust:100%}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:19px;margin:28px 0 6px}
p,li{max-width:760px;margin:6px 0}ul{padding-left:20px}
.development{background:#fff3d6;border:1px solid #d9a520;padding:8px 12px;max-width:none}
.blocks{display:flex;flex-wrap:wrap;gap:0 36px}.blocks h2{margin-top:22px}
table{border-collapse:collapse;margin:6px 0 12px;font-variant-numeric:tabular-nums;font-size:15px}
th,td{padding:5px 8px;text-align:right;border-bottom:1px solid #e4e3de}
thead th{border-bottom-color:#8b8a82;vertical-align:bottom;max-width:100px}
th:first-child{text-align:left}tbody th{font-weight:500}
th span{color:#5f5e57;font-weight:400;white-space:nowrap}
.models td,.models th{text-align:left}
button{font:inherit;min-width:48px;padding:7px 14px;border:1px solid #8b8a82;background:#fff;cursor:pointer}
button[aria-pressed=true]{background:#1c1c1a;color:#fff}
@media(max-width:640px){body{padding:14px}th,td{padding:5px 4px}table{font-size:13px}
.blocks section,.blocks table{width:100%}}
</style></head><body>
<h1>Ensemble forecasts against observations</h1>
<p>How good is the whole ensemble, and how does a single forecast compare with it?</p>
<p class="development"><strong>This is a test, not a ranking.</strong>
Start dates: $starts.</p>
<div role="group" aria-label="Forecast day">Forecast day: $buttons</div>
<div class="blocks">$blocks</div>
<h2>How to read it</h2>
<ul>
<li>CRPS and RMSE have the unit of the row. Lower is better.</li>
<li><strong>CRPS</strong> scores all the members together. For a single forecast it is the mean absolute error,
so ensembles and single forecasts can be read side by side.</li>
<li><strong>The mean of an ensemble is smooth</strong>, and its lower RMSE is partly due to that. One member
(average) is what a typical single member is worth: its squared error is averaged over the members.</li>
<li><strong>Spread over error</strong> is 1 when the members differ from each other as much as they miss the
observations. Below 1 they are too close to each other, or all wrong in the same way. It includes an observation error
that is provisional.</li>
<li>Every score of a row uses the same observations: those where every member and every model has a value.</li>
<li>Njord has 20 members. The first $member_count are used here. All are driven by the same atmosphere, the mean of the
ECMWF ensemble forecast.</li>
<li>Njord has only 6 depths. The values between them are interpolated, which adds errors below the surface that the
spread does not show.</li>
<li>Day 1 is the Wednesday on which the forecasts start, for all three models.</li>
</ul>
<h2>Models</h2>
<table class="models"><thead><tr><th scope="col">Model</th><th scope="col">Members</th>
<th scope="col">Grid</th></tr></thead><tbody>
<tr><th scope="row">Njord</th><td>$member_count of 20</td><td>1/4 degree, 6 depths</td></tr>
<tr><th scope="row">GLO12</th><td>1</td><td>1/12 degree</td></tr>
<tr><th scope="row">GLONET</th><td>1</td><td>1/4 degree</td></tr>
</tbody></table>
<script>
const buttons=document.querySelectorAll("button[data-day]");
buttons.forEach(button=>button.addEventListener("click",()=>{
buttons.forEach(other=>other.setAttribute("aria-pressed",other===button));
document.querySelectorAll("tbody[data-day]").forEach(body=>{body.hidden=body.dataset.day!==button.dataset.day})}));
</script></body></html>
"""
)


def _number(value: float, digits: int) -> str:
    return "" if pandas.isna(value) else f"{value:,.{digits}f}"


def _row(rows: pandas.DataFrame, columns: list[tuple]) -> str:
    first = rows.iloc[0]
    values = {
        **rows.set_index(["metric", "challenger"])["value"].to_dict(),
        ("scored", ENSEMBLE): first["observations"] - first["missing"],
    }
    cells = "".join(
        f"<td>{_number(values.get((metric, model), float('nan')), digits)}</td>" for metric, model, _, digits in columns
    )
    label = f"{VARIABLE_NAMES.get(first['variable'], first['variable'])}, {DEPTH_NAMES[first['depth']]}"
    unit = rows.loc[rows["metric"] == columns[0][0], "unit"].iloc[0]
    shown_unit = "" if unit == "1" else f" <span>{unit}</span>"
    return f'<tr><th scope="row">{label}{shown_unit}</th>{cells}</tr>'


def _body(rows: pandas.DataFrame, day: int, columns: list[tuple]) -> str:
    of_the_day = rows[rows["lead_day"] == day]
    table_rows = "".join(_row(group, columns) for _, group in of_the_day.groupby(["variable", "depth"], sort=False))
    return f'<tbody data-day="{day}"{"" if day == SHOWN_DAYS[0] else " hidden"}>{table_rows}</tbody>'


def _block(rows: pandas.DataFrame, title: str, columns: list[tuple]) -> str:
    headers = "".join(f'<th scope="col">{name}</th>' for _, _, name, _ in columns)
    bodies = "\n".join(_body(rows, day, columns) for day in SHOWN_DAYS)
    return (
        f"<section><h2>{title}</h2><table><thead><tr>"
        f'<th scope="col">Variable</th>{headers}</tr></thead>\n{bodies}</table></section>'
    )


def ensemble_page(documents: dict[str, dict]) -> str:
    if set(documents) != set(MODEL_NAMES):
        raise ValueError(f"The page needs the scores files of {', '.join(MODEL_NAMES)}")
    rows = pandas.concat([pandas.DataFrame(documents[model]["rows"]).assign(challenger=model) for model in MODEL_NAMES])
    selected_starts = documents[ENSEMBLE].get("selected_start_dates")
    return PAGE.substitute(
        starts=f"only {', '.join(selected_starts)}, too few to compare models" if selected_starts else ALL_STARTS,
        member_count=documents[ENSEMBLE]["ensemble_member_count"],
        buttons=" ".join(
            f'<button type="button" data-day="{day}" aria-pressed="{str(day == SHOWN_DAYS[0]).lower()}">{day}</button>'
            for day in SHOWN_DAYS
        ),
        blocks="\n".join(_block(rows, title, columns) for title, columns in SCORE_BLOCKS.items()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores_files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in arguments.scores_files]
    page = ensemble_page({document["challenger"]: document for document in documents})
    arguments.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
