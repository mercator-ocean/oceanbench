# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

_GLO12 = {
    "label": "GLO12",
    "url": "https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "method": "Physics-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "IFS HRES",
    "resolution": "1/12°",
}

_GLONET = {
    "label": "GLONET",
    "url": "https://glonet.lab.dive.edito.eu",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12",
    "resolution": "1/4°",
}

_WENHAI = {
    "label": "WenHai",
    "url": "https://www.nature.com/articles/s41467-025-57389-2",
    "organisation": "DOMES",
    "organisation_url": "http://iaos.ouc.edu.cn/DeepOceanMultispheresandEarthSystem/list.htm",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12/IFS",
    "resolution": "1/12°",
}

_XIHE = {
    "label": "XiHe",
    "url": "https://arxiv.org/abs/2402.02995",
    "organisation": "NUDT",
    "organisation_url": "https://english.nudt.edu.cn/",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12/IFS",
    "resolution": "1/12°",
}

_LANGYA = {
    "label": "LangYa",
    "url": "https://arxiv.org/abs/2412.18097",
    "organisation": "IOCAS",
    "organisation_url": "http://english.qdio.cas.cn/",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12/IFS",
    "resolution": "1/12°",
}

_GLO12_PERSISTENCE = {
    "label": "GLO12 persistence",
    "url": "https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "method": "Baseline",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12",
    "resolution": "1/12°",
}

_HCLIMREP = {
    "label": "HClimRep",
    "url": "https://arxiv.org/abs/2609.28601",
    "organisation": "AWI",
    "organisation_url": "https://www.awi.de/en/science/climate-sciences/climate-dynamics/team.html",
    "forecasts_run_by": "Authors",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12/ERA5",
    "resolution": "1/4°",
}

_NJORD = {
    "label": "Njord",
    "url": "https://arxiv.org/abs/2605.15470",
    "organisation": "University of Helsinki, Linköping University",
    "organisation_url": "https://arxiv.org/abs/2605.15470",
    "forecasts_run_by": "Authors",
    "method": "ML-based",
    "forecast_type": "Ensemble mean (20 members)",
    "initial_conditions": "GLO12/IFS ENS mean",
    "resolution": "1/4°",
}

_GLONET_3 = {
    "label": "GLONET 3",
    "url": "https://mercator-ocean.eu",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "GLO12/IFS",
    "resolution": "1/4°",
}

_GLOW_NEXTGEN_SSTL = {
    "label": "GLOW next-gen S-STL (dev)",
    "url": "https://mercator-ocean.eu",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "note": (
        "Dev challenger on a test branch. Each start uses the inputs available in real time at that start, except"
        " the Argo grey list, which is the one of 2025-06-29, a hindsight (the floor row uses none). Other deviations"
        " in 2024: the ODYSSEA SST files for 2024 were re-created late in 2024, not used as issued. HY-2B is absent"
        " from 2024-11-05. Cryosat-2 is absent before April and Jason-3 before June. The sea level offset table was"
        " fitted on 2010-2021 and extrapolated. Lead days 1 to 9 only."
    ),
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "Real-time observations/IFS",
    "resolution": "1/4°",
}

_GLOW_NEXTGEN_SSTL_FLOOR = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "GLOW next-gen S-STL floor (dev)",
    "note": (
        "Dev challenger on a test branch. Each start uses only inputs available in real time at that start, with no"
        " Argo grey list. Remaining deviations in 2024: the ODYSSEA SST files for 2024 were re-created late in 2024,"
        " not used as issued. HY-2B is absent from 2024-11-05. Cryosat-2 is absent before April and Jason-3 before"
        " June. The sea level offset table was fitted on 2010-2021 and extrapolated. Lead days 1 to 9 only."
    ),
}

_GLOW_NEXTGEN_SSTL_BEST = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "GLOW next-gen S-STL best estimate (dev)",
    "note": (
        "Dev challenger on a test branch. Each start uses only inputs available in real time at that start, with no"
        " Argo grey list. Sea level lag files are picked by age minus the 1-day margin, so every file read was"
        " produced on or before the day before the start. Remaining deviations in 2024: the ODYSSEA SST files for"
        " 2024 were re-created late in 2024, not used as issued. HY-2B is absent from 2024-11-05. Cryosat-2 is absent"
        " before April and Jason-3 before June. The sea level offset table was fitted on 2010-2021 and extrapolated."
        " Lead days 1 to 9 only."
    ),
}

_GLOW_NEXTGEN_SSTL_BEST_G = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "GLOW next-gen S-STL best estimate, all as-issued tracks (dev)",
    "note": (
        "Dev challenger on a test branch. As the S-STL best estimate (dev) row, plus as-issued Cryosat-2 and Jason-3"
        " tracks from GLO12 production archives, each produced on or before the day before the start, on the 25"
        " starts from 2024-01-03 to 2024-06-19. Real-time inputs, no Argo grey list. Remaining deviations in 2024: the"
        " ODYSSEA SST files for 2024 were re-created late in 2024, not used as issued. HY-2B is absent from"
        " 2024-11-05. The sea level offset table was fitted on 2010-2021 and extrapolated. Lead days 1 to 9 only."
    ),
}

_GLOW_NEXTGEN_SSTL_CEILING = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "GLOW next-gen S-STL ceiling (dev, not real time)",
    "note": (
        "NOT a real-time result. Sea level tracks are read from final files with a 24 h drop, as in training, not by"
        " production date, which gives 1.4 to 2.1 times more sea level points. Internal reference only, on a test"
        " branch: it measures what real-time conditions cost. Other inputs as in the S-STL floor (dev) row, plus the"
        " Argo grey list of 2025-06-29, a hindsight. Lead days 1 to 9 only."
    ),
    "initial_conditions": "Observations, not real time/IFS",
}

_GLOW_NEXTGEN_BASE2 = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "Base 2 (dev)",
    "note": (
        "Dev challenger on a test branch. A GLOW next-gen network trained twice as long, with unsmoothed satellite SST"
        " as input. Each start uses only inputs available in real time at that start, with no Argo grey list. Sea"
        " level lag files are picked by age minus the 1-day margin, so every file read was produced on or before the"
        " day before the start. Remaining deviations in 2024: the ODYSSEA SST files for 2024 were re-created late in"
        " 2024, not used as issued. HY-2B is absent from 2024-11-05. Cryosat-2 is absent before April and Jason-3"
        " before June. The sea level offset table was fitted on 2010-2021 and extrapolated. Lead days 1 to 9 only."
    ),
}

_NEXTGEN_BASE2_NOLATE = {
    **_GLOW_NEXTGEN_BASE2,
    "label": "Base 2 no late floats (dev)",
    "note": (
        "Dev challenger on a test branch. Base 2 (dev) run again without the Argo profiles that were not yet on the"
        " Argo data centre at the start date, by their creation date there. Some of these profiles reached forecast"
        " centres earlier by another route, so this run removes more profiles than a real-time system would. All else"
        " as Base 2 (dev). Lead days 1 to 9 only."
    ),
}

_NEXTGEN_BASE2_PACK52V2 = {
    **_GLOW_NEXTGEN_BASE2,
    "label": "Base 2 obs pack (dev)",
    "note": (
        "Dev challenger on a test branch. The Base 2 (dev) network fed from the as-issued 2024 observation pack"
        " instead of the Base 2 (dev) inputs. Lead days 1 to 9 only."
    ),
}

_NEXTGEN_N1 = {
    **_GLOW_NEXTGEN_BASE2,
    "label": "N1 (dev)",
    "note": (
        "Dev challenger on a test branch. N1: trained 2013-2022, cleaned float targets, real float arrival dates, same"
        " architecture as Base 2. Fed from the as-issued 2024 observation pack. Lead days 1 to 10."
    ),
}

_NEXTGEN_N2 = {
    **_GLOW_NEXTGEN_SSTL,
    "label": "N2 (dev)",
    "note": "Dev challenger on a test branch. N2: trained 2013-2022, 1/4° grid.",
}

_Y23 = {
    "label": "y23",
    "url": "https://mercator-ocean.eu",
    "organisation": "Mercator Ocean",
    "organisation_url": "https://mercator-ocean.eu",
    "note": (
        "Test model, trained on 2013 to 2023. The scores are those of its final run on 2024. The weather forecast is"
        " the public IFS one of Tuesday 12 UTC, the same as for GLONET 3 and the other AI models that use GLO12/IFS."
        " Surface temperature and sea ice inputs come from OSTIA. OSTIA uses drifting buoys, which are also used to"
        " judge the surface temperature. Against these buoys, the surface temperature of y23 is about equal to that of"
        " GLONET 3. The starts of 3, 10 and 17 January use OSTIA temperature at 0.25 degree and OSI SAF sea ice,"
        " because the public OSTIA archive begins on 17 January 2024."
    ),
    "method": "ML-based",
    "forecast_type": "Deterministic",
    "initial_conditions": "Observations/IFS",
    "resolution": "1/4°",
}

CHALLENGERS = {
    "glo12": _GLO12,
    "glo12_1_degree": {**_GLO12, "resolution": "1°"},
    "glonet": _GLONET,
    "glonet_1_degree": {**_GLONET, "resolution": "1°"},
    "wenhai": _WENHAI,
    "wenhai_1_degree": {**_WENHAI, "resolution": "1°"},
    "xihe": _XIHE,
    "xihe_1_degree": {**_XIHE, "resolution": "1°"},
    "langya": _LANGYA,
    "langya_1_degree": {**_LANGYA, "resolution": "1°"},
    "glo12_persistence": _GLO12_PERSISTENCE,
    "glo12_persistence_1_degree": {**_GLO12_PERSISTENCE, "resolution": "1°"},
    "hclimrep": _HCLIMREP,
    "hclimrep_1_degree": {**_HCLIMREP, "resolution": "1°"},
    "njord": _NJORD,
    "njord_1_degree": {**_NJORD, "resolution": "1°"},
    "glonet3": _GLONET_3,
    "glow-nextgen-sstl": _GLOW_NEXTGEN_SSTL,
    "glow-nextgen-sstl-floor": _GLOW_NEXTGEN_SSTL_FLOOR,
    "glow-nextgen-sstl-best": _GLOW_NEXTGEN_SSTL_BEST,
    "glow-nextgen-sstl-best-g": _GLOW_NEXTGEN_SSTL_BEST_G,
    "glow-nextgen-sstl-ceiling": _GLOW_NEXTGEN_SSTL_CEILING,
    "glow-nextgen-base2": _GLOW_NEXTGEN_BASE2,
    "nextgen-base2-nolate": _NEXTGEN_BASE2_NOLATE,
    "nextgen-base2-pack52v2": _NEXTGEN_BASE2_PACK52V2,
    "nextgen-n1": _NEXTGEN_N1,
    "nextgen-n2": _NEXTGEN_N2,
    "y23": _Y23,
}


def challenger_label(challenger_name: str) -> str:
    return CHALLENGERS.get(challenger_name, {}).get("label", challenger_name)


def challenger_category(challenger_name: str) -> str:
    method = CHALLENGERS.get(challenger_name, {}).get("method")
    return "baseline" if method == "Baseline" else "model"


def challenger_note(challenger_name: str) -> str | None:
    return CHALLENGERS.get(challenger_name, {}).get("note")


def challenger_forecasts_run_by(challenger_name: str) -> str:
    return CHALLENGERS.get(challenger_name, {}).get("forecasts_run_by", "Mercator Ocean")
