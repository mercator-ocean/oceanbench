# Open Njord forecast sample with xarray
from datetime import datetime
import xarray

challenger_dataset: xarray.Dataset = (
    xarray.open_mfdataset(
        [
            "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/ml-forecast-outputs/njord/v1/20240103.zarr",
        ],
        engine="zarr",
        preprocess=lambda dataset: dataset.rename({"time": "lead_day_index"}).assign({"lead_day_index": range(10)}),
        combine="nested",
        concat_dim="first_day_datetime",
        parallel=True,
    )
    .assign(
        {
            "first_day_datetime": [
                datetime.fromisoformat("2024-01-03"),
            ]
        }
    )
    .sel(latitude=slice(-78.0, None))
)
challenger_dataset
