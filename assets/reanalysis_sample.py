# Open one week of the GLORYS12 reanalysis at 1/4 degree with xarray.
# A reanalysis has one field per day on a "time" dimension, and no lead days.
# For your own files: xarray.open_mfdataset("my_reanalysis/*.nc", chunks={"time": 1})
import xarray

challenger_dataset: xarray.Dataset = (
    xarray.open_dataset(
        "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glorys14_refull_2024/20240103.zarr",
        engine="zarr",
        chunks={},
    )
    .sel(time=slice("2024-01-03", "2024-01-09"))
    .assign_attrs(
        # Which observations the product assimilated. Leave out the ones you do not know.
        assimilated_observations={
            "profiles": True,
            "sea_level": True,
            "drifter_currents": False,
        }
    )
)
challenger_dataset
