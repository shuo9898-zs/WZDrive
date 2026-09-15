"""RouteFormer package index with optional datasets loaded lazily."""
from routeformer.models import Routeformer, RouteformerK6, RouteformerV34
from routeformer.utils import set_logger_config

__all__ = [
    "GEMDataset",
    "DreyeveDataset",
    "set_logger_config",
    "Routeformer",
    "RouteformerK6",
    "RouteformerV34",
]


def __getattr__(name):
    # Work-zone training does not use these original datasets.  Lazy imports
    # avoid requiring GIS/video packages merely to import RouteFormer V3/V4.
    if name == "GEMDataset":
        from routeformer.io.dataset import GEMDataset

        return GEMDataset
    if name == "DreyeveDataset":
        from routeformer.io.dataset_dreyeve import DreyeveDataset

        return DreyeveDataset
    raise AttributeError(name)

# set the logger config per environment variables
set_logger_config()
