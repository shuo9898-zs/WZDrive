"""IO modules for RouteFormer, with optional original datasets loaded lazily."""

__all__ = ["GEMDataset", "DreyeveDataset"]


def __getattr__(name):
    if name == "GEMDataset":
        from routeformer.io.dataset import GEMDataset

        return GEMDataset
    if name == "DreyeveDataset":
        from routeformer.io.dataset_dreyeve import DreyeveDataset

        return DreyeveDataset
    raise AttributeError(name)
