"""Which raw file is used at each furnace temperature. Shared by all scripts."""
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OLD_800 = RAW / "800C.SSM"      # 1000 ms, saturated at 795-1001.5 nm; kept only for the repeat check


def raw_path(temp):
    """The 800 C spectrum is the later 87 ms measurement, which is not saturated."""
    return RAW / ("800CLowIntegrationTime.SSM" if temp == 800 else f"{temp}C.SSM")
