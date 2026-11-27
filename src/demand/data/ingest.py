"""Raw dataset validation.

The wide sales file is ~450 MB for real M5. Validation therefore reads the header
and the six id columns only, never the 1,941 demand columns. Structural checks
(row counts, contiguous day columns, date continuity) catch the failure modes that
silently corrupt every downstream lag: wrong file version, missing day, duplicate
series.

M5 dataset source: https://www.kaggle.com/c/m5-forecasting-accuracy
Requires a free Kaggle account; accept competition rules before downloading.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from demand.config import Config

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLUMNS = [
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
PRICE_COLUMNS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
_DAY_PATTERN = re.compile(r"^d_(\d+)$")


class IngestError(RuntimeError):
    """Raised when the raw dataset does not match the expected M5 layout."""


@dataclass(frozen=True)
class IngestReport:
    raw_dir: str
    n_series: int
    n_series_in_scope: int
    n_items: int
    n_stores: int
    n_days: int
    n_weeks: int
    start_date: str
    end_date: str
    calendar_end_date: str
    calendar_extra_days: int
    stores: list[str]
    depts: list[str]
    synthetic: bool


def _header(path: Path) -> list[str]:
    if not path.exists():
        raise IngestError(f"missing required file: {path}")
    return list(pd.read_csv(path, nrows=0).columns)


def _day_columns(columns: list[str]) -> list[str]:
    days = [c for c in columns if _DAY_PATTERN.match(c)]
    if not days:
        raise IngestError("sales file has no d_* demand columns")
    ordered = sorted(days, key=lambda c: int(_DAY_PATTERN.match(c).group(1)))  # type: ignore[union-attr]
    indexes = [int(_DAY_PATTERN.match(c).group(1)) for c in ordered]  # type: ignore[union-attr]
    if indexes != list(range(1, len(indexes) + 1)):
        expected = f"d_1..d_{len(indexes)}"
        raise IngestError(f"day columns are not contiguous ({expected}); found gaps")
    return ordered


def _calendar_frame(path: Path) -> pd.DataFrame:
    calendar = pd.read_csv(path, dtype={"d": "string"})
    missing = set(CALENDAR_COLUMNS) - set(calendar.columns)
    if missing:
        raise IngestError(f"calendar missing columns: {sorted(missing)}")
    if calendar["d"].duplicated().any():
        raise IngestError("calendar has duplicate day indexes")
    dates = pd.to_datetime(calendar["date"], format="%Y-%m-%d", errors="raise")
    if not dates.is_monotonic_increasing:
        raise IngestError("calendar dates are not sorted ascending")
    if dates.duplicated().any():
        raise IngestError("calendar has duplicate dates")
    gaps = dates.diff().dt.days.dropna()
    if not (gaps == 1).all():
        raise IngestError("calendar has missing calendar days")
    day_index = calendar["d"].str.removeprefix("d_").astype("int32")
    ordered = calendar.assign(_date=dates, _index=day_index).sort_values("_index")
    return ordered.reset_index(drop=True)


def validate_layout(cfg: Config) -> IngestReport:
    data = cfg.data
    sales_header = _header(data.sales_path)
    missing_ids = [c for c in ID_COLUMNS if c not in sales_header]
    if missing_ids:
        raise IngestError(f"sales file missing id columns: {missing_ids}")
    days = _day_columns(sales_header)

    prices_header = _header(data.prices_path)
    missing_prices = [c for c in PRICE_COLUMNS if c not in prices_header]
    if missing_prices:
        raise IngestError(f"price file missing columns: {missing_prices}")

    calendar = _calendar_frame(data.calendar_path)
    if len(calendar) < len(days):
        raise IngestError(
            f"calendar has {len(calendar)} rows but sales has {len(days)} day columns"
        )
    if not set(days).issubset(set(calendar["d"])):
        raise IngestError("sales day columns are missing from the calendar")

    keys = pd.read_csv(data.sales_path, usecols=ID_COLUMNS)
    if keys["id"].duplicated().any():
        raise IngestError("sales file has duplicate series ids")
    unknown = set(keys["store_id"].unique()) - set(STATE_BY_STORE_FOR_VALIDATION)
    if unknown:
        raise IngestError(f"unknown store ids: {sorted(unknown)}")
    in_scope = keys[keys["store_id"].isin(data.stores) & keys["dept_id"].isin(data.depts)]
    if in_scope.empty:
        raise IngestError(f"scope stores={data.stores} depts={data.depts} selected no series")
    computed_states = in_scope["store_id"].str.split("_").str[0]
    if not (computed_states == in_scope["state_id"]).all():
        raise IngestError("state_id does not match the store prefix")

    day_to_date = dict(zip(calendar["d"], calendar["_date"], strict=False))
    start = pd.Timestamp(day_to_date[days[0]])
    end = pd.Timestamp(day_to_date[days[-1]])
    calendar_end = pd.Timestamp(calendar["_date"].iloc[-1])
    report = IngestReport(
        raw_dir=str(data.raw_dir),
        n_series=int(keys["id"].nunique()),
        n_series_in_scope=len(in_scope),
        n_items=int(in_scope["item_id"].nunique()),
        n_stores=int(in_scope["store_id"].nunique()),
        n_days=len(days),
        n_weeks=int(calendar["wm_yr_wk"].nunique()),
        start_date=start.strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
        calendar_end_date=calendar_end.strftime("%Y-%m-%d"),
        calendar_extra_days=int(len(calendar) - len(days)),
        stores=list(data.stores),
        depts=list(data.depts),
        synthetic=data.synthetic,
    )
    data.reports_dir.mkdir(parents=True, exist_ok=True)
    (data.reports_dir / "dataset_summary.json").write_text(
        json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8"
    )
    return report


STATE_BY_STORE_FOR_VALIDATION = {
    "CA_1",
    "CA_2",
    "CA_3",
    "CA_4",
    "TX_1",
    "TX_2",
    "TX_3",
    "WI_1",
    "WI_2",
    "WI_3",
}
