"""Long daily panel built with DuckDB.

`sql/01_staging.sql` types the raw CSVs, `02_unpivot.sql` melts 1,941 wide demand
columns into rows, and `03_panel.sql` joins calendar and price and applies the
store/department scope. Only SQL decides the grain; pandas never reshapes the
raw file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import duckdb
import pandas as pd

from demand.config import Config

PANEL_COLUMNS = [
    "series_id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "date",
    "sales",
    "sell_price",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "wday",
    "weekday",
    "month",
    "year",
    "d_index",
]
SQL_DIR = Path(__file__).resolve().parents[3] / "sql"
SQL_FILES = ["01_staging.sql", "02_unpivot.sql", "03_panel.sql"]


class PanelError(RuntimeError):
    """Raised when the panel is structurally invalid."""


class PanelStats(TypedDict):
    n_rows: int
    n_series: int
    n_days: int
    zero_sales_share: float
    price_null_share: float


@dataclass(frozen=True)
class PanelBuild:
    path: Path
    n_rows: int
    n_series: int
    n_days: int
    start_date: str
    end_date: str
    seconds: float


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _render_sql(name: str, cfg: Config) -> str:
    stores = ", ".join(_quote(s) for s in cfg.data.stores)
    depts = ", ".join(_quote(d) for d in cfg.data.depts)
    template = (SQL_DIR / name).read_text(encoding="utf-8")
    return template.format(
        sales_path=cfg.data.sales_path.as_posix(),
        calendar_path=cfg.data.calendar_path.as_posix(),
        prices_path=cfg.data.prices_path.as_posix(),
        stores=stores,
        depts=depts,
    )


def build_panel(cfg: Config) -> PanelBuild:
    started = time.perf_counter()
    dest = cfg.data.panel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        for name in SQL_FILES:
            con.execute(_render_sql(name, cfg))
        con.execute(
            f"COPY (SELECT * FROM panel ORDER BY series_id, date) TO '{dest.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        counts = con.execute(
            "SELECT count(*), count(DISTINCT series_id), count(DISTINCT date) FROM panel"
        ).fetchone()
        bounds = con.execute("SELECT min(date), max(date) FROM panel").fetchone()
        if counts is None or bounds is None:
            raise PanelError("panel query returned no rows")
        n_rows, n_series, n_days = counts
        start, end = bounds
    finally:
        con.close()

    if n_rows != n_series * n_days:
        raise PanelError(
            f"panel is not balanced: {n_rows} rows for {n_series} series x {n_days} days"
        )
    seconds = time.perf_counter() - started
    return PanelBuild(
        path=dest,
        n_rows=int(n_rows),
        n_series=int(n_series),
        n_days=int(n_days),
        start_date=pd.Timestamp(start).strftime("%Y-%m-%d"),
        end_date=pd.Timestamp(end).strftime("%Y-%m-%d"),
        seconds=seconds,
    )


def read_panel(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise PanelError(f"panel not found: {path} (run `demand panel` first)")
    frame = pd.read_parquet(path, columns=columns)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame = frame.sort_values(["series_id", "date"], kind="stable").reset_index(drop=True)
    return frame


CALENDAR_SOURCE_COLUMNS = [
    "date",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]


def read_calendar(cfg: Config) -> pd.DataFrame:
    """Full calendar, including dates after the last observed demand day.

    Real M5 ships 1,969 calendar rows against 1,941 sales columns; the trailing
    28 days are exactly the forecast window. Serving needs those future weekday,
    holiday and SNAP facts, so the calendar artifact is built from the raw file
    rather than from the demand panel.
    """
    path = cfg.data.calendar_path
    if not path.exists():
        raise PanelError(f"calendar not found: {path}")
    frame = pd.read_csv(path)
    missing = [c for c in CALENDAR_SOURCE_COLUMNS if c not in frame.columns]
    if missing:
        raise PanelError(f"calendar missing columns: {missing}")
    frame = frame[CALENDAR_SOURCE_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def validate_panel(frame: pd.DataFrame) -> PanelStats:
    required = [c for c in PANEL_COLUMNS if c != "sell_price"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise PanelError(f"panel missing columns: {missing}")
    if frame.duplicated(["series_id", "date"]).any():
        raise PanelError("panel has duplicate (series_id, date) rows")
    if (frame["sales"] < 0).any():
        raise PanelError("panel has negative sales")
    counts = frame.groupby("series_id", observed=True)["date"].nunique()
    if counts.nunique() != 1:
        raise PanelError("panel series have different history lengths")
    expected_days = int(frame["date"].nunique())
    if int(counts.iloc[0]) != expected_days:
        raise PanelError("panel has missing days within series")
    return {
        "n_rows": len(frame),
        "n_series": int(frame["series_id"].nunique()),
        "n_days": expected_days,
        "zero_sales_share": float((frame["sales"] == 0).mean()),
        "price_null_share": float(frame["sell_price"].isna().mean()),
    }
