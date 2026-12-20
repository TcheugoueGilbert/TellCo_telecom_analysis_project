"""
Raw-to-normalized ingestion of the TellCo xDR dump.

The packaged ``data/telecom.sql`` is a ``pg_dump`` file whose ``xdr_data`` table
uses the source column names (``"MSISDN/Number"``, ``"Dur. (ms)"`` ...). The
analysis code expects a normalized table (``msisdn``, ``dur``, ``total_data`` ...).
This module bridges the two and loads the result into any SQLAlchemy database
(SQLite for local work, PostgreSQL in Docker).
"""

import io
import re
from pathlib import Path
from typing import List

import pandas as pd

from ..utils.logger import LoggerMixin

APPLICATIONS = ["social_media", "google", "email", "youtube", "netflix", "gaming", "other"]
_APP_SOURCE = {
    "social_media": "Social Media",
    "google": "Google",
    "email": "Email",
    "youtube": "Youtube",
    "netflix": "Netflix",
    "gaming": "Gaming",
    "other": "Other",
}

NORMALIZED_COLUMNS = [
    "bearer_id",
    "start_time",
    "end_time",
    "msisdn",
    "imei",
    "dur",
    "handset_manufacturer",
    "handset_type",
    "tcp_retransmission",
    "rtt",
    "throughput",
    "total_dl",
    "total_ul",
    "total_data",
] + [f"{a}_data" for a in APPLICATIONS]


class XDRIngestor(LoggerMixin):
    """Parse the raw dump and produce the normalized ``xdr_data`` frame."""

    COPY_MARKER = "COPY public.xdr_data"

    def read_raw_dump(self, path: str) -> pd.DataFrame:
        """Read the ``COPY ... FROM stdin`` block of a pg_dump file."""
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        start = text.find(self.COPY_MARKER)
        if start < 0:
            raise ValueError(f"No '{self.COPY_MARKER}' block found in {path}")
        header_end = text.find("FROM stdin;\n", start)
        columns = re.findall(r'"([^"]+)"', text[start:header_end])
        body = text[header_end + len("FROM stdin;\n") :]
        terminator = body.find("\n\\.")
        if terminator >= 0:
            body = body[:terminator]
        df = pd.read_csv(
            io.StringIO(body),
            sep="\t",
            header=None,
            names=columns,
            na_values=["\\N"],
            low_memory=False,
        )
        self.logger.info(f"Parsed {len(df)} raw xDR rows, {len(columns)} columns")
        return df

    @staticmethod
    def _sum(df: pd.DataFrame, cols: List[str]) -> pd.Series:
        """Row-wise sum that keeps NaN only when every part is missing."""
        return df[cols].sum(axis=1, min_count=1)

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Map source columns to the normalized analysis schema."""
        out = pd.DataFrame(index=raw.index)
        out["bearer_id"] = raw["Bearer Id"].astype("float64")
        out["start_time"] = pd.to_datetime(raw["Start"], errors="coerce")
        out["end_time"] = pd.to_datetime(raw["End"], errors="coerce")
        out["msisdn"] = raw["MSISDN/Number"]
        out["imei"] = raw["IMEI"]
        out["dur"] = raw["Dur. (ms)"]
        out["handset_manufacturer"] = raw["Handset Manufacturer"]
        out["handset_type"] = raw["Handset Type"]
        out["tcp_retransmission"] = self._sum(
            raw, ["TCP DL Retrans. Vol (Bytes)", "TCP UL Retrans. Vol (Bytes)"]
        )
        out["rtt"] = self._sum(raw, ["Avg RTT DL (ms)", "Avg RTT UL (ms)"])
        out["throughput"] = self._sum(raw, ["Avg Bearer TP DL (kbps)", "Avg Bearer TP UL (kbps)"])
        out["total_dl"] = raw["Total DL (Bytes)"]
        out["total_ul"] = raw["Total UL (Bytes)"]
        out["total_data"] = self._sum(raw, ["Total DL (Bytes)", "Total UL (Bytes)"])
        for key, label in _APP_SOURCE.items():
            out[f"{key}_data"] = self._sum(raw, [f"{label} DL (Bytes)", f"{label} UL (Bytes)"])
        for col in ("handset_manufacturer", "handset_type"):
            out[col] = out[col].replace("undefined", pd.NA)
        return out[NORMALIZED_COLUMNS]

    def ingest(self, dump_path: str, engine, table: str = "xdr_data") -> pd.DataFrame:
        """Parse, normalize and write to ``table`` (replacing it)."""
        df = self.normalize(self.read_raw_dump(dump_path))
        df.to_sql(table, engine, if_exists="replace", index=False, chunksize=2000)
        self.logger.info(f"Wrote {len(df)} rows to table '{table}'")
        return df
