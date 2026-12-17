"""Reading uploaded data into memory, with limits and refusals."""

from .readers import (
    FORMATS,
    MAX_BYTES,
    MAX_COLUMNS,
    MAX_COMPRESSION_RATIO,
    MAX_NODES,
    MAX_ROWS,
    MAX_UNCOMPRESSED,
    IngestionError,
    LoadedData,
    detect_format,
    detect_time_column,
    infer_dtype,
    read,
)

__all__ = [
    "FORMATS",
    "MAX_BYTES",
    "MAX_COLUMNS",
    "MAX_COMPRESSION_RATIO",
    "MAX_NODES",
    "MAX_ROWS",
    "MAX_UNCOMPRESSED",
    "IngestionError",
    "LoadedData",
    "detect_format",
    "detect_time_column",
    "infer_dtype",
    "read",
]
