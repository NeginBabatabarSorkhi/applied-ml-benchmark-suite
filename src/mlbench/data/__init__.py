"""Local dataset ingestion and manifest support."""


class DatasetError(ValueError):
    """A dataset operation failed without exposing individual records."""
