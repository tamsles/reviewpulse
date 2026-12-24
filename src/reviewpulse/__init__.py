"""ReviewPulse: recommendation MLOps demo."""

__version__ = "0.1.0"


class ReviewPulseError(Exception):
    """Base of every expected failure; the CLI prints it and exits with code 1."""
