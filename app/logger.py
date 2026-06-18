
import logging
import sys

from app.config import get_settings


def _get_json_formatter():

    try:
        # python-json-logger >= 3.0
        from pythonjsonlogger.json import JsonFormatter  # type: ignore
    except ImportError:
        # python-json-logger < 3.0
        from pythonjsonlogger import jsonlogger  # type: ignore
        JsonFormatter = jsonlogger.JsonFormatter

    return JsonFormatter(
        fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    settings = get_settings()
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(_get_json_formatter())

    logger.addHandler(handler)
    logger.propagate = False
    return logger
