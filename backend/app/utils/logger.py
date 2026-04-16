import sys
from loguru import logger
from app.config import get_settings

settings = get_settings()


def setup_logger():
    """
    Configure loguru logger for the entire app.
    Call this once at startup in main.py.
    """

    # Remove default handler
    logger.remove()

    # Console output — colored and readable
    log_level = "DEBUG" if settings.debug else "INFO"

    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
    )

    # File output — full logs saved to disk
    logger.add(
        "logs/repo_ai.log",
        level="DEBUG",
        rotation="10 MB",       # New file every 10MB
        retention="7 days",     # Keep logs for 7 days
        compression="zip",      # Compress old logs
        format="{time} | {level} | {name}:{line} — {message}",
    )

    logger.info(f"Logger initialized | env={settings.app_env} | debug={settings.debug}")


# Export the logger directly so any module can do:
# from app.utils.logger import logger
__all__ = ["logger", "setup_logger"]