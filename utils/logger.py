# logger.py
import logging
import sys
from pathlib import Path

def setup_logger(name: str= __name__,
                 log_file: str= "logs/app.log",
                 level: int= logging.DEBUG) -> logging.Logger:
    """
    Configure and return a logger with both file and console output.

    This function sets up a Python `logging.Logger` instance that writes log
    messages to both a log file and the console (stdout). It ensures that log
    directories are created automatically and avoids adding duplicate handlers
    when called multiple times.

    The log format includes the timestamp, log level, logger name, and message.

    Args:
        name (str, optional): Name of the logger. Defaults to the current module's
            `__name__`. Useful for namespacing log messages in multi-module projects.
        log_file (str, optional): Path to the log file where messages will be written.
            Intermediate directories are created automatically if they do not exist.
            Defaults to `"logs/app.log"`.
        level (int, optional): Logging level (e.g., `logging.DEBUG`, `logging.INFO`).
            Determines the minimum severity of messages to record. Defaults to `logging.DEBUG`.

    Returns:
        logging.Logger: Configured logger instance that writes to both console and file.
    """
    
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:  # Avoid adding handlers multiple times
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S"
        )

        # File handler
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(level)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger