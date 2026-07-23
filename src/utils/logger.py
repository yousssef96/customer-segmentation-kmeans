import sys
from loguru import logger
from datetime import datetime
from pathlib import Path

LOG_FILE = Path("logs") /f"{datetime.now().strftime('%d_%m_%Y-%H_%M_%S')}.log"

logger.remove()
logger.add(sys.stderr, level='INFO')

logger.add(
    LOG_FILE,
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    level='INFO',
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{line} - {message}"
)