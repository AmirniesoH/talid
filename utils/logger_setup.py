import logging

# Clear the log file by opening in write mode (w)
with open("app.log", "w") as file:
    file.write("")  # This clears the file

# Configure logging
logging.basicConfig(
    filename="app.log",  # Log file name
    level=logging.DEBUG,  # Log only INFO and above messages
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Create a logger instance
logger = logging.getLogger(__name__)