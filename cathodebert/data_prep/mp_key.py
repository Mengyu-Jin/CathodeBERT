"""Materials Project API key: read only from the environment variable MP_API_KEY (never stored in this repository)."""
import os


def load_key():
    return os.environ.get('MP_API_KEY', '')
