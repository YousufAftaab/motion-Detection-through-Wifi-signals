"""Configuration defaults for the GhostRadar local backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = BASE_DIR / "dashboard"
RECORDINGS_DIR = BASE_DIR / "recordings"
CALIBRATION_FILE = RECORDINGS_DIR / "calibration.json"

SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUDRATE = 921600
SERIAL_TIMEOUT_S = 0.5
RECONNECT_DELAY_S = 2.0
STALE_DATA_TIMEOUT_S = 2.0

HOST = "127.0.0.1"
PORT = 8000
WS_BROADCAST_HZ = 10.0

TIMESERIES_MAXLEN = 300   # ~30 seconds at 10 Hz snapshots
FEATURE_WINDOW_LEN = 32   # ~0.32 seconds at 100 Hz CSI packets
EVENT_LOG_MAXLEN = 50
DEFAULT_CALIBRATION_DURATION_S = 12.0
DEFAULT_RECORDING_MAX_DURATION_S = 300.0
