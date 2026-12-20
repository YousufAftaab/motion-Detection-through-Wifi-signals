"""Configuration defaults for the GhostRadar V2 local backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = BASE_DIR / "dashboard"
RECORDINGS_DIR = BASE_DIR / "recordings"
CALIBRATION_FILE = RECORDINGS_DIR / "calibration.json"

FEATURE_VERSION = "v2.0"

SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUDRATE = 921600
SERIAL_TIMEOUT_S = 0.25
RECONNECT_DELAY_S = 2.0
STALE_DATA_TIMEOUT_S = 2.0

HOST = "127.0.0.1"
PORT = 8000
WS_BROADCAST_HZ = 10.0

TIMESERIES_MAXLEN = 300       # ~30 seconds at 10 Hz snapshots
EVENT_LOG_MAXLEN = 50

# Signal processing windows (seconds, measured using monotonic timestamps)
SHORT_WINDOW_S = 0.25
MEDIUM_WINDOW_S = 1.0
LONG_WINDOW_S = 3.0
ROLLING_BUFFER_CAPACITY = 512

# Subcarrier & packet-gap parameters
MIN_SUBCARRIER_VALIDITY_RATIO = 0.50
MIN_ACTIVE_SUBCARRIERS = 20
MIN_ACTIVE_SUBCARRIER_RATIO = 0.45
PACKET_GAP_RESET_THRESHOLD = 3
TIME_GAP_RESET_S = 0.50
WARMUP_MIN_FRAMES = 8

# Calibration parameters
DEFAULT_CALIBRATION_DURATION_S = 30.0
DEFAULT_CALIBRATION_COUNTDOWN_S = 5.0
CALIBRATION_TRAIN_FRACTION = 0.50
MIN_CALIBRATION_COVERAGE_RATIO = 0.60
MIN_CALIBRATION_PACKET_RATE_HZ = 20.0
MAX_CALIBRATION_GAP_RATIO = 0.10
MAX_BASELINE_NOISE_STD = 0.12

# Motion detection & signal quality parameters
MIN_SIGNAL_QUALITY = 0.45
DEFAULT_SCORING_MODE = "reference_std"

# Recording parameters
DEFAULT_RECORDING_MAX_DURATION_S = 300.0
DEFAULT_RECORDING_COUNTDOWN_S = 5.0
RECORDING_QUEUE_MAXLEN = 1024
RECORDING_PRESETS = [
    "empty_room",
    "stationary_person",
    "controlled_walking",
    "hand_movement",
    "door_opening",
    "fan_running",
    "movement_adjacent_room",
]
