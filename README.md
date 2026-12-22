# GhostRadar

Local-only Wi-Fi Channel State Information (CSI) indoor RF disturbance / motion-sensing system built on a single classic ESP32, Espressif's [esp-csi](https://github.com/espressif/esp-csi) framework, and Python.

> **Experimental Scope & Limitations**
>
> GhostRadar measures statistical fluctuations in the 2.4 GHz wireless channel between one ESP32 board and a Wi-Fi router. It **does not** perform human tracking, localization, counting, pose estimation, or identity recognition (`LOCATION UNKNOWN`).
>
> Moving objects, doors, ceiling fans, pets, HVAC airflow, and neighboring wireless interference can trigger alerts alongside human movement. V3 trial reports measure **alert percentages during instructed phases**, not validated classification accuracy. Only operate in an authorized space with the knowledge of its occupants.

---

## Architecture

GhostRadar includes three layers:

1. **Firmware (`firmware/`)** — ESP-IDF project derived from `espressif/esp-csi` (`examples/get-started/csi_recv_router`). Pings the connected router's IPv4 gateway at 100 Hz and streams 25-column `CSI_DATA,...` CSV frames over UART at `921600` baud.
2. **GhostRadar V2 (`backend/` + `dashboard/`)** — FastAPI + WebSocket server bound to `127.0.0.1:8000` with a vanilla HTML/CSS/JS live monitor:
   - Strict CSI frame validation (signed 8-bit I/Q range, exact payload length, `first_word_invalid` masking).
   - Pre-allocated circular buffer with multi-window dispersion features (`short_rolling_std` over 250 ms, mean-normalized amplitude).
   - Still-room baseline calibration with 50/50 train/validation split, stability/coverage checks, link compatibility checks, and atomic persistence (`recordings/calibration.json`, gitignored).
   - Monotonic-clock motion state machine with dwell/confirmation timers, hysteresis release, and signal-quality gating.
   - Optional local JSONL recorder (disabled by default; bounded async queue; countdown & preset labels; saved under `recordings/`, gitignored).
3. **GhostRadar V3 Motion Lab (`v3/ghostradar_v3.py`)** — Self-contained, in-memory Python HTTP lab bound to `127.0.0.1:8010` (requires only NumPy):
   - Default mode polls V2's read-only `GET /api/status` at ~10 Hz.
   - Direct USB mode (`--serial /dev/ttyUSB0`) reads the classic ESP32's 128-byte `CSI_DATA` stream directly on Linux (stop V2 first).
   - Uses a separate robust dispersion metric (`quantile_65(max(MAD, |late_med - early_med|))` over 700 ms, median-normalized amplitude).
   - Guided 50 s `Still → Walking → Still again` trial runner with exploratory sensitivity replay and privacy-clean JSON export (no raw CSI or network identifiers).
   - Hardened with `Host`/`Origin` validation, per-run CSRF token header, strict CSP nonce, and `textContent`-only DOM updates.

---

## Hardware Target

- **MCU:** ESP32-WROOM-32 (`ESP32-D0WD-V3`, dual-core Xtensa LX6 @ 240 MHz, 4 MB SPI flash)
- **USB Bridge:** CP2102 (default port `/dev/ttyUSB0`)
- **Signal Source:** Existing 2.4 GHz Wi-Fi router (single-ESP32 router-ping CSI mode)
- **Tested Toolchain:** ESP-IDF `v5.5.7` · Python `3.14` (Linux)

> Note: Classic ESP32 does not expose hardware `agc_gain` / `fft_gain` fields in `wifi_pkt_rx_ctrl_t`, so amplitude normalization is performed in Python rather than firmware gain control.

---

## Repository Structure

```text
├── backend/              # V2 serial reader, signal processor, calibration, detector, recorder, FastAPI server
├── dashboard/            # V2 static dark-theme web dashboard (no build step or CDN dependencies)
├── firmware/             # ESP-IDF router-ping CSI firmware + UPSTREAM_LICENSE
├── recordings/           # Local-only runtime directory (calibration.json & *.jsonl, gitignored)
├── scripts/              # Convenience launchers (run_dashboard.sh, run_v3.sh)
├── tests/                # Synthetic offline unit tests for V2 parser, calibration, detector, recorder
├── v3/                   # Standalone V3 Motion Lab (ghostradar_v3.py + --self-test)
├── requirements.txt      # Pinned Python dependencies for V2 (V3 needs only numpy)
├── LICENSE               # Apache License 2.0
└── NOTICE                # Upstream espressif/esp-csi attribution
```

---

## Quick Start

### 1. Build and Flash Firmware

Install ESP-IDF (`v5.5.7` recommended), then configure Wi-Fi credentials **locally** (stored in gitignored `firmware/sdkconfig`):

```bash
. /path/to/esp-idf/export.sh
cd firmware
idf.py set-target esp32
idf.py menuconfig   # Example Connection Configuration -> Wi-Fi SSID / Password
idf.py build
idf.py -p /dev/ttyUSB0 flash
```

See [firmware/README.md](firmware/README.md) for full firmware notes and serial format details.

### 2. Set Up Python Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 3. Run GhostRadar V2 (Backend + Dashboard)

```bash
./scripts/run_dashboard.sh
```

Open `http://127.0.0.1:8000` in your browser.
- Default serial device is `/dev/ttyUSB0` at `921600` baud (configured in `backend/config.py`).
- Run **Baseline Calibration** in a still room before relying on motion state transitions.
- Recordings are **off by default** and saved locally under `recordings/` (gitignored).

### 4. Run GhostRadar V3 (Motion Lab)

**Default mode** (leave V2 running on port `8000`):

```bash
./scripts/run_v3.sh
```

**Direct USB mode** (Linux only; stop V2 first so the port is free):

```bash
.venv/bin/python v3/ghostradar_v3.py --serial /dev/ttyUSB0 --port 8010
```

Open `http://127.0.0.1:8010` in your browser. (Use `--port 8011` if port `8010` is busy.)

---

## Running Offline Tests

All tests use explicitly synthetic fixtures and do not require ESP32 hardware:

```bash
# V2 parser, signal processor, calibration, motion state machine, and recorder tests
.venv/bin/python -m unittest discover -s tests -v

# V3 Motion Lab self-tests
.venv/bin/python v3/ghostradar_v3.py --self-test
```

---

## Privacy & Security Notes

- Both web servers bind strictly to loopback (`127.0.0.1`).
- Wi-Fi credentials live only in local gitignored `firmware/sdkconfig` (never commit `sdkconfig` or `sdkconfig.old`).
- Local calibration profiles and CSI recordings under `recordings/` are gitignored and never transmitted externally.
- V3 keeps everything in memory and strips raw CSI and network identifiers from exported trial JSON.
- No telemetry or external CDN requests are made by either dashboard.

---

## Known Limitations

- Single-link CSI cannot localize, count, or identify people (`LOCATION UNKNOWN`).
- V2 `SERIAL_PORT` (`/dev/ttyUSB0`), `HOST`, and `PORT` are configured in `backend/config.py` (no CLI/env override yet).
- V3 `--serial` direct mode uses Linux `termios` and currently accepts `/dev/ttyUSB*` and `/dev/pts/*` paths only.
- `CSIFrame.phases` is computed as an experimental field and is not used in motion scoring.

---

## License & Attribution

GhostRadar is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Baseline CSI firmware originates from [espressif/esp-csi](https://github.com/espressif/esp-csi) (`examples/get-started/csi_recv_router`, commit `8633d67152db2808f141cc1595970aa9cf406045`, Apache-2.0 / CC0-1.0). The unmodified upstream license is retained at [firmware/UPSTREAM_LICENSE](firmware/UPSTREAM_LICENSE).
