# GhostRadar

Wi-Fi Channel State Information (CSI) indoor human motion sensing system built on Espressif's official [esp-csi](https://github.com/espressif/esp-csi) framework and ESP-IDF v5.5.7.

## Hardware Target
- **MCU:** ESP32-WROOM-32 (`ESP32-D0WD-V3`, rev 3.1, dual-core Xtensa LX6 @ 240 MHz, 520 KB SRAM, 4 MB SPI flash)
- **USB Bridge:** CP2102 (`/dev/ttyUSB0`)
- **Signal Source:** Existing 2.4 GHz Wi-Fi router (single-ESP32 router-ping CSI mode)

## Workspace Structure
- `upstream/esp-csi/` — Pristine upstream `espressif/esp-csi` repository (unmodified, excluded from GhostRadar Git)
- `firmware/` — Working ESP-IDF firmware project based on `examples/get-started/csi_recv_router`
- `backend/` — Python serial reader, CSI signal processing, motion detection, calibration, and local server (upcoming phases)
- `dashboard/` — Local web dashboard UI (upcoming phases)
- `recordings/` — Local CSI recordings (excluded from Git)
- `floorplans/` — Editable 2D floor plans (upcoming phases)
- `scripts/`, `tests/`, `docs/` — Utilities, tests, and beginner-friendly documentation

## Quick Start (Firmware)
```bash
. ~/esp/esp-idf/export.sh
cd ~/GhostRadar/firmware
idf.py set-target esp32
idf.py menuconfig   # Configure Wi-Fi SSID/password locally (gitignored in sdkconfig)
idf.py build
```

## Attribution
Baseline CSI firmware originates from [espressif/esp-csi](https://github.com/espressif/esp-csi) (`examples/get-started/csi_recv_router`, Apache-2.0 / CC0-1.0).
