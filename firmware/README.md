# GhostRadar Firmware (ESP-IDF)

ESP-IDF firmware derived unmodified from Espressif's official [esp-csi](https://github.com/espressif/esp-csi) example (`examples/get-started/csi_recv_router`, commit `8633d67152db2808f141cc1595970aa9cf406045`), with a 4 MB flash default added in `sdkconfig.defaults`.

It connects to a 2.4 GHz Wi-Fi router, sends ICMP pings to the IPv4 gateway at `100` Hz, and prints 25-column `CSI_DATA,...` lines over UART at `921600` baud.

## Hardware

- ESP32 development board (tested with ESP32-WROOM-32, `ESP32-D0WD-V3`, 4 MB flash, CP2102 USB bridge).
- Also supports other ESP-IDF CSI targets (`esp32s2`, `esp32s3`, `esp32c3`, `esp32c5`, `esp32c6`, `esp32c61`) via `idf.py set-target <chip>` — note that GhostRadar's V3 direct serial reader currently targets classic ESP32's 128-byte CSV payload.

## Build and Flash

Tested with **ESP-IDF v5.5.7**.

```bash
. /path/to/esp-idf/export.sh
cd firmware
idf.py set-target esp32
idf.py menuconfig   # Configure Wi-Fi SSID & password locally (saved in gitignored sdkconfig)
idf.py build
idf.py -p /dev/ttyUSB0 flash
```

To inspect raw serial output (exit with `Ctrl-]`):

```bash
idf.py -p /dev/ttyUSB0 monitor
```

> **Security:** Never commit `firmware/sdkconfig` or `firmware/sdkconfig.old` — they store your local Wi-Fi SSID and password in plain text. Both files are already listed in the root `.gitignore`.

## Upstream Attribution & License

- Source: [espressif/esp-csi](https://github.com/espressif/esp-csi) (`examples/get-started/csi_recv_router`)
- License: Apache License 2.0 (see [UPSTREAM_LICENSE](UPSTREAM_LICENSE) and root [NOTICE](../NOTICE))
- Managed dependencies fetched automatically by `idf.py build`: `espressif/esp_csi_gain_ctrl` (`>=0.1.4`, Apache-2.0) and `espressif/cmake_utilities` (Apache-2.0).
