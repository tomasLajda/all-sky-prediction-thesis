# All-Sky Pi Monitor Service

Author: Tomáš Lajda - xlajdat00.

A Raspberry Pi system monitor that collects CPU, memory, disk, temperature and uptime statistics and sends them to a network receiver for centralized logging.

## What it does

- Collects system metrics using `psutil` and Raspberry Pi hardware stats using `vcgencmd`.
- Sends JSON `POST` requests to a network receiver at `/stats`.
- Includes a HTTP receiver that prints incoming stats and can append them to a JSONL log.
- Provides an example `systemd` unit to run the monitor continuously on the Pi.

## Files

- [allsky-log-service/monitor.py](allsky-log-service/monitor.py) - main monitor client that collects and sends stats
- [allsky-log-service/monitor-receiver.py](allsky-log-service/monitor-receiver.py) - HTTP receiver for printing/logging stats
- [allsky-log-service/allsky-monitor.service](allsky-log-service/allsky-monitor.service) - example systemd unit (adjust paths before use)

## Prerequisites

- Python on the Raspberry Pi
- `psutil` Python package
- `vcgencmd` (Python wrapper or system binary available on Raspberry Pi)

## Setup

1. Install dependencies:

```bash
pip install psutil vcgencmd
```

## Running

- Start the monitor (client) and point it to your receiver host/port:

```bash
python monitor.py --host <RECEIVER_HOST> --port <PORT> --interval 30
```

- Run the receiver on server (prints stats and optionally appends to a JSONL file):

```bash
python monitor-receiver.py --port 6767 --log stats.jsonl
```

## Systemd (example)

1. Copy the unit file and adjust `ExecStart` paths if necessary:

```bash
sudo cp allsky-monitor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now allsky-monitor.service
sudo journalctl -u allsky-monitor.service -f
```

## JSON fields sent by the monitor

- `timestamp`, `hostname`, `cpu_percent`, `cpu_temp_c`, `arm_clock_mhz`, `throttled`,
- `memory_used_mb`, `memory_total_mb`, `memory_percent`,
- `disk_used_gb`, `disk_total_gb`, `disk_percent`,
- `uptime_hours`
