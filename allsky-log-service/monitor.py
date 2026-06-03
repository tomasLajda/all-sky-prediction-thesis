# Raspberry Pi system monitor - collects CPU, memory, disk, temperature stats and sends to a network receiver. 
# Author: Tomas Lajda - xlajdat00
from __future__ import annotations

import argparse
import json
import socket
import time
import urllib.request
from datetime import datetime

from vcgencmd import Vcgencmd

DEFAULT_INTERVAL = 30
DEFAULT_PORT = 5050

vcgm = Vcgencmd()

# Table values from this website: https://category.yahboom.net/blogs/news/test-the-power-rpi
THROTTLE_BITS: dict[int, str] = {
    0x00001: 'under_voltage_detected',
    0x00002: 'arm_freq_capped',
    0x00004: 'currently_throttled',
    0x00008: 'soft_temp_limit_active',
    0x10000: 'under_voltage_occurred',
    0x20000: 'arm_freq_capping_occurred',
    0x40000: 'throttling_occurred',
    0x80000: 'soft_temp_limit_occurred',
}

# Returns (temp_c, arm_clock_mhz, throttled_state) from vcgencmd.
# Throttled_state maps each vcgencmd bit name to a bool.
def read_vcgencmd() -> tuple[float | None, int | None, dict[str, bool] | None]:
    temp = vcgm.measure_temp()
    clock_mhz = int(vcgm.measure_clock('arm') / 1_000_000)
    raw = vcgm.get_throttled()['raw_value']
    throttled_state = {label: bool(raw & bit) for bit, label in THROTTLE_BITS.items()}
    return temp, clock_mhz, throttled_state


def collect_stats() -> dict:
    import psutil

    cpu_percent = psutil.cpu_percent(interval=1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    uptime_seconds = time.time() - psutil.boot_time()

    temp, clock_mhz, throttled_state = read_vcgencmd()

    return {
        'timestamp': datetime.now().isoformat(),
        'hostname': socket.gethostname(),
        'cpu_percent': cpu_percent,
        'cpu_temp_c': temp,
        'arm_clock_mhz': clock_mhz,
        'throttled': throttled_state,
        'memory_used_mb': round(mem.used / 1024 / 1024, 1),
        'memory_total_mb': round(mem.total / 1024 / 1024, 1),
        'memory_percent': mem.percent,
        'disk_used_gb': round(disk.used / 1024 / 1024 / 1024, 2),
        'disk_total_gb': round(disk.total / 1024 / 1024 / 1024, 2),
        'disk_percent': disk.percent,
        'uptime_hours': round(uptime_seconds / 3600, 2),
    }


def send_stats(stats: dict, url: str) -> bool:
    payload = json.dumps(stats).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception as e:
        print(f'[{stats["timestamp"]}] send failed: {e}')
        return False


def main():
    parser = argparse.ArgumentParser(description='Send Pi system stats to a network receiver')
    parser.add_argument('--host', required=True, help='Receiver host (IP or hostname)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help=f'Receiver port (default: {DEFAULT_PORT})')
    parser.add_argument('--interval', type=int, default=DEFAULT_INTERVAL, help=f'Seconds between sends (default: {DEFAULT_INTERVAL})')
    args = parser.parse_args()

    url = f'http://{args.host}:{args.port}/stats'
    print(f'Sending stats to {url} every {args.interval}s')

    while True:
        stats = collect_stats()
        ok = send_stats(stats, url)
        status = 'ok' if ok else 'failed'
        clock_str = f' clock={stats["arm_clock_mhz"]}MHz' if stats.get('arm_clock_mhz') is not None else ''
        throttled = stats.get('throttled') or {}
        active_flags = [k for k, v in throttled.items() if v]
        throttle_str = (' [' + ','.join(active_flags) + ']') if active_flags else ''
        print(
            f'[{stats["timestamp"]}] cpu={stats["cpu_percent"]}% mem={stats["memory_percent"]}% temp={stats["cpu_temp_c"]}°C{clock_str}{throttle_str} [{status}]')
        time.sleep(args.interval)

if __name__ == '__main__':
    main()
