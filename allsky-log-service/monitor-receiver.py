# Simple HTTP receiver for Pi monitor stats - prints and optionally logs to JSONL file. 
# Author: Tomas Lajda - xlajdat00
from __future__ import annotations

import argparse
import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

log_file: Path | None = None

class StatsHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/stats':
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)

        try:
            stats = json.loads(body)
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return

        self.send_response(200)
        self.end_headers()
        print_stats(stats)

        if log_file is not None:
            with log_file.open('a') as f:
                f.write(json.dumps(stats) + '\n')

    # silence default request logging
    def log_message(self, format, *args):
        pass


def print_stats(stats: dict):
    ts = stats.get('timestamp', datetime.now().isoformat())
    host = stats.get('hostname', '?')
    cpu = stats.get('cpu_percent', '?')
    temp = stats.get('cpu_temp_c')
    clock = stats.get('arm_clock_mhz')
    throttled = stats.get('throttled') or {}
    mem = stats.get('memory_percent', '?')
    disk = stats.get('disk_percent', '?')
    uptime = stats.get('uptime_hours', '?')
    temp_str = f'{temp}°C' if temp is not None else 'N/A'
    clock_str = f' clock={clock}MHz' if clock is not None else ''
    active_flags = [k for k, v in throttled.items() if v] if isinstance(throttled, dict) else []
    throttle_str = (' [' + ','.join(active_flags) + ']') if active_flags else ''
    print(f'[{ts}] {host} | cpu={cpu}% temp={temp_str}{clock_str} mem={mem}% disk={disk}% uptime={uptime}h{throttle_str}')


def main():
    parser = argparse.ArgumentParser(description='Receive Pi system stats over HTTP')
    parser.add_argument('--port', type=int, default=6767, help='Port to listen on (default: 6767)')
    parser.add_argument('--log', type=str, default=None, help='Optional JSONL file to append stats to')
    args = parser.parse_args()

    global log_file
    if args.log:
        log_file = Path(args.log)
        print(f'Logging to {log_file}')

    server = HTTPServer(('0.0.0.0', args.port), StatsHandler)
    print(f'Listening on port {args.port}...')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('Stopped.')


if __name__ == '__main__':
    main()
