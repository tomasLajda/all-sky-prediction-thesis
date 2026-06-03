# All-Sky Pi Service

Author: Tomáš Lajda - xlajdat00.

A Bun service that runs on a Raspberry Pi to collect weather data, capture all-sky photos, and back everything up to Gdrive.

## What It Does

- **Weather collection** - Fetches data from Weather Underground every 50 seconds and stores it in SQLite
- **Photo capture** - Takes all-sky photos every 30 seconds using `rpicam-jpeg`, converts to WebP, and uploads to Gdrive
- **Database backup** - Backs up the SQLite database to Gdrive daily at midnight

## Prerequisites

- [Bun](https://bun.sh/) runtime
- [rclone](https://rclone.org/) configured with a remote named `allsky` (see [SETUP_BACKUP.md](SETUP_BACKUP.md))
- `rpicam-jpeg` and `ffmpeg` installed on the Pi

## Setup

1. Install dependencies:

   ```bash
   bun install
   ```

2. Create a `.env` file with your Weather Underground credentials:

   ```dotenv
   WUNDERGROUND_STATION_ID=your_station_id
   WUNDERGROUND_API_KEY=your_api_key
   ```

3. Configure rclone for Gdrive - see [SETUP_BACKUP.md](SETUP_BACKUP.md)

## Running

### Development

```bash
bun run index.ts
```

### Calibration capture

```bash
bun run calibration.ts
```

This standalone script captures a photo every 5 seconds and uploads it to `allsky:calibration/`.

Optional environment overrides:

- `CALIBRATION_INTERVAL_SEC=5`
- `CALIBRATION_GDRIVE_PATH=calibration`
- `CALIBRATION_PHOTO_DIR=/home/pi/allsky-calibration`
- `CALIBRATION_KEEP_LOCAL=1`

### Production (systemd)

See [SETUP_SERVICE.md](SETUP_SERVICE.md) for full instructions:

```bash
sudo cp allsky.service /etc/systemd/system/
sudo systemctl enable --now allsky.service
```

## Database

Weather data is stored in `weather_data.db` (SQLite with WAL mode):

```sql
CREATE TABLE weather_data (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  observation_time TEXT NOT NULL UNIQUE,
  data TEXT NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### Example Query

```bash
# Latest observation
sqlite3 weather_data.db "SELECT * FROM weather_data ORDER BY created_at DESC LIMIT 1"


## Gdrive Structure

```text
allsky:/
-- allsky-photos/
   -- YYYY/MM/DD/HH/
        -- YYYYMMDD_HHMMSS_photo.webp
-- allsky-db/
    -- weather_data_YYYY-MM-DD.db
```

## Backups

- **Local**: `./backups/weather_data_YYYY-MM-DD.db`
- **Gdrive**: Synced automatically daily at 8 PM
- See [SETUP_BACKUP.md](SETUP_BACKUP.md) for manual backup and restore
