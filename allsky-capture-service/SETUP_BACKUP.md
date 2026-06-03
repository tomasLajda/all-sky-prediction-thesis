# Google Drive Backup Setup (rclone)

## Install rclone

```bash
sudo apt update && sudo apt install rclone
```

## Configure rclone

```bash
rclone config
```

1. `n` - new remote
2. Name: `allsky`
3. Storage type: Google Drive
4. Leave `client_id` and `client_secret` blank
5. Scope: `1` (Full access)
6. Leave `root_folder_id` and `service_account_file` blank
7. Advanced config: `n`
8. Auto config: `n` (headless Pi)

## Test Connection

```bash
rclone lsd allsky:
```

## Create Remote Folders

```bash
rclone mkdir allsky:allsky-photos
rclone mkdir allsky:allsky-db
```

## Manual Backup

```bash
cd /home/pi/allsky-capture-service
DATE=$(date +%Y-%m-%d)
rclone copy ./backups/weather_data_$DATE.db allsky:allsky-db/
```

## Verify Backup

```bash
rclone ls allsky:allsky-db/
```

## Restore from Backup

```bash
rclone copy allsky:allsky-db/weather_data_2026-01-18.db ./
```
