# All-Sky Pi Service - systemd Setup

## Prerequisites

### 1. Install Bun

```bash
curl -fsSL https://bun.sh/install | bash
echo 'export PATH="$HOME/.bun/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
bun --version
```

### 2. Install rclone

```bash
sudo apt-get update && sudo apt-get install -y rclone
```

### 3. Install ffmpeg

```bash
sudo apt-get install -y ffmpeg
```

### 4. Configure rclone

See [SETUP_BACKUP.md](SETUP_BACKUP.md) for detailed instructions.

## Installation

### 1. Install Modules

```bash
cd /home/pi/allsky-capture-service
bun install
```

### 2. Create Environment File

```bash
cp .env.example .env
vim .env
# Set WUNDERGROUND_STATION_ID and WUNDERGROUND_API_KEY
```

### 3. Install the Service

```bash
sudo cp weather-receiver.service /etc/systemd/system/allsky.service
sudo systemctl daemon-reload
sudo systemctl enable --now allsky.service
```

### 4. Verify

```bash
sudo systemctl status allsky.service
sudo journalctl -u allsky.service -f
```

## Managing the Service

```bash
sudo systemctl start allsky.service
sudo systemctl stop allsky.service
sudo systemctl restart allsky.service
```

### View Logs

```bash
# Follow live
sudo journalctl -u allsky.service -f

# Today's logs
sudo journalctl -u allsky.service --since today

# Last hour
sudo journalctl -u allsky.service --since "1 hour ago"
```

### Disable Service

```bash
sudo systemctl stop allsky.service
sudo systemctl disable allsky.service
```
