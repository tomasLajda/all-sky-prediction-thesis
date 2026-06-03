// Service to capture and upload data for Raspberry Pi.
// Author: Tomáš Lajda - xlajdat00.

import { $ } from "bun";
import { Database } from "bun:sqlite";
import SunCalc from "suncalc";

// Configuration
const config = {
	location: {
		lat: Number(Bun.env.LATITUDE ?? "49.2266"),
		lon: Number(Bun.env.LONGITUDE ?? "16.5968"),
		minSunElevation: -6,
	},
	db: {
		file: "weather_data.db",
		backupDir: "./backups",
	},
	weather: {
		stationId: Bun.env.WUNDERGROUND_STATION_ID ?? "",
		apiKey: Bun.env.WUNDERGROUND_API_KEY ?? "",
		intervalSec: 50,
	},
	photo: {
		dir: "/home/pi/allsky-photos",
		width: 2048,
		height: 2048,
		webpQuality: 100,
		webpCompression: 6,
		intervalSec: 30,
	},
	gdrive: {
		remote: "allsky",
		photosPath: "allsky-photos",
		dbPath: "allsky-db",
	},
	backup: {
		hour: 0,
	},
} as const;

// Helper functions
function pad(n: number): string {
	return String(n).padStart(2, "0");
}

// UTC timestamps so filenames align with observation_time in the weather DB.
function formatTimestamp(date: Date): string {
	const y = date.getUTCFullYear();
	const mo = pad(date.getUTCMonth() + 1);
	const d = pad(date.getUTCDate());
	const h = pad(date.getUTCHours());
	const mi = pad(date.getUTCMinutes());
	const s = pad(date.getUTCSeconds());
	return `${y}${mo}${d}${h}${mi}${s}`;
}

function formatDatePath(date: Date): string {
	const y = date.getUTCFullYear();
	const mo = pad(date.getUTCMonth() + 1);
	const d = pad(date.getUTCDate());
	const h = pad(date.getUTCHours());
	return `${y}/${mo}/${d}/${h}`;
}

function log(service: string, message: string): void {
	const ts = new Date().toISOString();
	console.log(`[${ts}] [${service}] ${message}`);
}

// Wait until next interval example 20:00:00, 20:00:30...
async function waitUntilNextInterval(intervalSec: number): Promise<void> {
	const now = new Date();
	const ms = now.getSeconds() * 1000 + now.getMilliseconds();
	const intervalMs = intervalSec * 1000;
	const msToWait = intervalMs - (ms % intervalMs);

	if (msToWait > 0 && msToWait <= intervalMs) {
		await Bun.sleep(msToWait);
	}
}

// DB Initialization
const db = new Database(config.db.file);

// Keep the weather database writable while other processes read it.
db.run("PRAGMA journal_mode = WAL");

// Create the weather table and the computed meteo feature columns used by inference.
db.run(`
  CREATE TABLE IF NOT EXISTS weather_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_time TEXT NOT NULL UNIQUE,
    ghi REAL,
    rh REAL,
    t REAL,
    sza REAL,
    csi REAL,
    wind_speed REAL,
    wind_gust REAL,
    wind_dir INTEGER,
    pressure REAL,
    dew_pt REAL,
    heat_index REAL,
    precip_rate REAL,
    precip_total REAL,
    uv REAL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  )
`);

// Add columns when upgrading an older weather database.
for (const col of [
	"ghi REAL",
	"rh REAL",
	"t REAL",
	"sza REAL",
	"csi REAL",
	"wind_speed REAL",
	"wind_gust REAL",
	"wind_dir INTEGER",
	"pressure REAL",
	"dew_pt REAL",
	"heat_index REAL",
	"precip_rate REAL",
	"precip_total REAL",
	"uv REAL",
]) {
	try {
		db.run(`ALTER TABLE weather_data ADD COLUMN ${col}`);
	} catch {}
}

log("db", "Database initialized");

// Prepare the insert used for each weather observation
const insertStmt = db.prepare(`
  INSERT OR IGNORE INTO weather_data
    (observation_time, ghi, rh, t, sza, csi, wind_speed, wind_gust, wind_dir, pressure, dew_pt, heat_index, precip_rate, precip_total, uv)
  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
`);

// Weather Service
interface WuMetric {
	temp: number | null;
	heatIndex: number | null;
	dewpt: number | null;
	windChill: number | null;
	windSpeed: number | null;
	windGust: number | null;
	pressure: number | null;
	precipRate: number | null;
	precipTotal: number | null;
	elev: number | null;
}

interface WuObservation {
	stationID: string;
	obsTimeUtc: string;
	obsTimeLocal: string;
	neighborhood: string;
	softwareType: string | null;
	country: string;
	solarRadiation: number | null;
	lon: number;
	realtimeFrequency: number | null;
	epoch: number;
	lat: number;
	uv: number | null;
	winddir: number | null;
	humidity: number | null;
	qcStatus: number;
	metric: WuMetric;
}

interface WeatherResponse {
	observations?: WuObservation[];
}

interface MeteoFeatures {
	ghi: number;
	rh: number;
	t: number;
	sza: number;
	csi: number;
}

function dayOfYear(date: Date): number {
	const start = new Date(date.getFullYear(), 0, 0);
	return Math.floor((date.getTime() - start.getTime()) / (1000 * 60 * 60 * 24));
}

// Mirrors pysolar.radiation.get_radiation_direct for consistency with training data
function computeMeteoFeatures(
	obs: WuObservation,
	lat: number,
	lon: number,
	ts: Date,
): MeteoFeatures {
	const ghi = obs.solarRadiation ?? 0;
	const rh = obs.humidity ?? 0;
	const t = obs.metric.temp ?? 0;

	const elevRad = SunCalc.getPosition(ts, lat, lon).altitude;
	const elevDeg = (elevRad * 180) / Math.PI;
	const sza = Math.max(0, 90 - elevDeg);

	let csi = 0;
	if (elevRad > 0) {
		const day = dayOfYear(ts);
		const flux = 1353.0 * (1 + 0.033 * Math.cos((2 * Math.PI * day) / 365));
		const airMass = 1 / Math.sin(elevRad);
		const clearSky = flux * 0.7 ** (airMass ** 0.678);
		csi = clearSky > 1.0 ? ghi / clearSky : 0;
	}

	return { ghi, rh, t, sza, csi };
}

async function fetchWeatherData(): Promise<WeatherResponse | null> {
	try {
		const url = `https://api.weather.com/v2/pws/observations/current?stationId=${config.weather.stationId}&format=json&units=m&apiKey=${config.weather.apiKey}`;
		const response = await fetch(url, { cache: "no-store" });

		if (!response.ok) {
			log("weather", `API error: ${response.status} ${response.statusText}`);
			return null;
		}

		return (await response.json()) as WeatherResponse;
	} catch (error) {
		log("weather", `Fetch error: ${error}`);
		return null;
	}
}

function saveWeatherData(weatherData: WeatherResponse): boolean {
	const observation = weatherData?.observations?.[0];
	if (!observation?.obsTimeUtc) {
		return false;
	}

	const obsTs = new Date(observation.obsTimeUtc);
	const meteo = computeMeteoFeatures(
		observation,
		config.location.lat,
		config.location.lon,
		obsTs,
	);

	try {
		insertStmt.run(
			observation.obsTimeUtc,
			meteo.ghi,
			meteo.rh,
			meteo.t,
			meteo.sza,
			meteo.csi,
			observation.metric.windSpeed,
			observation.metric.windGust,
			observation.winddir,
			observation.metric.pressure,
			observation.metric.dewpt,
			observation.metric.heatIndex,
			observation.metric.precipRate,
			observation.metric.precipTotal,
			observation.uv,
		);
		return true;
	} catch (error) {
		log("weather", `Save error: ${error}`);
		return false;
	}
}

async function startWeatherService(): Promise<void> {
	log(
		"weather",
		`Station ${config.weather.stationId}, interval ${config.weather.intervalSec}s`,
	);

	await waitUntilNextInterval(config.weather.intervalSec);

	while (true) {
		const data = await fetchWeatherData();
		if (data) saveWeatherData(data);
		await waitUntilNextInterval(config.weather.intervalSec);
	}
}

// Photo Service
async function capturePhoto() {
	const now = new Date();

	// Check sun elevation
	const sunPos = SunCalc.getPosition(
		now,
		config.location.lat,
		config.location.lon,
	);
	const sunElevation = (sunPos.altitude * 180) / Math.PI;

	if (sunElevation < config.location.minSunElevation) {
		log(
			"photo",
			`Skipping capture: Sun elevation is ${sunElevation.toFixed(2)} degrees (below ${config.location.minSunElevation} degrees)`,
		);
		return null;
	}

	const timeStr = formatTimestamp(now);
	const datePath = formatDatePath(now);
	const localDir = `${config.photo.dir}/${datePath}`;
	const tempJpg = `${localDir}/temp_${timeStr}.jpg`;

	try {
		await $`mkdir -p ${localDir}`;

		// Capture at native sensor resolution to preserve full fisheye image.
		await $`timeout 15 rpicam-jpeg -o ${tempJpg} --nopreview -t 2000 --quality 100`.quiet();

		const file = Bun.file(tempJpg);
		if (!(await file.exists()) || file.size === 0) {
			throw new Error("Camera captured nothing");
		}

		const filename = `${timeStr}.webp`;
		const filepath = `${localDir}/${filename}`;

		// Square-crop then scale to target resolution.
		await $`ffmpeg -i ${tempJpg} -vf "crop=min(iw\\,ih):min(iw\\,ih),scale=${config.photo.width}:${config.photo.height}" -c:v libwebp -compression_level ${config.photo.webpCompression} -q:v ${config.photo.webpQuality} -y ${filepath}`.quiet();
		await $`rm -f ${tempJpg}`;

		log("photo", `Captured: ${datePath}/${filename}`);
		return true;
	} catch (error) {
		log("photo", `Capture error: ${error}`);
		await $`rm -f ${tempJpg}`.nothrow();
		return false;
	}
}

async function startPhotoService(): Promise<void> {
	log(
		"photo",
		`Resolution ${config.photo.width}x${config.photo.height}, interval ${config.photo.intervalSec}s`,
	);

	await waitUntilNextInterval(config.photo.intervalSec);

	while (true) {
		await capturePhoto();
		await waitUntilNextInterval(config.photo.intervalSec);
	}
}

// Daily Sync and Backup Service
const SYNC_MAX_RETRIES = 3;
const SYNC_RETRY_DELAY_MS = 5 * 60 * 1000;

async function syncAndDeletePhotos(): Promise<void> {
	for (let attempt = 1; attempt <= SYNC_MAX_RETRIES; attempt++) {
		try {
			log(
				"photo",
				`Starting daily photo sync and cleanup (attempt ${attempt}/${SYNC_MAX_RETRIES})...`,
			);

			// rclone move only deletes local files after a successful remote transfer.
			const proc = Bun.spawn(
				[
					"rclone",
					"move",
					config.photo.dir,
					`${config.gdrive.remote}:${config.gdrive.photosPath}`,
					"--delete-empty-src-dirs",
					"--drive-use-trash=false",
					"--no-traverse",
				],
				{ stdout: "pipe", stderr: "pipe" },
			);

			if ((await proc.exited) === 0) {
				log("photo", "Daily photo sync and cleanup completed.");
				return;
			}

			const stderr = await new Response(proc.stderr).text();
			log("photo", `Rclone move error (attempt ${attempt}): ${stderr.trim()}`);
		} catch (error) {
			log("photo", `Sync error (attempt ${attempt}): ${error}`);
		}

		if (attempt < SYNC_MAX_RETRIES) {
			log(
				"photo",
				`Retrying sync in ${SYNC_RETRY_DELAY_MS / 60000} minutes...`,
			);
			await Bun.sleep(SYNC_RETRY_DELAY_MS);
		}
	}

	log(
		"photo",
		"Daily photo sync failed after all retries. Local photos retained for next attempt.",
	);
}

async function backupDatabase(): Promise<void> {
	try {
		await $`mkdir -p ${config.db.backupDir}`;

		const date = new Date().toISOString().split("T")[0];
		const backupPath = `${config.db.backupDir}/weather_data_${date}.db`;

		await Bun.write(backupPath, Bun.file(config.db.file));
		log("backup", `Local backup: ${backupPath}`);

		// Sync to ddrive with rclone
		const proc = Bun.spawn(
			[
				"rclone",
				"copy",
				backupPath,
				`${config.gdrive.remote}:${config.gdrive.dbPath}/`,
			],
			{ stdout: "pipe", stderr: "pipe" },
		);

		if ((await proc.exited) === 0) {
			log("backup", "Synced to gdrive");
		} else {
			const stderr = await new Response(proc.stderr).text();
			log("backup", `Rclone error: ${stderr}`);
		}
	} catch (error) {
		log("backup", `Error: ${error}`);
	}
}

function scheduleDailyTasks(): void {
	const now = new Date();
	const next = new Date(now);
	next.setHours(config.backup.hour, 0, 0, 0);

	if (next <= now) next.setDate(next.getDate() + 1);

	setTimeout(() => {
		backupDatabase();
		syncAndDeletePhotos();
		scheduleDailyTasks();
	}, next.getTime() - now.getTime());

	log("main", `Next daily tasks scheduled for: ${next.toLocaleString()}`);
}

log("main", "All-Sky Pi Service starting");
scheduleDailyTasks();
backupDatabase();
startWeatherService();
startPhotoService();
