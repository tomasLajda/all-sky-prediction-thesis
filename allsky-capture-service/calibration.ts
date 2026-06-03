// Calibration capture uploader for Raspberry Pi.
// Author: Tomáš Lajda - xlajdat00.

import { $ } from "bun";

const config = {
	location: {
		lat: Number(Bun.env.LATITUDE ?? "49.2266"),
		lon: Number(Bun.env.LONGITUDE ?? "16.5968"),
		minSunElevation: 0,
	},
	photo: {
		dir: Bun.env.CALIBRATION_PHOTO_DIR ?? "/home/pi/all-sky-calibration",
		width: Number(Bun.env.CALIBRATION_WIDTH ?? "2048"),
		height: Number(Bun.env.CALIBRATION_HEIGHT ?? "2048"),
		webpQuality: Number(Bun.env.CALIBRATION_WEBP_QUALITY ?? "100"),
		webpCompression: Number(Bun.env.CALIBRATION_WEBP_COMPRESSION ?? "6"),
		intervalSec: Number(Bun.env.CALIBRATION_INTERVAL_SEC ?? "5"),
	},
	gdrive: {
		remote: Bun.env.CALIBRATION_GDRIVE_REMOTE ?? "allsky",
		remotePath: Bun.env.CALIBRATION_GDRIVE_PATH ?? "calibration",
	},
	upload: {
		keepLocalCopy: Bun.env.CALIBRATION_KEEP_LOCAL === "1",
	},
} as const;

function pad(value: number): string {
	return String(value).padStart(2, "0");
}

// UTC timestamps for consistency with the weather DB observation_time.
function formatTimestamp(date: Date): string {
	const year = date.getUTCFullYear();
	const month = pad(date.getUTCMonth() + 1);
	const day = pad(date.getUTCDate());
	const hour = pad(date.getUTCHours());
	const minute = pad(date.getUTCMinutes());
	const second = pad(date.getUTCSeconds());
	return `${year}${month}${day}_${hour}${minute}${second}`;
}

function formatDatePath(date: Date): string {
	const year = date.getUTCFullYear();
	const month = pad(date.getUTCMonth() + 1);
	const day = pad(date.getUTCDate());
	const hour = pad(date.getUTCHours());
	return `${year}/${month}/${day}/${hour}`;
}

function log(service: string, message: string): void {
	const timestamp = new Date().toISOString();
	console.log(`[${timestamp}] [${service}] ${message}`);
}

async function uploadPhoto(
	filePath: string,
	remoteDir: string,
): Promise<boolean> {
	try {
		const proc = Bun.spawn(
			["rclone", "copyto", filePath, `${config.gdrive.remote}:${remoteDir}`],
			{ stdout: "pipe", stderr: "pipe" },
		);

		if ((await proc.exited) === 0) {
			return true;
		}

		const stderr = await new Response(proc.stderr).text();
		log("upload", `Rclone error: ${stderr.trim()}`);
		return false;
	} catch (error) {
		log("upload", `Upload error: ${error}`);
		return false;
	}
}

async function captureAndUploadPhoto(): Promise<boolean> {
	const now = new Date();
	const timeStr = formatTimestamp(now);
	const datePath = formatDatePath(now);
	const localDir = `${config.photo.dir}/${datePath}`;
	const tempJpg = `${localDir}/temp_${timeStr}.jpg`;
	const filename = `${timeStr}_calibration.webp`;
	const localPath = `${localDir}/${filename}`;
	const remotePath = `${config.gdrive.remotePath}/${datePath}/${filename}`;

	try {
		await $`mkdir -p ${localDir}`;

		// Capture at native sensor resolution to preserve the full fisheye hpoto.
		await $`timeout 5 rpicam-jpeg -o ${tempJpg} --nopreview -t 500 --quality 100`.quiet();

		const tempFile = Bun.file(tempJpg);
		if (!(await tempFile.exists()) || tempFile.size === 0) {
			throw new Error("Camera captured nothing");
		}

		// Crop a centered square from the native frame then scale to target size.
		await $`ffmpeg -i ${tempJpg} -vf "crop=min(iw\\,ih):min(iw\\,ih),scale=${config.photo.width}:${config.photo.height}" -c:v libwebp -compression_level ${config.photo.webpCompression} -q:v ${config.photo.webpQuality} -y ${localPath}`.quiet();
		await $`rm -f ${tempJpg}`;

		const uploaded = await uploadPhoto(localPath, remotePath);
		if (!uploaded) {
			return false;
		}

		if (!config.upload.keepLocalCopy) {
			await $`rm -f ${localPath}`.quiet();
		}

		log("photo", `Uploaded: ${remotePath}`);
		return true;
	} catch (error) {
		log("photo", `Capture error: ${error}`);
		await $`rm -f ${tempJpg}`.nothrow();
		return false;
	}
}

log("main", "All-Sky calibration service starting");

process.stdin.setRawMode(true);
process.stdin.resume();
process.stdin.setEncoding("utf8");

process.stdin.on("data", (key: string) => {
	if (key === "\r") {
		captureAndUploadPhoto().then(() => {
			log("main", "Manual capture triggered by user");
		});
	}

	if (key === "\u001b" || key === "\u0003") {
		log("main", "Exiting...");
		process.exit(0);
	}
});
