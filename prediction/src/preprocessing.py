"""Preprocessing pipeline for fisheye all-sky images.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import cv2 as cv
import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator
from pysolar.solar import get_altitude, get_azimuth


# Configuration for AllSkyPreprocessor.
class PreprocessorConfig(BaseModel):

    metadata_path: Path
    mask_path: Path | None = None
    camera_north_offset: int = 0
    lens_fov: Annotated[float, Field(gt=0, le=360)] = 180.0
    sun_mask_radius: Annotated[int, Field(ge=0)] = 150
    output_size: tuple[int, int] | None = (256, 64)
    skip_clear_sky: bool = True
    flip: bool = False
    mirror: bool = False
    crop_bottom_part: bool = True
    min_sun_elevation: float | None = None
    debug: bool = False

    model_config = {'arbitrary_types_allowed': True}

    @field_validator('metadata_path', mode='before')
    @classmethod
    def coerce_metadata_path(cls, v: object) -> Path:
        return Path(v)

    @field_validator('mask_path', mode='before')
    @classmethod
    def coerce_mask_path(cls, v: object) -> Path | None:
        return Path(v) if v is not None else None

# Preprocesses raw fisheye images to equirectangular.
class AllSkyPreprocessor:

    def __init__(self, config: PreprocessorConfig) -> None:
        self.camera_north_offset = config.camera_north_offset
        self.lens_fov = config.lens_fov
        self.sun_mask_radius = config.sun_mask_radius
        self.output_size = config.output_size
        self.mirror = config.mirror
        self.flip = config.flip
        self.skip_clear_sky = config.skip_clear_sky
        self.crop_bottom_part = config.crop_bottom_part
        self.min_sun_elevation = config.min_sun_elevation
        self.debug = config.debug
        self.debug_dir = Path('debug_dir') if config.debug else None

        with config.metadata_path.open() as f:
            self.metadata = yaml.safe_load(f)

        self.mask = None
        if config.mask_path:
            self.mask = self.load_image(config.mask_path)
            if self.mask.ndim == 3:
                self.mask = cv.cvtColor(self.mask, cv.COLOR_RGB2GRAY)
            if self.mirror:
                self.mask = cv.flip(self.mask, 1)
            if self.flip:
                self.mask = cv.flip(self.mask, 0)

        self.mean = None
        self.std = None

        # Cache projection maps.
        self.map_x = None
        self.map_y = None
        self.cached_input_shape = None

    # Runs the full pipeline on one image. Returns equirectangular uint8 array or None.
    def process(self, image_path: str | Path) -> np.ndarray | None:
        try:
            img = self.load_image(image_path)
        except FileNotFoundError as e:
            print(e)
            return None

        timestamp = self.extract_timestamp(image_path)

        if not self.check_sun_elevation(timestamp):
            return None

        if self.mirror:
            img = cv.flip(img, 1)

        dbg = (self.debug_dir / Path(image_path).stem) if self.debug else None
        if dbg is not None:
            dbg.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(dbg / '01_fisheye.jpg'), cv.cvtColor(img, cv.COLOR_RGB2BGR))

        if self.mask is not None:
            if img.shape[:2] != self.mask.shape[:2]:
                mask = cv.resize(
                    self.mask,
                    (img.shape[1], img.shape[0]),
                    interpolation=cv.INTER_NEAREST,
                )
            else:
                mask = self.mask.copy()
        else:
            mask = np.ones(img.shape[:2], dtype=np.uint8) * 255

        if dbg is not None:
            cv.imwrite(str(dbg / '02_mask.jpg'), mask)

        if self.sun_mask_radius > 0:
            mask = self.remove_sun_fisheye(mask, timestamp)
            if dbg is not None:
                cv.imwrite(str(dbg / '03_mask_sun_removed.jpg'), mask)

        img = cv.bitwise_and(img, img, mask=mask)
        if dbg is not None:
            cv.imwrite(str(dbg / '04_fisheye_masked.jpg'), cv.cvtColor(img, cv.COLOR_RGB2BGR))

        equi_img = self.fisheye_to_equirectangular(img)
        if dbg is not None:
            cv.imwrite(str(dbg / '05_equirectangular.jpg'), cv.cvtColor(equi_img, cv.COLOR_RGB2BGR))

        if self.skip_clear_sky:
            equi_mask = self.fisheye_to_equirectangular(mask)
            equi_mask = (equi_mask > 127).astype(np.uint8)
            if dbg is not None:
                cv.imwrite(str(dbg / '06_equi_mask.jpg'), equi_mask * 255)

            if self.is_sky_clear(equi_img, equi_mask, src_path=image_path):
                return None

        final_img = self.process_equirectangular(equi_img)
        if dbg is not None:
            cv.imwrite(str(dbg / '07_final.jpg'), cv.cvtColor(final_img, cv.COLOR_RGB2BGR))

        return final_img

    def check_sun_elevation(self, timestamp: datetime) -> bool:
        if self.min_sun_elevation is not None:
            _, altitude = self.get_sun_position(timestamp)
            if altitude < self.min_sun_elevation:
                return False
        return True

    def process_equirectangular(self, img: np.ndarray) -> np.ndarray:
        if self.crop_bottom_part:
            img = self.crop_bottom(img)

        if self.output_size:
            img = cv.resize(img, self.output_size, interpolation=cv.INTER_AREA)

        return img

    def load_image(self, path: str | Path) -> np.ndarray:
        img = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Image not loaded: {path}")

        if img.ndim == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            rgb = cv.cvtColor(img[:, :, :3], cv.COLOR_BGR2RGB)
            img = rgb
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        return img

    def extract_timestamp(self, filename: str) -> datetime:
        stem = Path(filename).stem
        try:
            timestamp = datetime.strptime(stem, "%Y%m%d%H%M%S")
        except ValueError:
            timestamp = datetime.now(timezone.utc).replace(tzinfo=None)

        return timestamp.replace(tzinfo=timezone.utc)

    def get_sun_position(self, timestamp: datetime) -> tuple[float, float]:
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        alt = get_altitude(
            self.metadata["latitude"], self.metadata["longitude"], timestamp
        )
        azi = get_azimuth(
            self.metadata["latitude"], self.metadata["longitude"], timestamp
        )
        return azi, alt

    def remove_sun_fisheye(self, img: np.ndarray, timestamp: datetime) -> np.ndarray:
        azimuth, altitude = self.get_sun_position(timestamp)

        if altitude <= 0:
            return img

        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        img_radius = min(h, w) // 2

        # Convert solar altitude to a radial distance.
        zenith_angle = 90.0 - altitude
        r_normalized = zenith_angle / (self.lens_fov / 2.0)
        r_pixels = r_normalized * img_radius

        # Rotate by the camera north offset.
        theta_deg = -(azimuth - self.camera_north_offset) + 90
        theta_rad = np.radians(theta_deg)

        # Convert polar coordinates to pixel coordinates.
        sun_x = int(cx + r_pixels * np.cos(theta_rad))
        sun_y = int(cy - r_pixels * np.sin(theta_rad))

        cv.circle(img, (sun_x, sun_y), self.sun_mask_radius, (0, 0, 0), -1)
        return img

    def fisheye_to_equirectangular(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]

        if self.map_x is None or self.cached_input_shape != (h, w):
            self.cached_input_shape = (h, w)
            out_h = int(h / 4)
            out_w = h

            # Build the output spherical grid.
            x = np.linspace(-np.pi, np.pi, out_w).astype(np.float32)
            y = np.linspace(np.pi / 2, 0, out_h).astype(np.float32)
            x_grid, y_grid = np.meshgrid(x, y)

            # Convert spherical coordinates to Cartesian.
            X = np.cos(y_grid) * np.cos(x_grid)
            Y = np.cos(y_grid) * np.sin(x_grid)
            Z = np.sin(y_grid)

            # Project onto the fisheye plane.
            theta = np.arctan2(np.sqrt(X**2 + Y**2), Z)
            phi = np.arctan2(Y, X)

            # Scale to image coordinates.
            r = theta / (np.radians(self.lens_fov) / 2)

            self.map_x = ((0.5 + r * np.cos(phi) * 0.5) * w).astype(np.float32)
            self.map_y = ((0.5 + r * np.sin(phi) * 0.5) * h).astype(np.float32)

        return cv.remap(
            img,
            self.map_x,
            self.map_y,
            interpolation=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0,
        )

    # Creates a binary equirectangular mask from a fisheye mask or a shape tuple.
    # Takes either an ndarray fisheye mask or an (h, w) shape to generate a full-sky mask.
    # Returns a binary uint8 array in equirectangular space.
    def create_equirectangular_mask(
        self,
        mask_source: np.ndarray | tuple[int, int],
        timestamp: datetime | None = None,
    ) -> np.ndarray:
        if isinstance(mask_source, tuple):
            fisheye_mask = np.ones(mask_source, dtype=np.uint8) * 255
        else:
            fisheye_mask = mask_source.copy()
            if fisheye_mask.ndim == 3:
                fisheye_mask = cv.cvtColor(fisheye_mask, cv.COLOR_RGB2GRAY)

        if timestamp is not None:
            fisheye_mask = self.remove_sun_fisheye(fisheye_mask, timestamp)

        mask_equi = self.fisheye_to_equirectangular(fisheye_mask)

        return (mask_equi > 127).astype(np.uint8)

    def save_clear_sky_debug(
        self,
        src_path: str | Path | None,
        rbr_norm: np.ndarray, 
        blur: np.ndarray,
        otsu_mask: np.ndarray | None
        ) -> None:
        if not self.debug or self.debug_dir is None or src_path is None:
            return
        dbg = self.debug_dir / Path(src_path).stem
        dbg.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(dbg / '08_rbr_norm.jpg'), rbr_norm)
        cv.imwrite(str(dbg / '09_rbr_blur.jpg'), blur)
        if otsu_mask is not None:
            cv.imwrite(str(dbg / '10_otsu_mask.jpg'), otsu_mask)

    # Returns True if the sky is clear or too dark.
    # Uses red-blue ratio segmentation followed by Otsu thresholding.
    # Takes the equirectangular image, binary valid-area mask, and coverage threshold.
    def is_sky_clear(
        self,
        img: np.ndarray,
        valid_area_mask: np.ndarray,
        coverage_threshold: float = 0.15,
        src_path: str | Path | None = None,
    ) -> bool:
        # Compute the red-blue ratio.
        red = img[:, :, 0].astype(float)
        blue = img[:, :, 2].astype(float)
        rbr = red / (blue + 1e-6)

        rbr_norm = np.clip(rbr * 100, 0, 255).astype(np.uint8)
        blur = cv.GaussianBlur(rbr_norm, (5, 5), 0)

        # Avoid Otsu on near-uniform skies.
        valid_blur = blur[valid_area_mask == 1]
        min_rbr_std = 8
        if np.std(valid_blur) < min_rbr_std:
            self._save_clear_sky_debug(src_path, rbr_norm, blur, None)
            return True

        if len(valid_blur) > 0:
            valid_pixels_2d = valid_blur.reshape(-1, 1)
            ret, _ = cv.threshold(valid_pixels_2d, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        else:
            ret = 0

        otsu_mask = np.zeros_like(blur)
        otsu_mask[blur > ret] = 255

        # Reject weak separations.
        min_physical_threshold = 45
        if ret < min_physical_threshold:
            self._save_clear_sky_debug(src_path, rbr_norm, blur, otsu_mask)
            return True

        cloud_pixels = (otsu_mask == 255) & (valid_area_mask == 1)
        total_valid_pixels = np.sum(valid_area_mask)
        if total_valid_pixels == 0:
            return True

        cloud_cover_percentage = np.sum(cloud_pixels) / total_valid_pixels
        self.save_clear_sky_debug(src_path, rbr_norm, blur, otsu_mask)

        return cloud_cover_percentage < coverage_threshold

    def crop_bottom(self, img: np.ndarray, crop_ratio: float = 0.135) -> np.ndarray:
        h = img.shape[0]
        crop_height = int(h * crop_ratio)
        return img[: h - crop_height, :]

def main() -> None:
    preprocessor = AllSkyPreprocessor(
        PreprocessorConfig(
            metadata_path='../data/metadata/FIT_station.yaml',
            mask_path='../data/masks/FIT_mask.png',
            camera_north_offset=-60,
            lens_fov=180,
            sun_mask_radius=150,
            skip_clear_sky=True,
            mirror=True,
            flip=False,
            crop_bottom_part=True,
            min_sun_elevation=0,
            debug=True,
        )
    )
    # Example usage on one image.
    img = preprocessor.process('20260423103130.webp')

    if img is not None:
        output_bgr = cv.cvtColor(img, cv.COLOR_RGB2BGR)
        cv.imwrite('20260423103130_prep.jpg', output_bgr)
        print('Processed image saved.')

if __name__ == '__main__':
    main()
