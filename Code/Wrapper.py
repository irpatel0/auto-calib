import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.optimize as sc

import Helper


def loadViews(folder):
    views = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(path))
        if img is None:
            print(f"Skipping {path.name}. Could not read image.", file=sys.stderr)
            continue
        if min(img.shape[:2]) < 16:
            print(f"Skipping {path.name}. Image is too small.", file=sys.stderr)
            continue
        corners = Helper.getImageCoords(img)
        if corners is None:
            print(f"Skipping {path.name}. Could not find all 54 corners.", file=sys.stderr)
            continue
        if views and img.shape != views[0][0].shape:
            raise ValueError("All calibration images must have the same dimensions.")
        views.append((img, corners))

    if len(views) < 3:
        raise ValueError(f"Found {len(views)} usable images. Provide at least 3 different checkerboard views.")
    return zip(*views)


def calibrate(imageCornerSet):
    # Map the calibration target to each image plane.
    Hs = [Helper.computeHomography(corners) for corners in imageCornerSet]
    b = Helper.computeB(Hs)
    with np.errstate(divide="raise", invalid="raise"):
        K = Helper.computeK(b)
        extrinsics = [Helper.computeExtrinsics(K, H) for H in Hs]

    # Refine the intrinsics and radial distortion with the extrinsics held fixed.
    params = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0]
    results = sc.least_squares(
        Helper.computeGeometricError, params, args=(imageCornerSet, extrinsics)
    )
    if not results.success:
        raise ValueError(results.message)

    fx, fy, cx, cy, k1, k2 = results.x
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    k_coeffs = np.array([k1, k2, 0, 0, 0])

    squared_errors = results.fun.reshape(-1, 2) ** 2
    print(f"RMS error per coordinate: {np.sqrt(squared_errors.mean()):.4f} pixels")
    print(f"RMS error per corner: {np.sqrt(squared_errors.sum(axis=1).mean()):.4f} pixels")
    print(f"f_x: {fx:.0f}, f_y: {fy:.0f}, c_x: {cx:.0f}, c_y: {cy:.0f}, "
          f"k_1: {k1:.4f}, k_2: {k2:.4f}")
    return K, k_coeffs, extrinsics


def main():
    parser = argparse.ArgumentParser(description="Calibrate a camera using a 10x7 checkerboard.")
    parser.add_argument("--imagesFolder", type=Path, default=Path("Calibration_Imgs"),
                        help="Folder with calibration images (default: Calibration_Imgs)")
    folder = parser.parse_args().imagesFolder
    if not folder.is_dir():
        parser.error(f"Image folder does not exist or is not a directory: {folder}")

    try:
        images, corners = loadViews(folder)
        K, k_coeffs, extrinsics = calibrate(corners)
        output = Path("Results")
        output.mkdir(exist_ok=True)
        for index, (img, points, pose) in enumerate(zip(images, corners, extrinsics), 1):
            rectified = cv2.undistort(img, K, k_coeffs)
            marked = Helper.Estimate2DPoint(rectified, K, points, pose)
            path = output / f"Calibration_Photo_{index}.jpg"
            if not cv2.imwrite(str(path), marked):
                raise OSError(f"Could not save {path}")
        print(f"Saved {len(images)} images in {output}.")
    except (FloatingPointError, np.linalg.LinAlgError):
        parser.error("Could not estimate camera parameters. Use different checkerboard orientations.")
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
