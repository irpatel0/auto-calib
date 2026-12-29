# AutoCalib

The goal of this program is to automatically perform calibration on a camera to find its intrinsic parameters and the radial distortion coefficients. The implemented method follows the procedure outlined by Zhengyou Zhang, which utilizes a calibration target.

This implementation uses a 10x7 checkerboard calibration target, where 13 images of the checkerboard are taken using a Google Pixel XL camera from various positions and orientations. The calibration target remains on the same plane across each image.

This project was completed for Homework 1: AutoCalib of CS549 - Computer Vision at Worcester Polytechnic Institute

## Results and Evaluation

| Original calibration image | Reprojected corners on the rectified image |
| :---: | :---: |
| ![Checkerboard photographed using a Google Pixel XL](assets/original.jpg) | ![The 54 reprojected corners marked in green](assets/reprojected.jpg) |

The estimated camera intrinsics and radial distortion coefficients for the 1512x2688 images are given below.

| Parameter | Estimated value |
| --- | ---: |
| Focal length ($f_x$, $f_y$) | (2041, 2028) pixels |
| Principal point ($c_x$, $c_y$) | (762, 1365) pixels |
| Radial distortion coefficients ($k_1$, $k_2$) | (0.0649, −0.3422) |

The root mean square reprojection error on the 13 images was 0.6608 pixels per coordinate, or 0.9345 pixels per corner. The [report](report.pdf) gives the error per coordinate and lists $c_x$ as 761 pixels. The program prints 762 pixels when rounded to the nearest pixel.

## Camera Calibration

The steps for estimating the camera intrinsics and distortion coefficients are as follows:

1. Approximate the camera intrinsic matrix.
2. Approximate the camera extrinsics for each calibration image.
3. Approximate the camera distortion.
4. Refine the approximations via geometric error minimization.

To obtain the homography for each image, the pixel coordinates of the inner corners of the 10x7 checkerboard are computed, yielding 54 points per image. Each point is assigned a world coordinate, with the top-left inner corner of the board at (0, 0) and the bottom-right at (8, 5). Using the point correspondences, the homography matrix $H$ is then computed using direct linear transform and singular value decomposition.

The homographies are used to approximate the camera intrinsic matrix $K$ and the extrinsics for each image. For the Google Pixel XL phone being calibrated, we can assume minimal lens distortion, so we can set $k_1 = 0$ and $k_2 = 0$ as an initial approximation.

The parameters are optimized using the SciPy optimization function, with the earlier approximations used as an initial guess. The extrinsics are held fixed while refining $f_x$, $f_y$, $c_x$, $c_y$, $k_1$, and $k_2$.

The derivation and the reprojected corners for all 13 images are included in the [report](report.pdf).

## Installation

```bash
git clone https://github.com/irpatel0/AutoCalib.git
cd AutoCalib
python -m pip install -r requirements.txt
```

## Usage

The calibration images are not included in the repository. Take at least 3 images of a 10x7 checkerboard (9x6 inner corners) from different orientations using the same camera and resolution. All 54 inner corners should be visible in each image.

Place the images in the `Calibration_Imgs` directory and run the following command from the root of the repository:

```bash
python Code/Wrapper.py
```

To use a different directory, specify the path to the images:

```bash
python Code/Wrapper.py --imagesFolder "path/to/images"
```

The program reads JPG, JPEG and PNG images in filename order and skips images that cannot be read or where all 54 corners could not be found.

The estimated parameters and reprojection errors are printed to the terminal. The calibration images will be rectified and the corners will be reprojected onto the image. The marked images are placed in the `Results` directory as `Calibration_Photo_1.jpg`, `Calibration_Photo_2.jpg`, etc. Running the program again overwrites images with the same filenames.
