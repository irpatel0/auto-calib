# AutoCalib

This program estimates the camera intrinsics and distortion coefficients using a calibration target.
A calibration target (checkerboard) is placed on the ground and imaged from various orientations and positions.
The program will output the estimated parameters.

### Usage

Open the irpatel_hw1 directory and run the following command:

```
python Code/Wrapper.py --imagesFolder [path_to_images]
```

The calibration images will be rectified and the corners will be reprojected onto the image. The marked images are placed in the Results directory