import numpy as np
import cv2
import scipy.optimize as sc
import Helper
import os


def main():

    #For each image get the H that goes from world coords to image coords
    Hs = []

    filenames = [f for f in os.listdir("Calibration_Imgs") if f.endswith(".jpg")]
    images = [cv2.imread(os.path.join("Calibration_Imgs", f)) for f in filenames]

    #We want to pair each images corners & H together for use during optimization
    imageCornerSet = []

    for img in images:
        imageCorners = Helper.getImageCoords(img)
        H = Helper.computeHomography(imageCorners)
        Hs.append(H)
        imageCornerSet.append(imageCorners)

    #Use Hs to solve for B
    b = Helper.computeB(Hs)

    #Use B to get K
    K = Helper.computeK(b)
    
    #Get the extrinsics for each photo using K
    extrinsics = []

    for H in Hs:
        Rt = Helper.computeExtrinsics(K, H)
        extrinsics.append(Rt)

    #Fine tune A with scipy
    f_x = K[0, 0]
    f_y = K[1, 1]
    c_x = K[0, 2]
    c_y = K[1, 2]

    params = np.array([f_x, f_y, c_x, c_y, 0, 0])

    refined_params = sc.least_squares(
        Helper.computeGeometricError,
        params,
        args=(imageCornerSet, extrinsics)
    )

    print(params)
    print(refined_params.x)

    print(np.sum(Helper.computeGeometricError(params, imageCornerSet, extrinsics)))
    print(np.sum(Helper.computeGeometricError(refined_params.x, imageCornerSet, extrinsics)))




if __name__ == "__main__":
    main()

#a