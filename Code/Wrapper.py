import numpy as np
import cv2
import argparse
import scipy.optimize as sc
import Helper
import os


def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--imagesFolder', default='Calibration_Imgs', help='Folder with calibration images, Default:Calibration_Imgs')
    Args = Parser.parse_args()

    image_folder = Args.imagesFolder


    #For each image get the H that goes from world plane to image plane
    Hs = []

    filenames = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]
    images = [cv2.imread(os.path.join(image_folder, f)) for f in filenames]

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

    results = sc.least_squares(
        Helper.computeGeometricError,
        params,
        args=(imageCornerSet, extrinsics)
    )

    #Avg pixel error
    RMS_error = np.sqrt(2 * results.cost / len(results.fun))
    print(f"RMS Error: {RMS_error:.4f} pixels")

    refined_params = results.x
    print(f"f_x: {refined_params[0]:.0f}, f_y: {refined_params[1]:.0f}, c_x: {refined_params[2]:.0f}, c_y: {refined_params[3]:.0f}, k_1: {refined_params[4]:.4f}, k_2: {refined_params[5]:.4f}")

    #Contruct refined K
    K = np.array(
        [[refined_params[0], 0, refined_params[2]],
         [0, refined_params[1], refined_params[3]],
         [0, 0, 1]])
    
    k_coeffs = np.array([refined_params[4], refined_params[5], 0, 0, 0])
    
    #Undistort each image and reproject the corners onto the rectified image
    markIdx = 0
    for img in images:
        undistorted_img = cv2.undistort(img, K, k_coeffs)
        markedImg = Helper.Estimate2DPoint(undistorted_img, 
                                           K,
                                           imageCornerSet[markIdx], 
                                           extrinsics[markIdx])
        cv2.imwrite(f"Results/Calibration_Photo_{markIdx+1}.jpg", markedImg)
        markIdx+=1

if __name__ == "__main__":
    main()
