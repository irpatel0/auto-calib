import numpy as np
import cv2
import scipy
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

    


if __name__ == "__main__":
    main()