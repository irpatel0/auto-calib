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

    for img in images:
        imageCorners = Helper.getImageCoords(img)
        H = Helper.computeHomography(imageCorners)
        Hs.append(H)

    #Use Hs to solve for B
    b = Helper.computeB(Hs)

    #Use B to get A
    K = Helper.computeK(b)

    print(K)

    #Fine tune A with scipy

    
    pass

if __name__ == "__main__":
    main()