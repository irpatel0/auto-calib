import cv2
import numpy as np

globalPoints = [(y, x) for y in range(9) for x in range(6)]
M = np.array([[y, x, 1] for y, x in globalPoints])


def getImageCoords(img):

    #cornerCoords is in col, row
    success, cornerCoords = cv2.findChessboardCorners(img, (6, 9))

    return cornerCoords if success else None



def computeHomography(imageCorners):
    # We want Ah = 0
    # Each of the 54 matches gives us two equations for the nine entries of H.
    A = []
    index = 0
    for corner in imageCorners:
        a_x, a_y = globalPoints[index]
        b_x, b_y = corner[0]
        A.append([a_x, a_y, 1, 0, 0, 0, -a_x * b_x, -a_y * b_x, -b_x])
        A.append([0, 0, 0, a_x, a_y, 1, -a_x * b_y, -a_y * b_y, -b_y])
        index+=1

    # We then perform SVD on our equations
    # The last vector of Vh is the one that makes Ah the closest to 0
    U, S, Vh = np.linalg.svd(np.asarray(A))
    H = Vh[-1].reshape(3, 3)
    H = H / H[2, 2]

    return H

def createV(H, i, j):
    return np.array(
        [
            H[0, i] * H[0, j],
            H[0, i] * H[1, j] + H[1, i] * H[0, j],
            H[1, i] * H[1, j],
            H[2, i] * H[0, j] + H[0, i] * H[2, j],
            H[2, i] * H[1, j] + H[1, i] * H[2, j],
            H[2, i] * H[2, j]
        ]
    )

def computeB(homographies):

    V = []
    for H in homographies:

        v12 = createV(H, 0, 1)
        v11 = createV(H, 0, 0)
        v22 = createV(H, 1, 1)

        V.append(v12)
        V.append(v11-v22)

    if np.linalg.matrix_rank(V) < 5:
        raise ValueError("Use at least 3 different checkerboard orientations.")
    U, S, Vh = np.linalg.svd(np.asarray(V))
    b = Vh[-1]

    if b[0] < 0:
        b = -b

    return b

def computeK(b):

    B11, B12, B22, B13, B23, B33 = b

    v_0 = (B12 * B13 - B11 * B23)/(B11 * B22 - B12**2)
    lambd = B33 - (B13**2 + v_0 * (B12*B13 - B11*B23))/B11
    alpha = np.sqrt(lambd/B11)
    beta = np.sqrt(lambd * B11 / (B11 * B22 - B12**2))
    gamma = -B12 * alpha**2 * beta / lambd
    u_0 = gamma * v_0 / beta - B13 * alpha**2 / lambd

    return np.array(
        [[alpha, gamma, u_0],
         [0, beta, v_0],
         [0, 0, 1]]
    )

def computeExtrinsics(K, H):

    lambd = 1 / np.linalg.norm(np.dot(np.linalg.inv(K), H[:, 0]))

    r1 = (np.dot(np.linalg.inv(K), H[:, 0])) * lambd
    r2 = (np.dot(np.linalg.inv(K), H[:, 1])) * lambd
    t = (np.dot(np.linalg.inv(K), H[:, 2])) * lambd

    return np.column_stack((r1, r2, t))


def computeGeometricError(params, cornerSet, extrinsics):

    f_x, f_y, c_x, c_y, k1, k2 = params

    K = np.array(
        [[f_x, 0, c_x],
         [0, f_y, c_y],
         [0, 0, 1]]
    )

    res = []
    for idx in range(len(cornerSet)):
        cornerIdx = 0
        for corner in cornerSet[idx]:
            u, v, s = np.dot(np.dot(K, extrinsics[idx]), np.transpose(M[cornerIdx]))
            u, v = (u/s, v/s)

            x = (u-c_x) / f_x
            y = (v-c_y) / f_y

            u_pred = u + (u-c_x) * (k1 * (x**2 + y**2) + k2 * (x**2 + y**2)**2)
            v_pred = v + (v-c_y) * (k1 * (x**2 + y**2) + k2 * (x**2 + y**2)**2)

            res.append(corner[0][0] - u_pred)
            res.append(corner[0][1] - v_pred)

            cornerIdx+=1

    return np.array(res)

def Estimate2DPoint(img, K, corners, extrinsic):

    cornerIdx = 0
    for corner in corners:
        u, v, s = np.dot(np.dot(K, extrinsic), np.transpose(M[cornerIdx]))
        u, v = (u/s, v/s)

        cv2.circle(img, (int(round(u)), int(round(v))), 10, (0, 255, 0), -1)

        cornerIdx+=1

    return img
