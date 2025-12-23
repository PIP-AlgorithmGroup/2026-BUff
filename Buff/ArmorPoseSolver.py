import cv2 as cv
import numpy as np
import math


class ArmorPoseSolver():
    def __init__(self, img_pts):
        self.img_pts = img_pts
        self.cameraMatrix = np.array([
            [1.90365369e+03, 0, 7.92724029e+02], 
            [0, 1.90699772e+03, 6.09222465e+02], 
            [0, 0, 1]], dtype = np.float32)
        self.distCoeffs = np.array(
            [-0.06353128, 0.21660403, 0.00581459, 0.00091639, -0.09228748], dtype = np.float32)

    def _order_point_(self, pst):
        rect = np.zeros((4, 2), dtype = "float32")
        s = pst.sum(axis = 1)
        rect[0] = pst[np.argmin(s)]
        rect[2] = pst[np.argmax(s)]
        diff = np.diff(pst)
        rect[3] = pst[np.argmax(diff)]
        rect[1] = pst[np.argmin(diff)]

        return rect
    
    def posesolver(self):
        obj_pts = np.array([
            [-7.034, -6.451, 0],
            [7.034, -6.451, 0],
            [7.034, 6.451, 0],
            [-7.034, 6.451, 0]
        ], dtype = np.float32)

        success, rvec, tvec = cv.solvePnP(
            obj_pts, 
            self.img_pts, 
            self.cameraMatrix, 
            self.distCoeffs, 
            flags=cv.SOLVEPNP_IPPE
        )
        yaw = np.arctan(abs(tvec[0][0])/abs(tvec[2][0]))
        pitch = np.arctan(abs(tvec[1][0])/abs(tvec[2][0]))
        

        return yaw, pitch




    





   
    





   
