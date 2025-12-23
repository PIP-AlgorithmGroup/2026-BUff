"""
opencv-python: 4.11.0
numpy: 1.24.3
"""

import cv2 as cv
import numpy as np


class ArmorDetector:
    def __init__(self, imgArg = None, lightArg = None, armorArg = None):

        if imgArg is None:
            imgArg = {"resolution": (0, 0)}

        if lightArg is None:
            lightArg = {"grayThresh": 0,
                        "areaRatioThresh": (0, 0),
                        "ratioThresh": (0, 0),
                        "angleThresh": (0, 0)}

        if armorArg is None:
            armorArg = {"angleThresh": (0, 0),
                        "ratioThresh": (0, 0),
                        "armorLightEdgeRatio": 0,
                        "adjacentArmorThresh": 0,
                        "datasetWidth": 0,
                        "transformedImgThresh": 0}

        self.resolution_x = imgArg["resolution"][0]
        self.resolution_y = imgArg["resolution"][1]

        self.grayThresh = lightArg["grayThresh"]

        self.lightArea_low = lightArg["areaRatioThresh"][0] * imgArg["resolution"][0] * imgArg["resolution"][1]
        self.lightArea_high = lightArg["areaRatioThresh"][1] * imgArg["resolution"][0] * imgArg["resolution"][1]

        self.lightRatio_low = lightArg["ratioThresh"][0]
        self.lightRatio_high = lightArg["ratioThresh"][1]

        self.lightAngle_low = lightArg["angleThresh"][0]
        self.lightAngle_high = lightArg["angleThresh"][1]

        self.armorLightEdgeRatio = armorArg["armorLightEdgeRatio"]

        self.armorAngle_low = armorArg["angleThresh"][0]
        self.armorAngle_high = armorArg["angleThresh"][1]

        self.armorRatio_low = armorArg["ratioThresh"][0]
        self.armorRatio_high = armorArg["ratioThresh"][1]

        self.adjacentArmorThresh = armorArg["adjacentArmorThresh"]

        self.datasetWidth = armorArg["datasetWidth"]
        self.transformedImgThresh = armorArg["transformedImgThresh"]



        # cv.namedWindow("trackbar")
        # cv.createTrackbar("grayThreshold", "trackbar", self.grayThresh, 255, self.__adjustGrayThresh)
        # cv.createTrackbar("areaThreshold", "trackbar", self.areaThresh, 1000, self.__adjustAreaThresh)

    def __adjustGrayThresh(self, value):
        self.grayThresh = value

    def __adjustAreaThresh(self, value):
        self.areaThresh = value

    def __orderPoints(self, box):

        box = np.array((box[0][0], box[1][0], box[2][0], box[3][0]))
        newBox = np.zeros((4, 2), dtype=np.float32)

        s = box.sum(axis=1)  # [x1+y1, x2+y2, x3+y3, x4+y4], axis=1是按行，axis=0是按列
        d = np.diff(box, axis=1)  # [y1-x1, y2-x2, y3-x3, y4-x4]

        #按照左上-》右上-》右下-》左下排序
        newBox[0] = box[np.argmin(s)]
        newBox[2] = box[np.argmax(s)]
        newBox[1] = box[np.argmin(d)]
        newBox[3] = box[np.argmax(d)]

        return newBox

    def __orderLightPair(self, lightPair):
        """
        将匹配好的灯条进行左右排序，使得左侧灯条在前，右侧在后
        :param lightPair:
        :return: lightPair(new)
        """
        newLightPair = [None, None]
        center1, width1, height1, angle1, ratio1, box1 = lightPair[0]
        center2, width2, height2, angle2, ratio2, box2 = lightPair[1]
        if center1[0] > center2[0]:
           newLightPair[0] = lightPair[1]
           newLightPair[1] = lightPair[0]
        else:
            newLightPair = lightPair

        return newLightPair

    def __testArea(self, img, contours):
        """
        调试：用于查看轮廓面积
        :param img:
        :param contours:
        :return:
        """
        for contour in contours:
            area = cv.contourArea(contour)
            cv.drawContours(img, [contour], -1, color=(0, 0, 255), thickness=3)
            cv.putText(img, str(int(area)), contour[0][0], cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))

    def __showLightsInfo(self, img, lightsInfo):
        """
        调试：用于查看灯条基本信息
        :param img:
        :param lightsInfo:
        :return: none
        """
        for center, width, height, angle, ratio, box in lightsInfo:
            texts = ["height = " + str(round(height, 2)),
                     "width = " + str(round(width, 2)),
                     "angle = " + str(round(angle, 2)),
                     "ratio = " + str(round(ratio, 2)),
                     "center = " + str((int(center[0]), int(center[1])))]
            y_start = box[0][1]
            line_height = self.resolution_y * 0.02
            for idx, text in enumerate(texts):
                y = y_start + idx * line_height
                cv.putText(img, texts[idx], (int(box[0][0]), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))

            for idx, point in enumerate(box):
                cv.putText(img, str(idx + 1), point.astype(np.int32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0))

            cv.drawContours(img, [box.astype(np.int32)], -1, color=(0, 0, 255), thickness=3)

    def __showArmorInfo(self, img, armorsInfos):
        """
        调试：用于查看装甲板基本信息
        :param img:
        :param armorsInfos:
        :return: none
        """
        for armor in armorsInfos:
            armor = armor[0]
            height = armor["height"]
            width = armor["width"]
            ratio = height / width
            angle = armor["angleBetweenLights"]
            box = armor["box"]
            texts = ["height = " + str(round(height, 2)),
                     "width = " + str(round(width, 2)),
                     "angle = " + str(round(angle, 2)),
                     "ratio = " + str(round(ratio, 2))]
            y_start = box[1][1]
            line_height = self.resolution_y * 0.02
            # for idx, text in enumerate(texts):
            #     y = y_start + idx * line_height
            #     cv.putText(img, texts[idx], (int(box[1][0]), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))
            #
            # for idx, point in enumerate(box):
            #     cv.putText(img, str(idx + 1), point.astype(np.int32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0))

            box = np.array(box, dtype=np.float32).reshape(4, 1, 2)

            cv.drawContours(img, [box.astype(np.int32)], -1, color=(0, 0, 255), thickness=3)

    def findLight(self, img):
        """
        用于识别灯条
        :param img:
        :return: grayscale_img, binary_img,
                 lights_Information -> [[center, width, height, angle, ratio, box], ... ]
        """

        #二值化图片与形态学变换
        B, G, R = cv.split(img)
        #####可以加一个if判断用来判断蓝红谁减谁
        grayImg = B
        ret, binImg = cv.threshold(grayImg, self.grayThresh, 255, cv.THRESH_BINARY)
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
        openedImg = cv.morphologyEx(binImg, cv.MORPH_OPEN, kernel)
        # self.__testArea(img, contours)

        #去掉噪点并拟合轮廓最小矩形
        contours, hierarchy = cv.findContours(openedImg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv.contourArea, reverse=True)
        rectsAndBoxes = []
        for contour in contours:
            area = cv.contourArea(contour)
            if self.lightArea_low <= area <= self.lightArea_high:
                rect = cv.minAreaRect(contour)
                box = cv.boxPoints(rect)
                box = box.reshape((-1, 1, 2)).astype(np.float32)          ####左下→左上→右上→右下
                rectsAndBoxes.append((rect, box))
            else: continue

        #根据矩形长宽比与倾斜角度筛选灯条
        lightsInfos = []         #[[center, width, height, angle, ratio, box], ...]
        for rect, box in rectsAndBoxes:
            center = rect[0]
            box = self.__orderPoints(box)
            width1 = np.linalg.norm(np.subtract(box[1][0], box[0][0]))
            width2 = np.linalg.norm(np.subtract(box[2][0], box[3][0]))
            height1 = np.linalg.norm(np.subtract(box[3][1], box[0][1]))
            height2 = np.linalg.norm(np.subtract(box[2][1], box[1][1]))
            width = max(width1,  width2)
            height = max(height1, height2)
            ratio = height / width
            defaultWidth, defaultHeight = rect[1]
            angle = rect[2]

            if defaultHeight < defaultWidth:
                angle = 90 - angle
            else: pass

            if self.lightAngle_low <= angle <= self.lightAngle_high:
                if self.lightRatio_low <= ratio <= self.lightRatio_high:
                    lightsInfos.append([center, width, height, angle, ratio, box])
                    cv.drawContours(img, [box.astype(np.int32)], -1, color=(0, 0, 255), thickness=3)
                else:   continue
            else:   continue

        #显示灯条信息
        # self.__showLightsInfo(img, lightsInfos)
        return grayImg, binImg, lightsInfos

    def findArmor(self, img):
        """
        将灯条匹配为装甲板，并获得装甲板坐标与装甲板中心图片
        :param img:
        :return: 二值化图片、装甲板图片
                 装甲板坐标 -> np.array([np.array(x, y), dtype=np.float32], ..., ..., ..., dtype=np.float32))
        """

        #列出所有可能的灯条组合为候选装甲板
        grayImg, binImg, lightsInfos = self.findLight(img)
        lightsPairs = []
        for idx, lightInfo1 in enumerate(lightsInfos):
            if idx != len(lightsInfos) - 1:
                for i, lightInfo2 in enumerate(lightsInfos[idx + 1 : ]):
                    lightsPairs.append([lightInfo1, lightInfo2])

        #筛选候选装甲板，得到最终装甲板
        armorsInfos = []
        i = 0
        for lightPair in lightsPairs:

            #重新灯条左右排序并解包灯条信息
            lightPair = self.__orderLightPair(lightPair)
            center1, width1, height1, angle1, ratio1, box1 = lightPair[0]
            center2, width2, height2, angle2, ratio2, box2 = lightPair[1]

            # 计算候选装甲板四点坐标：(向量真白学了我服了)
            leftVec = (1 + self.armorLightEdgeRatio) * np.subtract(box1[1], box1[2])
            point0 = box1[2] + leftVec
            point3 = box1[1] - leftVec
            rightVec = (1 + self.armorLightEdgeRatio) * np.subtract(box2[0], box2[3])
            point1 = box2[3] + rightVec
            point2 = box2[0] - rightVec
            largeRect = [point0, point1, point2, point3]

            # 计算候选装甲板的灯条平行度：利用2个灯条中心点所组成向量与左侧灯条内测竖直边向量，计算向量夹角（锐角）
            horizentalVector = np.subtract(center1, center2)
            verticalVector = np.subtract(box1[1], box1[2])
            dot = np.dot(horizentalVector, verticalVector)
            hrzNorm = np.linalg.norm(horizentalVector)
            vtcNorm = np.linalg.norm(verticalVector)
            if hrzNorm != 0 and vtcNorm != 0:
                angleBetweenLights = np.arccos(dot/(hrzNorm * vtcNorm))
                angleBetweenLights = np.degrees(angleBetweenLights)
            else:
                angleBetweenLights = 0

            # 筛选最终装甲板：通过限制平行度与装甲板长宽比进行筛选
            # 获取装甲板中心图片与装甲板四点坐标
            # 并打包装甲板基本信息
            newWidth1 = np.linalg.norm(np.subtract(largeRect[0], largeRect[1]))
            newWidth2 = np.linalg.norm(np.subtract(largeRect[2], largeRect[3]))
            newHeight1 = np.linalg.norm(np.subtract(largeRect[1], largeRect[2]))
            newHeight2 = np.linalg.norm(np.subtract(largeRect[3], largeRect[0]))
            width = (newWidth1 + newWidth2) / 2
            height = (newHeight1 + newHeight2) / 2
            ratio = height / width
            angle = angleBetweenLights

            if self.armorAngle_low <= abs(angle - 90) <= self.armorAngle_high:
                if self.armorRatio_low <= ratio <= self.armorRatio_high:
                    src_pts = np.array(largeRect,  dtype = "float32")
                    dst_pts = np.array([(0, 0), (self.datasetWidth , 0), (self.datasetWidth , self.datasetWidth ), (0, self.datasetWidth )],  dtype = "float32")
                    M = cv.getPerspectiveTransform(src_pts, dst_pts)
                    transformed_image = cv.warpPerspective(grayImg, M, (self.datasetWidth , self.datasetWidth ))
                    ret, transformed_image  = cv.threshold(transformed_image, self.transformedImgThresh, 255, cv.THRESH_BINARY)
                    armor = {
                                "lightPair": {'leftLight': lightPair[0], 'rightLight': lightPair[1]},
                                "angleBetweenLights": angleBetweenLights,
                                "width": width,
                                "height": height,
                                "box": largeRect,
                                "frame": transformed_image
                            },
                    armorsInfos.append(armor)       #把字典append时，会自动在字典外侧加上一对圆括号，成为元组
                else: continue
            else: continue

            # 补充筛选：筛选掉车在转向时相邻装甲板间极易出现并被误识别的伪装甲板
        if len(armorsInfos) >= 2:
            for idx, armor1 in enumerate(armorsInfos):
                for armor2 in armorsInfos[idx + 1: ]:
                    xAxis1 = armor1[0]["box"][0][0]
                    xAxis2 = armor2[0]["box"][0][0]
                    if xAxis1 < xAxis2:
                        leftArmor = armor1[0]
                        rightArmor = armor2[0]
                    else:
                        leftArmor = armor2[0]
                        rightArmor = armor1[0]
                    oneArmorWidth = (leftArmor["width"] + rightArmor["width"]) / 2
                    twoArmorWidth = np.linalg.norm(np.subtract(leftArmor["lightPair"]["leftLight"][0] , rightArmor["lightPair"]["leftLight"][0]))

                    # cv.putText(img, "one width: " + str(oneArmorWidth), (800, 20), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255))
                    # cv.putText(img, "two width: " + str(twoArmorWidth), (800, 80), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255))
                    # cv.putText(img, "diff: " + str(abs(twoArmorWidth - (oneArmorWidth + oneArmorWidth)) / oneArmorWidth), (800, 140), cv.FONT_HERSHEY_SIMPLEX, 1,(0, 0, 255))

                    isAdjacentArmor = abs(twoArmorWidth - (oneArmorWidth + oneArmorWidth)) / oneArmorWidth < self.adjacentArmorThresh
                    if isAdjacentArmor:
                        adjacentArmors = [(leftArmor, leftArmor["height"] / leftArmor["width"]), (rightArmor, rightArmor["height"] / rightArmor["width"])]
                        adjacentArmors = sorted(adjacentArmors, key=lambda x: x[1], reverse=False)       #True从大到小，False从小到大
                        falseArmor = (adjacentArmors[0][0],)            # 注意末尾的逗号表示这是一个元组
                        index = armorsInfos.index(falseArmor)
                        armorsInfos.pop(index)
                    else:
                        pass

            # 显示装甲板基本信息
        self.__showArmorInfo(img, armorsInfos)

            # 仅将装甲板中心图片与四点坐标作为返回值
        armorImgs = []
        armorBoxes = []
        if len(armorsInfos) >= 2:
            for idx, armor in enumerate(armorsInfos):
                armorImgs.append(armor[0]["frame"])
                armorBoxes.append(np.array(armor[0]["box"]))
        else:
            # print(armorsInfos[0])
            try:
                armorImgs.append(armorsInfos[0][0]["frame"])        #至于为啥是两层呢。。因为外面先有一层列表，再有的一层元组 eg：[({})]
                armorBoxes.append(np.array(armorsInfos[0][0]["box"]))            #[img1, img2] or [img], box同理
            except IndexError:
                pass

        return binImg, armorImgs, armorBoxes


class ArmorPoseSolver():
    def __init__(self):

        self.objPts = np.array([[-7.034, -6.451, 0],
                                       [7.034, -6.451, 0],
                                       [7.034, 6.451, 0],
                                       [-7.034, 6.451, 0]], dtype=np.float32)

        self.cameraMatrix = np.array([[1.90365369e+03, 0, 7.92724029e+02], [0, 1.90699772e+03, 6.09222465e+02],
                                             [0, 0, 1]], dtype=np.float32)

        self.distCoeffs = np.array([-0.06353128, 0.21660403, 0.00581459, 0.00091639, -0.09228748], dtype=np.float32)

    def __order_point_(self, pst):

        rect = np.zeros((4, 2), dtype="float32")
        s = pst.sum(axis=1)
        rect[0] = pst[np.argmin(s)]
        rect[2] = pst[np.argmax(s)]
        diff = np.diff(pst)
        rect[3] = pst[np.argmax(diff)]
        rect[1] = pst[np.argmin(diff)]

        return rect

    def solvePose(self, imgPts):

        success, rvec, tvec = cv.solvePnP( self.objPts,
                                           imgPts,
                                           self.cameraMatrix,
                                           self.distCoeffs,
                                           flags=cv.SOLVEPNP_IPPE_SQUARE )

        yaw = np.arctan(abs(tvec[0][0]) / abs(tvec[2][0]))
        pitch = np.arctan(abs(tvec[1][0]) / abs(tvec[2][0]))

        return yaw, pitch


if __name__ == "__main__":

    #加载模型
    model_path = r"C:\Users\wzqwc\PycharmProjects\ArmorDetector\detector\restore\SVM.xml"
    model = cv.ml.SVM_load(model_path)

    #设置摄像头
    cap = cv.VideoCapture(r"C:\Users\wzqwc\PycharmProjects\ArmorDetector\detector\attachment\video1.mp4")

    #初始化Detector
    imgArg = {"resolution": (2000, 1200)}

    lightArg = {"grayThresh" : 205,
                "areaRatioThresh": (0.000003, 0.2),
                "ratioThresh": (2.5, 10),
                "angleThresh": (0, 17)}

    armorArg = {"angleThresh": (0, 10),
                "ratioThresh": (1, 2.5),
                "armorLightEdgeRatio": 4/5,
                "adjacentArmorThresh": 1.5,
                "datasetWidth": 32,
                "transformedImgThresh": 100
                }
    armor_detector = ArmorDetector(imgArg, lightArg, armorArg)

    #初始化PoseSolver
    armorPoseSolver = ArmorPoseSolver()

    #录屏
    # fps = cap.get(cv.CAP_PROP_FPS)
    # fourcc = cv.VideoWriter_fourcc(*'mp4v')
    # out = cv.VideoWriter('output3.mp4', fourcc, fps, (1280, 720))

    #开始循环
    while True:
        #获取图片
        ret, img = cap.read()
        # img = cv.imread(r"C:\Users\wzqwc\PycharmProjects\ArmorDetector\detector\attachment\car1.jpg")
        # print(img.shape)

        #识别图片并确定俯仰角
        if ret:
            binImg, armorImgs, armorBoxes = armor_detector.findArmor(img)

            for idx, armorImg in enumerate(armorImgs):
                # 识别图片
                # cv.imshow(f"armor{idx}", armorImg)
                armorImg = armorImg.astype(np.float32)
                armorImg = armorImg.reshape((-1, 32 * 32))
                ret, results = model.predict(armorImg)  # OpenCV的SVM要求单样本输入为行向量（形状为(1, n_features)）
                cv.putText(img, str(results[0][0]), armorBoxes[idx][0].astype(np.int32), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                # 确定俯仰角
                yaw, pitch = armorPoseSolver.solvePose(armorBoxes[idx])
                cv.putText(img, f"y:{round(yaw, 2)}", np.array((armorBoxes[idx][3][0], armorBoxes[idx][3][1] + 25)).astype(np.int32), cv.FONT_HERSHEY_SIMPLEX, 0.7,(255, 255, 255), 2)
                cv.putText(img, f"p:{round(pitch, 2)}", np.array((armorBoxes[idx][3][0], armorBoxes[idx][3][1] + 50)).astype(np.int32), cv.FONT_HERSHEY_SIMPLEX, 0.7,(255, 255, 255), 2)

            cv.imshow("img", img)
            # cv.imshow("binImg", binImg)
            # out.write(img)

        #退出循环
        # if cv.waitKey(0) & 0xFF == ord('q'):
        #     continue
        if cv.waitKey(25) & 0xFF == 27:
            cv.destroyAllWindows()
            break

    #释放资源
    cap.release()
    # out.release()
    cv.destroyAllWindows()