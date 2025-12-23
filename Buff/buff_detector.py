import cv2 as cv
from ultralytics import YOLO
import numpy as np

class BuffDetector():
    def __init__(self):
        self.model = YOLO("best.pt")
    def buff_detector(self, frame):
        results = self.model(frame)
        r = results[0]  # 单帧 Results
        if len(r) == 0:
            print("没有检测到目标")
        else:
            try:
                target_cls_id = 1  # 待击打符（类别1）
                conf_thres = 0.5  # 置信度

                classes = r.boxes.cls.cpu().numpy()  # (N,)类别
                kpts_xy = r.keypoints.xy  # (N, K, 2) 关键点
                kpts_conf = r.keypoints.conf  # (N, K) 所有关键点置信度

                # 找所有类别1索引
                idxs = [i for i, value in enumerate(classes) if int(value) == int(target_cls_id)]
                # 关键点坐标：(K,2)
                selected = []
                for i in idxs:
                    kp_all = kpts_xy[i]  # (K,2)
                    if kpts_conf is not None:
                        confs = kpts_conf[i]
                        mask = (confs >= conf_thres)
                        kp_valid = kp_all[mask]  # 在NumPy等库中，一个由True/False组成的布尔数组可以直接作为索引来使用，它会自动筛选出所有对应位置为True的元素。
                    else:
                        kp_valid = kp_all
                    selected.append({"index": i, "keypoints": kp_valid, "all_keypoints": kp_all})

                    # 在图上绘制所有满足置信度的关键点
                    for (x, y) in kp_valid:
                        cv.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1, lineType=cv.LINE_AA)
            except:
                pass
        return kp_valid

class BuffPoseSolver():
    def __init__(self):
        self.cameraMatrix = np.array([
            [1.90365369e+03, 0, 7.92724029e+02],
            [0, 1.90699772e+03, 6.09222465e+02],
            [0, 0, 1]], dtype=np.float32)
        self.distCoeffs = np.array(
            [-0.06353128, 0.21660403, 0.00581459, 0.00091639, -0.09228748], dtype=np.float32)

    def _order_point_(self, pst):
        rect = np.zeros((4, 2), dtype="float32")
        s = pst.sum(axis=1)
        rect[0] = pst[np.argmin(s)]
        rect[2] = pst[np.argmax(s)]
        diff = np.diff(pst)
        rect[3] = pst[np.argmax(diff)]
        rect[1] = pst[np.argmin(diff)]

        return rect

    def posesolver(self, img_pts):
        if len(img_pts) == 4:
            obj_pts = np.array([
                [-7.034, -6.451, 0],
                [7.034, -6.451, 0],
                [7.034, 6.451, 0],
                [-7.034, 6.451, 0]
            ], dtype=np.float32)

            success, rvec, tvec = cv.solvePnP(
                obj_pts,
                img_pts,
                self.cameraMatrix,
                self.distCoeffs,
                flags=cv.SOLVEPNP_IPPE
            )
            yaw = np.arctan(abs(tvec[0][0]) / abs(tvec[2][0]))
            pitch = np.arctan(abs(tvec[1][0]) / abs(tvec[2][0]))
        else:
            yaw, pitch = 0, 0

        return yaw, pitch

if __name__ == "__main__":# 打开视频
    video_path = "buff_roling.mp4"
    cap = cv.VideoCapture(video_path)
    buff_detector = BuffDetector()
    buff_solver = BuffPoseSolver()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        kp_valid = buff_detector.buff_detector(frame)
        # yaw, pitch = buff_solver.posesolver(kp_valid)
        # print("yaw:",yaw, " ", "pitch:", pitch)
        # 显示
        cv.imshow("YOLO Pose", frame)

        if cv.waitKey(25) & 0xFF == 27:
            cv.destroyAllWindows()
            break

    cap.release()













