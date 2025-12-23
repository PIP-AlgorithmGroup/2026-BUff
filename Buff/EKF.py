import numpy as np
from scipy.linalg import inv


class ExtendedKalmanFilter:
    """
    扩展卡尔曼滤波器（EKF）用于目标跟踪
    状态向量: [x, y, vx, vy]  (位置和速度)
    观测向量: [x, y]  (直接观测位置)
    """

    def __init__(self, initial_state, initial_covariance, process_noise, measurement_noise):
        """
        初始化EKF参数
        :param initial_state: 初始状态向量 (4x1)
        :param initial_covariance: 初始协方差矩阵 (4x4)
        :param process_noise: 过程噪声协方差矩阵 (4x4)
        :param measurement_noise: 观测噪声协方差矩阵 (2x2)
        """
        # 状态向量和协方差初始化
        self.state = initial_state.reshape(-1, 1)  # 状态向量 [x, y, vx, vy]
        self.covariance = initial_covariance  # 状态协方差矩阵

        # 噪声模型
        self.Q = process_noise  # 过程噪声（加速度、转向等不确定性）
        self.R = measurement_noise  # 观测噪声（检测器误差）

        # 状态转移函数（非线性）
        self.state_transition = self._motion_model
        # 观测函数（非线性）
        self.measurement_function = self._measurement_model

    def _motion_model(self, state, dt):
        """
        非线性状态转移函数（匀速模型 + 转向）
        :param state: 当前状态 [x, y, vx, vy]
        :param dt: 时间间隔（秒）
        :return: 预测状态 [x_new, y_new, vx_new, vy_new]
        """
        x, y, vx, vy = state.flatten()
        # 假设匀速运动（实际中可替换为更复杂的模型）
        x_new = x + vx * dt
        y_new = y + vy * dt
        return np.array([[x_new], [y_new], [vx], [vy]])

    def _measurement_model(self, state):
        """
        非线性观测函数（仅观测位置）
        :param state: 当前状态 [x, y, vx, vy]
        :return: 观测向量 [x, y]
        """
        return state[:2]  # 只返回位置信息

    def predict(self, dt):
        """
        预测步骤：基于运动模型预测下一时刻状态
        :param dt: 时间间隔
        """
        # 1. 计算状态转移雅可比矩阵（F_jac）
        x, y, vx, vy = self.state.flatten()
        F_jac = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])  # 匀速模型的雅可比矩阵（线性近似）

        # 2. 更新状态预测
        self.state = self.state_transition(self.state, dt)

        # 3. 更新协方差预测
        self.covariance = F_jac @ self.covariance @ F_jac.T + self.Q

    def update(self, measurement):
        """
        更新步骤：融合观测值修正状态估计
        :param measurement: 当前观测值 [x, y]
        """
        # 1. 计算观测雅可比矩阵（H_jac）
        H_jac = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])  # 观测模型的雅可比矩阵（线性近似）

        # 2. 计算卡尔曼增益
        S = H_jac @ self.covariance @ H_jac.T + self.R
        K = self.covariance @ H_jac.T @ inv(S)

        # 3. 计算观测残差
        z = np.array(measurement).reshape(-1, 1)
        y = z - self.measurement_function(self.state)

        # 4. 更新状态和协方差
        self.state = self.state + K @ y
        self.covariance = (np.eye(4) - K @ H_jac) @ self.covariance
