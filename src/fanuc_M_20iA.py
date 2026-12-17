import numpy as np
import math
class Fanuc:
    def __init__(self, theta, d, a, alpha):
        self.theta = theta
        self.d = d
        self.a = a
        self.alpha = alpha
    # create matrix of angles
    def _get_transform_matrix(self, theta, d, a, alpha):

        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        
        # Matrix i-1 T i
        T = np.array([
            [ct,       -st,       0,      a],
            [st * ca,  ct * ca,  -sa,    -d * sa],
            [st * sa,  ct * sa,   ca,     d * ca],
            [0,        0,         0,      1]
        ])
        return T

    # forward kinematic
    def _forward_kinematic(self):
        T_final = np.eye(4)
        
        # Количество строк в таблице (может быть 6 для суставов или 7, если включен TCP)
        num_rows = len(self.theta)
        
        for i in range(num_rows):
            # Извлекаем параметры для текущего сустава из списков класса
            theta_i = self.theta[i]
            d_i = self.d[i]
            a_i_minus_1 = self.a[i]
            alpha_i_minus_1 = self.alpha[i]
            
            # Если theta равен None (как для TCP), считаем его равным 0
            # (так как для TCP нет вращения, только сдвиг вдоль Z)
            if theta_i is None:
                theta_i = 0.0
                
            # Получаем матрицу преобразования для текущего шага
            T_i = self._get_transform_matrix(theta_i, d_i, a_i_minus_1, alpha_i_minus_1)
            
            # Умножаем текущую итоговую матрицу на новую
            # (порядок важен: T_final = T_final * T_i)
            T_final = np.dot(T_final, T_i)
            
        # Возвращаем итоговую матрицу 4x4
        return T_final
    def _inverse_kinematic(self):

        # 1. Получаем элементы матрицы из прямой кинематики
        T = self._forward_kinematic()
        
        nx, ox, ax, wx = T[0, 0], T[0, 1], T[0, 2], T[0, 3]
        ny, oy, ay, wy = T[1, 0], T[1, 1], T[1, 2], T[1, 3]
        nz, oz, az, wz = T[2, 0], T[2, 1], T[2, 2], T[2, 3]

        # Извлекаем параметры звеньев из класса
        a1 = self.a[1]
        a2 = self.a[2]
        a3 = self.a[3]
        d4 = self.d[3]

        # Вспомогательная функция для ограничения значений перед sqrt/arccos
        def clamp(val, min_val=-1.0, max_val=1.0):
            return max(min_val, min(val, max_val))

        # ---------------------------------------------------------
        # 1. Solve for theta1 (Equation A2)
        # ---------------------------------------------------------
        # Используем + ветвь. Для другой конфигурации: theta1 = math.atan2(-wy, -wx)
        theta1 = math.atan2(wy, wx)
        s1, c1 = math.sin(theta1), math.cos(theta1)

        # ---------------------------------------------------------
        # 2. Solve for theta2 (Equations A3 - A6)
        # ---------------------------------------------------------
        # k1 = wx/c1 - a1. Если c1 близок к 0, используем wy/s1
        if abs(c1) > 1e-6:
            k1 = (wx / c1) - a1
        else:
            k1 = (wy / s1) - a1
            
        k3 = wz
        
        # K = (k1^2 + k3^2 + a2^2 - a3^2 - d4^2) / (2*a2)
        K = (k1**2 + k3**2 + a2**2 - a3**2 - d4**2) / (2 * a2)
        
        rho = math.sqrt(k1**2 + k3**2)
        
        # Защита от деления на ноль, если робот вытянут в струнку
        if rho < 1e-6:
            rho = 1e-6
            
        # theta2 = atan2(K/rho, +/-sqrt(1 - (K/rho)^2)) - atan2(k3, k1)
        # Используем + ветвь для sqrt
        val_sqrt = math.sqrt(clamp(1 - (K / rho)**2))
        theta2 = math.atan2(K / rho, val_sqrt) - math.atan2(k3, k1)
        
        s2, c2 = math.sin(theta2), math.cos(theta2)

        # ---------------------------------------------------------
        # 3. Solve for theta3 (Equation A7)
        # ---------------------------------------------------------
        l1 = k1 - a2 * s2
        l3 = k3 - a2 * c2
        
        s23 = (a3 * l1 - d4 * l3) / (a3**2 + d4**2)
        c23 = (a3 * l3 + d4 * l1) / (a3**2 + d4**2)
        
        theta3 = math.atan2(s23, c23) - theta2

        # ---------------------------------------------------------
        # 4. Solve for theta5 (Equations A8 - A9)
        # ---------------------------------------------------------
        c5 = ax * c1 * c23 - az * s23 + ay * s1 * c23
        
        # theta5 = atan2(+/-sqrt(1 - c5^2), c5)
        # Используем + ветвь (запястье "вверх")
        s5 = math.sqrt(clamp(1 - c5**2))
        theta5 = math.atan2(s5, c5)
        
        # ---------------------------------------------------------
        # 5. Solve for theta4 (Equation A10)
        # ---------------------------------------------------------
        # Обратите внимание: в знаменателе используется s23 (как на картинке)
        num_theta4 = ax * s1 - ay * c1
        den_theta4 = ax * c1 * s23 + az * c23 + ay * s1 * s23
        
        theta4 = math.atan2(num_theta4, den_theta4)
        
        # ---------------------------------------------------------
        # 6. Solve for theta6 (Equation A11)
        # ---------------------------------------------------------
        num_theta6 = -ox * c1 * c23 + oz * s23 - oy * s1 * c23
        den_theta6 = nx * c1 * c23 - nz * s23 + ny * s1 * c23
        
        theta6 = math.atan2(num_theta6, den_theta6)

        # Возвращаем вектор углов (в радианах)
        return np.array([theta1, theta2, theta3, theta4, theta5, theta6])


