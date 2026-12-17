"""Прямая кинематика для одной пробной траектории. Единицы СИ, углы в радианах."""
from matrix import Matrix
from action import Action
import numpy as np


class Modeling:
    def __init__(self, L, M, theta0):
        self.L = np.asarray(L, dtype=float).reshape(4)
        self.M = np.asarray(M, dtype=float).reshape(4)
        self.theta0 = np.asarray(theta0, dtype=float).reshape(3)

    def geometry(self, joints, theta, d):
        """Матрицы преобразования и центры масс четырёх тел в СК 0."""
        L1, L2, L3, L4 = self.L
        q4, q5, q6 = joints

        T01 = Matrix.get_T0_1(*theta, *d)
        T12 = Matrix.get_T1_2(q4, L1)
        T23 = Matrix.get_T2_3(q5, L2)
        T34 = Matrix.get_T3_4(q6, L3)
        T45 = Matrix.get_T4_5(L4)

        T02 = T01 @ T12
        T03 = T02 @ T23
        T04 = T03 @ T34
        T05 = T04 @ T45

        r_C1 = T01[:3, 3]
        r_C2 = (T02 @ np.array([0, L2/2, 0, 1]))[:3]
        r_C3 = (T03 @ np.array([0, L3/2, 0, 1]))[:3]
        r_C4 = (T04 @ np.array([0, L4/2, 0, 1]))[:3]

        centers = np.array([r_C1, r_C2, r_C3, r_C4])
        rc = Matrix.calculate_r_c(self.M, centers)
        return T01, T02, T03, T04, T05, centers, rc

    def initial_q(self, joints0, d0):
        """joints0 = [q4(0), q5(0), q6(0)]. Первые три координаты вычисляем."""
        joints0 = np.asarray(joints0, dtype=float).reshape(3)
        d0 = np.asarray(d0, dtype=float).reshape(3)
        rc0 = self.geometry(joints0, self.theta0, d0)[-1]
        return np.concatenate((rc0, joints0))

    def state(self, t, T, q0, d0, qf, thetaf, df):
        """t — время от начала движения, T — длительность. Входные векторы одномерные."""
        if T <= 0 or not 0 <= t <= T:
            raise ValueError("Требуется T > 0 и 0 <= t <= T")

        q, dq, ddq = Action.calculate_q(t, T, q0, qf)
        theta, dtheta, ddtheta = Action.calculate_theta(t, T, self.theta0, thetaf)
        d, v_d, a_d = Action.calculate_d(t, T, d0, df)

        T01, T02, T03, T04, T05, centers, rc = self.geometry(q[3:], theta, d)

        # Уравнение (4). Сохраняем невязку, не меняя заданные полиномы.
        return {
            "q": q, "dq": dq, "ddq": ddq,
            "theta": theta, "dtheta": dtheta, "ddtheta": ddtheta,
            "d": d, "v_d": v_d, "a_d": a_d,
            "T01": T01, "T02": T02, "T03": T03, "T04": T04, "T05": T05,
            "centers": centers, "rc": rc, "residual_c": q[:3] - rc,
            "tool": T05[:3, 3], "R_tool": T05[:3, :3]
        }

    def modeling(self, T_0, T_end, T_step, d0, joints0, qf, thetaf, df):
        """Строка k каждого массива соответствует time[k]. Последний шаг может быть короче."""
        T = T_end - T_0
        if T <= 0 or T_step <= 0:
            raise ValueError("Нужно T_end > T_0 и T_step > 0")

        d0 = np.asarray(d0, dtype=float).reshape(3)
        q0 = self.initial_q(joints0, d0)
        qf = np.asarray(qf, dtype=float).reshape(6)
        thetaf = np.asarray(thetaf, dtype=float).reshape(3)
        df = np.asarray(df, dtype=float).reshape(3)

        elapsed = np.arange(0, T, T_step, dtype=float)
        if len(elapsed) > 1 and np.isclose(elapsed[-1], T, rtol=1e-14, atol=0):
            elapsed[-1] = T
        else:
            elapsed = np.append(elapsed, T)

        data = {}
        for t in elapsed:
            point = self.state(t, T, q0, d0, qf, thetaf, df)
            for name, value in point.items():
                data.setdefault(name, []).append(value)

        for name in data:
            data[name] = np.array(data[name])
        data["time"] = T_0 + elapsed
        data["time"][-1] = T_end
        return data
