import numpy as np


class Action:

    @staticmethod
    def polynomial(t, T, x0, xf):

        x0 = np.array(x0, dtype=float)
        xf = np.array(xf, dtype=float)

        # Коэффициенты полинома
        a0 = x0
        a3 = 10 * (xf - x0) / T**3
        a4 = -15 * (xf - x0) / T**4
        a5 = 6 * (xf - x0) / T**5

        # Координаты
        x = a0 + a3*t**3 + a4*t**4 + a5*t**5

        # Скорости
        dx = 3*a3*t**2 + 4*a4*t**3 + 5*a5*t**4

        # Ускорения
        ddx = 6*a3*t + 12*a4*t**2 + 20*a5*t**3

        return x, dx, ddx

    @staticmethod
    def calculate_q(t, T, q0, qf):

        return Action.polynomial(t, T, q0, qf)

    @staticmethod
    def calculate_theta(t, T, theta0, thetaf):

        return Action.polynomial(t, T, theta0, thetaf)

    @staticmethod
    def calculate_d(t, T, d0, df):

        return Action.polynomial(t, T, d0, df)
    @staticmethod
    def calculate_by_coefficients(t, coefficients):
    
        a0, a1, a2, a3, a4, a5 = coefficients.T
    
        # Координаты
        x = a0 + a1*t + a2*t**2 + a3*t**3 + a4*t**4 + a5*t**5
    
        # Скорости
        dx = a1 + 2*a2*t + 3*a3*t**2 + 4*a4*t**3 + 5*a5*t**4
    
        # Ускорения
        ddx = 2*a2 + 6*a3*t + 12*a4*t**2 + 20*a5*t**3
    
        return x, dx, ddx
