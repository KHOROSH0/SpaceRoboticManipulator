import numpy as np
class Matrix:

    def __init__(self):
        pass
    @staticmethod
    def get_T0_1(theta1, theta2, theta3, d1, d2, d3):
        c1, s1 = np.cos(theta1), np.sin(theta1)
        c2, s2 = np.cos(theta2), np.sin(theta2)
        c3, s3 = np.cos(theta3), np.sin(theta3)

        return np.array([
            [c2*c3,              -s3*c2,             s2,    d1],
            [s1*s2*c3 + s3*c1,  -s1*s2*s3 + c1*c3,  -s1*c2, d2],
            [s1*s3 - s2*c1*c3,   s1*c3 + s2*s3*c1,   c1*c2, d3],
            [0,                  0,                  0,     1]
        ])
    @staticmethod
    def get_T1_2( q4, L1):
        c4, s4 = np.cos(q4), np.sin(q4)

        return np.array([
            [1, 0,    0,    0],
            [0, c4,  -s4,  L1/2],
            [0, s4,   c4,  L1/2],
            [0, 0,    0,    1]
        ])
    @staticmethod
    def get_T2_3( q5, L2):
        c5, s5 = np.cos(q5), np.sin(q5)

        return np.array([
            [c5, -s5, 0, 0],
            [s5,  c5, 0, L2],
            [0,   0,  1, 0],
            [0,   0,  0, 1]
        ])
    @staticmethod
    def get_T3_4( q6, L3):

        c6, s6 = np.cos(q6), np.sin(q6)

        return np.array([
            [c6,  0, s6, 0],
            [0,   1, 0,  L3],
            [-s6, 0, c6, 0],
            [0,   0, 0,  1]
        ])
    @staticmethod
    def get_T4_5(L4):
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, L4],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
    @staticmethod
    def calculate_r_c(M, r_c):
        M1, M2, M3, M4 = M
        r_C1, r_C2, r_C3, r_C4 = r_c

        rc = (
        M1 * r_C1 +
        M2 * r_C2 +
        M3 * r_C3 +
        M4 * r_C4
        ) / np.sum(M)

        return rc