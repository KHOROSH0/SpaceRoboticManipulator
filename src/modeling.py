from matrix import Matrix
from action import Action
import numpy as np
class Modeling:
    def __init__(self,L,M,theta0):
        self.L = L
        self.M = M
        self.theta0 = theta0
    def modeling(self,T_0, T_end,T_step, d0):
        #parametres
        L1,L2,L3,L4 = self.L
        M1,M2,M3,M4 = self.M
        # initital condition
        theta1, theta2, theta3 = self.theta0
        d1,d2,d3 = d0

        # arrays for trajectory
        q1_array = []
        q2_array = []
        q3_array = []
        q4_array = []
        q5_array = []
        q6_array = []    
        d1_array = []
        d2_array = []
        d3_array = []
        time = []
        t_end = int((T_end - T_0)/T_step)

        # start position
        q1, q2, q3, q4, q5, q6 = Action.calculate_q(t = T_0)
        q1_array.append(q1)
        q2_array.append(q2)
        q3_array.append(q3)
        q4_array.append(q4)
        q5_array.append(q5)
        q6_array.append(q6)
        d1_array.append(d1)
        d2_array.append(d2)
        d3_array.append(d3)
        time.append(T_0)
        # modeling
        t = T_0
        for i in range(t_end):
            t = t + T_step
            # The law of action
            q1, q2, q3, q4, q5, q6 = Action.calculate_q(t)
            # matrix for convert
            T01 = Matrix.get_T0_1(theta1, theta2, theta3, d1, d2, d3)
            T12 = Matrix.get_T1_2(q4, L1)
            T23 = Matrix.get_T2_3(q5, L2)
            T34 = Matrix.get_T3_4(q6, L3)
            T45 = Matrix.get_T4_5(L4)

            T02 = T01 @ T12
            T03 = T02 @ T23
            T04 = T03 @ T34
            T05 = T04 @ T45

            # determinate di and ROi
            r_C1 = T01[:-1, 3:4]
            vec_C2 = np.array([[0], [L2 / 2], [0], [1]])

            vec_C3 = np.array([[0], [L3 / 2], [0], [1]])

            vec_C4 = np.array([[0], [L4 / 2], [0], [1]])

            r_C2 = T02 @ vec_C2

            r_C3 = T03 @ vec_C3

            r_C4 = T04 @ vec_C4
            rc = np.array([q1,q2,q3])

            r_C1 = Matrix.calculate_r_c1([M1,M2,M3,M4], [rc,r_C2,r_C3,r_C4])

            d1,d2,d3 = r_C1
            d1 = d1[0]
            d2 = d2[0]
            d3 = d3[0]
            q1_array.append(q1)
            q2_array.append(q2)
            q3_array.append(q3)
            q4_array.append(q4)
            q5_array.append(q5)
            q6_array.append(q6)
            d1_array.append(d1)
            d2_array.append(d2)
            d3_array.append(d3)
            time.append(t)

        q = [q1_array,q2_array,q3_array,q4_array,q5_array,q6_array]
        d = [d1_array,d2_array,d3_array]
        print(T05)
        return q,d,time
