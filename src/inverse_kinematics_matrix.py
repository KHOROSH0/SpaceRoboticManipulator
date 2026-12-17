"""Помести рядом с matrix.py. Углы в радианах, длины в метрах, время в секундах."""
from matrix import Matrix
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def vector(x, n=3):
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size != n or not np.isfinite(a).all():
        raise ValueError(f"Ожидалось {n} конечных чисел")
    return a.copy()


class InverseKinematics:
    def __init__(self, L, M, joints0, theta0, d0, Xd, T, n=101, penalty=1e6):
        """joints0 = [q4,q5,q6], theta0 = углы основания XYZ, d0 = положение O1.
        Xd — полная целевая матрица 4x4. T — время движения, n — число узлов.
        penalty — вес среднего квадрата невязки, требует настройки под задачу.
        """
        self.L, self.M = vector(L, 4), vector(M, 4)
        self.joints0, self.theta0, self.d0 = map(vector, (joints0, theta0, d0))
        self.Xd = np.array(Xd, dtype=float)
        self.T, self.n, self.penalty = float(T), int(n), float(penalty)
        if (min(self.L) <= 0 or min(self.M) <= 0 or T <= 0 or n < 3
                or n != self.n or penalty < 0 or not np.isfinite([T, penalty]).all()):
            raise ValueError("Нужны L,M,T > 0, целое n >= 3, penalty >= 0")
        R = self.Xd[:3, :3]
        if (self.Xd.shape != (4, 4) or not np.isfinite(self.Xd).all()
                or not np.allclose(self.Xd[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-8, rtol=0)
                or np.linalg.det(R) <= 0):
            raise ValueError("Xd должна быть однородной матрицей с R в SO(3)")
        self.rc0 = self.center_of_mass(self.d0, self.theta0, self.joints0)

    def inverse_angles(self, theta_f, branch=0):
        """Разложение R01.T @ Rd = Rx(q4) Rz(q5) Ry(q6)."""
        if branch not in (0, 1):
            raise ValueError("branch = 0 или 1")
        T01 = Matrix.get_T0_1(*theta_f, 0, 0, 0)
        R = T01[:3, :3].T @ self.Xd[:3, :3]
        c = np.hypot(R[0, 0], R[0, 2])
        b = np.arctan2(-R[0, 1], c)
        if c < 1e-10:
            # При sin(b)=s известна только комбинация a-s*g.
            s = np.sign(b)
            g = self.joints0[2]
            a = np.arctan2(R[2, 0]*s, R[1, 0]*s) + s*g
        else:
            a = np.arctan2(R[2, 1], R[1, 1])
            g = np.arctan2(R[0, 2], R[0, 0])
            if branch:
                a, b, g = a + np.pi, np.pi - b, g + np.pi
        delta = np.array([a, b, g]) - self.joints0
        return self.joints0 + np.arctan2(np.sin(delta), np.cos(delta))

    def matrices(self, theta, joints, d=(0, 0, 0)):
        L1, L2, L3, L4 = self.L
        q4, q5, q6 = joints

        T01 = Matrix.get_T0_1(*theta, *d)
        T02 = T01 @ Matrix.get_T1_2(q4, L1)
        T03 = T02 @ Matrix.get_T2_3(q5, L2)
        T04 = T03 @ Matrix.get_T3_4(q6, L3)
        T05 = T04 @ Matrix.get_T4_5(L4)
        return T01, T02, T03, T04, T05

    def forward(self, d, theta, joints):
        return self.matrices(theta, joints, d)[4]

    def base_position(self, theta_f, joints_f):
        T05 = self.matrices(theta_f, joints_f)[4]
        return self.Xd[:3, 3] - T05[:3, 3]

    def center_of_mass(self, d, theta, joints):
        T01, T02, T03, T04, T05 = self.matrices(theta, joints, d)
        M1, M2, M3, M4 = self.M
        C1 = T01[:3, 3]
        C2 = (T02[:3, 3] + T03[:3, 3]) / 2
        C3 = (T03[:3, 3] + T04[:3, 3]) / 2
        C4 = (T04[:3, 3] + T05[:3, 3]) / 2
        return (M1*C1 + M2*C2 + M3*C3 + M4*C4) / sum(self.M)

    @staticmethod
    def polynomial(t, T, x0, xf):
        s = t[:, None] / T
        delta = xf - x0
        x = x0 + (10*s**3 - 15*s**4 + 6*s**5)*delta
        v = 30*s**2*(1-s)**2 * delta / T
        a = 60*s*(1-s)*(1-2*s) * delta / T**2
        return x, v, a

    def trajectory(self, theta_f, branch=0, n=None):
        """Возвращает массивы по строкам времени. q = [rc, joints].
        rho и dd_rho имеют форму (n,4,3), включая основание.
        """
        theta_f = vector(theta_f)
        jf = self.inverse_angles(theta_f, branch)
        df = self.base_position(theta_f, jf)
        cf = self.center_of_mass(df, theta_f, jf)
        n = self.n if n is None else n
        if n < 3:
            raise ValueError("Нужно хотя бы три узла")
        t = np.linspace(0, self.T, n)
        x0 = np.r_[self.rc0, self.joints0, self.theta0]
        xf = np.r_[cf, jf, theta_f]
        x, v, acc = self.polynomial(t, self.T, x0, xf)
        rc, joints, theta = x[:, :3], x[:, 3:6], x[:, 6:]

        # Сначала берём нулевой перенос, чтобы получить векторы от O1.
        transforms = []
        for k in range(n):
            transforms.append(self.matrices(theta[k], joints[k]))
        T01, T02, T03, T04, T05 = np.stack(transforms, axis=1)

        rho = np.zeros((n, 4, 3))
        rho[:, 1] = (T02[:, :3, 3] + T03[:, :3, 3]) / 2
        rho[:, 2] = (T03[:, :3, 3] + T04[:, :3, 3]) / 2
        rho[:, 3] = (T04[:, :3, 3] + T05[:, :3, 3]) / 2
        d = Matrix.calculate_r_c1(self.M, rc, rho[:, 1], rho[:, 2], rho[:, 3])

        # Оси трёх поворотов основания XYZ в неподвижной системе.
        ex = np.zeros((n, 3))
        ex[:, 0] = 1
        ey = np.zeros((n, 3))
        ey[:, 1] = np.cos(theta[:, 0])
        ey[:, 2] = np.sin(theta[:, 0])
        ez = T01[:, :3, 2]

        w = np.zeros((n, 3))
        alpha = np.zeros((n, 3))
        for axis, col in zip([ex, ey, ez], [6, 7, 8]):
            dw = axis * v[:, col:col+1]
            alpha += axis * acc[:, col:col+1] + np.cross(w, dw)
            w += dw

        spin = np.zeros_like(rho)
        spin[:, 0] = self.M[0]*self.L[0]**2/6 * alpha
        dd_rho = np.zeros_like(rho)
        p = T02[:, :3, 3]
        ap = np.cross(alpha, p) + np.cross(w, np.cross(w, p))

        # Оси шарниров X, Z, Y и направления стержней в СК 0.
        axes = [T01[:, :3, 0], T02[:, :3, 2], T03[:, :3, 1]]
        links = [T02, T03, T04]
        for i in range(1, 4):
            axis = axes[i-1]
            col = i + 2
            dw = axis * v[:, col:col+1]
            alpha += axis * acc[:, col:col+1] + np.cross(w, dw)
            w += dw
            u = links[i-1][:, :3, 1]
            au = np.cross(alpha, u) + np.cross(w, np.cross(w, u))
            dd_rho[:, i] = ap + self.L[i]/2 * au
            ap = ap + self.L[i]*au
            spin[:, i] = self.M[i]*self.L[i]**2/12 * np.cross(u, au)

        dd_d = Matrix.calculate_r_c1(self.M, acc[:, :3], dd_rho[:, 1],
                                      dd_rho[:, 2], dd_rho[:, 3])
        return dict(t=t, q=x[:, :6], dq=v[:, :6], ddq=acc[:, :6],
                    rc=x[:, :3], joints=x[:, 3:6], theta=x[:, 6:], d=d,
                    dtheta=v[:, 6:], ddtheta=acc[:, 6:], rho=rho, dd_rho=dd_rho,
                    centers=d[:, None, :] + rho, accelerations=dd_d[:, None, :] + dd_rho,
                    spin_rate=spin, tool=d+T05[:, :3, 3], R_tool=T05[:, :3, :3])

    def momentum_residual(self, tr):
        """Невязка в Н·м при нулевом внешнем моменте относительно O1.
        При дифференцировании суммы rho_i × m_i v_i член -v_O1 × Q
        сокращается с +v_O1 × Q из теоремы для подвижного центра.
        """
        orbital = np.cross(tr["rho"], tr["accelerations"]) * self.M[None, :, None]
        return (orbital + tr["spin_rate"]).sum(axis=1)

    def _terms(self, theta_f, branch):
        tr = self.trajectory(theta_f, branch)
        delta = tr["q"][-1] - tr["q"][0]
        motion = np.sqrt([.25, .25, .25, .1, .1, .05])*delta
        weights = np.full(self.n, 1.0/(self.n-1))
        weights[[0, -1]] *= .5  # трапеции для интеграла, делённого на T
        dyn = np.sqrt(self.penalty*weights[:, None])*self.momentum_residual(tr)
        return np.r_[motion, dyn.ravel()]

    def objective(self, theta_f, branch=0):
        terms = self._terms(theta_f, branch)
        return terms @ terms

    def solve(self, guess=None, max_nfev=300):
        """Локальный поиск по трём углам, две ветви, без ограничений приводов."""
        start = self.theta0 if guess is None else vector(guess)
        results = [least_squares(self._terms, start, args=(b,), max_nfev=max_nfev)
                   for b in (0, 1)]
        b = int(np.argmin([r.cost for r in results]))
        opt = results[b]
        tr = self.trajectory(opt.x, b)
        check = self.trajectory(opt.x, b, 4*(self.n-1)+1)
        err = np.linalg.norm(self.momentum_residual(check), axis=1)
        rms = np.sqrt(np.sum((err[:-1]**2 + err[1:]**2)/2)/(len(err)-1))
        X = self.forward(tr["d"][-1], opt.x, tr["joints"][-1])
        return dict(theta_f=opt.x, q_f=tr["q"][-1], d_f=tr["d"][-1], branch=b,
                    trajectory=tr, residual=self.momentum_residual(tr),
                    objective=2*opt.cost, rms_Nm=rms, peak_Nm=err.max(),
                    position_error_m=np.linalg.norm(X[:3, 3]-self.Xd[:3, 3]),
                    angle_error_rad=Rotation.from_matrix(X[:3,:3].T @ self.Xd[:3,:3]).magnitude(),
                    optimizer=opt, both_results=results)


if __name__ == "__main__":
    # Собственный тестовый пример, целевая поза задана в инерциальной СК.
    Xd = np.eye(4)
    Xd[:3, 3] = [1, 5, 1.5]
    robot = InverseKinematics(L=[2, 1.8, 1.5, .8], M=[200, 60, 40, 20],
                              joints0=[.1, -.3, .2], theta0=[0, 0, 0],
                              d0=[0, 0, 0], Xd=Xd, T=100)
    result = robot.solve()
    import matplotlib.pyplot as plt

    # Получение результатов моделирования
    trajectory = result["trajectory"]

    t = trajectory["t"]
    q = trajectory["q"]
    d = trajectory["d"]
    theta = trajectory["theta"]
    tool = trajectory["tool"]

    # Желаемое положение инструмента
    target = robot.Xd[:3, 3]

    # --------------------------------------------------
    # 1. Управляемые обобщенные координаты
    # --------------------------------------------------

    fig, axes = plt.subplots(3, 2, figsize=(12, 9))

    fig.suptitle("Управляемые обобщённые координаты", fontsize=16)

    for i in range(3):

        # Координаты центра масс системы
        axes[i, 0].plot(t, q[:, i], color="blue", linewidth=2)
        axes[i, 0].set_ylabel(f"$q_{i+1}$, м")
        axes[i, 0].set_xlabel("t, с")
        axes[i, 0].grid(True)

        # Углы поворота звеньев
        axes[i, 1].plot(t, q[:, i+3], color="red", linewidth=2)
        axes[i, 1].set_ylabel(f"$q_{i+4}$, рад")
        axes[i, 1].set_xlabel("t, с")
        axes[i, 1].grid(True)

    axes[0, 0].set_title("Положение центра масс системы")
    axes[0, 1].set_title("Углы поворота звеньев")

    plt.tight_layout()


    # --------------------------------------------------
    # 2. Неуправляемые обобщенные координаты
    # --------------------------------------------------

    fig, axes = plt.subplots(3, 2, figsize=(12, 9))

    fig.suptitle("Неуправляемые обобщённые координаты", fontsize=16)

    for i in range(3):

        # Положение основания
        axes[i, 0].plot(t, d[:, i], color="blue", linewidth=2)
        axes[i, 0].set_ylabel(f"$d_{i+1}$, м")
        axes[i, 0].set_xlabel("t, с")
        axes[i, 0].grid(True)

        # Ориентация основания
        axes[i, 1].plot(t, theta[:, i], color="red", linewidth=2)
        axes[i, 1].set_ylabel(rf"$\theta_{i+1}$, рад")
        axes[i, 1].set_xlabel("t, с")
        axes[i, 1].grid(True)

    axes[0, 0].set_title("Положение основания")
    axes[0, 1].set_title("Ориентация основания")

    plt.tight_layout()


    # --------------------------------------------------
    # 3. Движение инструмента
    # --------------------------------------------------

    fig = plt.figure(figsize=(14, 9))

    fig.suptitle("Движение инструмента", fontsize=16)

    labels = ["x", "y", "z"]
    colors = ["red", "green", "blue"]

    for i in range(3):

        ax = fig.add_subplot(3, 2, 2*i+1)

        ax.plot(t, tool[:, i],
                color=colors[i], linewidth=2,
                label="Текущая координата")

        ax.axhline(target[i],
                   color="black", linestyle="--",
                   label="Заданная координата")

        ax.set_xlabel("t, с")
        ax.set_ylabel(f"{labels[i]}, м")
        ax.grid(True)
        ax.legend()


    # Пространственная траектория инструмента
    ax = fig.add_subplot(1, 2, 2, projection="3d")

    ax.plot(tool[:, 0], tool[:, 1], tool[:, 2],
            color="blue", linewidth=2,
            label="Траектория инструмента")

    ax.scatter(*tool[0], color="green", s=80,
               label="Начальное положение")

    ax.scatter(*tool[-1], color="red", s=80,
               label="Конечное положение")

    ax.scatter(*target, color="black", marker="x", s=150,
               label="Заданное положение")

    ax.set_xlabel("X, м")
    ax.set_ylabel("Y, м")
    ax.set_zlabel("Z, м")
    ax.set_title("Пространственная траектория")
    ax.set_aspect("equal")
    ax.legend()

    plt.tight_layout()
    # --------------------------------------------------
# 4. Невязка уравнения кинетического момента
# --------------------------------------------------

    residual = result["residual"]
    residual_norm = np.linalg.norm(residual, axis=1)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    fig.suptitle("Невязка уравнения кинетического момента",
                 fontsize=16)

    for i in range(3):
        axes[0].plot(t, residual[:, i],
                     color=colors[i],
                     linewidth=2,
                     label=rf"$\varepsilon_{labels[i]}$")

    axes[0].set_xlabel("t, с")
    axes[0].set_ylabel("Невязка, Н·м")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, residual_norm,
                 color="black", linewidth=2)

    axes[1].set_xlabel("t, с")
    axes[1].set_ylabel(r"$\|\varepsilon(t)\|$, Н·м")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()
    print(result["optimizer"].message)
    for name in ("theta_f", "q_f", "d_f", "branch", "objective", "rms_Nm",
                     "peak_Nm", "position_error_m", "angle_error_rad"):
        print(name, result[name])
