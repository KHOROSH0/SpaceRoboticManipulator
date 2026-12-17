"""SLSQP с обязательными конечными условиями. Запуск через main.py."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from modeling import Modeling


class Optimizer:
    """Те же 12 конечных координат и полиномы, что в optimizer.py."""

    def __init__(self, robot, joints0, d0, T=100):
        self.robot = robot
        self.L, self.M = robot.L, robot.M
        self.T = float(T)
        if not np.isfinite(self.T) or self.T <= 0:
            raise ValueError("T должно быть положительным")
        self.n = 1001
        self.d0 = np.asarray(d0, dtype=float).reshape(3)
        self.joints0 = np.asarray(joints0, dtype=float).reshape(3)
        self.q0 = robot.initial_q(self.joints0, self.d0)
        self.x0 = np.r_[self.q0, robot.theta0, self.d0]
        self.weights = np.array([.25, .25, .25, .1, .1, .05])

    def configuration(self, angles, position):
        """При заданных углах подбираем перенос и согласованный центр масс."""
        joints, theta = angles[:3], angles[3:]
        geometry = self.robot.geometry(joints, theta, np.zeros(3))
        d = position - geometry[4][:3, 3]
        rc = d + geometry[-1]
        return np.r_[rc, joints, theta, d]

    def solve(self, target, starts=4, seed=42, *, maxiter=300):
        """обязательная конечная поза и центр масс.
        Для цели из трёх координат ориентация свободна.
        """
        target = np.asarray(target, dtype=float)
        if not np.isfinite(target).all() or starts < 1:
            raise ValueError("Проверь цель и число стартов")
        R = None
        if target.shape == (4, 4):
            p, R = target[:3, 3], target[:3, :3]
            if (not np.allclose(target[3], [0, 0, 0, 1]) or np.linalg.det(R) <= 0
                    or not np.allclose(R.T @ R, np.eye(3), atol=2e-4)):
                raise ValueError("Нужна однородная матрица с поворотом")
            # Напечатанная в статье матрица округлена. Ближайшее вращение
            # используем для равенства и измерения угла, исходную R — для штрафа.
            U, _, Vt = np.linalg.svd(R)
            Rd = U @ Vt
        elif target.size == 3:
            p = target.reshape(3)
        else:
            raise ValueError("Передай Xd 4x4 или [x,y,z]")

        def equalities(x):
            geom = self.robot.geometry(x[3:6], x[6:9], x[9:])
            X, center = geom[4], geom[-1]
            err = np.r_[X[:3, 3] - p, x[:3] - center]
            if R is not None:
                # Только три независимых уравнения для ориентации.
                rot = Rotation.from_matrix(Rd.T @ X[:3, :3]).as_rotvec()
                err = np.r_[err, rot]
            return err

        def cost(x):
            # Делим весь функционал на 10^6 для численного масштабирования.
            N = 100

            tr = self.trajectory(x, n=N+2)
            
            moment = self.momentum_residual(
                tr, use_q=True
            )[1:-1]
            
            moment = np.sqrt(3 / N) * moment
            value = self.weights @ (x[:6] - self.q0)**2 / 1e6 + np.sum(moment**2)
            return value

        constraints = [{"type": "eq", "fun": equalities}]
        rng = np.random.default_rng(seed)
        self.runs = []
        best = None
        for i in range(starts):
            angles = self.x0[3:9].copy()
            if i:
                angles += rng.uniform(-np.pi, np.pi, 6)
            x0 = self.configuration(angles, p)
            opt = minimize(cost, x0, method="SLSQP", constraints=constraints,
                           options={"ftol": 1e-10, "maxiter": maxiter})
            self.runs.append(opt)
            if not opt.success or not np.isfinite(opt.fun):
                continue
            if np.max(np.abs(equalities(opt.x))) > 1e-7:
                continue
            if best is None or opt.fun < best.fun:
                best = opt
        if best is None:
            raise RuntimeError("Нет сошедшегося решения. Проверь self.runs и увеличь starts.")

        x = best.x
        qf, thetaf, df = x[:6], x[6:9], x[9:]
        tr = self.trajectory(x, n=1001)
        end = self.robot.state(self.T, self.T, self.q0, self.d0, qf, thetaf, df)
        center = np.linalg.norm(tr["rc"] - tr["rc_actual"], axis=1)
        moment = np.linalg.norm(self.momentum_residual(tr, use_q=True), axis=1)
        physical = np.linalg.norm(self.momentum_residual(tr, use_q=False), axis=1)
        angle = None
        if R is not None:
            angle = np.degrees(Rotation.from_matrix(Rd.T @ end["R_tool"]).magnitude())
        self.info = dict(converged=True, exact=True, objective=1e6*best.fun,
                         tool=end["tool"], position_error_m=np.linalg.norm(end["tool"]-p),
                         orientation_error_deg=angle, center_error_m=center[-1],
                         max_center_error_m=center.max(), peak_moment_residual_Nm=moment.max(),
                         physical_peak_Nm=physical.max())
        return qf, thetaf, df


    def matrices(self, theta, joints, d=(0, 0, 0)):
        return self.robot.geometry(joints, theta, d)[:5]

    @staticmethod
    def polynomial(t, T, x0, xf):
        s = t[:, None] / T
        delta = xf - x0
        x = x0 + (10*s**3 - 15*s**4 + 6*s**5)*delta
        v = 30*s**2*(1-s)**2 * delta / T
        a = 60*s*(1-s)*(1-2*s) * delta / T**2
        return x, v, a


    def trajectory(self, xf, n=None):
        """xf = [q1,...,q6, theta1,...,theta3, d1,...,d3].
        Внутри функционала n=5, для диагностики используется self.n.
        """
        xf = np.asarray(xf, dtype=float).reshape(12)
        n = self.n if n is None else n
        t = np.linspace(0, self.T, n)
        x, v, acc = self.polynomial(t, self.T, self.x0, xf)
        rc, joints, theta, d = x[:, :3], x[:, 3:6], x[:, 6:9], x[:, 9:12]
        dd_d = acc[:, 9:12]

        # Сначала берём нулевой перенос, чтобы получить векторы от O1.
        transforms = []
        for k in range(n):
            transforms.append(self.matrices(theta[k], joints[k]))
        T01, T02, T03, T04, T05 = np.stack(transforms, axis=1)

        rho = np.zeros((n, 4, 3))
        rho[:, 1] = (T02[:, :3, 3] + T03[:, :3, 3]) / 2
        rho[:, 2] = (T03[:, :3, 3] + T04[:, :3, 3]) / 2
        rho[:, 3] = (T04[:, :3, 3] + T05[:, :3, 3]) / 2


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
        drho = np.zeros_like(rho)
        vp = np.cross(w, p)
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
            vu = np.cross(w, u)
            drho[:, i] = vp + self.L[i]/2 * vu
            vp = vp + self.L[i]*vu
            au = np.cross(alpha, u) + np.cross(w, np.cross(w, u))
            dd_rho[:, i] = ap + self.L[i]/2 * au
            ap = ap + self.L[i]*au
            spin[:, i] = self.M[i]*self.L[i]**2/12 * np.cross(u, au)

        rc_actual = d + np.average(rho, axis=1, weights=self.M)
        v_base = v[:, 9:12]
        v_actual = v_base + np.average(drho, axis=1, weights=self.M)
        # Скорость фактического центра масс нужна для проверки Q.

        return dict(t=t, q=x[:, :6], dq=v[:, :6], ddq=acc[:, :6],
                    rc=x[:, :3], joints=x[:, 3:6], theta=x[:, 6:], d=d,
                    rc_actual=rc_actual, v_actual=v_actual, dd_d=dd_d, vd=v_base,
                    dtheta=v[:, 6:9], ddtheta=acc[:, 6:9], rho=rho, dd_rho=dd_rho,
                    centers=d[:, None, :] + rho, accelerations=dd_d[:, None, :] + dd_rho,
                    spin_rate=spin, tool=d+T05[:, :3, 3], R_tool=T05[:, :3, :3])

    def momentum_residual(self, tr, use_q=True):
        """Уравнение (3) в СК 0. Норма не зависит от поворота осей.
        use_q=True: Q=M*dq[:3]. False: Q по скоростям тел для диагностики.
        dK/dt содержит -v_O1 x Q_actual, поэтому при независимых полиномах
        для q и d нужно учесть разность двух значений импульса.
        """
        orbital = np.cross(tr["rho"], tr["accelerations"]) * self.M[None, :, None]
        residual = (orbital + tr["spin_rate"]).sum(axis=1)
        if use_q:
            delta_Q = sum(self.M)*(tr["dq"][:, :3] - tr["v_actual"])
            residual += np.cross(tr["vd"], delta_Q)
        return residual


