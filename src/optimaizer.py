"""Метод имитации отжига по Efimova et al., раздел 4, Program algorithm.
Углы в радианах, расстояния в метрах, время в секундах.
Запуск python optimaizer.py — короткий тест. Для полного запуска см. ниже.
"""
import numpy as np
from optimizer_constrained import Optimizer as RobotModel
from modeling_2 import Modeling


class Optimizer(RobotModel):
    # Из RobotModel берём начальную конфигурацию, траекторию и механику.
    # Родительский метод solve (SLSQP) здесь не вызывается.

    def coefficients(self, xf):
        """Строки: q1..q6, theta1..theta3, d1..d3. Столбцы: a0..a5."""
        delta = np.asarray(xf, dtype=float).reshape(12) - self.x0
        a = np.zeros((12, 6))
        a[:, 0] = self.x0
        a[:, 3] = 10 * delta / self.T**3
        a[:, 4] = -15 * delta / self.T**4
        a[:, 5] = 6 * delta / self.T**5
        return a

    def terminal_cost(self, x, Xd):
        """Стоимость перемещения и два штрафа в конце движения."""
        qf, thetaf, df = x[:6], x[6:9], x[9:]
        geometry = self.robot.geometry(qf[3:], thetaf, df)
        T05, rc = geometry[4], geometry[-1]

        motion = np.sum(self.weights * (qf - self.q0)**2)
        pose_error = T05[:3, :] - Xd[:3, :]
        center_error = qf[:3] - rc
        return motion + 1e6 * (np.sum(pose_error**2) + np.sum(center_error**2))

    def dynamics_cost(self, x):
        """Квадраты невязок (3) в T/4, T/2, 3T/4. Импульс Q = M*dq[:3]."""
        tr = self.trajectory(x, n=5)
        residual = self.momentum_residual(tr, use_q=True)[1:4]
        return 1e6 * np.sum(residual**2)

    def objective(self, x, Xd):
        return self.terminal_cost(x, Xd) + self.dynamics_cost(x)

    def solve(self, Xd, starts=1, seed=42, *, T0=100, Tmin=1,
              alpha=0.999, max_iterations=1000, verbose=False):
        """Возвращает qf, thetaf, df. Полный режим по умолчанию долгий.
        starts > 1 запускает несколько цепей и выбирает лучшую из конечных.
        self.best_x хранит лучшую посещённую точку, self.xf — возвращённую.
        """
        Xd = np.asarray(Xd, dtype=float)
        if Xd.shape != (4, 4) or not np.isfinite(Xd).all():
            raise ValueError("Xd должна быть матрицей 4x4")
        R = Xd[:3, :3]
        if (not np.allclose(Xd[3], [0, 0, 0, 1]) or np.linalg.det(R) <= 0
                or not np.allclose(R.T @ R, np.eye(3), atol=2e-4)):
            raise ValueError("Проверь ориентацию и последнюю строку Xd")
        if not (0 < Tmin < T0 < np.inf and 0 < alpha < 1):
            raise ValueError("Нужны 0 < Tmin < T0 и 0 < alpha < 1")
        if starts < 1 or max_iterations < 1:
            raise ValueError("Число запусков и число попыток должны быть положительными")

        rng = np.random.default_rng(seed)
        self.history = []  # номер запуска, температура, F, число принятых переходов
        initial_cost = self.objective(self.x0, Xd)
        self.best_x = self.x0.copy()
        self.best_cost = initial_cost
        final_cost = np.inf

        for run in range(starts):
            x = self.x0.copy()
            cost = initial_cost
            temp = T0
            while temp > Tmin:
                accepted = 0
                for _ in range(max_iterations):
                    # Распределение rand не указано. Берём независимые U(-1, 1).
                    candidate = x + temp * rng.uniform(-1, 1, 12)

                    # Правило Метрополиса: F_new <= F_old - temp*log(U).
                    # Если уже первые слагаемые больше порога, полная сумма
                    # тоже больше него, поэтому расчёт динамики можно пропустить.
                    limit = cost - temp * np.log(1.0 - rng.random())
                    new_cost = self.terminal_cost(candidate, Xd)
                    if new_cost > limit:
                        continue
                    new_cost += self.dynamics_cost(candidate)
                    if new_cost <= limit:
                        x, cost = candidate, new_cost
                        accepted += 1
                        if cost < self.best_cost:
                            self.best_x = x.copy()
                            self.best_cost = cost

                self.history.append((run + 1, temp, cost, accepted))
                if verbose and len(self.history) % 100 == 0:
                    print(f"Запуск {run+1}, температура {temp:.5g}, F = {cost:.8g}", flush=True)
                temp *= alpha

            # Псевдокод авторов возвращает последнее принятое состояние.
            if cost < final_cost:
                self.xf = x.copy()
                final_cost = cost

        self.coef = self.coefficients(self.xf)
        tr = self.trajectory(self.xf, n=1001)
        centers = np.linalg.norm(tr["rc"] - tr["rc_actual"], axis=1)
        torque = np.linalg.norm(self.momentum_residual(tr, use_q=True), axis=1)
        self.info = dict(initial_objective=initial_cost, objective=final_cost,
                         best_objective=self.best_cost, attempts=len(self.history)*max_iterations,
                         tool=tr["tool"][-1],
                         position_error_m=np.linalg.norm(tr["tool"][-1]-Xd[:3,3]),
                         rotation_error_fro=np.linalg.norm(tr["R_tool"][-1]-R),
                         center_error_m=centers[-1], max_center_error_m=centers.max(),
                         peak_moment_residual_Nm=torque.max())
        return self.xf[:6].copy(), self.xf[6:9].copy(), self.xf[9:].copy()


if __name__ == "__main__":
    robot = Modeling([2, 1.8, 1.5, .8], [200, 60, 40, 20], np.deg2rad([15, 15, 30]))
    solver = Optimizer(robot, np.deg2rad([15, -60, 7.5]), [4, 1.8, -1], T=100)
    Xd = np.array([[ .9061, -.1951,  .3753, -6],
                   [ .3474,  .8494, -.3973,  2],
                   [-.2413,  .4904,  .8374,  3],
                   [     0,      0,      0,  1]])

    # Короткая проверка. Полный режим: solver.solve(Xd, seed=42, verbose=True)
    qf, thetaf, df = solver.solve(Xd, seed=42,verbose = True)
    print("qf =", qf, "\nthetaf =", thetaf, "\ndf =", df)
    print("Коэффициенты q4, q5, q6 по строкам, от a0 до a5")
    print(solver.coef[3:6])
    print(solver.info)
    # Сохранение найденных коэффициентов
    np.savez(
    "coefficients.npz",
    coefficients=solver.coef,
    T=solver.T
    )