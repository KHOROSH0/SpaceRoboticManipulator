"""Положить рядом с inverse_kinematics_article.py, matrix.py, modeling.py, action.py."""
import numpy as np
import sys
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from inverse_kinematics_article import InverseKinematics
from modeling import Modeling

Xd = np.array([[ .9061, -.1951,  .3753, -6],
               [ .3474,  .8494, -.3973,  2],
               [-.2413,  .4904,  .8374,  3],
               [     0,      0,      0,  1]])
published = np.array([-4.1879, -1.0331, .9708, 1.2085, .5054, 3.623,
                      -1.5829, 2.7419, .606, -3.4857, -1.7807, .348])


def make_robot():
    return InverseKinematics(
        L=[2, 1.8, 1.5, .8], M=[200, 60, 40, 20],
        joints0=np.deg2rad([15, -60, 7.5]), theta0=np.deg2rad([15, 15, 30]),
        d0=[4, 1.8, -1], Xd=Xd, T=100)


def residuals(x, robot):
    # x = [q1,...,q6, theta1,...,theta3, d1,...,d3]
    tr = robot.trajectory(x, n=5)
    motion = np.sqrt(robot.weights) * (x[:6] - robot.x0[:6])
    pose = robot.forward(x[9:], x[6:9], x[3:6])[:3] - robot.Xd[:3]
    moment = robot.momentum_residual(tr)[1:4]
    center = x[:3] - tr["rc_actual"][-1]
    return np.r_[motion, np.sqrt(robot.penalty)*np.r_[pose.ravel(), moment.ravel(), center]]


def guesses(robot, count=150):
    yield robot.x0
    yield published
    rng = np.random.default_rng(42)
    for i in range(count):
        angles = robot.x0[3:9].copy()
        if i:
            angles += rng.uniform(-np.pi, np.pi, 6)
        joints, theta = angles[:3], angles[3:]
        d = robot.Xd[:3, 3] - robot.forward(np.zeros(3), theta, joints)[:3, 3]
        yield np.r_[robot.center_of_mass(d, theta, joints), angles, d]


def solve(robot, start):
    result = least_squares(residuals, start, args=(robot,), method="lm",
                           ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=300)
    assert np.isclose(2*result.cost, robot.objective(result.x), rtol=1e-9)
    return result


def check(robot, x):
    qf, thetaf, df = x[:6], x[6:9], x[9:]
    model = Modeling(robot.L, robot.M, robot.theta0)
    data = model.modeling(0, robot.T, robot.T/1000, robot.d0, robot.joints0, qf, thetaf, df)
    tr = robot.trajectory(x, n=1001)
    np.testing.assert_allclose(data["tool"], tr["tool"], atol=1e-10)
    np.testing.assert_allclose(data["rc"], tr["rc_actual"], atol=1e-10)
    err = np.linalg.norm(data["residual_c"], axis=1)
    torque = np.linalg.norm(robot.momentum_residual(tr), axis=1)
    print("qf =", qf.tolist(), "\nthetaf =", thetaf.tolist(), "\ndf =", df.tolist())
    print("F =", robot.objective(x))
    print("T05 =", data["T05"][-1])
    print("Ошибка положения, м", np.linalg.norm(data["tool"][-1]-robot.Xd[:3, 3]))
    print("Ошибка вращения (норма Фробениуса)", np.linalg.norm(data["R_tool"][-1]-robot.Xd[:3,:3]))
    U, _, Vt = np.linalg.svd(robot.Xd[:3,:3])
    relative = (U @ Vt).T @ data["R_tool"][-1]
    print("Ошибка ориентации, град", np.degrees(Rotation.from_matrix(relative).magnitude()))
    print("Центр масс, м (конец, максимум)", err[-1], err.max())
    print("Невязка, Н·м (три точки, максимум)", torque[[250,500,750]], torque.max())
    return data


if __name__ == "__main__":
    robot = make_robot()
    print("F для опубликованных координат", robot.objective(published))
    results = []
    for i, start in enumerate(guesses(robot)):
        # Быстрая проверка лучшего старта. Для всех 152: python optimize_article.py --all
        if "--all" not in sys.argv and i != 68:
            continue
        opt = solve(robot, start)
        print(i, "F =", 2*opt.cost, "сходимость", opt.success, flush=True)
        results.append(opt)
    best = min(results, key=lambda r: r.cost)
    data = check(robot, best.x)
