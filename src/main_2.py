"""Запуск прямой кинематики. Рядом нужны modeling.py, matrix.py и action.py."""
import numpy as np
from action import Action
import matplotlib.pyplot as plt
from optimaizer import Optimizer
from modeling_2 import Modeling

def plot_coordinates(time, positions, angles, title, labels, symbols):
    """Три линейные координаты слева, три угловые справа."""
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True,
                             constrained_layout=True)
    fig.suptitle(title, fontsize=15)
    axes[0, 0].set_title(labels[0])
    axes[0, 1].set_title(labels[1])

    for i in range(3):
        left, right = axes[i]
        left.plot(time, positions[:, i], color="#1864a4", lw=2)
        right.plot(time, angles[:, i], color="#b84d24", lw=2)
        left.set_ylabel(symbols[i] + ", м")
        right.set_ylabel(symbols[i + 3] + ", рад")
        for ax in (left, right):
            ax.grid(alpha=0.25)
            ax.set_xlim(time[0], time[-1])

    for ax in axes[-1]:
        ax.set_xlabel("Время, с")


def plot_tool(time, tool, target):
    fig = plt.figure(figsize=(12, 7), constrained_layout=True)
    fig.suptitle("Движение конца отвёртки в неподвижной системе координат",
                 fontsize=15)
    grid = fig.add_gridspec(3, 2)
    for i, name in enumerate("xyz"):
        ax = fig.add_subplot(grid[i, 0])
        ax.plot(time, tool[:, i], color="#1864a4", lw=2, label="Расчёт")
        ax.axhline(target[i], color="#b84d24", ls="--", label="Цель")
        ax.set_ylabel(name + ", м")
        ax.set_xlim(time[0], time[-1])
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend()
        if i == 2:
            ax.set_xlabel("Время, с")

    ax = fig.add_subplot(grid[:, 1], projection="3d")
    ax.plot(tool[:, 0], tool[:, 1], tool[:, 2], color="#1864a4", lw=2)
    ax.scatter(*tool[0], color="#14805e", s=55, label="Начало")
    ax.scatter(*tool[-1], color="#1864a4", s=55, label="Конец")
    ax.scatter(*target, color="#b84d24", marker="x", s=90, label="Цель")
    ax.set(xlabel="x, м", ylabel="y, м", zlabel="z, м")
    ax.legend(loc="upper left")
    # Одинаковый масштаб по трём осям, включая целевую точку.
    points = np.vstack((tool, target))
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    radius = 0.55 * np.ptp(points, axis=0).max() or 1.0
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def main():
    # Параметры системы
    L = [2, 1.8, 1.5, 0.8]
    M = [200, 60, 40, 20]

    # Желаемое положение инструмента
    target = np.array([-6, 2, 3])

    # Загрузка результатов оптимизации
    data = np.load("coefficients.npz")

    coefficients = data["coefficients"]
    T = float(data["T"])

    # Начальные значения обобщенных координат
    x0, _, _ = Action.calculate_by_coefficients(
        0, coefficients
    )

    q0 = x0[:6]
    theta0 = x0[6:9]
    d0 = x0[9:12]

    joints0 = q0[3:6]

    # Конечные значения обобщенных координат
    xf, _, _ = Action.calculate_by_coefficients(
        T, coefficients
    )

    qf = xf[:6]
    thetaf = xf[6:9]
    df = xf[9:12]

    print("Начальные координаты")
    print("q0 =", q0)
    print("theta0 =", theta0)
    print("d0 =", d0)

    print("Конечные координаты")
    print("qf =", qf)
    print("thetaf =", thetaf)
    print("df =", df)

    # Моделирование
    robot = Modeling(L, M, theta0)

    result = robot.modeling(
        T_0=0,
        T_end=T,
        T_step=0.1,
        d0=d0,
        joints0=joints0,
        qf=qf,
        thetaf=thetaf,
        df=df
    )

    time = result["time"]
    q = result["q"]
    tool = result["tool"]

    # Вывод результатов
    print("Конечная матрица инструмента")
    print(result["T05"][-1])

    print("Конечное положение инструмента, м", tool[-1])
    print("Цель, м", target)

    print(
        f"Расстояние до цели "
        f"{np.linalg.norm(tool[-1] - target):.4f} м"
    )

    print(
        "Конечная невязка центра масс, м",
        result["residual_c"][-1]
    )

    # Графики управляемых координат
    plot_coordinates(
        time, q[:, :3], q[:, 3:6],
        "Управляемые координаты",
        ("Заданный центр масс системы", "Углы в шарнирах"),
        ["$q_1$", "$q_2$", "$q_3$",
         "$q_4$", "$q_5$", "$q_6$"]
    )

    # Графики неуправляемых координат
    plot_coordinates(
        time, result["d"], result["theta"],
        "Неуправляемые координаты",
        ("Положение основания", "Ориентация основания"),
        ["$d_1$", "$d_2$", "$d_3$",
         r"$\theta_1$", r"$\theta_2$", r"$\theta_3$"]
    )

    # Графики движения инструмента
    plot_tool(time, tool, target)

    plt.show()




if __name__ == "__main__":
    main()
