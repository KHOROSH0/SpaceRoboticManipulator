
import numpy as np
import matplotlib.pyplot as plt
from modeling import Modeling
def main():
    # Pararametres
    # lenght of bodies
    L1,L2,L3,L4 = np.array([2.0, 1.8,1.5, 0.8])

    # Mass of bodies
    M1,M2,M3,M4 = np.array([200, 60, 40, 20])

    # Angles of box
    theta1, theta2, theta3 = np.array([np.pi/6, np.pi/12, -np.pi/12])

    # d of the system
    d1,d2,d3 = [1,2,-1]
    # parametres of modeling
    T0 = 0
    T_end = 60
    T_step = 0.1
    model = Modeling(L = [L1,L2,L3,L4], M = [M1,M2,M3,M4], theta0= [theta1, theta2, theta3])
    q,d,time = model.modeling(T_0=T0, T_end=T_end, T_step=T_step, d0 = [d1,d2,d3])
    
        # graphs 


    # Создаем массив значений времени от 0 до 100 (например, секунд)
    # 500 точек для плавных линий
    t_values = np.linspace(0, T_end, int((T_end - T0)/T_step) + 1)

    # Вычисляем все значения

    # Создаем окно с двумя графиками (1 строка, 2 колонки)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- ГРАФИК 1: q(t) ---
    # Цикл для отрисовки каждого q от q1 до q6
    for i, q in enumerate(q, start=1):
        ax1.plot(t_values, q, label=f'q{i}(t)')
    
    ax1.set_title('Зависимость q(t)')
    ax1.set_xlabel('Время t')
    ax1.set_ylabel('Значение q')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend() # Показывает легенду (какой цвет какой линии)

    # --- ГРАФИК 2: d(t) ---
    # Цикл для отрисовки каждого d от d1 до d3
    for i, d in enumerate(d, start=1):
        ax2.plot(t_values, d, label=f'd{i}(t)', linewidth=2)
    
    ax2.set_title('Зависимость d(t)')
    ax2.set_xlabel('Время t')
    ax2.set_ylabel('Значение d')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    # Автоматически подгоняет расположение элементов, чтобы ничего не наезжало
    plt.tight_layout()

    # Показывает графики на экране
    plt.show()   

            


if __name__ =="__main__":
    main()