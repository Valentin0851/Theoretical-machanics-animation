import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.widgets as widgets
from scipy.optimize import minimize

# Параметры механизма
L = 0.141  # Длина каждого звена

# Глобальные переменные для управления анимацией
global_speed_factor = 1.0
is_playing = False
current_time = 0.0
current_frame = 0
pause_at_time = None
animation_running = False

# Параметры анимации
t_start = 0.0
t_end = 1.0
fps = 30
total_frames = int((t_end - t_start) * fps)
t = np.linspace(t_start, t_end, total_frames)

# ФОРМУЛЫ ДЛЯ ЗАКОНОВ ДВИЖЕНИЯ
def law_phi1(t_val):
    """Закон движения первого звена: φ₁(t) = π(1.5t - 0.5t²)/4"""
    return np.pi * (1.5*t_val - 0.5*t_val**2) / 4

def law_point_A_x(t_val):
    """Xa = 0.25 + 0.05t"""
    return 0.25 + 0.05 * t_val

def law_point_A_y(t_val):
    """Ya = 0.1 + 0.05t - 0.05t^2"""
    return 0.1 + 0.05 * t_val - 0.05 * t_val**2

# Производные для скоростей
def law_phi1_derivative(t_val):
    """Производная φ₁'(t) = π(1.5 - t)/4"""
    return np.pi * (1.5 - t_val) / 4

def law_point_A_x_derivative(t_val):
    """Производная Xa' = 0.05"""
    return 0.05

def law_point_A_y_derivative(t_val):
    """Производная Ya' = 0.05 - 0.1t"""
    return 0.05 - 0.1 * t_val

# Вторые производные для ускорений
def law_phi1_second_derivative(t_val):
    """Вторая производная φ₁''(t) = -π/4"""
    return -np.pi / 4

def law_point_A_x_second_derivative(t_val):
    """Вторая производная Xa'' = 0"""
    return 0.0

def law_point_A_y_second_derivative(t_val):
    """Вторая производная Ya'' = -0.1"""
    return -0.1

# Глобальная переменная для хранения предыдущих углов (для плавности)
last_angles = None

def calculate_angles_for_target(x_target, y_target, phi1):
    """Вычисляет углы phi2 и phi3 для достижения целевой точки при заданном phi1"""
    global last_angles
    
    def objective(angles):
        phi2, phi3 = angles
        # Координаты конца третьего звена
        x3 = L * np.cos(phi1) + L * np.cos(phi2) + L * np.cos(phi3)
        y3 = L * np.sin(phi1) + L * np.sin(phi2) + L * np.sin(phi3)
        # Ошибка - расстояние до целевой точки
        error = np.sqrt((x3 - x_target)**2 + (y3 - y_target)**2)
        
        # Дополнительное условие: второе звено в 4-й четверти (x2>0, y2<0)
        x2 = L * np.cos(phi1) + L * np.cos(phi2)
        y2 = L * np.sin(phi1) + L * np.sin(phi2)
        if not (x2 > 0 and y2 < 0):  # Если второе звено не в 4-й четверти
            error += 10.0  # Большой штраф
            
        # Для плавности: штраф за большие изменения углов
        if last_angles is not None:
            angle_change = np.sqrt((phi2 - last_angles[0])**2 + (phi3 - last_angles[1])**2)
            error += 0.1 * angle_change
            
        return error
    
    # Начальные приближения
    if last_angles is not None:
        x0 = last_angles  # Используем предыдущие углы для плавности
    else:
        x0 = [5.8, 0.5]  # phi2≈332°, phi3≈29°
    
    # Минимизация ошибки с увеличенным количеством итераций
    result = minimize(objective, x0, method='Nelder-Mead', 
                     options={'maxiter': 1000, 'xatol': 1e-8, 'fatol': 1e-8})
    
    if result.success:
        last_angles = result.x
        return result.x
    else:
        print(f"Ошибка оптимизации в t={current_time:.2f}, ошибка={result.fun:.6f}")
        # Пробуем другие начальные значения
        best_error = float('inf')
        best_angles = x0
        
        for attempt in range(5):
            x0_alt = [np.random.uniform(5.5, 6.0), np.random.uniform(0.0, 1.0)]
            result_alt = minimize(objective, x0_alt, method='Nelder-Mead',
                                options={'maxiter': 500, 'xatol': 1e-8, 'fatol': 1e-8})
            if result_alt.success and result_alt.fun < best_error:
                best_error = result_alt.fun
                best_angles = result_alt.x
        
        if best_error < float('inf'):
            last_angles = best_angles
            return best_angles
        else:
            return x0

def calculate_angular_velocities(phi1, phi2, phi3, t_val):
    """Вычисляет угловые скорости звеньев"""
    # Угловая скорость первого звена (известна из закона движения)
    omega1 = law_phi1_derivative(t_val)
    
    # Для вычисления omega2 и omega3 решаем систему уравнений
    # на основе скоростей точки A
    xA_dot = law_point_A_x_derivative(t_val)
    yA_dot = law_point_A_y_derivative(t_val)
    
    # Матрица коэффициентов для системы уравнений
    A = np.array([
        [-L*np.sin(phi2) - L*np.sin(phi3), -L*np.sin(phi3)],
        [L*np.cos(phi2) + L*np.cos(phi3), L*np.cos(phi3)]
    ])
    
    # Вектор правых частей
    b = np.array([
        xA_dot + L*omega1*np.sin(phi1),
        yA_dot - L*omega1*np.cos(phi1)
    ])
    
    try:
        # Решаем систему уравнений
        omega2, omega3 = np.linalg.solve(A, b)
        return omega1, omega2, omega3
    except:
        # Если матрица вырождена, возвращаем нулевые скорости
        return omega1, 0, 0

def calculate_angular_accelerations(phi1, phi2, phi3, omega1, omega2, omega3, t_val):
    """Вычисляет угловые ускорения звеньев"""
    # Угловое ускорение первого звена
    epsilon1 = law_phi1_second_derivative(t_val)
    
    # Вторые производные координат точки A
    xA_ddot = law_point_A_x_second_derivative(t_val)
    yA_ddot = law_point_A_y_second_derivative(t_val)
    
    # Матрица коэффициентов (такая же как для скоростей)
    A = np.array([
        [-L*np.sin(phi2) - L*np.sin(phi3), -L*np.sin(phi3)],
        [L*np.cos(phi2) + L*np.cos(phi3), L*np.cos(phi3)]
    ])
    
    # Вектор правых частей для ускорений
    b_ddot = np.array([
        xA_ddot + L*epsilon1*np.sin(phi1) + L*omega1**2*np.cos(phi1) +
        L*omega2**2*np.cos(phi2) + L*omega3**2*np.cos(phi3),
        yA_ddot - L*epsilon1*np.cos(phi1) + L*omega1**2*np.sin(phi1) +
        L*omega2**2*np.sin(phi2) + L*omega3**2*np.sin(phi3)
    ])
    
    try:
        epsilon2, epsilon3 = np.linalg.solve(A, b_ddot)
        return epsilon1, epsilon2, epsilon3
    except:
        return epsilon1, 0, 0

def calculate_point_velocities(phi1, phi2, phi3, omega1, omega2, omega3):
    """Вычисляет скорости всех характерных точек"""
    # Координаты точек
    xO, yO = 0, 0
    xA = L * np.cos(phi1)
    yA = L * np.sin(phi1)
    xB = xA + L * np.cos(phi2)
    yB = yA + L * np.sin(phi2)
    xC = xB + L * np.cos(phi3)
    yC = yB + L * np.sin(phi3)
    
    # Точка M - середина второго звена
    xM = xA + 0.5 * L * np.cos(phi2)
    yM = yA + 0.5 * L * np.sin(phi2)
    
    # Скорости точек
    vA = np.array([-L * omega1 * np.sin(phi1), L * omega1 * np.cos(phi1)])
    vB = vA + np.array([-L * omega2 * np.sin(phi2), L * omega2 * np.cos(phi2)])
    vC = vB + np.array([-L * omega3 * np.sin(phi3), L * omega3 * np.cos(phi3)])
    vM = vA + np.array([-0.5 * L * omega2 * np.sin(phi2), 0.5 * L * omega2 * np.cos(phi2)])
    
    return (xO, yO), (xA, yA), (xB, yB), (xC, yC), (xM, yM), vA, vB, vC, vM

def calculate_point_accelerations(phi1, phi2, phi3, omega1, omega2, omega3, epsilon1, epsilon2, epsilon3):
    """Вычисляет ускорения всех характерных точек"""
    # Ускорения точек
    aA = np.array([
        -L * epsilon1 * np.sin(phi1) - L * omega1**2 * np.cos(phi1),
        L * epsilon1 * np.cos(phi1) - L * omega1**2 * np.sin(phi1)
    ])
    
    aB = aA + np.array([
        -L * epsilon2 * np.sin(phi2) - L * omega2**2 * np.cos(phi2),
        L * epsilon2 * np.cos(phi2) - L * omega2**2 * np.sin(phi2)
    ])
    
    aC = aB + np.array([
        -L * epsilon3 * np.sin(phi3) - L * omega3**2 * np.cos(phi3),
        L * epsilon3 * np.cos(phi3) - L * omega3**2 * np.sin(phi3)
    ])
    
    aM = aA + np.array([
        -0.5 * L * epsilon2 * np.sin(phi2) - 0.5 * L * omega2**2 * np.cos(phi2),
        0.5 * L * epsilon2 * np.cos(phi2) - 0.5 * L * omega2**2 * np.sin(phi2)
    ])
    
    return aA, aB, aC, aM

def calculate_mcs(phi1, phi2, phi3, omega1, omega2, omega3, vA, vB, vC):
    """Вычисляет МЦС (мгновенный центр скоростей) для каждого звена"""
    
    # Координаты точек
    xA = L * np.cos(phi1)
    yA = L * np.sin(phi1)
    xB = xA + L * np.cos(phi2)
    yB = yA + L * np.sin(phi2)
    xC = xB + L * np.cos(phi3)
    yC = yB + L * np.sin(phi3)
    
    # Звено 1 (вращается вокруг точки O)
    mcs1 = np.array([0, 0])
    mcs1_exists = True
    
    # Звено 2
    if abs(omega2) > 1e-6:  # Вращательное движение
        try:
            vA_dir = vA / (np.linalg.norm(vA) + 1e-10)
            vB_dir = vB / (np.linalg.norm(vB) + 1e-10)
            
            perp_A = np.array([-vA_dir[1], vA_dir[0]])
            perp_B = np.array([-vB_dir[1], vB_dir[0]])
            
            A_mat = np.array([perp_A, -perp_B]).T
            b_vec = np.array([xB - xA, yB - yA])
            
            t_values = np.linalg.solve(A_mat, b_vec)
            mcs2 = np.array([xA, yA]) + t_values[0] * perp_A
            mcs2_exists = True
        except:
            # Альтернативный расчет
            dist = np.linalg.norm(vA) / abs(omega2)
            perp_dir = np.array([-vA[1], vA[0]]) / (np.linalg.norm(vA) + 1e-10)
            mcs2 = np.array([xA, yA]) + (dist if omega2 > 0 else -dist) * perp_dir
            mcs2_exists = True
    else:  # Поступательное движение
        mcs2 = np.array([np.inf, np.inf])  # Бесконечность
        mcs2_exists = False
    
    # Звено 3
    if abs(omega3) > 1e-6:  # Вращательное движение
        try:
            vB_dir = vB / (np.linalg.norm(vB) + 1e-10)
            vC_dir = vC / (np.linalg.norm(vC) + 1e-10)
            
            perp_B = np.array([-vB_dir[1], vB_dir[0]])
            perp_C = np.array([-vC_dir[1], vC_dir[0]])
            
            A_mat = np.array([perp_B, -perp_C]).T
            b_vec = np.array([xC - xB, yC - yB])
            
            t_values = np.linalg.solve(A_mat, b_vec)
            mcs3 = np.array([xB, yB]) + t_values[0] * perp_B
            mcs3_exists = True
        except:
            dist = np.linalg.norm(vB) / abs(omega3)
            perp_dir = np.array([-vB[1], vB[0]]) / (np.linalg.norm(vB) + 1e-10)
            mcs3 = np.array([xB, yB]) + (dist if omega3 > 0 else -dist) * perp_dir
            mcs3_exists = True
    else:  # Поступательное движение
        mcs3 = np.array([np.inf, np.inf])  # Бесконечность
        mcs3_exists = False
    
    return mcs1, mcs2, mcs3, mcs1_exists, mcs2_exists, mcs3_exists

def calculate_mcu(phi1, phi2, phi3, omega1, omega2, omega3, epsilon1, epsilon2, epsilon3, aA, aB, aC):
    """Вычисляет МЦУ (мгновенный центр ускорений) для каждого звена"""
    
    # Координаты точек
    xA = L * np.cos(phi1)
    yA = L * np.sin(phi1)
    xB = xA + L * np.cos(phi2)
    yB = yA + L * np.sin(phi2)
    
    # Звено 1
    mcu1 = np.array([0, 0])
    mcu1_exists = True
    
    # Звено 2
    total_effect = epsilon2**2 + omega2**4
    if total_effect > 1e-10:  # Есть вращательный эффект
        try:
            # Расчет МЦУ для звена 2
            dist = np.linalg.norm(aA) / np.sqrt(total_effect)
            if abs(epsilon2) > 1e-6:
                angle_to_mcu = np.arctan2(-omega2**2, epsilon2)
                dir_vector = np.array([np.cos(phi2 + angle_to_mcu), np.sin(phi2 + angle_to_mcu)])
                mcu2 = np.array([xA, yA]) + dist * dir_vector
                mcu2_exists = True
            else:
                mcu2 = np.array([np.inf, np.inf])  # Бесконечность
                mcu2_exists = False
        except:
            mcu2 = np.array([np.inf, np.inf])
            mcu2_exists = False
    else:  # Чисто поступательное движение
        mcu2 = np.array([np.inf, np.inf])
        mcu2_exists = False
    
    # Звено 3 (упрощенный расчет)
    total_effect3 = epsilon3**2 + omega3**4
    if total_effect3 > 1e-10:
        try:
            dist = np.linalg.norm(aB) / np.sqrt(epsilon3**2 + omega3**4)
            if abs(epsilon3) > 1e-6:
                angle_to_mcu = np.arctan2(-omega3**2, epsilon3)
                dir_vector = np.array([np.cos(phi3 + angle_to_mcu), np.sin(phi3 + angle_to_mcu)])
                mcu3 = np.array([xB, yB]) + dist * dir_vector
                mcu3_exists = True
            else:
                mcu3 = np.array([np.inf, np.inf])
                mcu3_exists = False
        except:
            mcu3 = np.array([np.inf, np.inf])
            mcu3_exists = False
    else:
        mcu3 = np.array([np.inf, np.inf])
        mcu3_exists = False
    
    return mcu1, mcu2, mcu3, mcu1_exists, mcu2_exists, mcu3_exists

# Вычисляем начальные углы для нужной конфигурации
initial_phi1 = law_phi1(0.0)
initial_phi2, initial_phi3 = calculate_angles_for_target(0.25, 0.1, initial_phi1)

print("НАЧАЛЬНОЕ ПОЛОЖЕНИЕ (L=0.141):")
print(f"2 звено в 4-й четверти, конец 3 звена в (0.25, 0.1)")
print(f"φ₁ = {initial_phi1:.6f} рад ({np.degrees(initial_phi1):.2f}°)")
print(f"φ₂ = {initial_phi2:.6f} рад ({np.degrees(initial_phi2):.2f}°)")
print(f"φ₃ = {initial_phi3:.6f} рад ({np.degrees(initial_phi3):.2f}°)")

# Создаем фигуру
fig = plt.figure(figsize=(16, 12))

# Основная область анимации
ax_main = plt.axes([0.1, 0.35, 0.8, 0.6])

# Элементы управления
ax_speed_slider = plt.axes([0.2, 0.25, 0.6, 0.03])
ax_pause_time_text = plt.axes([0.1, 0.18, 0.15, 0.04])
ax_play_button = plt.axes([0.3, 0.18, 0.1, 0.04])
ax_reset_button = plt.axes([0.42, 0.18, 0.1, 0.04])
ax_set_pause_button = plt.axes([0.55, 0.18, 0.15, 0.04])

# Настройка области
ax_main.set_xlim(-0.3, 0.6)
ax_main.set_ylim(-0.4, 0.4)
ax_main.set_aspect('equal')
ax_main.grid(True, alpha=0.3)
ax_main.set_title(f'Три звена (L={L}) - МЦС, МЦУ и кинематические характеристики', fontsize=14)
ax_main.set_xlabel('X')
ax_main.set_ylabel('Y')
text_O = ax_main.text(0, 0, 'O', fontsize=10, ha='right', va='bottom')
text_A = ax_main.text(0, 0, 'A', fontsize=10, ha='right', va='bottom')
text_B = ax_main.text(0, 0, 'B', fontsize=10, ha='right', va='bottom')
text_C = ax_main.text(0, 0, 'C', fontsize=10, ha='right', va='bottom')
text_M = ax_main.text(0, 0, 'M', fontsize=10, ha='right', va='bottom')

# Создаем линии для звеньев
(line1,) = ax_main.plot([], [], 'o-', lw=4, color='blue', label='Звено 1', markersize=6)
(line2,) = ax_main.plot([], [], 'o-', lw=3, color='red', label='Звено 2', markersize=6)
(line3,) = ax_main.plot([], [], 'o-', lw=2, color='green', label='Звено 3', markersize=6)

# Точки механизма
(point_O,) = ax_main.plot([], [], 'ko', markersize=8, label='Точка O')
(point_A,) = ax_main.plot([], [], 'bo', markersize=6, label='Точка A')
(point_B,) = ax_main.plot([], [], 'ro', markersize=6, label='Точка B')
(point_C,) = ax_main.plot([], [], 'go', markersize=6, label='Точка C')
(point_M,) = ax_main.plot([], [], 'mo', markersize=8, label='Точка M (середина 2)')

# Векторы скоростей
scale_v = 0.5  # Масштаб для векторов скоростей
(vA_arrow,) = ax_main.plot([], [], 'b-', lw=2, label='vA')
(vB_arrow,) = ax_main.plot([], [], 'r-', lw=2, label='vB')
(vC_arrow,) = ax_main.plot([], [], 'g-', lw=2, label='vC')
(vM_arrow,) = ax_main.plot([], [], 'm-', lw=2, label='vM')

# Векторы ускорений - УМЕНЬШЕННЫЙ МАСШТАБ
scale_a = 0.9 
(aA_arrow,) = ax_main.plot([], [], 'b--', lw=2, label='aA')
(aB_arrow,) = ax_main.plot([], [], 'r--', lw=2, label='aB')
(aC_arrow,) = ax_main.plot([], [], 'g--', lw=2, label='aC')
(aM_arrow,) = ax_main.plot([], [], 'm--', lw=2, label='aM')

# МЦС (мгновенные центры скоростей)
(mcs1_point,) = ax_main.plot([], [], 'bs', markersize=8, label='МЦС1')
(mcs2_point,) = ax_main.plot([], [], 'rs', markersize=8, label='МЦС2')
(mcs3_point,) = ax_main.plot([], [], 'gs', markersize=8, label='МЦС3')

# МЦУ (мгновенные центры ускорений)
(mcu1_point,) = ax_main.plot([], [], 'b*', markersize=10, label='МЦУ1')
(mcu2_point,) = ax_main.plot([], [], 'r*', markersize=10, label='МЦУ2')
(mcu3_point,) = ax_main.plot([], [], 'g*', markersize=10, label='МЦУ3')

# Линии от точек до МЦС (для визуализации)
(mcs1_line,) = ax_main.plot([], [], 'b:', alpha=0.5, lw=1)
(mcs2_line,) = ax_main.plot([], [], 'r:', alpha=0.5, lw=1)
(mcs3_line,) = ax_main.plot([], [], 'g:', alpha=0.5, lw=1)

# Линии от точек до МЦУ (для визуализации)
(mcu1_line,) = ax_main.plot([], [], 'b-.', alpha=0.5, lw=1)
(mcu2_line,) = ax_main.plot([], [], 'r-.', alpha=0.5, lw=1)
(mcu3_line,) = ax_main.plot([], [], 'g-.', alpha=0.5, lw=1)

# Текст информации
info_text = ax_main.text(0.02, 0.98, '', transform=ax_main.transAxes, 
                        verticalalignment='top', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# Текст для скоростей и ускорений
velocity_text = ax_main.text(0.02, 0.45, '', transform=ax_main.transAxes, 
                           verticalalignment='top', fontsize=7,
                           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# Текст для МЦС и МЦУ
mcs_mcu_text = ax_main.text(0.02, 0.02, '', transform=ax_main.transAxes, 
                          verticalalignment='bottom', fontsize=7,
                          bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# Элементы управления
speed_slider = widgets.Slider(ax_speed_slider, 'Скорость', 0.1, 3.0, valinit=1.0)
pause_time_text = widgets.TextBox(ax_pause_time_text, 'Пауза в (с):', initial="")
button_play = widgets.Button(ax_play_button, 'Пуск')
button_reset = widgets.Button(ax_reset_button, 'Сброс')
button_set_pause = widgets.Button(ax_set_pause_button, 'Установить паузу')

# Переменная для анимации
ani = None

def update_mechanism_position(time_value):
    """Обновляет положение механизма для заданного времени"""
    
    # Угол первого звена по закону движения
    phi1 = law_phi1(time_value)
    
    # Целевые координаты точки A
    xA_target = law_point_A_x(time_value)
    yA_target = law_point_A_y(time_value)
    
    # Вычисляем углы второго и третьего звеньев
    phi2, phi3 = calculate_angles_for_target(xA_target, yA_target, phi1)
    
    # Расчет координат всех точек
    x1 = L * np.cos(phi1)
    y1 = L * np.sin(phi1)
    x2 = x1 + L * np.cos(phi2)
    y2 = y1 + L * np.sin(phi2)
    x3 = x2 + L * np.cos(phi3)
    y3 = y2 + L * np.sin(phi3)
    
    # Точка M - середина второго звена
    xM = x1 + 0.5 * L * np.cos(phi2)
    yM = y1 + 0.5 * L * np.sin(phi2)
    
    # Вычисляем угловые скорости
    omega1, omega2, omega3 = calculate_angular_velocities(phi1, phi2, phi3, time_value)
    
    # Вычисляем угловые ускорения
    epsilon1, epsilon2, epsilon3 = calculate_angular_accelerations(phi1, phi2, phi3, 
                                                                 omega1, omega2, omega3, time_value)
    
    # Вычисляем скорости и ускорения точек
    points = calculate_point_velocities(phi1, phi2, phi3, omega1, omega2, omega3)
    (xO, yO), (xA, yA), (xB, yB), (xC, yC), (xM, yM), vA, vB, vC, vM = points
    
    aA, aB, aC, aM = calculate_point_accelerations(phi1, phi2, phi3, 
                                                  omega1, omega2, omega3, 
                                                  epsilon1, epsilon2, epsilon3)
    
    # Вычисляем МЦС и МЦУ (теперь они возвращают 6 значений вместо 3)
    mcs1, mcs2, mcs3, mcs1_exists, mcs2_exists, mcs3_exists = calculate_mcs(phi1, phi2, phi3, omega1, omega2, omega3, vA, vB, vC)
    mcu1, mcu2, mcu3, mcu1_exists, mcu2_exists, mcu3_exists = calculate_mcu(phi1, phi2, phi3, omega1, omega2, omega3, 
                                                                           epsilon1, epsilon2, epsilon3, aA, aB, aC)
    
    # ОБНОВЛЯЕМ ГРАФИКУ
    line1.set_data([0, x1], [0, y1])
    line2.set_data([x1, x2], [y1, y2])
    line3.set_data([x2, x3], [y2, y3])
    
    # Обновляем точки
    point_O.set_data([0], [0])
    point_A.set_data([xA], [yA])
    point_B.set_data([xB], [yB])
    point_C.set_data([xC], [yC])
    point_M.set_data([xM], [yM])
    
    # Обновляем векторы скоростей
    vA_arrow.set_data([xA, xA + scale_v * vA[0]], [yA, yA + scale_v * vA[1]])
    vB_arrow.set_data([xB, xB + scale_v * vB[0]], [yB, yB + scale_v * vB[1]])
    vC_arrow.set_data([xC, xC + scale_v * vC[0]], [yC, yC + scale_v * vC[1]])
    vM_arrow.set_data([xM, xM + scale_v * vM[0]], [yM, yM + scale_v * vM[1]])
    
    # Обновляем векторы ускорений (с уменьшенным масштабом)
    aA_arrow.set_data([xA, xA + scale_a * aA[0]], [yA, yA + scale_a * aA[1]])
    aB_arrow.set_data([xB, xB + scale_a * aB[0]], [yB, yB + scale_a * aB[1]])
    aC_arrow.set_data([xC, xC + scale_a * aC[0]], [yC, yC + scale_a * aC[1]])
    aM_arrow.set_data([xM, xM + scale_a * aM[0]], [yM, yM + scale_a * aM[1]])
    
    # Обновляем МЦС (только если они существуют)
    if mcs1_exists:
        mcs1_point.set_data([mcs1[0]], [mcs1[1]])
        mcs1_point.set_visible(True)
    else:
        mcs1_point.set_visible(False)
        
    if mcs2_exists:
        mcs2_point.set_data([mcs2[0]], [mcs2[1]])
        mcs2_point.set_visible(True)
    else:
        mcs2_point.set_visible(False)
        
    if mcs3_exists:
        mcs3_point.set_data([mcs3[0]], [mcs3[1]])
        mcs3_point.set_visible(True)
    else:
        mcs3_point.set_visible(False)
    
    # Обновляем МЦУ (только если они существуют)
    if mcu1_exists:
        mcu1_point.set_data([mcu1[0]], [mcu1[1]])
        mcu1_point.set_visible(True)
    else:
        mcu1_point.set_visible(False)
        
    if mcu2_exists:
        mcu2_point.set_data([mcu2[0]], [mcu2[1]])
        mcu2_point.set_visible(True)
    else:
        mcu2_point.set_visible(False)
        
    if mcu3_exists:
        mcu3_point.set_data([mcu3[0]], [mcu3[1]])
        mcu3_point.set_visible(True)
    else:
        mcu3_point.set_visible(False)
    
    # Линии от характерных точек до МЦС (только если МЦС существуют)
    if mcs1_exists:
        mcs1_line.set_data([xA, mcs1[0]], [yA, mcs1[1]])
        mcs1_line.set_visible(True)
    else:
        mcs1_line.set_visible(False)
        
    if mcs2_exists:
        mcs2_line.set_data([xB, mcs2[0]], [yB, mcs2[1]])
        mcs2_line.set_visible(True)
    else:
        mcs2_line.set_visible(False)
        
    if mcs3_exists:
        mcs3_line.set_data([xC, mcs3[0]], [yC, mcs3[1]])
        mcs3_line.set_visible(True)
    else:
        mcs3_line.set_visible(False)
    
    # Линии от характерных точек до МЦУ (только если МЦУ существуют)
    if mcu1_exists:
        mcu1_line.set_data([xA, mcu1[0]], [yA, mcu1[1]])
        mcu1_line.set_visible(True)
    else:
        mcu1_line.set_visible(False)
        
    if mcu2_exists:
        mcu2_line.set_data([xB, mcu2[0]], [yB, mcu2[1]])
        mcu2_line.set_visible(True)
    else:
        mcu2_line.set_visible(False)
        
    if mcu3_exists:
        mcu3_line.set_data([xC, mcu3[0]], [yC, mcu3[1]])
        mcu3_line.set_visible(True)
    else:
        mcu3_line.set_visible(False)
    
    return (phi1, phi2, phi3, x3, y3, omega1, omega2, omega3, 
            epsilon1, epsilon2, epsilon3, vA, vB, vC, vM, aA, aB, aC, aM,
            mcs1, mcs2, mcs3, mcs1_exists, mcs2_exists, mcs3_exists,
            mcu1, mcu2, mcu3, mcu1_exists, mcu2_exists, mcu3_exists)

def update_info_text():
    phi1_val = law_phi1(current_time)
    xA_target = law_point_A_x(current_time)
    yA_target = law_point_A_y(current_time)
    status = "ВОСПРОИЗВЕДЕНИЕ" if is_playing else "ПАУЗА"
    pause_info = f"Пауза в: {pause_at_time} с" if pause_at_time is not None else "Пауза не установлена"
    
    # Получаем текущие данные (теперь больше значений)
    result = update_mechanism_position(current_time)
    omega1, omega2, omega3 = result[5:8]
    epsilon1, epsilon2, epsilon3 = result[8:11]
    vA, vB, vC, vM = result[11:15]
    aA, aB, aC, aM = result[15:19]
    mcs1, mcs2, mcs3 = result[19:22]
    mcs1_exists, mcs2_exists, mcs3_exists = result[22:25]
    mcu1, mcu2, mcu3 = result[25:28]
    mcu1_exists, mcu2_exists, mcu3_exists = result[28:31]
    
    # Определяем существование МЦС и МЦУ
    mcs2_exists = not (np.isnan(mcs2[0]) or np.isinf(mcs2[0]))
    mcs3_exists = not (np.isnan(mcs3[0]) or np.isinf(mcs3[0]))
    mcu2_exists = not (np.isnan(mcu2[0]) or np.isinf(mcu2[0]))
    mcu3_exists = not (np.isnan(mcu3[0]) or np.isinf(mcu3[0]))
    
    # Модули скоростей
    vA_mod = np.linalg.norm(vA)
    vB_mod = np.linalg.norm(vB)
    vC_mod = np.linalg.norm(vC)
    vM_mod = np.linalg.norm(vM)
    
    # Модули ускорений
    aA_mod = np.linalg.norm(aA)
    aB_mod = np.linalg.norm(aB)
    aC_mod = np.linalg.norm(aC)
    aM_mod = np.linalg.norm(aM)
    
    info_text.set_text(
        f'Статус: {status}\n'
        f'{pause_info}\n'
        f'Длина звена: L={L}\n'
        f'Время: {current_time:.2f} с\n'
        f'Скорость: {global_speed_factor:.1f}\n\n'
        f'φ₁: {phi1_val:.3f} рад ({np.degrees(phi1_val):.1f}°)\n'
        f'Цель A: ({xA_target:.3f}, {yA_target:.3f})'
    )
    
    velocity_text.set_text(
        f'УГЛОВЫЕ СКОРОСТИ:\n'
        f'ω₁: {omega1:.3f} рад/с\n'
        f'ω₂: {omega2:.3f} рад/с\n'
        f'ω₃: {omega3:.3f} рад/с\n\n'
        f'УГЛОВЫЕ УСКОРЕНИЯ:\n'
        f'ε₁: {epsilon1:.3f} рад/с²\n'
        f'ε₂: {epsilon2:.3f} рад/с²\n'
        f'ε₃: {epsilon3:.3f} рад/с²\n\n'
        f'СКОРОСТИ ТОЧЕК:\n'
        f'vA: {vA_mod:.3f} м/с\n'
        f'vB: {vB_mod:.3f} м/с\n'
        f'vC: {vC_mod:.3f} м/с\n'
        f'vM: {vM_mod:.3f} м/с'
    )
    
    # ОБНОВЛЯЕМ ТЕКСТ МЦС/МЦУ ВНИЗУ
    mcs_mcu_text.set_text(
        f'МЦС (□): 1({mcs1[0]:.3f},{mcs1[1]:.3f}) | '
        f'2:{"∞" if not mcs2_exists else f"({mcs2[0]:.3f},{mcs2[1]:.3f})"} | '
        f'3:{"∞" if not mcs3_exists else f"({mcs3[0]:.3f},{mcs3[1]:.3f})"}\n'
        f'МЦУ (★): 1({mcu1[0]:.3f},{mcu1[1]:.3f}) | '
        f'2:{"∞" if not mcu2_exists else f"({mcu2[0]:.3f},{mcu2[1]:.3f})"} | '
        f'3:{"∞" if not mcu3_exists else f"({mcu3[0]:.3f},{mcu3[1]:.3f})"} | '
    )

def reset_trajectories():
    global last_angles
    last_angles = None

def set_pause_time(event):
    global pause_at_time
    try:
        time_val = float(pause_time_text.text)
        if t_start <= time_val <= t_end:
            pause_at_time = time_val
            print(f"Установлена пауза в {pause_at_time} секунд")
        else:
            print(f"Время должно быть в диапазоне [{t_start}, {t_end}]")
            pause_at_time = None
    except ValueError:
        print("Введите корректное число")
        pause_at_time = None
    update_info_text()

def start_stop_animation(event):
    global is_playing, ani, current_frame, animation_running
    if not is_playing:
        is_playing = True
        button_play.label.set_text('Стоп')
        start_animation()
    else:
        is_playing = False
        button_play.label.set_text('Пуск')
        if ani is not None:
            ani.event_source.stop()
            animation_running = False
    update_info_text()

def start_animation():
    global ani, current_frame, animation_running
    if ani is not None and animation_running:
        ani.event_source.stop()
    
    def animate_frame(i):
        global current_time, current_frame, is_playing, animation_running
        
        if not is_playing:
            animation_running = False
            return (line1, line2, line3, point_O, point_A, point_B, point_C, point_M,
                    vA_arrow, vB_arrow, vC_arrow, vM_arrow,
                    aA_arrow, aB_arrow, aC_arrow, aM_arrow,
                    mcs1_point, mcs2_point, mcs3_point,
                    mcu1_point, mcu2_point, mcu3_point,
                    mcs1_line, mcs2_line, mcs3_line,
                    mcu1_line, mcu2_line, mcu3_line,
                    info_text, velocity_text, mcs_mcu_text)
        
        animation_running = True
        
        # Учитываем скорость при расчете кадра
        effective_frame = int(i * global_speed_factor)
        if effective_frame >= total_frames:
            effective_frame = total_frames - 1
            is_playing = False
            button_play.label.set_text('Пуск')
        
        current_frame = effective_frame
        current_time = t[current_frame]
        
        # Проверка на достижение времени паузы
        if pause_at_time is not None and current_time >= pause_at_time:
            is_playing = False
            button_play.label.set_text('Пуск')
            animation_running = False
            if ani is not None:
                ani.event_source.stop()
            return (line1, line2, line3, point_O, point_A, point_B, point_C, point_M,
                    vA_arrow, vB_arrow, vC_arrow, vM_arrow,
                    aA_arrow, aB_arrow, aC_arrow, aM_arrow,
                    mcs1_point, mcs2_point, mcs3_point,
                    mcu1_point, mcu2_point, mcu3_point,
                    mcs1_line, mcs2_line, mcs3_line,
                    mcu1_line, mcu2_line, mcu3_line,
                    info_text, velocity_text, mcs_mcu_text)
        
        # Обновляем положение
        update_mechanism_position(current_time)
        update_info_text()
        
        return (line1, line2, line3, point_O, point_A, point_B, point_C, point_M,
                vA_arrow, vB_arrow, vC_arrow, vM_arrow,
                aA_arrow, aB_arrow, aC_arrow, aM_arrow,
                mcs1_point, mcs2_point, mcs3_point,
                mcu1_point, mcu2_point, mcu3_point,
                mcs1_line, mcs2_line, mcs3_line,
                mcu1_line, mcu2_line, mcu3_line,
                info_text, velocity_text, mcs_mcu_text)
    
    ani = FuncAnimation(fig, animate_frame, frames=total_frames, init_func=init, 
                       blit=True, interval=1000/fps, repeat=False, cache_frame_data=False)
    plt.draw()

def reset_animation(event):
    global current_time, is_playing, current_frame, pause_at_time, last_angles, animation_running
    current_time = t_start
    current_frame = 0
    is_playing = False
    animation_running = False
    pause_at_time = None
    last_angles = None
    pause_time_text.set_val("")
    button_play.label.set_text('Пуск')
    
    if ani is not None:
        ani.event_source.stop()
        ani = None
    
    reset_trajectories()
    update_mechanism_position(current_time)
    update_info_text()
    plt.draw()
    print("Анимация сброшена в начальное положение")

def update_speed(val):
    global global_speed_factor
    global_speed_factor = val
    
    if is_playing and ani is not None:
        ani.event_source.stop()
        start_animation()
    
    update_info_text()

def init():
    """Инициализация - устанавливаем начальное положение"""
    global last_angles
    last_angles = None
    update_mechanism_position(t_start)
    update_info_text()
    return (line1, line2, line3, point_O, point_A, point_B, point_C, point_M,
            vA_arrow, vB_arrow, vC_arrow, vM_arrow,
            aA_arrow, aB_arrow, aC_arrow, aM_arrow,
            mcs1_point, mcs2_point, mcs3_point,
            mcu1_point, mcu2_point, mcu3_point,
            mcs1_line, mcs2_line, mcs3_line,
            mcu1_line, mcu2_line, mcu3_line,
            info_text, velocity_text, mcs_mcu_text)

# Подключаем обработчики
speed_slider.on_changed(update_speed)
button_play.on_clicked(start_stop_animation)
button_reset.on_clicked(reset_animation)
button_set_pause.on_clicked(set_pause_time)
pause_time_text.on_submit(set_pause_time)

# ИНИЦИАЛИЗИРУЕМ НАЧАЛЬНОЕ ПОЛОЖЕНИЕ
init()

# Легенда и оформление
ax_main.legend(loc='upper right', fontsize=7)
ax_main.plot(0, 0, 'ko', markersize=6)
ax_main.axhline(y=0, color='k', linestyle='-', alpha=0.3)
ax_main.axvline(x=0, color='k', linestyle='-', alpha=0.3)

# Подписываем четверти
ax_main.text(0.5, 0.3, 'I', fontsize=12, color='gray', alpha=0.5)
ax_main.text(0.5, -0.3, 'IV', fontsize=12, color='gray', alpha=0.5)
ax_main.text(-0.2, 0.3, 'II', fontsize=12, color='gray', alpha=0.5)
ax_main.text(-0.2, -0.3, 'III', fontsize=12, color='gray', alpha=0.5)

# Отмечаем целевую точку
ax_main.plot(0.25, 0.1, 'rx', markersize=10, markeredgewidth=2, label='Цель (0.25, 0.1)')

# Информация о векторах
vectors_info = (
    "ВЕКТОРЫ:\n"
    "--- сплошные - скорости\n"
    "--- пунктир - ускорения\n"
    "Масштабы:\n"
    f"v: 1 м/с = {scale_v:.1f} м\n"
    f"a: 1 м/с² = {scale_a:.1f} м\n\n"
    "МЦС: квадраты □\n"
    "МЦУ: звезды ★"
)
ax_main.text(0.65, 0.15, vectors_info, transform=ax_main.transAxes, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7), fontsize=7)

plt.tight_layout()
plt.show()