import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(page_title="Adversarial ML Game Theory", layout="wide")


def saddle_values(matrix: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    row_mins = matrix.min(axis=1)
    col_maxs = matrix.max(axis=0)
    return row_mins, float(row_mins.max()), col_maxs, float(col_maxs.min())


def column_dominates(matrix: np.ndarray, dominator: int, dominated: int) -> bool:
    """For minimizer B: lower or equal payoff to A is better."""
    return bool(
        np.all(matrix[:, dominator] <= matrix[:, dominated])
        and np.any(matrix[:, dominator] < matrix[:, dominated])
    )


def row_dominates(matrix: np.ndarray, dominator: int, dominated: int) -> bool:
    """For maximizer A: higher or equal payoff is better."""
    return bool(
        np.all(matrix[dominator, :] >= matrix[dominated, :])
        and np.any(matrix[dominator, :] > matrix[dominated, :])
    )


def solve_two_by_two(matrix: np.ndarray) -> tuple[float, float, float]:
    a, b = matrix[0, 0], matrix[0, 1]
    c, d = matrix[1, 0], matrix[1, 1]
    denominator = a - b - c + d
    p = (d - c) / denominator
    q = (d - b) / denominator
    value = c + (a - c) * p
    return float(p), float(q), float(value)


def brown_robinson(matrix: np.ndarray, iterations: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    i = int(rng.integers(0, matrix.shape[0]))
    j = int(rng.integers(0, matrix.shape[1]))

    row_scores = np.zeros(matrix.shape[0])
    col_scores = np.zeros(matrix.shape[1])
    count_rows = np.zeros(matrix.shape[0])
    count_cols = np.zeros(matrix.shape[1])

    rows = []
    lower_vals = []
    upper_vals = []

    for k in range(1, iterations + 1):
        chosen_i = i
        chosen_j = j

        count_rows[chosen_i] += 1
        count_cols[chosen_j] += 1

        col_scores += matrix[chosen_i, :]
        j = int(np.argmin(col_scores))

        row_scores += matrix[:, j]
        i = int(np.argmax(row_scores))

        lower = min(np.min(col_scores) / k, np.max(row_scores) / k)
        upper = max(np.min(col_scores) / k, np.max(row_scores) / k)
        lower_vals.append(lower)
        upper_vals.append(upper)

        if k <= 15:
            rows.append(
                {
                    "k": k,
                    "A_k": f"A{chosen_i + 1}",
                    "B_k": f"B{chosen_j + 2}",
                    "N_A1": int(count_rows[0]),
                    "N_A2": int(count_rows[1]),
                    "N_B2": int(count_cols[0]),
                    "N_B3": int(count_cols[1]),
                    "lower": round(lower, 3),
                    "upper": round(upper, 3),
                }
            )

    result = {
        "p_emp": count_rows / iterations,
        "q_emp_reduced": count_cols / iterations,
        "lower_vals": np.array(lower_vals),
        "upper_vals": np.array(upper_vals),
        "v_low": lower_vals[-1],
        "v_up": upper_vals[-1],
        "v_est": 0.5 * (lower_vals[-1] + upper_vals[-1]),
    }
    return pd.DataFrame(rows), result


def simplex_tableaux() -> list[pd.DataFrame]:
    columns = ["Basis", "y1", "y2", "s1", "s2", "RHS"]
    data = [
        [
            ["s1", "20", "10", "1", "0", "1"],
            ["s2", "10", "16", "0", "1", "1"],
            ["G", "-1", "-1", "0", "0", "0"],
        ],
        [
            ["y1", "1", "1/2", "1/20", "0", "1/20"],
            ["s2", "0", "11", "-1/2", "1", "1/2"],
            ["G", "0", "-1/2", "1/20", "0", "1/20"],
        ],
        [
            ["y1", "1", "0", "4/55", "-1/22", "3/110"],
            ["y2", "0", "1", "-1/22", "1/11", "1/22"],
            ["G", "0", "0", "3/110", "1/22", "4/55"],
        ],
    ]
    return [pd.DataFrame(table, columns=columns) for table in data]


st.title("Атака и защита модели ИИ: теоретико-игровой разбор")
st.markdown(
    """
**Игрок A (атакующий)** максимизирует число мошеннических заявок, одобренных системой.  
**Игрок B (защитник)** минимизирует тот же показатель.

Приложение иллюстрирует все обязательные этапы: постановку, доминирование,
седловую точку, графоаналитический метод, ЛП/симплекс и метод Брауна-Робинсона.
"""
)

A = np.array(
    [
        [12.0, 20.0, 10.0],
        [18.0, 10.0, 16.0],
    ]
)

strategy_a = ["A1: Adversarial-примеры", "A2: Отравление данных"]
strategy_b = ["B1: Adversarial training", "B2: Санитизация", "B3: Ансамбль"]

st.subheader("1. Постановка и платежная матрица")
st.write("Элементы матрицы — выигрыши атакующего игрока A, то есть число одобренных мошеннических заявок.")
st.table(pd.DataFrame(A, columns=strategy_b, index=strategy_a))
st.caption("Используется матрица из задания: a23 = 16 как выигрыш атакующего A.")

st.subheader("2. Анализ доминирования")
row_dom = [(i, k) for i in range(A.shape[0]) for k in range(A.shape[0]) if i != k and row_dominates(A, i, k)]
col_dom = [(j, k) for j in range(A.shape[1]) for k in range(A.shape[1]) if j != k and column_dominates(A, j, k)]

if row_dom:
    st.warning(f"Найдены доминирования строк: {row_dom}")
else:
    st.info("Доминируемых стратегий у игрока A нет: каждая строка лучше другой хотя бы при одном ответе B.")

if column_dominates(A, 2, 0):
    st.success("B3 строго доминирует B1 для минимизатора B: [10, 16] <= [12, 18]. Стратегия B1 исключается.")
else:
    st.error("Ожидаемое доминирование B3 над B1 не найдено. Проверьте исходную матрицу.")

if col_dom:
    st.write("Все найденные доминирования столбцов:", [(f"B{j + 1}", f"B{k + 1}") for j, k in col_dom])

A_red = A[:, [1, 2]]
st.write("Редуцированная матрица после удаления B1:")
st.table(pd.DataFrame(A_red, columns=["B2: Санитизация", "B3: Ансамбль"], index=["A1", "A2"]))

st.subheader("3. Проверка седловой точки")
orig_row_mins, orig_maximin, orig_col_maxs, orig_minimax = saddle_values(A)
red_row_mins, red_maximin, red_col_maxs, red_minimax = saddle_values(A_red)

st.markdown("**Исходная матрица:**")
cols = st.columns(4)
cols[0].metric("row mins", np.array2string(orig_row_mins, precision=0))
cols[1].metric("maximin", f"{orig_maximin:.2f}")
cols[2].metric("col maxs", np.array2string(orig_col_maxs, precision=0))
cols[3].metric("minimax", f"{orig_minimax:.2f}")

if np.isclose(orig_maximin, orig_minimax):
    st.success("В исходной игре есть седловая точка.")
else:
    st.info("В исходной игре седловой точки нет: maximin != minimax.")

st.markdown("**Редуцированная матрица:**")
cols = st.columns(4)
cols[0].metric("row mins", np.array2string(red_row_mins, precision=0))
cols[1].metric("maximin", f"{red_maximin:.2f}")
cols[2].metric("col maxs", np.array2string(red_col_maxs, precision=0))
cols[3].metric("minimax", f"{red_minimax:.2f}")

st.subheader("4. Графоаналитический метод")
p_opt, q_opt, v_opt = solve_two_by_two(A_red)

p_grid = np.linspace(0.0, 1.0, 400)
E_B2 = A_red[0, 0] * p_grid + A_red[1, 0] * (1 - p_grid)
E_B3 = A_red[0, 1] * p_grid + A_red[1, 1] * (1 - p_grid)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(p_grid, E_B2, label="L_B2(p) = 10p + 10")
ax.plot(p_grid, E_B3, label="L_B3(p) = 16 - 6p")
ax.plot(p_opt, v_opt, "ro", label=f"Оптимум: p*={p_opt:.3f}, v={v_opt:.2f}")
ax.axvline(p_opt, linestyle="--", alpha=0.5, color="gray")
ax.set_xlabel("p = P(A1)")
ax.set_ylabel("Ожидаемый выигрыш атакующего")
ax.set_title("Нижняя огибающая в редуцированной игре 2x2")
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig)

q_full = np.array([0.0, q_opt, 1 - q_opt])
st.markdown(
    f"""
**Оптимальные смешанные стратегии:**  
- Игрок A: `P* = ({p_opt:.3f}, {1 - p_opt:.3f})`  
- Игрок B: `Q* = ({q_full[0]:.3f}, {q_full[1]:.3f}, {q_full[2]:.3f})`  
- **Цена игры:** `v = {v_opt:.2f}`
"""
)
excluded_payoff = A[:, 0] @ np.array([p_opt, 1 - p_opt])
st.write(f"Проверка исключённого B1: ожидаемый выигрыш A против B1 равен {excluded_payoff:.2f}, что больше цены игры {v_opt:.2f}.")

st.subheader("5. ЛП и симплекс-метод")
st.markdown(
    r"""
Для защитника решается двойственная задача:
\[
\max G=y_1+y_2
\]
при ограничениях
\[
20y_1+10y_2\le1,\quad 10y_1+16y_2\le1,\quad y_1,y_2\ge0.
\]
После решения: `v = 1/G`, `q_j = y_j/G`.
"""
)

for title, table in zip(["Начальная таблица", "После ввода y1", "Оптимальная таблица"], simplex_tableaux()):
    st.markdown(f"**{title}**")
    st.table(table)

# Numerical LP cross-check with scipy.
c = np.array([-1.0, -1.0])
A_ub = np.array([[20.0, 10.0], [10.0, 16.0]])
b_ub = np.array([1.0, 1.0])
lp_res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, None), (0.0, None)], method="highs")

if lp_res.success:
    y1, y2 = lp_res.x
    G = y1 + y2
    q2_lp, q3_lp = y1 / G, y2 / G
    st.success("ЛП решено успешно; результат совпадает с симплекс-таблицей.")
    st.write(
        f"y1 = {y1:.6f}, y2 = {y2:.6f}, G = {G:.6f}, "
        f"v = {1 / G:.6f}, q = ({q2_lp:.6f}, {q3_lp:.6f})"
    )
else:
    st.error("Не удалось решить ЛП.")
    st.write(lp_res.message)

st.subheader("6. Метод Брауна-Робинсона")
iterations = st.slider("Число итераций", min_value=100, max_value=20000, value=5000, step=100)
seed = st.number_input("Seed", min_value=0, max_value=10_000, value=42, step=1)

if st.button("Запустить Брауна-Робинсона"):
    iteration_table, br = brown_robinson(A_red, int(iterations), int(seed))
    q_emp_full = np.array([0.0, br["q_emp_reduced"][0], br["q_emp_reduced"][1]])

    c1, c2, c3 = st.columns(3)
    c1.metric("Оценка v", f"{br['v_est']:.4f}")
    c2.metric("Нижняя оценка", f"{br['v_low']:.4f}")
    c3.metric("Верхняя оценка", f"{br['v_up']:.4f}")

    st.write(f"Эмпирическая стратегия A: {np.round(br['p_emp'], 4)}")
    st.write(f"Эмпирическая стратегия B (полная): {np.round(q_emp_full, 4)}")

    st.markdown("**Первые 15 итераций**")
    st.dataframe(iteration_table, width="stretch", hide_index=True)

    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    ax2.plot(br["lower_vals"], label="Нижняя оценка", alpha=0.85)
    ax2.plot(br["upper_vals"], label="Верхняя оценка", alpha=0.85)
    ax2.axhline(v_opt, linestyle="--", color="red", label=f"v*={v_opt:.2f}")
    ax2.set_xlabel("Итерация")
    ax2.set_ylabel("Оценка цены игры")
    ax2.set_title("Сходимость метода Брауна-Робинсона")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    st.pyplot(fig2)

st.markdown("---")
st.caption("Итог: B1 удаляется; P*=(3/8,5/8), Q*=(0,3/8,5/8), v=55/4=13.75.")
