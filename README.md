# cloud-networks-labs

## ЛР2. Распределенный поиск, DHT (вариант: Chord)

Экспериментальное сравнение алгоритма Chord с базовым алгоритмом ping-pong
в симулированной сети. Параметры варианта: 1200 узлов, 7 % отказов, 16650 запросов.

### Состав

- `lab2/lab2_sim.py` – дискретно-событийный симулятор (Chord и ping-pong), все параметры заданы константами в начале файла
- `lab2/lab2_analyze.py` – агрегация результатов, построение графиков и сводной таблицы
- `lab2/results/summary.json` – итоговые метрики (среднее и стандартное отклонение по 3 запускам)
- `lab2/figs/` – графики для отчёта
- `lab2/Отчет_ЛР2_Chord.docx` – отчёт

### Запуск

Требуется Python 3.9+ и библиотеки `numpy`, `scipy`, `matplotlib`:

    pip install numpy scipy matplotlib

Из папки `lab2`:

    python lab2_sim.py        # все 18 прогонов (3 seed x 2 алгоритма x 3 сценария), ~5 минут
    python lab2_analyze.py    # графики в figs/ и сводка в results/summary.json

Один прогон: `python lab2_sim.py <chord|pingpong> <stable|churn|mass> <seed>`.
Сценарии: `stable` – стабильная сеть, `churn` – сеть с churn, `mass` – массовый отказ 7 % узлов.
Файлы с сырыми результатами (`results/*.pkl`) создаются при запуске симулятора и в репозиторий не включены.
