"""
Веб-приложение для анализа ЭЭГ
Streamlit приложение для загрузки CSV файлов и анализа когнитивных показателей
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import warnings
warnings.filterwarnings('ignore')

# Импорт модулей анализа
from src.preprocessing import EEGLoader, SignalPreprocessor
from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
from src.utils import ConfigLoader

# Настройка страницы
st.set_page_config(
    page_title="EEG Cognitive Analysis",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS для научного стиля
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 600;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
        border-bottom: 3px solid #34495e;
        padding-bottom: 1rem;
        font-family: 'Georgia', serif;
    }
    .stButton>button {
        width: 100%;
        background-color: #34495e;
        color: white;
        font-weight: 500;
        border: none;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #2c3e50;
    }
    .info-box {
        padding: 1.2rem;
        border-radius: 2px;
        background-color: #f8f9fa;
        border-left: 4px solid #34495e;
        margin: 1rem 0;
        font-size: 0.95rem;
    }
    .formula-box {
        padding: 1.2rem;
        border-radius: 2px;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
    .help-section {
        padding: 1.5rem;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 2px;
        margin: 1rem 0;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #ecf0f1;
        padding-bottom: 0.5rem;
    }
    .subsection-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #34495e;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)


class WebEEGAnalyzer:
    """Класс для веб-анализа ЭЭГ"""
    
    def __init__(self):
        """Инициализация анализатора"""
        self.sampling_rate = 100
        self.initialize_analyzers()
    
    def initialize_analyzers(self):
        """Инициализация всех анализаторов"""
        self.loader = EEGLoader(self.sampling_rate)
        self.preprocessor = SignalPreprocessor(self.sampling_rate)
        self.fourier_analyzer = FourierAnalyzer(self.sampling_rate)
        self.wavelet_analyzer = WaveletAnalyzer(self.sampling_rate)
        self.ssa_analyzer = SSAAnalyzer(window_size=100, sampling_rate=self.sampling_rate)
        
        self.alpha_analyzer = AlphaRhythmAnalyzer(
            alpha_range=(8, 13), sampling_rate=self.sampling_rate
        )
        self.component_grouper = ComponentGrouper(epsilon=0.5)
        self.freq_shift_analyzer = FrequencyShiftAnalyzer(
            normal_range=(8, 13), min_amplitude_ratio=1.5
        )
    
    def analyze_data(self, open_data, closed_data, channel_idx=0):
        """
        Анализ данных ЭЭГ
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        channel_idx : int
            Индекс канала для анализа
            
        Returns:
        --------
        dict
            Результаты анализа
        """
        # Предобработка
        open_signal = self.preprocessor.preprocess_eeg(
            open_data.iloc[:, channel_idx].values
        )
        closed_signal = self.preprocessor.preprocess_eeg(
            closed_data.iloc[:, channel_idx].values
        )
        
        # Фурье-анализ
        fourier_results = {}
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            result = self.fourier_analyzer.analyze_signal(signal)
            fourier_results[condition] = result
        
        # SSA анализ
        ssa_results = {}
        n_components = 50  # Уменьшено для веб-версии
        
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            # SSA разложение
            elementary_components = self.ssa_analyzer.decompose(
                signal, n_components=n_components
            )
            
            # Оценка частот
            component_frequencies = self.ssa_analyzer.estimate_frequencies(
                elementary_components, method='zero_crossing', use_median=True
            )
            
            # Группировка
            grouped_components_dict = self.ssa_analyzer.group_components(
                elementary_components, component_frequencies, epsilon=0.5
            )
            
            # Суммирование групп
            grouped_components = {}
            group_frequencies = {}
            for group_id, indices in grouped_components_dict.items():
                summed = self.ssa_analyzer.sum_grouped_components(
                    elementary_components, indices
                )
                grouped_components[group_id] = summed
                group_freqs = [component_frequencies[i] for i in indices 
                              if component_frequencies[i] is not None]
                group_frequencies[group_id] = np.mean(group_freqs) if group_freqs else None
            
            # Альфа-ритм
            alpha_result = self.alpha_analyzer.detect_alpha_peak_ssa(
                elementary_components, component_frequencies,
                grouped_components, group_frequencies
            )
            
            ssa_results[condition] = {
                'elementary_components': elementary_components[:20],  # Первые 20 для визуализации
                'component_frequencies': component_frequencies,
                'alpha_frequency': alpha_result['alpha_frequency'],
                'alpha_amplitude': alpha_result['alpha_amplitude'],
                'singular_values': self.ssa_analyzer.singular_values
            }
        
        # Когнитивные показатели
        cognitive_indicators = self.freq_shift_analyzer.assess_cognitive_indicators(
            ssa_results['closed'], ssa_results['open']
        )
        
        # Сравнение методов
        comparison = self._compare_methods(fourier_results, ssa_results)
        
        return {
            'fourier': fourier_results,
            'ssa': ssa_results,
            'cognitive_indicators': cognitive_indicators,
            'comparison': comparison,
            'open_signal': open_signal,
            'closed_signal': closed_signal,
            'sampling_rate': self.sampling_rate
        }
    
    def _compare_methods(self, fourier_results, ssa_results):
        """Сравнение методов"""
        comparison = {}
        
        fourier_shift = None
        if (fourier_results['open']['alpha_frequency'] and 
            fourier_results['closed']['alpha_frequency']):
            fourier_shift = abs(
                fourier_results['closed']['alpha_frequency'] - 
                fourier_results['open']['alpha_frequency']
            )
        
        ssa_shift = None
        if (ssa_results['open']['alpha_frequency'] and 
            ssa_results['closed']['alpha_frequency']):
            ssa_shift = abs(
                ssa_results['closed']['alpha_frequency'] - 
                ssa_results['open']['alpha_frequency']
            )
        
        comparison = {
            'frequency_shift': {'fourier': fourier_shift, 'ssa': ssa_shift},
            'more_accurate': 'ssa' if (ssa_shift and fourier_shift and ssa_shift < fourier_shift) else 'fourier'
        }
        
        return comparison


def show_help_section():
    """Отображение раздела справки с теоретическими данными"""
    st.markdown('<div class="section-title">Теоретическая справка</div>', unsafe_allow_html=True)
    
    # Создаем вкладки для разных разделов справки
    help_tab1, help_tab2, help_tab3, help_tab4, help_tab5 = st.tabs([
        "Электроэнцефалография",
        "Методология анализа",
        "Математические формулы",
        "Методы обработки сигналов",
        "Интерпретация результатов"
    ])
    
    with help_tab1:
        st.markdown("""
        ### Электроэнцефалография (ЭЭГ)
        
        **Электроэнцефалография (ЭЭГ)** — это метод регистрации электрической активности головного мозга 
        с помощью электродов, размещенных на поверхности головы.
        
        #### Основные характеристики:
        
        - **Частота дискретизации**: обычно 100-1000 Гц
        - **Разрешение**: микровольты (мкВ)
        - **Количество каналов**: от 1 до 256
        - **Временное разрешение**: миллисекунды
        
        #### Частотные диапазоны ЭЭГ:
        
        | Диапазон | Частота (Гц) | Характеристика |
        |----------|--------------|----------------|
        | Дельта (δ) | 0.5 - 4 | Глубокий сон, патология |
        | Тета (θ) | 4 - 8 | Сонливость, медитация |
        | **Альфа (α)** | **8 - 13** | **Расслабленное бодрствование, закрытые глаза** |
        | Бета (β) | 13 - 30 | Активное мышление, концентрация |
        | Гамма (γ) | 30 - 100 | Когнитивная обработка, связь между областями |
        
        #### Альфа-ритм
        
        **Альфа-ритм** — это доминирующий ритм ЭЭГ в состоянии расслабленного бодрствования с закрытыми глазами.
        
        - **Частота**: 8-13 Гц (обычно 9-11 Гц)
        - **Амплитуда**: 20-60 мкВ
        - **Локализация**: затылочная и теменная области
        - **Усиление**: при закрытых глазах
        - **Ослабление**: при открывании глаз, умственной активности
        
        #### Клиническое значение
        
        Анализ альфа-ритма используется для:
        - Оценки функционального состояния мозга
        - Диагностики неврологических расстройств
        - Исследования когнитивных процессов
        - Мониторинга эффективности лечения
        """)
    
    with help_tab2:
        st.markdown("""
        ### Методология анализа ЭЭГ
        
        Наша система использует комбинированный подход для точного определения когнитивных показателей:
        
        #### 1. Предобработка сигнала
        
        **Этапы предобработки:**
        
        1. **Удаление линейного тренда** — устранение медленных дрейфов
        2. **Подавление сетевой помехи** — фильтрация 50 Гц (60 Гц в США)
        3. **Полосовая фильтрация** — выделение диапазона 1-40 Гц
        4. **Нормализация** — приведение к единому масштабу
        
        #### 2. Сингулярный спектральный анализ (SSA)
        
        **SSA** — это метод разложения временного ряда на элементарные компоненты без предположений 
        о периодичности сигнала.
        
        **Преимущества SSA:**
        - Точная оценка частоты без привязки к сетке частот
        - Разделение сигнала на информативные компоненты
        - Устойчивость к шуму
        - Адаптивность к нестационарным сигналам
        
        #### 3. Преобразование Фурье (DFT)
        
        **Дискретное преобразование Фурье** — классический метод спектрального анализа.
        
        **Характеристики:**
        - Быстрое вычисление (FFT алгоритм)
        - Четкое разделение частотных компонентов
        - Ограничение: привязка к сетке частот
        
        #### 4. Вейвлет-анализ
        
        **Вейвлет-преобразование** — анализ временно-частотных характеристик сигнала.
        
        **Применение:**
        - Определение локализации частотных компонентов во времени
        - Анализ нестационарных процессов
        - Выделение кратковременных событий
        
        #### 5. Определение когнитивных показателей
        
        **Ключевые показатели:**
        
        - **Частота альфа-пика** — доминирующая частота в альфа-диапазоне
        - **Амплитуда альфа-ритма** — мощность сигнала (стандартное отклонение)
        - **Частотное смещение** — разница частот между состояниями
        - **Отношение амплитуд** — усиление при закрытых глазах
        """)
    
    with help_tab3:
        st.markdown("""
        ### Математические формулы
        
        #### 1. Дискретное преобразование Фурье (DFT)
        
        Преобразование сигнала из временной области в частотную:
        
        $$
        X(k) = \\sum_{n=0}^{N-1} x(n) e^{-j2\\pi kn/N}
        $$
        
        где:
        - $x(n)$ — дискретный сигнал
        - $N$ — количество отсчетов
        - $k$ — индекс частоты
        - $X(k)$ — комплексный спектр
        
        **Спектр мощности:**
        
        $$
        P(k) = |X(k)|^2
        $$
        
        **Частота:**
        
        $$
        f_k = \\frac{k \\cdot f_s}{N}
        $$
        
        где $f_s$ — частота дискретизации.
        
        ---
        
        #### 2. Сингулярный спектральный анализ (SSA)
        
        **Шаг 1: Вложение (Embedding)**
        
        Построение траекторной матрицы $X$ размером $L \\times K$:
        
        $$
        X = \\begin{bmatrix}
        x_1 & x_2 & \\cdots & x_K \\\\
        x_2 & x_3 & \\cdots & x_{K+1} \\\\
        \\vdots & \\vdots & \\ddots & \\vdots \\\\
        x_L & x_{L+1} & \\cdots & x_N
        \\end{bmatrix}
        $$
        
        где $K = N - L + 1$, $L$ — размер окна.
        
        **Шаг 2: SVD разложение**
        
        $$
        X = U \\Sigma V^T
        $$
        
        где:
        - $U$ — левые сингулярные векторы ($L \\times L$)
        - $\\Sigma$ — диагональная матрица сингулярных значений
        - $V$ — правые сингулярные векторы ($K \\times K$)
        
        **Шаг 3: Элементарные компоненты**
        
        $$
        X_i = \\sigma_i \\mathbf{u}_i \\mathbf{v}_i^T
        $$
        
        где $\\sigma_i$ — $i$-е сингулярное значение.
        
        **Шаг 4: Восстановление (Hankelization)**
        
        Диагональное усреднение для восстановления сигнала:
        
        $$
        \\tilde{x}_j = \\frac{1}{w_j} \\sum_{i+l=j+1} X_{i,l}
        $$
        
        где $w_j$ — количество элементов на диагонали $j$.
        
        ---
        
        #### 3. Оценка частоты через нули функции
        
        **Метод из статьи:**
        
        1. Нахождение нулей функции через линейную интерполяцию:
        
        $$
        x_{zero} = i - \\frac{x_i}{x_{i+1} - x_i}
        $$
        
        где $x_i$ и $x_{i+1}$ — точки противоположных знаков.
        
        2. Вычисление полупериодов:
        
        $$
        T_{half} = \\frac{x_{zero}^{j+1} - x_{zero}^j}{f_s}
        $$
        
        3. Оценка частоты:
        
        $$
        f = \\frac{1}{2 \\cdot T_{half}}
        $$
        
        4. Использование медианы для устойчивости:
        
        $$
        f_{estimated} = \\text{median}(f_1, f_2, \\ldots, f_n)
        $$
        
        ---
        
        #### 4. Группировка компонентов
        
        Компоненты группируются, если их частоты отличаются не более чем на $\\varepsilon$:
        
        $$
        |f_i - f_j| \\leq \\varepsilon
        $$
        
        где $\\varepsilon$ — порог группировки (обычно 0.5 Гц).
        
        **Суммирование группы:**
        
        $$
        S_{group} = \\sum_{i \\in \\text{group}} C_i
        $$
        
        где $C_i$ — элементарные компоненты группы.
        
        ---
        
        #### 5. Оценка амплитуды альфа-ритма
        
        Амплитуда оценивается через стандартное отклонение:
        
        $$
        A_{\\alpha} = \\sqrt{\\frac{1}{N-1} \\sum_{i=1}^{N} (x_i - \\bar{x})^2}
        $$
        
        где:
        - $x_i$ — значения альфа-компонента
        - $\\bar{x}$ — среднее значение
        - $N$ — количество отсчетов
        """)
    
    with help_tab4:
        st.markdown("""
        ### Методы обработки сигналов
        
        #### 1. Фильтрация Баттерворта
        
        **Полосовой фильтр:**
        
        Передаточная функция фильтра Баттерворта $n$-го порядка:
        
        $$
        H(s) = \\frac{1}{1 + (s/s_c)^{2n}}
        $$
        
        где $s_c$ — частота среза.
        
        **Нормализованные частоты:**
        
        $$
        f_{norm} = \\frac{f}{f_s/2}
        $$
        
        где $f_s$ — частота дискретизации.
        
        ---
        
        #### 2. Удаление тренда
        
        **Линейный тренд:**
        
        $$
        y = ax + b
        $$
        
        Удаление:
        
        $$
        x_{detrended} = x - (ax + b)
        $$
        
        ---
        
        #### 3. Нормализация (Z-score)**
        
        $$
        z = \\frac{x - \\mu}{\\sigma}
        $$
        
        где:
        - $\\mu$ — среднее значение
        - $\\sigma$ — стандартное отклонение
        
        ---
        
        #### 4. Вейвлет Морле
        
        **Вейвлет Морле:**
        
        $$
        \\psi(t) = e^{j\\omega_0 t} e^{-t^2/2}
        $$
        
        **Вейвлет-преобразование:**
        
        $$
        W(a, b) = \\frac{1}{\\sqrt{a}} \\int_{-\\infty}^{\\infty} x(t) \\psi^*\\left(\\frac{t-b}{a}\\right) dt
        $$
        
        где:
        - $a$ — масштаб (соответствует частоте)
        - $b$ — сдвиг (соответствует времени)
        - $\\omega_0$ — центральная частота
        """)
    
    with help_tab5:
        st.markdown("""
        ### Интерпретация результатов
        
        #### Нормальные показатели альфа-ритма
        
        | Параметр | Нормальное значение |
        |----------|---------------------|
        | Частота (закрытые глаза) | 8-13 Гц |
        | Частота (открытые глаза) | 8-13 Гц (снижение на 1-2 Гц) |
        | Амплитуда (закрытые) | 20-60 мкВ |
        | Отношение амплитуд | > 1.5x |
        
        ---
        
        #### Критерии оценки
        
        **Норма:**
        - Выраженный альфа-ритм при закрытых глазах
        - Частота в диапазоне 8-13 Гц
        - Усиление амплитуды при закрытых глазах > 1.5x
        - Частотное смещение < 2 Гц
        
        **Возможные отклонения:**
        - Отсутствие выраженного альфа-ритма
        - Частота вне диапазона 8-13 Гц
        - Слабое усиление при закрытых глазах (< 1.5x)
        - Высокое частотное смещение (> 2 Гц)
        
        ---
        
        #### Сравнение методов
        
        **Преимущества SSA:**
        - Точная оценка частоты без привязки к сетке
        - Разделение близких частотных компонентов
        - Устойчивость к шуму
        
        **Преимущества Фурье:**
        - Быстрое вычисление
        - Четкое разделение частот
        - Стандартизированный метод
        
        **Рекомендация:** Использовать SSA для более точной оценки частоты, 
        особенно когда требуется высокая точность определения альфа-пика.
        
        ---
        
        #### Клиническая интерпретация
        
        **Низкочастотный альфа-ритм (< 8 Гц):**
        - Возможная патология
        - Нарушения сна
        - Неврологические расстройства
        
        **Высокочастотный альфа-ритм (> 13 Гц):**
        - Возможная патология
        - Напряжение, стресс
        - Медикаментозное воздействие
        
        **Отсутствие альфа-ритма:**
        - Нарушение функционального состояния
        - Патологические изменения
        - Требуется дополнительное обследование
        
        ---
        
        #### Формат результатов (из статьи)
        
        Результаты выводятся в формате:
        
        ```
        Peak frequency with eyes open is X.XX Hz,
        and the average amplitude estimated as standard deviation is X.XXe-XX μV.
        
        Peak frequency with eyes closed is X.XX Hz,
        and the average amplitude is X.XXe-XX μV.
        ```
        
        Это позволяет сравнить результаты с опубликованными данными исследований.
        """)


def main():
    """Основная функция веб-приложения"""
    
    # Заголовок
    st.markdown('<h1 class="main-header">Анализ ЭЭГ для определения когнитивных показателей</h1>', 
                unsafe_allow_html=True)
    
    # Главное меню - выбор между анализом и справкой
    menu_option = st.sidebar.radio(
        "Навигация",
        ["Анализ данных", "Теоретическая справка"],
        index=0
    )
    
    if menu_option == "Теоретическая справка":
        show_help_section()
        return
    
    # Основной интерфейс анализа
    st.markdown("""
    <div class="info-box">
    <h3 style="font-weight: 600; color: #2c3e50; margin-bottom: 0.8rem;">Инструкция по использованию:</h3>
    <ol style="line-height: 1.8; color: #2c3e50;">
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>открытых глазах</strong></li>
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>закрытых глазах</strong></li>
        <li>Выберите индекс канала для анализа</li>
        <li>Нажмите кнопку "Начать анализ"</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Боковая панель для загрузки файлов
    with st.sidebar:
        if menu_option == "Анализ данных":
            st.markdown("### Загрузка данных")
            
            st.markdown("**Состояние: открытые глаза**")
            open_eyes_file = st.file_uploader(
                "CSV файл (открытые глаза)",
                type=['csv'],
                key='open_eyes',
                label_visibility="collapsed"
            )
            
            st.markdown("**Состояние: закрытые глаза**")
            closed_eyes_file = st.file_uploader(
                "CSV файл (закрытые глаза)",
                type=['csv'],
                key='closed_eyes',
                label_visibility="collapsed"
            )
            
            st.markdown("---")
            st.markdown("### Параметры анализа")
            channel_idx = st.number_input(
                "Индекс канала",
                min_value=1,
                value=1,
                help="Номер канала для анализа (начиная с 1)"
            )
            
            analyze_button = st.button("Начать анализ", type="primary", use_container_width=True)
        else:
            analyze_button = False
            open_eyes_file = None
            closed_eyes_file = None
            channel_idx = 0
    
    # Основная область
    if menu_option == "Анализ данных" and open_eyes_file is not None and closed_eyes_file is not None:
        # Загрузка данных
        try:
            open_data = pd.read_csv(open_eyes_file)
            closed_data = pd.read_csv(closed_eyes_file)
            
            st.success("Файлы загружены успешно")
            st.info(f"Открытые глаза: {len(open_data)} отсчетов, {len(open_data.columns)} каналов | "
                   f"Закрытые глаза: {len(closed_data)} отсчетов, {len(closed_data.columns)} каналов")
            
            # Показ предпросмотра данных
            with st.expander("Предпросмотр данных (первые 5 строк)"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Открытые глаза:**")
                    st.dataframe(open_data.head())
                with col2:
                    st.write("**Закрытые глаза:**")
                    st.dataframe(closed_data.head())
            
            # Кнопка анализа
            if analyze_button:
                with st.spinner("Выполняется анализ... Это может занять некоторое время."):
                    # Инициализация анализатора
                    analyzer = WebEEGAnalyzer()
                    
                    # Выполнение анализа
                    results = analyzer.analyze_data(open_data, closed_data, channel_idx - 1)
                    
                    # Сохранение результатов в session state
                    st.session_state['analysis_results'] = results
                    st.session_state['open_data'] = open_data
                    st.session_state['closed_data'] = closed_data
                    
                    st.success("Анализ завершен")
                    st.rerun()
        
        except Exception as e:
            st.error(f"Ошибка при загрузке файлов: {e}")
            st.exception(e)
    
    # Отображение результатов
    if 'analysis_results' in st.session_state:
        results = st.session_state['analysis_results']
        
        st.markdown("---")
        st.markdown('<div class="section-title">Результаты анализа</div>', unsafe_allow_html=True)
        
        # Основные показатели
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Альфа-ритм (открытые)",
                f"{results['ssa']['open']['alpha_frequency']:.2f} Гц" 
                if results['ssa']['open']['alpha_frequency'] else "N/A"
            )
        
        with col2:
            st.metric(
                "Альфа-ритм (закрытые)",
                f"{results['ssa']['closed']['alpha_frequency']:.2f} Гц"
                if results['ssa']['closed']['alpha_frequency'] else "N/A"
            )
        
        with col3:
            freq_shift = results['cognitive_indicators'].get('frequency_shift')
            st.metric(
                "Частотное смещение",
                f"{freq_shift:.2f} Гц" if freq_shift else "N/A"
            )
        
        with col4:
            amp_ratio = results['cognitive_indicators'].get('amplitude_ratio')
            st.metric(
                "Отношение амплитуд",
                f"{amp_ratio:.2f}x" if amp_ratio else "N/A"
            )
        
        # Статус
        is_normal = results['cognitive_indicators'].get('is_normal', False)
        if is_normal:
            st.success("Результат в пределах нормы")
        else:
            st.warning("Обнаружены возможные отклонения")
            with st.expander("Детали отклонений"):
                for deviation in results['cognitive_indicators'].get('deviations', []):
                    st.write(f"• {deviation}")
        
        # Вкладки для различных визуализаций
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Временные сигналы", 
            "Спектральный анализ", 
            "SSA компоненты",
            "Сравнение методов",
            "Детальный отчет"
        ])
        
        with tab1:
            st.markdown('<div class="subsection-title">Фрагменты сигналов ЭЭГ (1 секунда)</div>', unsafe_allow_html=True)
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # Открытые глаза
            open_signal = results['open_signal']
            sampling_rate = results.get('sampling_rate', 100)
            time_open = np.arange(min(len(open_signal), 100)) / sampling_rate
            axes[0].plot(time_open, open_signal[:100], linewidth=2, color='orange')
            axes[0].set_title('Открытые глаза', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Время (с)')
            axes[0].set_ylabel('Амплитуда (мкВ)')
            axes[0].grid(True, alpha=0.3)
            
            # Закрытые глаза
            closed_signal = results['closed_signal']
            sampling_rate = results.get('sampling_rate', 100)
            time_closed = np.arange(min(len(closed_signal), 100)) / sampling_rate
            axes[1].plot(time_closed, closed_signal[:100], linewidth=2, color='blue')
            axes[1].set_title('Закрытые глаза', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Время (с)')
            axes[1].set_ylabel('Амплитуда (мкВ)')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with tab2:
            st.markdown('<div class="subsection-title">Амплитудные спектры (0-40 Гц)</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Открытые глаза**")
                open_freq = results['fourier']['open']['frequencies']
                open_power = results['fourier']['open']['power_spectrum']
                mask = (open_freq >= 0) & (open_freq <= 40)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(open_freq[mask], np.sqrt(open_power[mask]), linewidth=2, color='orange')
                ax.set_xlabel('Частота (Гц)')
                ax.set_ylabel('Амплитуда')
                ax.set_title('Открытые глаза')
                ax.grid(True, alpha=0.3)
                
                # Выделение альфа-диапазона
                alpha_mask = (open_freq >= 8) & (open_freq <= 13) & mask
                if np.any(alpha_mask):
                    ax.fill_between(open_freq[alpha_mask], 0, np.sqrt(open_power[alpha_mask]), 
                                   alpha=0.3, color='yellow', label='Альфа-диапазон')
                ax.legend()
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.write("**Закрытые глаза**")
                closed_freq = results['fourier']['closed']['frequencies']
                closed_power = results['fourier']['closed']['power_spectrum']
                mask = (closed_freq >= 0) & (closed_freq <= 40)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(closed_freq[mask], np.sqrt(closed_power[mask]), linewidth=2, color='blue')
                ax.set_xlabel('Частота (Гц)')
                ax.set_ylabel('Амплитуда')
                ax.set_title('Закрытые глаза')
                ax.grid(True, alpha=0.3)
                
                # Выделение альфа-диапазона
                alpha_mask = (closed_freq >= 8) & (closed_freq <= 13) & mask
                if np.any(alpha_mask):
                    ax.fill_between(closed_freq[alpha_mask], 0, np.sqrt(closed_power[alpha_mask]), 
                                   alpha=0.3, color='yellow', label='Альфа-диапазон')
                ax.legend()
                st.pyplot(fig)
                plt.close()
        
        with tab3:
            st.markdown('<div class="subsection-title">SSA Компоненты</div>', unsafe_allow_html=True)
            
            # Сингулярные значения
            st.markdown("**Сингулярные значения**")
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            axes[0].plot(results['ssa']['open']['singular_values'][:30], 'o-', markersize=4)
            axes[0].set_title('Открытые глаза')
            axes[0].set_xlabel('Номер компонента')
            axes[0].set_ylabel('Сингулярное значение')
            axes[0].set_yscale('log')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(results['ssa']['closed']['singular_values'][:30], 'o-', markersize=4, color='blue')
            axes[1].set_title('Закрытые глаза')
            axes[1].set_xlabel('Номер компонента')
            axes[1].set_ylabel('Сингулярное значение')
            axes[1].set_yscale('log')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Элементарные компоненты
            st.markdown("**Первые 10 элементарных компонентов**")
            n_components_show = min(10, len(results['ssa']['open']['elementary_components']))
            
            fig, axes = plt.subplots(2, 5, figsize=(16, 6))
            fig.suptitle('Элементарные компоненты SSA', fontsize=14, fontweight='bold')
            
            sampling_rate = results.get('sampling_rate', 100)
            time = np.arange(len(results['ssa']['open']['elementary_components'][0])) / sampling_rate
            
            for i in range(n_components_show):
                row = i // 5
                col = i % 5
                
                # Открытые глаза
                axes[0, col].plot(time, results['ssa']['open']['elementary_components'][i][:len(time)], 
                                linewidth=1, color='orange')
                axes[0, col].set_title(f'Компонент {i+1}')
                axes[0, col].grid(True, alpha=0.3)
                
                # Закрытые глаза
                axes[1, col].plot(time, results['ssa']['closed']['elementary_components'][i][:len(time)], 
                                linewidth=1, color='blue')
                axes[1, col].set_xlabel('Время (с)')
                axes[1, col].grid(True, alpha=0.3)
            
            axes[0, 0].set_ylabel('Открытые', fontweight='bold')
            axes[1, 0].set_ylabel('Закрытые', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with tab4:
            st.markdown('<div class="subsection-title">Сравнение методов Фурье и SSA</div>', unsafe_allow_html=True)
            
            # Сравнение частот
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            conditions = ['Открытые', 'Закрытые']
            fourier_freqs = [
                results['fourier']['open']['alpha_frequency'],
                results['fourier']['closed']['alpha_frequency']
            ]
            ssa_freqs = [
                results['ssa']['open']['alpha_frequency'],
                results['ssa']['closed']['alpha_frequency']
            ]
            
            x = np.arange(len(conditions))
            width = 0.35
            
            axes[0].bar(x - width/2, fourier_freqs, width, label='Фурье', 
                       color='steelblue', alpha=0.7)
            axes[0].bar(x + width/2, ssa_freqs, width, label='SSA', 
                       color='coral', alpha=0.7)
            axes[0].set_ylabel('Частота альфа-пика (Гц)')
            axes[0].set_title('Сравнение частот альфа-ритма')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(conditions)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3, axis='y')
            
            # Частотное смещение
            methods = ['Фурье', 'SSA']
            shifts = [
                results['comparison']['frequency_shift']['fourier'],
                results['comparison']['frequency_shift']['ssa']
            ]
            
            axes[1].bar(methods, shifts, color=['steelblue', 'coral'], alpha=0.7)
            axes[1].set_ylabel('Частотное смещение (Гц)')
            axes[1].set_title('Смещение частоты между состояниями')
            axes[1].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            st.info(f"Более точный метод: **{results['comparison']['more_accurate'].upper()}**")
        
        with tab5:
            st.markdown('<div class="subsection-title">Детальный отчет</div>', unsafe_allow_html=True)
            
            # Результаты в формате статьи
            st.markdown("### Результаты анализа")
            st.markdown("---")
            
            open_freq = results['ssa']['open']['alpha_frequency']
            open_amp = results['ssa']['open']['alpha_amplitude']
            closed_freq = results['ssa']['closed']['alpha_frequency']
            closed_amp = results['ssa']['closed']['alpha_amplitude']
            
            if open_freq and open_amp:
                st.write(f"**Peak frequency with eyes open is {open_freq:.2f} Hz,**")
                st.write(f"and the average amplitude estimated as standard deviation "
                        f"is {open_amp:.2e} μV.")
            
            if closed_freq and closed_amp:
                st.write(f"\n**Peak frequency with eyes closed is {closed_freq:.2f} Hz,**")
                st.write(f"and the average amplitude is {closed_amp:.2e} μV.")
            
            st.markdown("---")
            
            # Дополнительная информация
            st.markdown("### Дополнительные показатели")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Фурье-анализ")
                st.write(f"- Альфа-ритм (открытые): {results['fourier']['open']['alpha_frequency']:.2f} Гц")
                st.write(f"- Альфа-ритм (закрытые): {results['fourier']['closed']['alpha_frequency']:.2f} Гц")
                st.write(f"- Отношение мощности: {results['fourier']['closed']['alpha_ratio']:.4f}")
            
            with col2:
                st.markdown("#### SSA-анализ")
                st.write(f"- Альфа-ритм (открытые): {open_freq:.2f} Гц")
                st.write(f"- Альфа-ритм (закрытые): {closed_freq:.2f} Гц")
                st.write(f"- Отношение амплитуд: {amp_ratio:.2f}x" if amp_ratio else "-")
        
        # Кнопка очистки
        if st.button("Очистить результаты", use_container_width=True):
            if 'analysis_results' in st.session_state:
                del st.session_state['analysis_results']
            if 'open_data' in st.session_state:
                del st.session_state['open_data']
            if 'closed_data' in st.session_state:
                del st.session_state['closed_data']
            st.rerun()
    
    elif menu_option == "Анализ данных":
        st.info("Загрузите CSV файлы в боковой панели для начала анализа.")


if __name__ == "__main__":
    main()

