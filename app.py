"""
Веб-приложение для анализа ЭЭГ
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import json
warnings.filterwarnings('ignore')

# Импорт модулей анализа - теперь БЕЗ заглушек
try:
    from src.preprocessing import EEGLoader, SignalPreprocessor
    from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
    from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
    from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
    from src.visualization.multichannel_viewer import MultichannelViewer
    from src.utils import ConfigLoader
    MODULES_AVAILABLE = True
except ImportError as e:
    MODULES_AVAILABLE = False
    st.error(f"❌ Ошибка импорта модулей анализа: {e}")
    st.error("Убедитесь, что все модули из папки 'src' доступны.")
    st.stop()

# Настройка страницы
st.set_page_config(
    page_title="EEG Cognitive Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/IDswamp/EEG_analyzer',
        'Report a bug': "https://github.com/IDswamp/EEG_analyzer/issues",
        'About': "# Анализ ЭЭГ для определения когнитивных показателей\nМногоканальный анализ электроэнцефалограмм"
    }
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
    .error-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #ffeaea;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .success-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .channel-card {
        padding: 1rem;
        border-radius: 8px;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .channel-card:hover {
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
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
    
    def analyze_single_channel(self, open_data, closed_data, channel_idx=0):
        """
        Анализ данных ЭЭГ для одного канала
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        channel_idx : int
            Индекс канала для анализа (0-based)
            
        Returns:
        --------
        dict
            Результаты анализа
        """
        # Проверка корректности индекса канала
        if channel_idx < 0 or channel_idx >= len(open_data.columns):
            raise IndexError(f"Индекс канала {channel_idx} находится вне диапазона. "
                           f"Доступные каналы: 0-{len(open_data.columns)-1}")
        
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
            'sampling_rate': self.sampling_rate,
            'selected_channel': channel_idx,
            'channel_name': open_data.columns[channel_idx] if channel_idx < len(open_data.columns) else f"Channel_{channel_idx}"
        }
    
    def analyze_channels_range(self, open_data, closed_data, start_channel=0, end_channel=None):
        """
        Анализ диапазона каналов ЭЭГ
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        start_channel : int
            Начальный канал (включительно, 0-based)
        end_channel : int, optional
            Конечный канал (не включается, 0-based). Если None, то до конца
            
        Returns:
        --------
        dict
            Результаты анализа всех каналов в диапазоне
        """
        if end_channel is None:
            end_channel = min(len(open_data.columns), len(closed_data.columns))
        
        # Проверка корректности диапазона
        if start_channel < 0 or start_channel >= len(open_data.columns):
            raise IndexError(f"Начальный канал {start_channel} находится вне диапазона. "
                           f"Доступные каналы: 0-{len(open_data.columns)-1}")
        
        if end_channel <= start_channel:
            raise ValueError(f"Конечный канал ({end_channel}) должен быть больше начального ({start_channel})")
        
        if end_channel > len(open_data.columns):
            end_channel = len(open_data.columns)
        
        results_by_channel = []
        summary_stats = {
            'channels': [],
            'open_frequencies': [],
            'closed_frequencies': [],
            'frequency_shifts': [],
            'amplitude_ratios': [],
            'is_normal': [],
            'channel_names': [],
            'original_indices': []  # Сохраняем оригинальные индексы
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        total_channels = end_channel - start_channel
        
        for i in range(start_channel, end_channel):
            channel_idx = i
            channel_name = open_data.columns[i] if i < len(open_data.columns) else f"Channel_{i}"
            
            current_progress = (i - start_channel + 1) / total_channels
            status_text.text(f"Анализ канала {i+1-start_channel}/{total_channels}: {channel_name} (исходный индекс: {i+1})")
            
            try:
                # Анализ одного канала
                result = self.analyze_single_channel(open_data, closed_data, channel_idx)
                
                # Сохраняем результаты
                results_by_channel.append({
                    'channel_idx': channel_idx,
                    'channel_name': channel_name,
                    'result': result
                })
                
                # Собираем статистику
                summary_stats['channels'].append(channel_idx)
                summary_stats['channel_names'].append(channel_name)
                summary_stats['original_indices'].append(i + 1)  # 1-based индекс для пользователя
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                if open_freq is not None:
                    summary_stats['open_frequencies'].append(open_freq)
                if closed_freq is not None:
                    summary_stats['closed_frequencies'].append(closed_freq)
                if freq_shift is not None:
                    summary_stats['frequency_shifts'].append(freq_shift)
                if amp_ratio is not None:
                    summary_stats['amplitude_ratios'].append(amp_ratio)
                
                summary_stats['is_normal'].append(is_normal)
                
            except Exception as e:
                st.warning(f"Ошибка при анализе канала {i+1} ({channel_name}): {str(e)}")
                results_by_channel.append({
                    'channel_idx': channel_idx,
                    'channel_name': channel_name,
                    'error': str(e)
                })
                summary_stats['original_indices'].append(i + 1)
            
            progress_bar.progress(current_progress)
        
        progress_bar.empty()
        status_text.empty()
        
        # Рассчитываем общую статистику
        overall_stats = self._calculate_overall_statistics(summary_stats)
        
        return {
            'results_by_channel': results_by_channel,
            'summary_stats': summary_stats,
            'overall_stats': overall_stats,
            'total_channels_analyzed': total_channels,
            'successful_channels': len([r for r in results_by_channel if 'result' in r]),
            'start_channel': start_channel,
            'end_channel': end_channel
        }
    
    def _calculate_overall_statistics(self, summary_stats):
        """Расчет общей статистики по всем каналам"""
        stats = {}
        
        # Статистика по частотам
        if summary_stats['open_frequencies']:
            stats['open_freq_mean'] = np.mean(summary_stats['open_frequencies'])
            stats['open_freq_std'] = np.std(summary_stats['open_frequencies'])
            stats['open_freq_min'] = np.min(summary_stats['open_frequencies'])
            stats['open_freq_max'] = np.max(summary_stats['open_frequencies'])
            stats['open_freq_median'] = np.median(summary_stats['open_frequencies'])
        
        if summary_stats['closed_frequencies']:
            stats['closed_freq_mean'] = np.mean(summary_stats['closed_frequencies'])
            stats['closed_freq_std'] = np.std(summary_stats['closed_frequencies'])
            stats['closed_freq_min'] = np.min(summary_stats['closed_frequencies'])
            stats['closed_freq_max'] = np.max(summary_stats['closed_frequencies'])
            stats['closed_freq_median'] = np.median(summary_stats['closed_frequencies'])
        
        # Статистика по смещениям
        if summary_stats['frequency_shifts']:
            stats['freq_shift_mean'] = np.mean(summary_stats['frequency_shifts'])
            stats['freq_shift_std'] = np.std(summary_stats['frequency_shifts'])
            stats['freq_shift_min'] = np.min(summary_stats['frequency_shifts'])
            stats['freq_shift_max'] = np.max(summary_stats['frequency_shifts'])
        
        # Статистика по амплитудам
        if summary_stats['amplitude_ratios']:
            stats['amp_ratio_mean'] = np.mean(summary_stats['amplitude_ratios'])
            stats['amp_ratio_std'] = np.std(summary_stats['amplitude_ratios'])
            stats['amp_ratio_min'] = np.min(summary_stats['amplitude_ratios'])
            stats['amp_ratio_max'] = np.max(summary_stats['amplitude_ratios'])
        
        # Статистика по нормальности
        if summary_stats['is_normal']:
            stats['normal_count'] = np.sum(summary_stats['is_normal'])
            stats['abnormal_count'] = len(summary_stats['is_normal']) - stats['normal_count']
            stats['normal_percentage'] = (stats['normal_count'] / len(summary_stats['is_normal'])) * 100
        
        return stats
    
    def _compare_methods(self, fourier_results, ssa_results):
        """Сравнение методов"""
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
        
        **SSA** — это метод разложение временного ряда на элементарные компоненты без предположений 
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
        
        #### 6. Многоканальный анализ
        
        **Полный анализ всех каналов позволяет:**
        - Оценить пространственное распределение альфа-ритма
        - Выявить асимметрию между полушариями мозга
        - Определить доминирующие области альфа-активности
        - Получить более надежные статистические данные
        """)
    
    with help_tab3:
        st.markdown(r"""
        ### Математические формулы
        
        #### 1. Дискретное преобразование Фурье (DFT)
        
        Преобразование сигнала из временной области в частотную:
        
        $$
        X(k) = \sum_{n=0}^{N-1} x(n) e^{-j2\pi kn/N}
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
        f_k = \frac{k \cdot f_s}{N}
        $$
        
        где $f_s$ — частота дискретизации.
        
        ---
        
        #### 2. Сингулярный спектральный анализ (SSA)
        
        **Шаг 1: Вложение (Embedding)**
        
        Построение траекторной матрицы $X$ размером $L \times K$:
        
        $$
        X = \begin{bmatrix}
        x_1 & x_2 & \cdots & x_K \\
        x_2 & x_3 & \cdots & x_{K+1} \\
        \vdots & \vdots & \ddots & \vdots \\
        x_L & x_{L+1} & \cdots & x_N
        \end{bmatrix}
        $$
        
        где $K = N - L + 1$, $L$ — размер окна.
        
        **Шаг 2: SVD разложение**
        
        $$
        X = U \Sigma V^T
        $$
        
        где:
        - $U$ — левые сингулярные векторы ($L \times L$)
        - $\Sigma$ — диагональная матрица сингулярных значений
        - $V$ — правые сингулярные векторы ($K \times K$)
        
        **Шаг 3: Элементарные компоненты**
        
        $$
        X_i = \sigma_i \mathbf{u}_i \mathbf{v}_i^T
        $$
        
        где $\sigma_i$ — $i$-е сингулярное значение.
        
        **Шаг 4: Восстановление (Hankelization)**
        
        Диагональное усреднение для восстановления сигнала:
        
        $$
        \tilde{x}_j = \frac{1}{w_j} \sum_{i+l=j+1} X_{i,l}
        $$
        
        где $w_j$ — количество элементов на диагонали $j$.
        
        ---
        
        #### 3. Статистика многоканального анализа
        
        **Средняя частота по каналам:**
        
        $$
        \bar{f} = \frac{1}{N} \sum_{i=1}^{N} f_i
        $$
        
        **Стандартное отклонение:**
        
        $$
        \sigma_f = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (f_i - \bar{f})^2}
        $$
        
        **Коэффициент вариации:**
        
        $$
        CV = \frac{\sigma_f}{\bar{f}} \times 100\%
        $$
        
        **Процент нормальных каналов:**
        
        $$
        P_{norm} = \frac{N_{norm}}{N_{total}} \times 100\%
        $$
        """)
    
    with help_tab4:
        st.markdown(r"""
        ### Методы обработки сигналов
        
        #### 1. Фильтрация Баттерворта
        
        **Полосовой фильтр:**
        
        Передаточная функция фильтра Баттерворта $n$-го порядка:
        
        $$
        H(s) = \frac{1}{1 + (s/s_c)^{2n}}
        $$
        
        где $s_c$ — частота среза.
        
        **Нормализованные частоты:**
        
        $$
        f_{norm} = \frac{f}{f_s/2}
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
        
        #### 3. Нормализация (Z-score)
        
        $$
        z = \frac{x - \mu}{\sigma}
        $$
        
        где:
        - $\mu$ — среднее значение
        - $\sigma$ — стандартное отклонение
        
        ---
        
        #### 4. Вейвлет Морле
        
        **Вейвлет Морле:**
        
        $$
        \psi(t) = e^{j\omega_0 t} e^{-t^2/2}
        $$
        
        **Вейвлет-преобразование:**
        
        $$
        W(a, b) = \frac{1}{\sqrt{a}} \int_{-\infty}^{\infty} x(t) \psi^*\left(\frac{t-b}{a}\right) dt
        $$
        
        где:
        - $a$ — масштаб (соответствует частоте)
        - $b$ — сдвиг (соответствует времени)
        - $\omega_0$ — центральная частота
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
        
        **Норма для одного канала:**
        - Выраженный альфа-ритм при закрытых глазах
        - Частота в диапазоне 8-13 Гц
        - Усиление амплитуды при закрытых глазах > 1.5x
        - Частотное смещение < 2 Гц
        
        **Норма для многоканального анализа:**
        - >70% каналов показывают нормальные результаты
        - Низкая вариабельность между каналами (CV < 20%)
        - Согласованность частот между симметричными каналами
        
        ---
        
        #### Пространственная интерпретация
        
        **Затылочные каналы (O1, O2, Oz):**
        - Ожидается наиболее выраженный альфа-ритм
        - Высокие амплитуды (30-60 мкВ)
        
        **Теменные каналы (P3, P4, Pz):**
        - Умеренный альфа-ритм
        - Средние амплитуды (20-40 мкВ)
        
        **Лобные каналы (F3, F4, Fz):**
        - Слабый альфа-ритм
        - Низкие амплитуды (10-30 мкВ)
        
        ---
        
        #### Клиническая интерпретация многоканальных данных
        
        **Очаговая патология:**
        - Отклонения только в отдельных каналах
        - Асимметрия между полушариями > 2 Гц
        
        **Диффузная патология:**
        - Отклонения во многих каналах
        - Низкая согласованность между каналах
        
        **Нормальная картина:**
        - Высокая согласованность между каналами
        - Плавное градиентное распределение амплитуд
        - Симметрия между левым и правым полушариями
        """)


def show_all_channels_viewer():
    """Интерфейс для просмотра всех каналов ЭЭГ"""
    
    st.markdown('<h1 class="main-header">Просмотр всех каналов ЭЭГ</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>Функциональность просмотра всех каналов:</h3>
    <ul style="line-height: 1.8;">
        <li><strong>Визуализация всех каналов</strong> одновременно в различных режимах</li>
        <li><strong>Обнаружение проблемных каналов</strong> (шум, артефакты, плохой сигнал)</li>
        <li><strong>Сравнение сигналов</strong> разных электродов</li>
        <li><strong>Оценка общего качества данных</strong> перед углубленным анализом</li>
        <li><strong>Интерактивная навигация</strong> по каналам и времени</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Боковая панель для настроек
    with st.sidebar:
        st.markdown("### Настройки просмотра")
        
        # Загрузка файла
        uploaded_file = st.file_uploader(
            "Загрузите CSV файл с данными ЭЭГ", 
            type=['csv'],
            help="Файл должен содержать данные ЭЭГ по каналам в колонках",
            key="all_channels_viewer"
        )
        
        if uploaded_file:
            try:
                # Чтение данных
                data = pd.read_csv(uploaded_file)
                channel_names = list(data.columns)
                
                st.success(f"✅ Файл загружен: {len(data)} отсчетов, {len(channel_names)} каналов")
                
                # Настройки отображения
                st.markdown("---")
                st.markdown("#### Параметры визуализации")
                
                view_mode = st.selectbox(
                    "Режим отображения",
                    ["Наложение всех каналов", 
                     "Сетка каналов (8×8)", 
                     "Группы с прокруткой",
                     "Тепловая карта качества"],
                    key="view_mode"
                )
                
                time_window = st.slider(
                    "Временное окно (секунды)",
                    min_value=0.1, 
                    max_value=10.0, 
                    value=1.0, 
                    step=0.1,
                    help="Количество секунд данных для отображения",
                    key="time_window"
                )
                
                if view_mode in ["Наложение всех каналов", "Группы с прокруткой"]:
                    normalize = st.checkbox("Нормализовать сигналы", value=True, key="normalize")
                else:
                    normalize = False
                
                if view_mode == "Группы с прокруткой":
                    channels_per_page = st.slider(
                        "Каналов на странице",
                        min_value=4,
                        max_value=16,
                        value=8,
                        step=4,
                        key="channels_per_page"
                    )
                    # Создаем сессионное состояние для хранения номера страницы
                    if 'viewer_page' not in st.session_state:
                        st.session_state.viewer_page = 0
                
                st.markdown("---")
                st.markdown("#### Обнаружение проблем")
                
                detect_problems = st.checkbox(
                    "Автоматически обнаруживать проблемные каналы", 
                    value=True,
                    key="detect_problems"
                )
                
                if detect_problems:
                    noise_threshold = st.slider(
                        "Порог шума (стандартное отклонение)",
                        min_value=1.0,
                        max_value=10.0,
                        value=3.0,
                        step=0.5,
                        key="noise_threshold"
                    )
                
                st.markdown("---")
                st.markdown("#### Экспорт данных")
                
                export_format = st.selectbox(
                    "Формат экспорта",
                    ["PNG (графики)", "CSV (статистика)", "JSON (полный отчет)"],
                    key="export_format"
                )
                
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
                return
    
    # Основная область
    if uploaded_file:
        try:
            # Создание просмотрщика
            viewer = MultichannelViewer(sampling_rate=100)
            
            # Вкладки для различных представлений
            tab1, tab2, tab3 = st.tabs(["📊 Визуализация", "⚠️ Проблемные каналы", "📋 Сводный отчет"])
            
            with tab1:
                st.markdown('<div class="section-title">Визуализация всех каналов</div>', 
                          unsafe_allow_html=True)
                
                # Создание визуализации в зависимости от выбранного режима
                if view_mode == "Наложение всех каналов":
                    fig = viewer.plot_all_channels_overlay(
                        data, channel_names, time_window, normalize
                    )
                    st.pyplot(fig)
                    
                    st.markdown("""
                    <div class="info-box">
                    <strong>Интерпретация режима "Наложение":</strong><br>
                    - Все каналы отображены на одном графике с вертикальным смещением<br>
                    - Быстрое сравнение формы сигналов между каналами<br>
                    - Выявление каналов с аномальным поведением
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Кнопка экспорта
                    if st.button("💾 Сохранить график как PNG", use_container_width=True):
                        fig.savefig("eeg_channels_overlay.png", dpi=300, bbox_inches='tight')
                        st.success("График сохранен как 'eeg_channels_overlay.png'")
                    
                elif view_mode == "Сетка каналов (8×8)":
                    fig = viewer.plot_all_channels_grid(
                        data, channel_names, time_window=time_window
                    )
                    st.pyplot(fig)
                    
                    st.markdown("""
                    <div class="info-box">
                    <strong>Интерпретация режима "Сетка":</strong><br>
                    - Каждый канал отображен в отдельном подграфике<br>
                    - Детальный просмотр формы сигнала каждого канала<br>
                    - Легко идентифицировать проблемные каналы
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Кнопка экспорта
                    if st.button("💾 Сохранить график как PNG", use_container_width=True):
                        fig.savefig("eeg_channels_grid.png", dpi=300, bbox_inches='tight')
                        st.success("График сохранен как 'eeg_channels_grid.png'")
                    
                elif view_mode == "Группы с прокруткой":
                    # Кнопки навигации
                    col1, col2, col3, col4, col5 = st.columns([1, 2, 2, 2, 1])
                    
                    total_channels = len(channel_names)
                    max_page = (total_channels - 1) // channels_per_page
                    
                    with col1:
                        if st.button("◀◀ Первая страница", use_container_width=True):
                            st.session_state.viewer_page = 0
                            st.rerun()
                    
                    with col2:
                        if st.button("◀ Предыдущие", use_container_width=True):
                            if st.session_state.viewer_page > 0:
                                st.session_state.viewer_page -= 1
                            st.rerun()
                    
                    with col3:
                        current_page = st.session_state.viewer_page
                        start_chan = current_page * channels_per_page + 1
                        end_chan = min((current_page + 1) * channels_per_page, total_channels)
                        st.markdown(f"<center><b>Каналы {start_chan}-{end_chan} из {total_channels}</b></center>", 
                                  unsafe_allow_html=True)
                    
                    with col4:
                        if st.button("Следующие ▶", use_container_width=True):
                            if st.session_state.viewer_page < max_page:
                                st.session_state.viewer_page += 1
                            st.rerun()
                    
                    with col5:
                        if st.button("Последняя страница ▶▶", use_container_width=True):
                            st.session_state.viewer_page = max_page
                            st.rerun()
                    
                    # Отображение текущей страницы
                    fig = viewer.plot_channel_groups(
                        data, channel_names, 
                        channels_per_page=channels_per_page,
                        time_window=time_window,
                        page=st.session_state.viewer_page
                    )
                    st.pyplot(fig)
                    
                    # Кнопка экспорта
                    col_export1, col_export2 = st.columns(2)
                    with col_export1:
                        if st.button("💾 Сохранить текущую страницу как PNG", use_container_width=True):
                            filename = f"eeg_channels_page_{st.session_state.viewer_page + 1}.png"
                            fig.savefig(filename, dpi=300, bbox_inches='tight')
                            st.success(f"График сохранен как '{filename}'")
                    
                    with col_export2:
                        if st.button("📊 Показать все страницы", use_container_width=True):
                            st.info(f"Всего страниц: {max_page + 1}. Используйте кнопки навигации для просмотра.")
                    
                elif view_mode == "Тепловая карта качества":
                    fig, stats_df = viewer.plot_channel_quality_heatmap(
                        data, channel_names
                    )
                    st.pyplot(fig)
                    
                    # Показываем таблицу статистики
                    st.markdown("### Статистика по каналам")
                    st.dataframe(stats_df.style.background_gradient(cmap='Blues'), 
                               use_container_width=True, height=400)
                    
                    # Кнопка экспорта
                    if st.button("📥 Скачать статистику как CSV", use_container_width=True):
                        csv = stats_df.to_csv(index=True).encode('utf-8')
                        st.download_button(
                            label="Нажмите для скачивания",
                            data=csv,
                            file_name="eeg_channels_statistics.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
            
            with tab2:
                st.markdown('<div class="section-title">Обнаружение проблемных каналов</div>', 
                          unsafe_allow_html=True)
                
                if detect_problems:
                    # Обнаружение проблемных каналов
                    problematic = viewer.detect_problematic_channels(
                        data, channel_names, 
                        noise_threshold=noise_threshold
                    )
                    
                    # Сводка по проблемам
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Высокий шум",
                            f"{len(problematic['high_noise'])}",
                            help="Каналы с аномально высоким уровнем шума"
                        )
                    
                    with col2:
                        st.metric(
                            "Артефакты",
                            f"{len(problematic['artifacts'])}",
                            help="Каналы с резкими скачками (артефакты)"
                        )
                    
                    with col3:
                        st.metric(
                            "Нулевой сигнал",
                            f"{len(problematic['zero_signal'])}",
                            help="Каналы с почти нулевым сигналом"
                        )
                    
                    with col4:
                        total_problems = (len(problematic['high_noise']) + 
                                        len(problematic['artifacts']) + 
                                        len(problematic['zero_signal']) +
                                        len(problematic['flat_signal']) +
                                        len(problematic['out_of_range']))
                        st.metric(
                            "Всего проблем",
                            f"{total_problems}",
                            delta=f"{total_problems}/{len(channel_names)}",
                            delta_color="inverse"
                        )
                    
                    # Детальный список проблемных каналов
                    st.markdown("#### Детали проблемных каналов")
                    
                    if total_problems > 0:
                        # Создаем таблицу проблемных каналов
                        problems_data = []
                        
                        for problem_type, channels in problematic.items():
                            if problem_type not in ['all_channels'] and channels:
                                for channel in channels:
                                    problems_data.append({
                                        'Тип проблемы': problem_type.replace('_', ' ').title(),
                                        'Канал': channel['channel_name'],
                                        'Индекс': channel['channel_idx'] + 1,
                                        'Детали': str(channel)[:100] + '...'
                                    })
                        
                        if problems_data:
                            problems_df = pd.DataFrame(problems_data)
                            st.dataframe(problems_df, use_container_width=True)
                            
                            # Экспорт списка проблем
                            csv = problems_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Скачать список проблемных каналов",
                                data=csv,
                                file_name="eeg_problematic_channels.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                            
                            # Визуализация проблемных каналов на карте
                            st.markdown("#### Расположение проблемных каналов")
                            
                            # Создаем простую карту каналов
                            fig_map, ax = plt.subplots(figsize=(12, 6))
                            
                            # Создаем координаты для каналов (упрощенная 2D проекция)
                            n_channels = len(channel_names)
                            x_positions = np.arange(n_channels)
                            y_positions = np.ones(n_channels)
                            
                            # Цвета для каналов
                            colors = ['green'] * n_channels
                            sizes = [50] * n_channels
                            
                            # Отмечаем проблемные каналы
                            for problem_type, channels in problematic.items():
                                if problem_type != 'all_channels':
                                    for channel in channels:
                                        idx = channel['channel_idx']
                                        if problem_type == 'high_noise':
                                            colors[idx] = 'orange'
                                            sizes[idx] = 100
                                        elif problem_type == 'artifacts':
                                            colors[idx] = 'red'
                                            sizes[idx] = 150
                                        elif problem_type == 'zero_signal':
                                            colors[idx] = 'gray'
                                            sizes[idx] = 75
                            
                            # Рисуем точки
                            scatter = ax.scatter(x_positions, y_positions, s=sizes, c=colors, alpha=0.7)
                            
                            # Подписи
                            ax.set_xticks(x_positions)
                            ax.set_xticklabels([str(i+1) for i in range(n_channels)], rotation=90, fontsize=8)
                            ax.set_yticks([])
                            ax.set_title('Карта проблемных каналов', fontsize=14, fontweight='bold')
                            
                            # Легенда
                            legend_elements = [
                                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                                          markersize=10, label='Нормальный'),
                                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', 
                                          markersize=10, label='Высокий шум'),
                                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                                          markersize=10, label='Артефакты'),
                                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                                          markersize=10, label='Нулевой сигнал')
                            ]
                            ax.legend(handles=legend_elements, loc='upper right')
                            
                            plt.tight_layout()
                            st.pyplot(fig_map)
                            
                            # Рекомендации по проблемным каналам
                            st.markdown("#### Рекомендации по обработке")
                            
                            if len(problematic['zero_signal']) > 0:
                                st.warning(f"**Каналы с нулевым сигналом ({len(problematic['zero_signal'])})**: "
                                          "Рекомендуется исключить из анализа или проверить подключение электродов.")
                            
                            if len(problematic['artifacts']) > 0:
                                st.warning(f"**Каналы с артефактами ({len(problematic['artifacts'])})**: "
                                          "Рекомендуется очистить от артефактов с помощью фильтров или интерполяции.")
                            
                            if len(problematic['high_noise']) > 0:
                                st.info(f"**Шумные каналы ({len(problematic['high_noise'])})**: "
                                       "Рекомендуется дополнительная фильтрация.")
                            
                            if total_problems > len(channel_names) * 0.3:
                                st.error("**ВНИМАНИЕ**: Более 30% каналов имеют проблемы. "
                                        "Рекомендуется перезапись данных или тщательная предобработка.")
                        else:
                            st.success("✅ Проблемные каналы не обнаружены!")
                    else:
                        st.success("✅ Отличное качество данных! Проблемные каналы не обнаружены.")
                    
                    # Визуализация качества каждого канала
                    st.markdown("#### Оценка качества каждого канала")
                    
                    quality_data = []
                    for channel_info in problematic['all_channels']:
                        quality_data.append({
                            'Канал': channel_info['channel_name'],
                            'Индекс': channel_info['channel_idx'] + 1,
                            'Качество (0-1)': channel_info['quality_score'],
                            'Проблемы': ', '.join(channel_info['issues']) if channel_info['issues'] else 'Нет',
                            'Стд. отклонение': channel_info['std'],
                            'Макс. амплитуда': channel_info['max_amplitude']
                        })
                    
                    quality_df = pd.DataFrame(quality_data)
                    
                    # Сортировка по качеству
                    quality_df = quality_df.sort_values('Качество (0-1)')
                    
                    # Визуализация качества
                    fig_quality, ax = plt.subplots(figsize=(12, 8))
                    bars = ax.barh(quality_df['Канал'], quality_df['Качество (0-1)'], 
                                  color=plt.cm.RdYlGn(quality_df['Качество (0-1)']))
                    
                    ax.set_xlabel('Оценка качества (1 = отлично, 0 = плохо)', fontsize=12)
                    ax.set_title('Оценка качества по каналам', fontsize=14, fontweight='bold')
                    ax.set_xlim([0, 1])
                    ax.grid(axis='x', alpha=0.3)
                    
                    # Добавление значений на бары
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                               f'{width:.2f}', ha='left', va='center', fontsize=9)
                    
                    plt.tight_layout()
                    st.pyplot(fig_quality)
                    
                    # Таблица качества
                    st.dataframe(quality_df.style.background_gradient(
                        subset=['Качество (0-1)'], 
                        cmap='RdYlGn',
                        vmin=0, vmax=1
                    ), use_container_width=True, height=400)
                    
                else:
                    st.info("Включите опцию 'Автоматически обнаруживать проблемные каналы' для анализа.")
            
            with tab3:
                st.markdown('<div class="section-title">Сводный отчет по качеству данных</div>', 
                          unsafe_allow_html=True)
                
                # Создание сводного отчета
                summary = viewer.create_summary_report(data, channel_names)
                
                # Основные метрики
                st.markdown("#### Основные показатели качества")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric(
                        "Всего каналов",
                        f"{summary['total_channels']}",
                        help="Общее количество каналов в данных"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric(
                        "Длительность",
                        f"{summary['duration_seconds']:.1f} с",
                        help="Общая длительность записи"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric(
                        "Проблемные каналы",
                        f"{summary['problematic_channels']['total']}",
                        delta=f"{summary['problematic_channels']['total']}/{summary['total_channels']}",
                        delta_color="inverse"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    quality_percent = summary['overall_quality_score'] * 100
                    st.metric(
                        "Общее качество",
                        f"{quality_percent:.1f}%",
                        help="Средняя оценка качества всех каналов"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Детали качества
                st.markdown("#### Распределение качества каналов")
                
                quality_counts = summary['channel_quality']
                fig_dist, ax = plt.subplots(figsize=(10, 6))
                
                categories = ['Отлично (≥90%)', 'Хорошо (70-90%)', 'Удовл. (50-70%)', 'Плохо (<50%)']
                counts = [quality_counts['excellent'], quality_counts['good'], 
                         quality_counts['fair'], quality_counts['poor']]
                colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
                
                bars = ax.bar(categories, counts, color=colors, edgecolor='black')
                
                ax.set_ylabel('Количество каналов', fontsize=12)
                ax.set_title('Распределение каналов по качеству', fontsize=14, fontweight='bold')
                ax.grid(axis='y', alpha=0.3)
                
                # Добавление значений на бары
                for bar, count in zip(bars, counts):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, height + 0.5, 
                           str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig_dist)
                
                # Рекомендации
                st.markdown("#### Рекомендации по обработке данных")
                
                recommendations = []
                
                if summary['problematic_channels']['zero_signal'] > 0:
                    recommendations.append({
                        'Приоритет': 'Высокий',
                        'Рекомендация': f"Исключить {summary['problematic_channels']['zero_signal']} каналов с нулевым сигналом из анализа",
                        'Действие': 'Исключение каналов'
                    })
                
                if summary['problematic_channels']['artifacts'] > 0:
                    recommendations.append({
                        'Приоритет': 'Высокий',
                        'Рекомендация': f"Очистить {summary['problematic_channels']['artifacts']} каналов с артефактами",
                        'Действие': 'Очистка артефактов'
                    })
                
                if summary['problematic_channels']['high_noise'] > 0:
                    recommendations.append({
                        'Приоритет': 'Средний',
                        'Рекомендация': f"Применить фильтрацию к {summary['problematic_channels']['high_noise']} шумным каналам",
                        'Действие': 'Фильтрация'
                    })
                
                if summary['overall_quality_score'] < 0.7:
                    recommendations.append({
                        'Приоритет': 'Высокий',
                        'Рекомендация': "Общее качество данных ниже рекомендуемого уровня",
                        'Действие': 'Перезапись/Предобработка'
                    })
                
                if recommendations:
                    rec_df = pd.DataFrame(recommendations)
                    st.dataframe(rec_df.style.apply(
                        lambda x: ['background-color: #ffcccc' if v == 'Высокий' else 
                                  'background-color: #fff3cd' if v == 'Средний' else 
                                  '' for v in x], 
                        subset=['Приоритет']
                    ), use_container_width=True)
                    
                    # Генерация текстового отчета
                    report_text = f"""
# ОТЧЕТ О КАЧЕСТВЕ ДАННЫХ ЭЭГ

## Общая информация
- Всего каналов: {summary['total_channels']}
- Длительность записи: {summary['duration_seconds']:.1f} с
- Частота дискретизации: {summary['sampling_rate']} Гц
- Общая оценка качества: {summary['overall_quality_score']:.2%}

## Проблемные каналы
- Высокий шум: {summary['problematic_channels']['high_noise']}
- Артефакты: {summary['problematic_channels']['artifacts']}
- Нулевой сигнал: {summary['problematic_channels']['zero_signal']}
- Плоский сигнал: {summary['problematic_channels']['flat_signal']}
- Вне диапазона: {summary['problematic_channels']['out_of_range']}
- **Всего проблемных: {summary['problematic_channels']['total']}**

## Распределение качества
- Отличное (≥90%): {quality_counts['excellent']} каналов
- Хорошее (70-90%): {quality_counts['good']} каналов
- Удовлетворительное (50-70%): {quality_counts['fair']} каналов
- Плохое (<50%): {quality_counts['poor']} каналов

## Рекомендации
"""
                    for rec in recommendations:
                        report_text += f"- **[{rec['Приоритет']}]** {rec['Рекомендация']}\n"
                    
                    st.markdown("#### Текстовый отчет")
                    st.code(report_text, language='markdown')
                    
                else:
                    st.success("✅ Качество данных отличное! Можно переходить к углубленному анализу.")
                
                # Кнопки экспорта
                st.markdown("#### Экспорт результатов")
                
                col_export1, col_export2, col_export3 = st.columns(3)
                
                with col_export1:
                    # Экспорт сводного отчета в JSON
                    report_json = json.dumps(summary, indent=2, ensure_ascii=False, default=str)
                    st.download_button(
                        label="📥 Скачать полный отчет (JSON)",
                        data=report_json,
                        file_name="eeg_quality_report.json",
                        mime="application/json",
                        use_container_width=True
                    )
                
                with col_export2:
                    # Экспорт статистики в CSV
                    all_channels_df = pd.DataFrame(summary['detailed_problems']['all_channels'])
                    csv = all_channels_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Скачать статистику по каналам (CSV)",
                        data=csv,
                        file_name="eeg_channels_statistics.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                with col_export3:
                    # Экспорт текстового отчета
                    if 'report_text' in locals():
                        st.download_button(
                            label="📝 Скачать текстовый отчет",
                            data=report_text,
                            file_name="eeg_quality_summary.txt",
                            mime="text/plain",
                            use_container_width=True
                        )
            
            # Информация о данных
            with st.expander("📋 Детальная информация о загруженных данных"):
                col_info1, col_info2 = st.columns(2)
                
                with col_info1:
                    st.markdown("**Общая информация:**")
                    st.write(f"- Количество отсчетов: {len(data):,}")
                    st.write(f"- Количество каналов: {len(channel_names)}")
                    st.write(f"- Частота дискретизации: 100 Гц")
                    st.write(f"- Длительность: {len(data)/100:.1f} секунд")
                    st.write(f"- Размер данных: {data.memory_usage().sum()/1024:.1f} КБ")
                    st.write(f"- Тип данных: {data.dtypes.iloc[0] if len(data.columns) > 0 else 'Не определен'}")
                    
                    # Основные статистики
                    st.markdown("**Основные статистики:**")
                    if len(data) > 0:
                        desc = data.describe()
                        st.write(f"- Минимальное значение: {desc.iloc[3].min():.2f}")
                        st.write(f"- Максимальное значение: {desc.iloc[7].max():.2f}")
                        st.write(f"- Среднее значение: {desc.iloc[1].mean():.2f}")
                        st.write(f"- Стандартное отклонение: {desc.iloc[2].mean():.2f}")
                
                with col_info2:
                    st.markdown("**Список каналов:**")
                    channels_text = ""
                    for i, name in enumerate(channel_names):
                        channels_text += f"{i+1}. {name}\n"
                    
                    st.text_area("", channels_text, height=200, disabled=True)
                    
                    if len(channel_names) > 20:
                        st.info(f"Показано 20 из {len(channel_names)} каналов. Используйте прокрутку для просмотра всех.")
                
                st.markdown("**Предпросмотр данных:**")
                preview_cols = st.columns([1, 3])
                with preview_cols[0]:
                    preview_rows = st.slider("Количество строк для предпросмотра", 5, 50, 10)
                
                with preview_cols[1]:
                    st.dataframe(data.head(preview_rows), use_container_width=True)
                
                # Кнопка скачивания сырых данных
                raw_csv = data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Скачать обработанные данные (CSV)",
                    data=raw_csv,
                    file_name="eeg_processed_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        except Exception as e:
            st.error(f"Ошибка при обработке данных: {e}")
            st.exception(e)
    
    else:
        st.info("👈 Загрузите CSV файл с данными ЭЭГ в боковой панели для начала просмотра.")
        
        # Пример формата данных
        st.markdown("""
        <div class="info-box">
        <h4>Ожидаемый формат CSV файла:</h4>
        <ul>
            <li>Каждый столбец представляет один канал ЭЭГ</li>
            <li>Названия каналов в первой строке (заголовки)</li>
            <li>Каждая строка - отсчеты во времени</li>
            <li>Частота дискретизации: 100 Гц</li>
            <li>Пример названий каналов: Fc5., Fc3., Fc1., Fcz., и т.д.</li>
        </ul>
        
        <h4>Пример структуры данных:</h4>
        <pre>
Fc5.,Fc3.,Fc1.,Fcz.,Fc2.,Fc4.,Fc6.,C5..
0.12,0.08,0.05,0.03,0.06,0.09,0.11,0.07
0.14,0.09,0.06,0.04,0.07,0.10,0.13,0.08
0.11,0.07,0.04,0.02,0.05,0.08,0.10,0.06
...
        </pre>
        </div>
        """, unsafe_allow_html=True)


def read_csv_safely(file_object, max_rows_to_check=5):
    """
    Безопасное чтение CSV файла для определения количества колонок
    """
    try:
        # Сбрасываем указатель файла на начало
        file_object.seek(0)
        
        # Читаем первые несколько строк для определения структуры
        df = pd.read_csv(file_object, nrows=max_rows_to_check)
        
        # Сбрасываем указатель файла на начало для последующего использования
        file_object.seek(0)
        
        return df
    except Exception as e:
        # Сбрасываем указатель файла на начало даже при ошибке
        file_object.seek(0)
        raise e


def visualize_channels_range_results(results):
    """Визуализация результатов анализа диапазона каналов"""
    
    # Основные метрики
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Всего каналов",
            f"{results['total_channels_analyzed']}"
        )
    
    with col2:
        st.metric(
            "Успешно проанализировано",
            f"{results['successful_channels']}"
        )
    
    with col3:
        if 'overall_stats' in results and 'normal_percentage' in results['overall_stats']:
            normal_perc = results['overall_stats']['normal_percentage']
            st.metric(
                "Нормальные каналы",
                f"{normal_perc:.1f}%"
            )
        else:
            st.metric("Нормальные каналы", "N/A")
    
    with col4:
        if 'overall_stats' in results and 'open_freq_mean' in results['overall_stats']:
            mean_freq = results['overall_stats']['open_freq_mean']
            st.metric(
                "Средняя частота (открытые)",
                f"{mean_freq:.2f} Гц"
            )
        else:
            st.metric("Средняя частота", "N/A")
    
    # Вкладки для различных визуализаций
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Распределение частот", 
        "Пространственная карта", 
        "Сравнение состояний",
        "Детали по каналам",
        "Сводный отчет"
    ])
    
    with tab1:
        st.markdown('<div class="subsection-title">Распределение частот альфа-ритма по каналам</div>', unsafe_allow_html=True)
        
        # Подготовка данных для визуализации
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        
        if open_freqs and closed_freqs:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Гистограмма частот открытых глаз
            axes[0].hist(open_freqs, bins=20, alpha=0.7, color='orange', edgecolor='black')
            axes[0].axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            axes[0].axvline(x=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            axes[0].set_xlabel('Частота (Гц)')
            axes[0].set_ylabel('Количество каналов')
            axes[0].set_title('Распределение частот (открытые глаза)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Гистограмма частот закрытых глаз
            axes[1].hist(closed_freqs, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[1].axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            axes[1].axvline(x=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            axes[1].set_xlabel('Частота (Гц)')
            axes[1].set_ylabel('Количество каналов')
            axes[1].set_title('Распределение частот (закрытые глаза)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Боксплоты
            fig, ax = plt.subplots(figsize=(10, 6))
            data = [open_freqs, closed_freqs]
            labels_list = ['Открытые глаза', 'Закрытые глаза']
            
            box_plot = ax.boxplot(data, labels=labels_list, patch_artist=True)
            
            # Цвета для боксплотов
            colors = ['orange', 'blue']
            for patch, color in zip(box_plot['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_ylabel('Частота альфа-ритма (Гц)')
            ax.set_title('Сравнение распределения частот между состояниями')
            ax.axhline(y=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            ax.axhline(y=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Нет данных о частотах для отображения распределения.")
    
    with tab2:
        st.markdown('<div class="subsection-title">Пространственное распределение альфа-ритма</div>', unsafe_allow_html=True)
        
        # Создаем простую пространственную карту
        channel_names = results['summary_stats'].get('channel_names', [])
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        original_indices = results['summary_stats'].get('original_indices', [])
        
        if len(channel_names) > 0 and len(open_freqs) > 0:
            # Создаем DataFrame для визуализации
            df_heatmap = pd.DataFrame({
                'Канал': channel_names[:len(open_freqs)],
                'Оригинальный индекс': original_indices[:len(open_freqs)],
                'Частота_открытые': open_freqs,
                'Частота_закрытые': closed_freqs[:len(open_freqs)] if len(closed_freqs) >= len(open_freqs) else open_freqs
            })
            
            # Сортируем по оригинальным индексам
            df_heatmap = df_heatmap.sort_values('Оригинальный индекс')
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # График частот по каналам (открытые)
            x_labels = [f"{idx}\n({name})" for idx, name in zip(df_heatmap['Оригинальный индекс'], df_heatmap['Канал'])]
            axes[0].bar(range(len(df_heatmap)), df_heatmap['Частота_открытые'], 
                       color='orange', alpha=0.7, label='Открытые глаза')
            axes[0].set_xlabel('Канал (индекс и название)')
            axes[0].set_ylabel('Частота (Гц)')
            axes[0].set_title('Частота альфа-ритма по каналам (открытые глаза)')
            axes[0].set_xticks(range(len(df_heatmap)))
            axes[0].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
            axes[0].axhline(y=8, color='red', linestyle='--', alpha=0.5)
            axes[0].axhline(y=13, color='red', linestyle='--', alpha=0.5)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # График частот по каналам (закрытые)
            axes[1].bar(range(len(df_heatmap)), df_heatmap['Частота_закрытые'], 
                       color='blue', alpha=0.7, label='Закрытые глаза')
            axes[1].set_xlabel('Канал (индекс и название)')
            axes[1].set_ylabel('Частота (Гц)')
            axes[1].set_title('Частота альфа-ритма по каналам (закрытые глаза)')
            axes[1].set_xticks(range(len(df_heatmap)))
            axes[1].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
            axes[1].axhline(y=8, color='red', linestyle='--', alpha=0.5)
            axes[1].axhline(y=13, color='red', linestyle='--', alpha=0.5)
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Недостаточно данных для построения пространственной карты.")
    
    with tab3:
        st.markdown('<div class="subsection-title">Сравнение состояний по всем каналам</div>', unsafe_allow_html=True)
        
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        freq_shifts = results['summary_stats'].get('frequency_shifts', [])
        
        if open_freqs and closed_freqs and len(open_freqs) == len(closed_freqs):
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Диаграмма рассеяния
            axes[0].scatter(open_freqs, closed_freqs, alpha=0.6, s=50)
            axes[0].plot([0, 20], [0, 20], 'r--', alpha=0.5, label='y = x')
            axes[0].set_xlabel('Частота открытые (Гц)')
            axes[0].set_ylabel('Частота закрытые (Гц)')
            axes[0].set_title('Сравнение частот между состояниями')
            axes[0].set_xlim([0, 20])
            axes[0].set_ylim([0, 20])
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Распределение частотных смещений
            if freq_shifts:
                axes[1].hist(freq_shifts, bins=20, alpha=0.7, color='green', edgecolor='black')
                axes[1].axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Порог нормы (2 Гц)')
                axes[1].set_xlabel('Частотное смещение (Гц)')
                axes[1].set_ylabel('Количество каналов')
                axes[1].set_title('Распределение частотных смещений')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            else:
                axes[1].text(0.5, 0.5, 'Нет данных о частотных смещениях', 
                           ha='center', va='center', transform=axes[1].transAxes)
                axes[1].set_title('Распределение частотных смещений')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Линейный график изменений
            if len(open_freqs) > 1:
                fig, ax = plt.subplots(figsize=(12, 6))
                channels = results['summary_stats'].get('original_indices', range(1, len(open_freqs) + 1))
                ax.plot(channels, open_freqs, 'o-', label='Открытые глаза', color='orange', markersize=5)
                ax.plot(channels, closed_freqs, 'o-', label='Закрытые глаза', color='blue', markersize=5)
                ax.set_xlabel('Номер канала (оригинальный)')
                ax.set_ylabel('Частота (Гц)')
                ax.set_title('Изменение частоты альфа-ритма по каналам')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        else:
            st.info("Недостаточно данных для сравнения состояний.")
    
    with tab4:
        st.markdown('<div class="subsection-title">Детальные результаты по каналам</div>', unsafe_allow_html=True)
        
        # Создаем таблицу с результатами
        data = []
        for i, channel_result in enumerate(results['results_by_channel']):
            original_idx = results['summary_stats']['original_indices'][i] if i < len(results['summary_stats']['original_indices']) else i + 1
            
            if 'result' in channel_result:
                result = channel_result['result']
                channel_name = channel_result['channel_name']
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                data.append({
                    'Оригинальный индекс': original_idx,
                    'Канал': channel_name,
                    'Частота (откр)': f"{open_freq:.2f}" if open_freq is not None else "N/A",
                    'Частота (закр)': f"{closed_freq:.2f}" if closed_freq is not None else "N/A",
                    'Смещение': f"{freq_shift:.2f}" if freq_shift is not None else "N/A",
                    'Отношение амплитуд': f"{amp_ratio:.2f}x" if amp_ratio is not None else "N/A",
                    'Статус': '✅ НОРМА' if is_normal else '⚠️ ОТКЛОНЕНИЕ'
                })
            else:
                data.append({
                    'Оригинальный индекс': original_idx,
                    'Канал': channel_result['channel_name'],
                    'Частота (откр)': "ОШИБКА",
                    'Частота (закр)': "ОШИБКА",
                    'Смещение': "ОШИБКА",
                    'Отношение амплитуд': "ОШИБКА",
                    'Статус': f"❌ {channel_result.get('error', 'Ошибка анализа')}"
                })
        
        if data:
            # Сортируем по оригинальному индексу
            df_results = pd.DataFrame(data)
            df_results = df_results.sort_values('Оригинальный индекс')
            st.dataframe(df_results, use_container_width=True)
            
            # Экспорт результатов
            csv = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Скачать результаты как CSV",
                data=csv,
                file_name="eeg_channels_results.csv",
                mime="text/csv",
            )
        else:
            st.info("Нет данных для отображения.")
    
    with tab5:
        st.markdown('<div class="subsection-title">Сводный отчет</div>', unsafe_allow_html=True)
        
        # Основные статистики
        if 'overall_stats' in results:
            stats = results['overall_stats']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Основные показатели")
                if 'open_freq_mean' in stats:
                    st.write(f"- **Средняя частота (открытые):** {stats['open_freq_mean']:.2f} ± {stats.get('open_freq_std', 0):.2f} Гц")
                    st.write(f"  - Минимум: {stats.get('open_freq_min', 0):.2f} Гц")
                    st.write(f"  - Максимум: {stats.get('open_freq_max', 0):.2f} Гц")
                    st.write(f"  - Медиана: {stats.get('open_freq_median', 0):.2f} Гц")
                
                if 'closed_freq_mean' in stats:
                    st.write(f"- **Средняя частота (закрытые):** {stats['closed_freq_mean']:.2f} ± {stats.get('closed_freq_std', 0):.2f} Гц")
                    st.write(f"  - Минимум: {stats.get('closed_freq_min', 0):.2f} Гц")
                    st.write(f"  - Максимум: {stats.get('closed_freq_max', 0):.2f} Гц")
                    st.write(f"  - Медиана: {stats.get('closed_freq_median', 0):.2f} Гц")
            
            with col2:
                st.markdown("#### Статистика отклонений")
                if 'normal_percentage' in stats:
                    st.write(f"- **Нормальные каналы:** {stats['normal_percentage']:.1f}% ({stats.get('normal_count', 0)} из {results['total_channels_analyzed']})")
                    st.write(f"- **Каналы с отклонениями:** {100 - stats['normal_percentage']:.1f}% ({stats.get('abnormal_count', 0)} из {results['total_channels_analyzed']})")
                
                if 'freq_shift_mean' in stats:
                    st.write(f"- **Среднее смещение частоты:** {stats['freq_shift_mean']:.2f} ± {stats.get('freq_shift_std', 0):.2f} Гц")
                
                if 'amp_ratio_mean' in stats:
                    st.write(f"- **Среднее отношение амплитуд:** {stats['amp_ratio_mean']:.2f} ± {stats.get('amp_ratio_std', 0):.2f}x")
            
            # Интерпретация
            st.markdown("#### Клиническая интерпретация")
            
            if 'normal_percentage' in stats:
                normal_perc = stats['normal_percentage']
                
                if normal_perc >= 80:
                    st.markdown('<div class="success-box">'
                               '<strong>ОТЛИЧНЫЙ РЕЗУЛЬТАТ:</strong><br>'
                               'Большинство каналов показывают нормальные показатели альфа-ритма. '
                               'Пространственное распределение согласовано.'
                               '</div>', unsafe_allow_html=True)
                elif normal_perc >= 60:
                    st.markdown('<div class="warning-box">'
                               '<strong>УДОВЛЕТВОРИТЕЛЬНЫЙ РЕЗУЛЬТАТ:</strong><br>'
                               'Большая часть каналов в норме, но есть некоторые отклонения. '
                               'Рекомендуется обратить внимание на конкретные каналы с аномалиями.'
                               '</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="error-box">'
                               '<strong>ТРЕБУЕТСЯ ВНИМАНИЕ:</strong><br>'
                               'Значительное количество каналов показывает отклонения от нормы. '
                               'Рекомендуется дополнительное обследование и консультация специалиста.'
                               '</div>', unsafe_allow_html=True)
            else:
                st.info("Нет данных для клинической интерпретации.")
            
            # Рекомендации
            st.markdown("#### Рекомендации")
            st.write("1. Обратите внимание на каналы с наибольшими отклонениями от нормы")
            st.write("2. Проверьте симметрию между левым и правым полушариями")
            st.write("3. Учитывайте пространственное распределение альфа-ритма")
            st.write("4. Для точной диагностики рекомендуется консультация невролога")
        else:
            st.info("Нет данных для сводного отчета.")


def show_data_analysis():
    """Основной интерфейс анализа данных"""
    st.markdown('<h1 class="main-header">Анализ ЭЭГ для определения когнитивных показателей</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3 style="font-weight: 600; color: #2c3e50; margin-bottom: 0.8rem;">Инструкция по использованию:</h3>
    <ol style="line-height: 1.8; color: #2c3e50;">
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>открытых глазах</strong></li>
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>закрытых глазах</strong></li>
        <li>Выберите диапазон каналов для анализа</li>
        <li>Нажмите кнопку "Начать анализ"</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Боковая панель для загрузки файлов
    with st.sidebar:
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
        
        # Инициализируем переменные для количества каналов
        open_channels = 0
        closed_channels = 0
        max_channel = 0
        
        # Если файлы загружены, пытаемся определить количество каналов
        if open_eyes_file is not None and closed_eyes_file is not None:
            try:
                # Используем безопасное чтение для определения структуры
                open_preview = read_csv_safely(open_eyes_file)
                open_channels = len(open_preview.columns)
                
                closed_preview = read_csv_safely(closed_eyes_file)
                closed_channels = len(closed_preview.columns)
                
                # Берем минимальное количество каналов из двух файлов
                max_channel = min(open_channels, closed_channels)
                
                if max_channel > 0:
                    st.info(f"Доступно каналов: **{max_channel}**\n"
                           f"(открытые глаза: {open_channels}, закрытые глаза: {closed_channels})")
                    
                    # Проверка совпадения количества каналов
                    if open_channels != closed_channels:
                        st.warning("⚠️ Количество каналов в файлах не совпадает!")
                        st.warning(f"Будет использовано минимальное количество: {max_channel}")
                
            except Exception as e:
                st.error(f"Ошибка при чтении файлов: {e}")
                max_channel = 0
        elif open_eyes_file is not None:
            try:
                open_preview = read_csv_safely(open_eyes_file)
                open_channels = len(open_preview.columns)
                max_channel = open_channels
                st.info(f"В файле с открытыми глазами: **{open_channels}** каналов")
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
        elif closed_eyes_file is not None:
            try:
                closed_preview = read_csv_safely(closed_eyes_file)
                closed_channels = len(closed_preview.columns)
                max_channel = closed_channels
                st.info(f"В файле с закрытыми глазами: **{closed_channels}** каналов")
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
        
        # Единственный вариант - анализ диапазона каналов
        if max_channel > 0:
            st.info(f"Выберите диапазон каналов для анализа (от 1 до {max_channel}):")
            
            # Используем range slider с двумя ручками
            channel_range = st.slider(
                "Диапазон каналов",
                min_value=1,
                max_value=max_channel,
                value=(1, min(max_channel, 10)),  # Кортеж для диапазона
                help="Перемещайте обе ручки для выбора диапазона каналов"
            )
            
            start_channel, end_channel = channel_range
            
            # Проверяем, что диапазон минимум 1 канал
            if end_channel - start_channel < 0:
                st.error("Диапазон должен содержать минимум 1 канал!")
                st.info("Раздвиньте ползунки так, чтобы между ними был хотя бы 1 канал")
                channel_range_valid = False
            else:
                channel_range_valid = True
                channels_to_analyze = end_channel - start_channel + 1
                st.success(f"Будут проанализированы каналы с {start_channel} по {end_channel} (всего {channels_to_analyze} каналов)")
        else:
            channel_range = (1, 1)
            channel_range_valid = False
            st.warning("Сначала загрузите файлы")
        
        analyze_button = st.button("Начать анализ", type="primary", use_container_width=True, key="analyze_button")
    
    # Основная область
    if open_eyes_file is not None and closed_eyes_file is not None:
        # Загрузка данных (сбрасываем указатели файлов)
        try:
            open_eyes_file.seek(0)
            closed_eyes_file.seek(0)
            
            open_data = pd.read_csv(open_eyes_file)
            closed_data = pd.read_csv(closed_eyes_file)
            
            # Проверка на пустые файлы
            if len(open_data.columns) == 0:
                raise ValueError("Файл с открытыми глазами не содержит колонок (пустой или некорректный CSV)")
            
            if len(closed_data.columns) == 0:
                raise ValueError("Файл с закрытыми глазами не содержит колонок (пустой или некорректный CSV)")
            
            # Определяем количество каналов и берем минимальное
            open_channels = len(open_data.columns)
            closed_channels = len(closed_data.columns)
            max_channel = min(open_channels, closed_channels)
            
            if max_channel == 0:
                st.markdown(f"""
                <div class="error-box">
                <strong>Ошибка:</strong> В одном из файлов нет колонок!<br>
                Проверьте формат CSV файлов.
                </div>
                """, unsafe_allow_html=True)
                return
            
            # Проверка валидности диапазона
            if not channel_range_valid:
                st.error("Некорректный диапазон каналов! Убедитесь, что выбран хотя бы 1 канал.")
                return
            
            start_channel, end_channel = channel_range
            
            # Проверка, что выбранные каналы существуют
            if start_channel < 1 or start_channel > max_channel or end_channel > max_channel:
                st.error(f"Выбранные каналы вне допустимого диапазона (1-{max_channel})!")
                return
            
            st.success("Файлы загружены успешно")
            st.info(f"Открытые глаза: {len(open_data)} отсчетов, {open_channels} каналов | "
                   f"Закрытые глаза: {len(closed_data)} отсчетов, {closed_channels} каналов")
            
            # Если количество каналов не совпадает, показываем предупреждение
            if open_channels != closed_channels:
                st.warning(f"⚠️ Количество каналов в файлах не совпадает! "
                          f"Будет проанализировано только {max_channel} каналов.")
            
            # Показ предпросмотра данных
            with st.expander("Предпросмотр данных и информация о каналах"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Открытые глаза:**")
                    st.write(f"Каналы (первые 10): {list(open_data.columns[:10])}")
                    if open_channels > 10:
                        st.write(f"... и еще {open_channels - 10} каналов")
                    st.dataframe(open_data.head())
                with col2:
                    st.write("**Закрытые глаза:**")
                    st.write(f"Каналы (первые 10): {list(closed_data.columns[:10])}")
                    if closed_channels > 10:
                        st.write(f"... и еще {closed_channels - 10} каналов")
                    st.dataframe(closed_data.head())
                
                st.write(f"**Будут проанализированы каналы с {start_channel} по {end_channel}:**")
                
                channel_names = []
                for i in range(start_channel, end_channel + 1):
                    if i <= len(open_data.columns):
                        channel_names.append(f"{i}: {open_data.columns[i-1]}")
                
                if channel_names:
                    st.write("Названия каналов:")
                    for name in channel_names:
                        st.write(f"- {name}")
            
            # Кнопка анализа
            if analyze_button:
                with st.spinner("Выполняется анализ... Это может занять некоторое время."):
                    try:
                        # Инициализация анализатора
                        analyzer = WebEEGAnalyzer()
                        
                        # Выполнение анализа диапазона каналов
                        results = analyzer.analyze_channels_range(
                            open_data, 
                            closed_data, 
                            start_channel - 1,  # Переводим в 0-based индекс
                            end_channel  # Уже правильный индекс (не включается)
                        )
                        
                        # Сохранение результатов в session state
                        st.session_state['analysis_results'] = results
                        st.session_state['analysis_type'] = 'range'
                        st.session_state['channel_range'] = channel_range
                        st.session_state['open_data'] = open_data
                        st.session_state['closed_data'] = closed_data
                        
                        st.success(f"Анализ завершен! Проанализировано {results['successful_channels']} из {results['total_channels_analyzed']} каналов.")
                        st.rerun()
                    
                    except IndexError as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка индекса канала:</strong><br>
                        {e}<br><br>
                        Пожалуйста, выберите корректный диапазон каналов от 1 до {max_channel}.
                        </div>
                        """, unsafe_allow_html=True)
                    
                    except ValueError as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка данных:</strong><br>
                        {e}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка при выполнении анализа:</strong><br>
                        {str(e)}
                        </div>
                        """, unsafe_allow_html=True)
                        st.exception(e)
        
        except Exception as e:
            st.markdown(f"""
            <div class="error-box">
            <strong>Ошибка при загрузке файлов:</strong><br>
            {str(e)}<br><br>
            Убедитесь, что файлы имеют корректный CSV формат и не пустые.
            </div>
            """, unsafe_allow_html=True)
            # Показываем полную трассировку только в режиме отладки
            if st.checkbox("Показать детали ошибки"):
                st.exception(e)
    
    # Отображение результатов
    if 'analysis_results' in st.session_state:
        results = st.session_state['analysis_results']
        analysis_type = st.session_state.get('analysis_type', 'range')
        
        st.markdown("---")
        st.markdown('<div class="section-title">Результаты анализа</div>', unsafe_allow_html=True)
        
        if analysis_type == 'range':
            # Отображение результатов анализа диапазона каналов
            start_channel = st.session_state.get('channel_range', (1, 1))[0]
            end_channel = st.session_state.get('channel_range', (1, 1))[1]
            
            st.info(f"**Анализируемый диапазон каналов:** с {start_channel} по {end_channel} (всего {results['total_channels_analyzed']} каналов)")
            
            # Визуализация результатов
            visualize_channels_range_results(results)
        
        # Кнопка очистки
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("Очистить результаты", use_container_width=True, key="clear_results"):
                if 'analysis_results' in st.session_state:
                    del st.session_state['analysis_results']
                if 'analysis_type' in st.session_state:
                    del st.session_state['analysis_type']
                if 'channel_range' in st.session_state:
                    del st.session_state['channel_range']
                if 'open_data' in st.session_state:
                    del st.session_state['open_data']
                if 'closed_data' in st.session_state:
                    del st.session_state['closed_data']
                st.rerun()
    
    elif open_eyes_file is not None or closed_eyes_file is not None:
        st.info("Загрузите оба CSV файла (открытые и закрытые глаза) для начала анализа.")
    else:
        st.info("👈 Загрузите CSV файлы в боковой панели для начала анализа.")


def main():
    """Основная функция веб-приложения"""
    
    # Заголовок приложения
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem 0; border-bottom: 2px solid #34495e; margin-bottom: 1rem;">
    <h2 style="color: #2c3e50; margin: 0;">🧠 EEG Analyzer</h2>
    <p style="color: #7f8c8d; font-size: 0.9rem; margin: 0.5rem 0 0 0;">Многоканальный анализ ЭЭГ</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Главное меню - выбор между анализом и справкой
    menu_option = st.sidebar.radio(
        "Навигация",
        [
            "📊 Анализ данных", 
            "👁️ Просмотр всех каналов",
            "📚 Теоретическая справка"
        ],
        index=0
    )
    
    st.sidebar.markdown("---")
    
    # Информация о системе
    st.sidebar.markdown("""
    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 5px; margin-top: 2rem;">
    <h4 style="color: #2c3e50; margin-bottom: 0.5rem;">ℹ️ О системе</h4>
    <p style="color: #7f8c8d; font-size: 0.85rem; margin: 0;">
    Система анализа ЭЭГ для определения когнитивных показателей. 
    Поддерживает многоканальные данные (до 64 каналов) и различные методы анализа.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Ссылки
    st.sidebar.markdown("""
    <div style="margin-top: 1rem;">
    <a href="https://github.com/IDswamp/EEG_analyzer" target="_blank" style="text-decoration: none; color: #34495e; display: block; padding: 0.5rem; border: 1px solid #dee2e6; border-radius: 5px; text-align: center; margin-bottom: 0.5rem;">
    📁 GitHub репозиторий
    </a>
    </div>
    """, unsafe_allow_html=True)
    
    # Выбор соответствующего раздела
    if menu_option == "📚 Теоретическая справка":
        show_help_section()
    elif menu_option == "👁️ Просмотр всех каналов":
        show_all_channels_viewer()
    else:  # "📊 Анализ данных"
        show_data_analysis()


if __name__ == "__main__":
    main()