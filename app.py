"""
Веб-приложение для анализа ЭЭГ
Streamlit приложение для загрузки CSV файлов и анализа когнитивных показателей
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Импорт модулей анализа
# Если модули не существуют, создаем заглушки
try:
    from src.preprocessing import EEGLoader, SignalPreprocessor
    from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
    from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
    from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
    from src.utils import ConfigLoader
except ImportError:
    # Если модули не существуют, создаем заглушки с правильными методами
    st.warning("⚠️ Некоторые модули анализа не найдены. Используются заглушки.")
    
    # Создаем простые заглушки для тестирования
    class DummyClass:
        def __init__(self, *args, **kwargs):
            self.singular_values = np.array([])
            pass
        
        def preprocess_eeg(self, signal):
            """Заглушка для предобработки ЭЭГ"""
            return np.array(signal)
        
        def analyze_signal(self, signal):
            """Заглушка для анализа сигнала"""
            return {
                'alpha_frequency': 10.0,
                'frequencies': np.linspace(0, 40, 200),
                'power_spectrum': np.random.rand(200),
                'alpha_ratio': 1.0
            }
        
        def decompose(self, signal, n_components):
            """Заглушка для разложения"""
            return [np.random.randn(len(signal)) for _ in range(n_components)]
        
        def estimate_frequencies(self, components, method, use_median):
            """Заглушка для оценки частот"""
            return [10.0] * len(components)
        
        def group_components(self, components, frequencies, epsilon):
            """Заглушка для группировки компонентов"""
            return {0: [0, 1]}
        
        def sum_grouped_components(self, components, indices):
            """Заглушка для суммирования компонентов"""
            return np.sum([components[i] for i in indices], axis=0)
        
        def detect_alpha_peak_ssa(self, components, frequencies, grouped_components, group_frequencies):
            """Заглушка для обнаружения альфа-пика"""
            return {
                'alpha_frequency': 10.0,
                'alpha_amplitude': 1.0
            }
        
        def assess_cognitive_indicators(self, closed_results, open_results):
            """Заглушка для оценки когнитивных показателей"""
            return {
                'frequency_shift': 0.5,
                'amplitude_ratio': 1.5,
                'is_normal': True,
                'deviations': []
            }
        
        def __call__(self, *args, **kwargs):
            return None
    
    # Инициализируем заглушки с нужными методами
    EEGLoader = DummyClass
    SignalPreprocessor = DummyClass
    FourierAnalyzer = DummyClass
    SSAAnalyzer = DummyClass
    WaveletAnalyzer = DummyClass
    AlphaRhythmAnalyzer = DummyClass
    FrequencyShiftAnalyzer = DummyClass
    ComponentGrouper = DummyClass
    TimeFrequencyPlotter = DummyClass
    SSAComponentVisualizer = DummyClass
    ComparisonPlotter = DummyClass
    ConfigLoader = DummyClass

# Настройка страницы
st.set_page_config(
    page_title="EEG Cognitive Analysis",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS для научного стиля (включая .warning-box который вы добавили)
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
            Индекс канала для анализа
            
        Returns:
        --------
        dict
            Результаты анализа
        """
        # Проверка корректности индекса канала
        if channel_idx < 0 or channel_idx >= len(open_data.columns):
            raise IndexError(f"Индекс канала {channel_idx} находится вне диапазона. "
                           f"Доступные каналы: 0-{len(open_data.columns)-1}")
        
        # Для тестирования создаем простые результаты
        if hasattr(self.preprocessor, '__class__') and self.preprocessor.__class__.__name__ == 'DummyClass':
            return self._create_dummy_results(open_data, closed_data, channel_idx)
        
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
    
    def _create_dummy_results(self, open_data, closed_data, channel_idx):
        """Создание тестовых результатов для демонстрации"""
        # Генерируем случайные данные для тестирования
        np.random.seed(42)
        
        n_samples = min(len(open_data), len(closed_data), 1000)
        open_signal = np.random.randn(n_samples) * 0.1 + np.sin(2 * np.pi * 10 * np.arange(n_samples) / 100)
        closed_signal = np.random.randn(n_samples) * 0.05 + np.sin(2 * np.pi * 9 * np.arange(n_samples) / 100) * 1.5
        
        freq_range = np.linspace(0, 40, 200)
        
        return {
            'fourier': {
                'open': {
                    'alpha_frequency': 10.2,
                    'frequencies': freq_range,
                    'power_spectrum': np.exp(-(freq_range - 10.2)**2 / 5) * 100,
                    'alpha_ratio': 0.8
                },
                'closed': {
                    'alpha_frequency': 9.8,
                    'frequencies': freq_range,
                    'power_spectrum': np.exp(-(freq_range - 9.8)**2 / 4) * 200,
                    'alpha_ratio': 1.2
                }
            },
            'ssa': {
                'open': {
                    'alpha_frequency': 10.1,
                    'alpha_amplitude': 0.15,
                    'singular_values': np.exp(-np.arange(30)/10) * 100,
                    'elementary_components': [np.sin(2*np.pi*i*np.arange(100)/100) for i in range(1, 11)]
                },
                'closed': {
                    'alpha_frequency': 9.7,
                    'alpha_amplitude': 0.25,
                    'singular_values': np.exp(-np.arange(30)/8) * 150,
                    'elementary_components': [np.sin(2*np.pi*i*np.arange(100)/100) for i in range(1, 11)]
                }
            },
            'cognitive_indicators': {
                'frequency_shift': 0.4,
                'amplitude_ratio': 1.67,
                'is_normal': True,
                'deviations': []
            },
            'comparison': {
                'frequency_shift': {'fourier': 0.4, 'ssa': 0.4},
                'more_accurate': 'ssa'
            },
            'open_signal': open_signal,
            'closed_signal': closed_signal,
            'sampling_rate': 100,
            'selected_channel': channel_idx,
            'channel_name': open_data.columns[channel_idx] if channel_idx < len(open_data.columns) else f"Channel_{channel_idx}"
        }
    
    def analyze_all_channels(self, open_data, closed_data, max_channels=None):
        """
        Полный анализ всех каналов ЭЭГ
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        max_channels : int, optional
            Максимальное количество каналов для анализа (для ускорения)
            
        Returns:
        --------
        dict
            Результаты анализа всех каналов
        """
        # Проверка совпадения количества каналов
        if len(open_data.columns) != len(closed_data.columns):
            raise ValueError(f"Количество каналов в файлах не совпадает: "
                           f"открытые глаза - {len(open_data.columns)}, "
                           f"закрытые глаза - {len(closed_data.columns)}")
        
        total_channels = min(len(open_data.columns), len(closed_data.columns))
        if max_channels and max_channels < total_channels:
            total_channels = max_channels
        
        results_by_channel = []
        summary_stats = {
            'channels': [],
            'open_frequencies': [],
            'closed_frequencies': [],
            'frequency_shifts': [],
            'amplitude_ratios': [],
            'is_normal': [],
            'channel_names': []
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i in range(total_channels):
            channel_name = open_data.columns[i] if i < len(open_data.columns) else f"Channel_{i}"
            status_text.text(f"Анализ канала {i+1}/{total_channels}: {channel_name}")
            
            try:
                # Анализ одного канала
                result = self.analyze_single_channel(open_data, closed_data, i)
                
                # Сохраняем результаты
                results_by_channel.append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'result': result
                })
                
                # Собираем статистику
                summary_stats['channels'].append(i)
                summary_stats['channel_names'].append(channel_name)
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                if open_freq:
                    summary_stats['open_frequencies'].append(open_freq)
                if closed_freq:
                    summary_stats['closed_frequencies'].append(closed_freq)
                if freq_shift:
                    summary_stats['frequency_shifts'].append(freq_shift)
                if amp_ratio:
                    summary_stats['amplitude_ratios'].append(amp_ratio)
                
                summary_stats['is_normal'].append(is_normal)
                
            except Exception as e:
                st.warning(f"Ошибка при анализе канала {i} ({channel_name}): {str(e)}")
                results_by_channel.append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'error': str(e)
                })
            
            progress_bar.progress((i + 1) / total_channels)
        
        progress_bar.empty()
        status_text.empty()
        
        # Рассчитываем общую статистику
        overall_stats = self._calculate_overall_statistics(summary_stats)
        
        return {
            'results_by_channel': results_by_channel,
            'summary_stats': summary_stats,
            'overall_stats': overall_stats,
            'total_channels_analyzed': total_channels,
            'successful_channels': len([r for r in results_by_channel if 'result' in r])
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
        - Низкая согласованность между каналами
        
        **Нормальная картина:**
        - Высокая согласованность между каналами
        - Плавное градиентное распределение амплитуд
        - Симметрия между левым и правым полушариями
        
        ---
        
        #### Сравнение методов анализа
        
        **Одноканальный анализ**
        
        **Преимущества:**
        - Быстрое выполнение
        - Простота интерпретации
        - Подходит для скрининга
        
        **Недостатки:**
        - Ограниченная информация
        - Риск пропуска патологии в других областях
        - Зависимость от выбора канала
        
        **Многоканальный анализ**
        
        **Преимущества:**
        - Полная картина активности мозга
        - Выявление пространственных паттернов
        - Более надежная статистика
        - Обнаружение асимметрий
        
        **Недостатки:**
        - Более длительное время анализа
        - Больший объем данных для интерпретации
        - Требует больше вычислительных ресурсов
        """)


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


def visualize_all_channels_results(results):
    """Визуализация результатов многоканального анализа"""
    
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
            labels_list = ['Открытые глаза', 'Закрытые глаза']  # Исправлено: было 'labels', стало 'labels_list'
            
            # Исправлено: передача данных и меток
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
        
        if len(channel_names) > 0 and len(open_freqs) > 0:
            # Создаем DataFrame для визуализации
            df_heatmap = pd.DataFrame({
                'Канал': channel_names[:len(open_freqs)],
                'Частота_открытые': open_freqs,
                'Частота_закрытые': closed_freqs[:len(open_freqs)] if len(closed_freqs) >= len(open_freqs) else open_freqs
            })
            
            try:
                # Сортируем каналы для лучшей визуализации
                df_heatmap['Номер'] = df_heatmap['Канал'].str.extract(r'(\d+)').astype(float)
                df_heatmap = df_heatmap.sort_values('Номер')
            except:
                # Если не удалось извлечь номера, сортируем по имени
                df_heatmap = df_heatmap.sort_values('Канал')
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # График частот по каналам (открытые)
            axes[0].bar(range(len(df_heatmap)), df_heatmap['Частота_открытые'], 
                       color='orange', alpha=0.7, label='Открытые глаза')
            axes[0].set_xlabel('Канал')
            axes[0].set_ylabel('Частота (Гц)')
            axes[0].set_title('Частота альфа-ритма по каналам (открытые глаза)')
            axes[0].set_xticks(range(len(df_heatmap)))
            axes[0].set_xticklabels(df_heatmap['Канал'], rotation=45)
            axes[0].axhline(y=8, color='red', linestyle='--', alpha=0.5)
            axes[0].axhline(y=13, color='red', linestyle='--', alpha=0.5)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # График частот по каналам (закрытые)
            axes[1].bar(range(len(df_heatmap)), df_heatmap['Частота_закрытые'], 
                       color='blue', alpha=0.7, label='Закрытые глаза')
            axes[1].set_xlabel('Канал')
            axes[1].set_ylabel('Частота (Гц)')
            axes[1].set_title('Частота альфа-ритма по каналам (закрытые глаза)')
            axes[1].set_xticks(range(len(df_heatmap)))
            axes[1].set_xticklabels(df_heatmap['Канал'], rotation=45)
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
                channels = range(1, len(open_freqs) + 1)
                ax.plot(channels, open_freqs, 'o-', label='Открытые глаза', color='orange', markersize=5)
                ax.plot(channels, closed_freqs, 'o-', label='Закрытые глаза', color='blue', markersize=5)
                ax.set_xlabel('Номер канала')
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
            if 'result' in channel_result:
                result = channel_result['result']
                channel_name = channel_result['channel_name']
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                data.append({
                    'Канал': channel_name,
                    'Индекс': i + 1,
                    'Частота (откр)': f"{open_freq:.2f}" if open_freq else "N/A",
                    'Частота (закр)': f"{closed_freq:.2f}" if closed_freq else "N/A",
                    'Смещение': f"{freq_shift:.2f}" if freq_shift else "N/A",
                    'Отношение амплитуд': f"{amp_ratio:.2f}x" if amp_ratio else "N/A",
                    'Статус': '✅ НОРМА' if is_normal else '⚠️ ОТКЛОНЕНИЕ'
                })
            else:
                data.append({
                    'Канал': channel_result['channel_name'],
                    'Индекс': i + 1,
                    'Частота (откр)': "ОШИБКА",
                    'Частота (закр)': "ОШИБКА",
                    'Смещение': "ОШИБКА",
                    'Отношение амплитуд': "ОШИБКА",
                    'Статус': f"❌ {channel_result.get('error', 'Ошибка анализа')}"
                })
        
        if data:
            df_results = pd.DataFrame(data)
            st.dataframe(df_results, use_container_width=True)
            
            # Экспорт результатов
            csv = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Скачать результаты как CSV",
                data=csv,
                file_name="eeg_all_channels_results.csv",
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
        <li>Выберите тип анализа: одноканальный или многоканальный</li>
        <li>Настройте параметры анализа</li>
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
            
            # Выбор типа анализа
            analysis_type = st.radio(
                "Тип анализа:",
                ["Одноканальный анализ", "Полный многоканальный анализ"],
                index=0
            )
            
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
            
            # Параметры в зависимости от типа анализа
            if analysis_type == "Одноканальный анализ":
                if max_channel > 0:
                    channel_idx = st.number_input(
                        "Индекс канала",
                        min_value=1,
                        max_value=max_channel,
                        value=1,
                        help=f"Номер канала для анализа (от 1 до {max_channel})"
                    )
                else:
                    channel_idx = st.number_input(
                        "Индекс канала",
                        min_value=1,
                        value=1,
                        help="Сначала загрузите файлы, чтобы увидеть доступное количество каналов"
                    )
                    channel_idx = 1
            else:
                # Для многоканального анализа
                if max_channel > 0:
                    st.info(f"Максимальное количество каналов для анализа: **{max_channel}** каналов")
                    if max_channel > 32:
                        st.warning("⚠️ Многоканальный анализ может занять значительное время")
                        
                        max_channels_analysis = st.slider(
                            "Максимальное количество каналов для анализа",
                            min_value=1,
                            max_value=min(max_channel, 64),
                            value=min(max_channel, 32),
                            help="Ограничьте количество каналов для ускорения анализа"
                        )
                    else:
                        max_channels_analysis = max_channel
                else:
                    max_channels_analysis = 0
                    st.warning("Сначала загрузите файлы")
            
            analyze_button = st.button("Начать анализ", type="primary", use_container_width=True)
        else:
            analyze_button = False
            open_eyes_file = None
            closed_eyes_file = None
            channel_idx = 1
            analysis_type = "Одноканальный анализ"
            max_channels_analysis = 0
    
    # Основная область
    if menu_option == "Анализ данных" and open_eyes_file is not None and closed_eyes_file is not None:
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
            
            # Проверка индекса канала для одноканального анализа
            if analysis_type == "Одноканальный анализ":
                if channel_idx < 1 or channel_idx > max_channel:
                    st.markdown(f"""
                    <div class="error-box">
                    <strong>Ошибка:</strong> Некорректный индекс канала!<br>
                    Вы выбрали канал {channel_idx}, но доступны только каналы от 1 до {max_channel}.<br><br>
                    Пожалуйста, выберите корректный индекс канала.
                    </div>
                    """, unsafe_allow_html=True)
                    return
            
            st.success("Файлы загружены успешно")
            st.info(f"Открытые глаза: {len(open_data)} отсчетов, {open_channels} каналов | "
                   f"Закрытые глаза: {len(closed_data)} отсчетов, {closed_channels} каналов")
            
            # Если количество каналов не совпадает, показываем предупреждение
            if open_channels != closed_channels:
                st.warning(f"⚠️ Количество каналов в файлах не совпадает! "
                          f"Будет проанализировано только {max_channel} каналов.")
            
            # Показ предпросмотра данных
            with st.expander("Предпросмотр данных и информация о каналам"):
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
                
                if analysis_type == "Одноканальный анализ":
                    st.write(f"**Будет анализироваться канал #{channel_idx}:**")
                    if channel_idx <= len(open_data.columns):
                        st.write(f"Название канала: `{open_data.columns[channel_idx-1]}`")
                else:
                    st.write(f"**Будет проанализировано {min(max_channel, max_channels_analysis)} каналов**")
            
            # Кнопка анализа
            if analyze_button:
                with st.spinner("Выполняется анализ... Это может занять некоторое время."):
                    try:
                        # Инициализация анализатора
                        analyzer = WebEEGAnalyzer()
                        
                        if analysis_type == "Одноканальный анализ":
                            # Выполнение одноканального анализа
                            results = analyzer.analyze_single_channel(open_data, closed_data, channel_idx - 1)
                            
                            # Сохранение результатов в session state
                            st.session_state['analysis_results'] = results
                            st.session_state['analysis_type'] = 'single'
                            st.session_state['channel_idx'] = channel_idx
                            st.session_state['open_data'] = open_data
                            st.session_state['closed_data'] = closed_data
                            
                            st.success("Анализ завершен")
                            st.rerun()
                        
                        else:
                            # Выполнение многоканального анализа
                            max_channels = min(max_channel, max_channels_analysis)
                            results = analyzer.analyze_all_channels(open_data, closed_data, max_channels)
                            
                            # Сохранение результатов в session state
                            st.session_state['analysis_results'] = results
                            st.session_state['analysis_type'] = 'all'
                            st.session_state['open_data'] = open_data
                            st.session_state['closed_data'] = closed_data
                            
                            st.success(f"Многоканальный анализ завершен! Проанализировано {results['successful_channels']} из {results['total_channels_analyzed']} каналов.")
                            st.rerun()
                    
                    except IndexError as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка индекса канала:</strong><br>
                        {e}<br><br>
                        Пожалуйста, выберите корректный индекс канала от 1 до {max_channel}.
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
        analysis_type = st.session_state.get('analysis_type', 'single')
        
        st.markdown("---")
        st.markdown('<div class="section-title">Результаты анализа</div>', unsafe_allow_html=True)
        
        if analysis_type == 'single':
            # Отображение результатов одноканального анализа
            selected_channel = results.get('selected_channel', 0) + 1
            channel_name = results.get('channel_name', f"Канал {selected_channel}")
            
            st.info(f"**Анализируемый канал:** #{selected_channel} ({channel_name})")
            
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
                open_signal = results.get('open_signal', np.random.randn(100))
                sampling_rate = results.get('sampling_rate', 100)
                time_open = np.arange(min(len(open_signal), 100)) / sampling_rate
                axes[0].plot(time_open, open_signal[:100], linewidth=2, color='orange')
                axes[0].set_title(f'Открытые глаза (канал #{selected_channel})', fontsize=14, fontweight='bold')
                axes[0].set_xlabel('Время (с)')
                axes[0].set_ylabel('Амплитуда (мкВ)')
                axes[0].grid(True, alpha=0.3)
                
                # Закрытые глаза
                closed_signal = results.get('closed_signal', np.random.randn(100))
                time_closed = np.arange(min(len(closed_signal), 100)) / sampling_rate
                axes[1].plot(time_closed, closed_signal[:100], linewidth=2, color='blue')
                axes[1].set_title(f'Закрытые глаза (канал #{selected_channel})', fontsize=14, fontweight='bold')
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
                    st.write(f"**Открытые глаза (канал #{selected_channel})**")
                    
                    # Проверяем наличие данных
                    if 'fourier' in results and 'open' in results['fourier']:
                        fourier_open = results['fourier']['open']
                        if 'frequencies' in fourier_open and 'power_spectrum' in fourier_open:
                            open_freq = fourier_open['frequencies']
                            open_power = fourier_open['power_spectrum']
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
                        else:
                            st.info("Нет данных для построения спектра")
                    else:
                        st.info("Нет данных для построения спектра")
                
                with col2:
                    st.write(f"**Закрытые глаза (канал #{selected_channel})**")
                    
                    # Проверяем наличие данных
                    if 'fourier' in results and 'closed' in results['fourier']:
                        fourier_closed = results['fourier']['closed']
                        if 'frequencies' in fourier_closed and 'power_spectrum' in fourier_closed:
                            closed_freq = fourier_closed['frequencies']
                            closed_power = fourier_closed['power_spectrum']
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
                        else:
                            st.info("Нет данных для построения спектра")
                    else:
                        st.info("Нет данных для построения спектра")
            
            with tab3:
                st.markdown('<div class="subsection-title">SSA Компоненты</div>', unsafe_allow_html=True)
                
                # Сингулярные значения
                st.markdown("**Сингулярные значения**")
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                # Открытые глаза
                if 'ssa' in results and 'open' in results['ssa'] and 'singular_values' in results['ssa']['open']:
                    axes[0].plot(results['ssa']['open']['singular_values'][:30], 'o-', markersize=4)
                    axes[0].set_title('Открытые глаза')
                    axes[0].set_xlabel('Номер компонента')
                    axes[0].set_ylabel('Сингулярное значение')
                    axes[0].set_yscale('log')
                    axes[0].grid(True, alpha=0.3)
                else:
                    axes[0].text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=axes[0].transAxes)
                    axes[0].set_title('Открытые глаза')
                
                # Закрытые глаза
                if 'ssa' in results and 'closed' in results['ssa'] and 'singular_values' in results['ssa']['closed']:
                    axes[1].plot(results['ssa']['closed']['singular_values'][:30], 'o-', markersize=4, color='blue')
                    axes[1].set_title('Закрытые глаза')
                    axes[1].set_xlabel('Номер компонента')
                    axes[1].set_ylabel('Сингулярное значение')
                    axes[1].set_yscale('log')
                    axes[1].grid(True, alpha=0.3)
                else:
                    axes[1].text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=axes[1].transAxes)
                    axes[1].set_title('Закрытые глаза')
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Элементарные компоненты
                st.markdown("**Первые 10 элементарных компонентов**")
                
                if 'ssa' in results and 'open' in results['ssa'] and 'elementary_components' in results['ssa']['open']:
                    n_components_show = min(10, len(results['ssa']['open']['elementary_components']))
                    
                    if n_components_show > 0:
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
                    else:
                        st.info("Нет данных о элементарных компонентах")
                else:
                    st.info("Нет данных о элементарных компонентах")
            
            with tab4:
                st.markdown('<div class="subsection-title">Сравнение методов Фурье и SSA</div>', unsafe_allow_html=True)
                
                # Сравнение частот
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                conditions = ['Открытые', 'Закрытые']
                fourier_freqs = [
                    results['fourier']['open']['alpha_frequency'] if 'fourier' in results and 'open' in results['fourier'] else None,
                    results['fourier']['closed']['alpha_frequency'] if 'fourier' in results and 'closed' in results['fourier'] else None
                ]
                ssa_freqs = [
                    results['ssa']['open']['alpha_frequency'] if 'ssa' in results and 'open' in results['ssa'] else None,
                    results['ssa']['closed']['alpha_frequency'] if 'ssa' in results and 'closed' in results['ssa'] else None
                ]
                
                # Фильтруем None значения
                fourier_freqs_filtered = [f for f in fourier_freqs if f is not None]
                ssa_freqs_filtered = [f for f in ssa_freqs if f is not None]
                
                if fourier_freqs_filtered and ssa_freqs_filtered:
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
                else:
                    axes[0].text(0.5, 0.5, 'Нет данных для сравнения', 
                               ha='center', va='center', transform=axes[0].transAxes)
                    axes[0].set_title('Сравнение частот альфа-ритма')
                
                # Частотное смещение
                if 'comparison' in results and 'frequency_shift' in results['comparison']:
                    methods = ['Фурье', 'SSA']
                    shifts = [
                        results['comparison']['frequency_shift']['fourier'],
                        results['comparison']['frequency_shift']['ssa']
                    ]
                    
                    axes[1].bar(methods, shifts, color=['steelblue', 'coral'], alpha=0.7)
                    axes[1].set_ylabel('Частотное смещение (Гц)')
                    axes[1].set_title('Смещение частоты между состояниями')
                    axes[1].grid(True, alpha=0.3, axis='y')
                else:
                    axes[1].text(0.5, 0.5, 'Нет данных о смещениях', 
                               ha='center', va='center', transform=axes[1].transAxes)
                    axes[1].set_title('Смещение частоты между состояниями')
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                if 'comparison' in results and 'more_accurate' in results['comparison']:
                    st.info(f"Более точный метод: **{results['comparison']['more_accurate'].upper()}**")
                else:
                    st.info("Нет данных для сравнения методов")
            
            with tab5:
                st.markdown('<div class="subsection-title">Детальный отчет</div>', unsafe_allow_html=True)
                
                # Результаты в формате статьи
                st.markdown("### Результаты анализа")
                st.markdown("---")
                
                open_freq = results['ssa']['open']['alpha_frequency'] if 'ssa' in results and 'open' in results['ssa'] else None
                open_amp = results['ssa']['open']['alpha_amplitude'] if 'ssa' in results and 'open' in results['ssa'] else None
                closed_freq = results['ssa']['closed']['alpha_frequency'] if 'ssa' in results and 'closed' in results['ssa'] else None
                closed_amp = results['ssa']['closed']['alpha_amplitude'] if 'ssa' in results and 'closed' in results['ssa'] else None
                
                # ПЕРЕВОД С АНГЛИЙСКОГО НА РУССКИЙ:
                if open_freq and open_amp:
                    st.write(f"**Пиковая частота при открытых глазах составляет {open_freq:.2f} Гц,**")
                    st.write(f"а средняя амплитуда, оцененная как стандартное отклонение, "
                            f"составляет {open_amp:.2e} мкВ.")
                
                if closed_freq and closed_amp:
                    st.write(f"\n**Пиковая частота при закрытых глазах составляет {closed_freq:.2f} Гц,**")
                    st.write(f"а средняя амплитуда составляет {closed_amp:.2e} мкВ.")
                
                st.markdown("---")
                
                # Дополнительная информация
                st.markdown("### Дополнительные показатели")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Фурье-анализ")
                    if 'fourier' in results:
                        fourier_open = results['fourier'].get('open', {})
                        fourier_closed = results['fourier'].get('closed', {})
                        st.write(f"- Альфа-ритм (открытые): {fourier_open.get('alpha_frequency', 'N/A')}")
                        st.write(f"- Альфа-ритм (закрытые): {fourier_closed.get('alpha_frequency', 'N/A')}")
                        st.write(f"- Отношение мощности: {fourier_closed.get('alpha_ratio', 'N/A')}")
                
                with col2:
                    st.markdown("#### SSA-анализ")
                    if 'ssa' in results:
                        ssa_open = results['ssa'].get('open', {})
                        ssa_closed = results['ssa'].get('closed', {})
                        st.write(f"- Альфа-ритм (открытые): {ssa_open.get('alpha_frequency', 'N/A')}")
                        st.write(f"- Альфа-ритм (закрытые): {ssa_closed.get('alpha_frequency', 'N/A')}")
                        
                        amp_ratio = results['cognitive_indicators'].get('amplitude_ratio') if 'cognitive_indicators' in results else None
                        if amp_ratio:
                            st.write(f"- Отношение амплитуд: {amp_ratio:.2f}x")
                
                # Информация о данных
                st.markdown("### Информация о данных")
                st.write(f"- Проанализированный канал: #{selected_channel} ({channel_name})")
                st.write(f"- Частота дискретизации: {results.get('sampling_rate', 100)} Гц")
                st.write(f"- Длина сигнала: {len(results.get('open_signal', []))} отсчетов")
        
        else:
            # Отображение результатов многоканального анализа
            visualize_all_channels_results(results)
        
        # Кнопка очистки
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("Очистить результаты", use_container_width=True):
                if 'analysis_results' in st.session_state:
                    del st.session_state['analysis_results']
                if 'analysis_type' in st.session_state:
                    del st.session_state['analysis_type']
                if 'channel_idx' in st.session_state:
                    del st.session_state['channel_idx']
                if 'open_data' in st.session_state:
                    del st.session_state['open_data']
                if 'closed_data' in st.session_state:
                    del st.session_state['closed_data']
                st.rerun()
    
    elif menu_option == "Анализ данных":
        st.info("Загрузите CSV файлы в боковой панели для начала анализа.")


if __name__ == "__main__":
    main()