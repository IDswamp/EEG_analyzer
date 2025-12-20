"""
main.py - Основной скрипт для анализа ЭЭГ по методике из статьи
"Electroencephalogram Processing Method for More Accurate Determination 
of Cognitive Process Indicators"
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from src.preprocessing import EEGLoader, SignalPreprocessor
from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
from src.utils import ConfigLoader


class EEGCognitiveAnalysis:
    """
    Основной класс анализа, реализующий методику из статьи:
    "Electroencephalogram Processing Method for More Accurate 
    Determination of Cognitive Process Indicators"
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Инициализация анализатора
        
        Parameters:
        -----------
        config_path : str
            Путь к конфигурационному файлу
        """
        self.config = ConfigLoader.load_config(config_path)
        
        # Параметры из конфигурации
        self.sampling_rate = ConfigLoader.get_config_value(
            self.config, 'data', 'sampling_rate', default=100
        )
        
        # Инициализация компонентов
        self.initialize_analyzers()
    
    def initialize_analyzers(self):
        """Инициализация всех анализаторов"""
        # Предобработка
        self.loader = EEGLoader(self.sampling_rate)
        self.preprocessor = SignalPreprocessor(self.sampling_rate)
        
        # Спектральный анализ
        self.fourier_analyzer = FourierAnalyzer(self.sampling_rate)
        self.wavelet_analyzer = WaveletAnalyzer(self.sampling_rate)
        
        # SSA параметры
        ssa_window = ConfigLoader.get_config_value(
            self.config, 'ssa', 'window_size', default=100
        )
        self.ssa_analyzer = SSAAnalyzer(ssa_window, self.sampling_rate)
        
        # Когнитивные показатели
        alpha_range = ConfigLoader.get_config_value(
            self.config, 'alpha', 'frequency_range', default=[8.0, 13.0]
        )
        self.alpha_analyzer = AlphaRhythmAnalyzer(
            tuple(alpha_range), self.sampling_rate
        )
        
        grouping_epsilon = ConfigLoader.get_config_value(
            self.config, 'ssa', 'grouping_epsilon', default=0.5
        )
        self.component_grouper = ComponentGrouper(grouping_epsilon)
        
        min_amp_ratio = ConfigLoader.get_config_value(
            self.config, 'diagnostics', 'min_amplitude_ratio', default=1.5
        )
        normal_range = ConfigLoader.get_config_value(
            self.config, 'diagnostics', 'normal_alpha_freq_range', 
            default=[8.0, 13.0]
        )
        self.freq_shift_analyzer = FrequencyShiftAnalyzer(
            tuple(normal_range), min_amp_ratio
        )
        
        # Визуализация
        self.time_freq_plotter = TimeFrequencyPlotter(self.sampling_rate)
        self.ssa_visualizer = SSAComponentVisualizer(self.sampling_rate)
        self.comparison_plotter = ComparisonPlotter()
    
    def analyze_subject(self, subject_id, open_eyes_path, closed_eyes_path, 
                       channel_idx=0, visualize=True):
        """
        Полный анализ для одного испытуемого
        
        Parameters:
        -----------
        subject_id : str
            ID испытуемого
        open_eyes_path : str
            Путь к файлу с открытыми глазами
        closed_eyes_path : str
            Путь к файлу с закрытыми глазами
        channel_idx : int
            Индекс канала для анализа
        visualize : bool
            Создавать ли визуализации
            
        Returns:
        --------
        dict
            Словарь с результатами анализа
        """
        print("=" * 60)
        print(f"АНАЛИЗ ИСПЫТУЕМОГО: {subject_id}")
        print("=" * 60)
        
        # 1. Загрузка данных
        print("\n1. Загрузка данных...")
        open_data = self.loader.load_eeg_data(open_eyes_path, 'open')
        closed_data = self.loader.load_eeg_data(closed_eyes_path, 'closed')
        
        # 2. Предобработка
        print("\n2. Предобработка сигналов...")
        open_signal = self.preprocessor.preprocess_eeg(
            open_data.iloc[:, channel_idx].values
        )
        closed_signal = self.preprocessor.preprocess_eeg(
            closed_data.iloc[:, channel_idx].values
        )
        
        # 3. Фурье-анализ (традиционный подход)
        print("\n3. Фурье-анализ...")
        fourier_results = self._fourier_analysis(open_signal, closed_signal)
        
        # 4. SSA анализ (предложенный метод)
        print("\n4. SSA анализ...")
        ssa_results = self._ssa_analysis(open_signal, closed_signal)
        
        # 5. Определение когнитивных показателей
        print("\n5. Определение когнитивных показателей...")
        cognitive_indicators = self._extract_cognitive_indicators(
            fourier_results, ssa_results
        )
        
        # 6. Сравнение методов
        print("\n6. Сравнение методов...")
        comparison = self._compare_methods(fourier_results, ssa_results)
        
        # 7. Визуализация результатов
        if visualize:
            print("\n7. Создание визуализаций...")
            self._visualize_results(
                open_signal, closed_signal,
                fourier_results, ssa_results,
                cognitive_indicators, comparison
            )
        
        # 8. Вывод результатов в формате статьи
        self._print_results(ssa_results, cognitive_indicators, comparison)
        
        return {
            'subject_id': subject_id,
            'fourier': fourier_results,
            'ssa': ssa_results,
            'cognitive_indicators': cognitive_indicators,
            'comparison': comparison
        }
    
    def _fourier_analysis(self, open_signal, closed_signal):
        """Фурье-анализ для обоих состояний"""
        results = {}
        
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            result = self.fourier_analyzer.analyze_signal(signal)
            results[condition] = result
        
        return results
    
    def _ssa_analysis(self, open_signal, closed_signal):
        """
        Реализация SSA анализа по методике из статьи
        """
        results = {}
        
        n_components = ConfigLoader.get_config_value(
            self.config, 'ssa', 'n_components', default=100
        )
        freq_method = ConfigLoader.get_config_value(
            self.config, 'frequency_estimation', 'method', default='zero_crossing'
        )
        use_median = ConfigLoader.get_config_value(
            self.config, 'frequency_estimation', 'use_median', default=True
        )
        
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            print(f"  Обработка состояния: {condition}")
            
            # Шаг 1: SSA разложение
            elementary_components = self.ssa_analyzer.decompose(
                signal, n_components=n_components
            )
            
            # Шаг 2: Оценка частот компонентов
            component_frequencies = self.ssa_analyzer.estimate_frequencies(
                elementary_components, 
                method=freq_method,
                use_median=use_median
            )
            
            # Шаг 3: Группировка компонентов
            grouped_components_dict = self.ssa_analyzer.group_components(
                elementary_components,
                component_frequencies,
                epsilon=self.component_grouper.epsilon
            )
            
            # Суммирование сгруппированных компонентов
            grouped_components = {}
            group_frequencies = {}
            for group_id, indices in grouped_components_dict.items():
                summed = self.ssa_analyzer.sum_grouped_components(
                    elementary_components, indices
                )
                grouped_components[group_id] = summed
                # Средняя частота группы
                group_freqs = [component_frequencies[i] for i in indices 
                              if component_frequencies[i] is not None]
                group_frequencies[group_id] = np.mean(group_freqs) if group_freqs else None
            
            # Шаг 4: Выделение альфа-компонентов
            alpha_result = self.alpha_analyzer.detect_alpha_peak_ssa(
                elementary_components,
                component_frequencies,
                grouped_components,
                group_frequencies
            )
            
            results[condition] = {
                'elementary_components': elementary_components,
                'component_frequencies': component_frequencies,
                'grouped_components': grouped_components,
                'group_frequencies': group_frequencies,
                'alpha_frequency': alpha_result['alpha_frequency'],
                'alpha_amplitude': alpha_result['alpha_amplitude'],
                'alpha_components': alpha_result['alpha_components'],
                'singular_values': self.ssa_analyzer.singular_values
            }
        
        return results
    
    def _extract_cognitive_indicators(self, fourier_results, ssa_results):
        """Извлечение когнитивных показателей"""
        # Используем SSA результаты для когнитивных показателей
        closed_ssa = ssa_results['closed']
        open_ssa = ssa_results['open']
        
        indicators = self.freq_shift_analyzer.assess_cognitive_indicators(
            closed_ssa, open_ssa
        )
        
        return indicators
    
    def _compare_methods(self, fourier_results, ssa_results):
        """Сравнение точности Фурье и SSA методов"""
        comparison = {}
        
        # Частотное смещение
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
        
        # Отношение амплитуд
        fourier_ratio = None
        if (fourier_results['closed']['alpha_power'] and 
            fourier_results['open']['alpha_power']):
            fourier_ratio = (fourier_results['closed']['alpha_power'] / 
                           fourier_results['open']['alpha_power'])
        
        ssa_ratio = None
        if (ssa_results['closed']['alpha_amplitude'] and 
            ssa_results['open']['alpha_amplitude']):
            ssa_ratio = (ssa_results['closed']['alpha_amplitude'] / 
                        ssa_results['open']['alpha_amplitude'])
        
        comparison = {
            'frequency_shift': {
                'fourier': fourier_shift,
                'ssa': ssa_shift
            },
            'amplitude_ratio': {
                'fourier': fourier_ratio,
                'ssa': ssa_ratio
            }
        }
        
        # Определение более точного метода
        if fourier_shift and ssa_shift:
            comparison['more_accurate'] = 'ssa' if ssa_shift < fourier_shift else 'fourier'
        else:
            comparison['more_accurate'] = 'ssa' if ssa_shift else 'fourier'
        
        return comparison
    
    def _visualize_results(self, open_signal, closed_signal,
                          fourier_results, ssa_results,
                          cognitive_indicators, comparison):
        """Визуализация всех результатов"""
        # Визуализация временных и частотных характеристик
        self.time_freq_plotter.plot_eeg_signal(open_signal, 'open')
        self.time_freq_plotter.plot_eeg_signal(closed_signal, 'closed')
        
        # Амплитудные спектры
        open_freq, open_amp = self.fourier_analyzer.compute_amplitude_spectrum(open_signal)
        closed_freq, closed_amp = self.fourier_analyzer.compute_amplitude_spectrum(closed_signal)
        
        self.time_freq_plotter.plot_amplitude_spectrum(
            open_freq, open_amp, 'open'
        )
        self.time_freq_plotter.plot_amplitude_spectrum(
            closed_freq, closed_amp, 'closed'
        )
        
        # SSA компоненты
        self.ssa_visualizer.plot_singular_values(
            ssa_results['open']['singular_values'], 'open'
        )
        self.ssa_visualizer.plot_singular_values(
            ssa_results['closed']['singular_values'], 'closed'
        )
        
        # Элементарные компоненты
        self.ssa_visualizer.plot_elementary_components(
            ssa_results['open']['elementary_components'],
            list(range(10)), 'open'
        )
        self.ssa_visualizer.plot_elementary_components(
            ssa_results['closed']['elementary_components'],
            list(range(10)), 'closed'
        )
        
        # Сравнение методов
        self.comparison_plotter.plot_method_comparison(
            fourier_results, ssa_results
        )
        
        # Когнитивные показатели
        self.comparison_plotter.plot_cognitive_indicators(cognitive_indicators)
    
    def _print_results(self, ssa_results, cognitive_indicators, comparison):
        """Вывод результатов в формате статьи"""
        print("\n" + "=" * 60)
        print("РЕЗУЛЬТАТЫ АНАЛИЗА (по методике из статьи)")
        print("=" * 60)
        
        open_freq = ssa_results['open']['alpha_frequency']
        open_amp = ssa_results['open']['alpha_amplitude']
        closed_freq = ssa_results['closed']['alpha_frequency']
        closed_amp = ssa_results['closed']['alpha_amplitude']
        
        if open_freq and open_amp:
            print(f"\nPeak frequency with eyes open is {open_freq:.2f} Hz,")
            print(f"and the average amplitude estimated as standard deviation "
                  f"is {open_amp:.2e} μV.")
        
        if closed_freq and closed_amp:
            print(f"\nPeak frequency with eyes closed is {closed_freq:.2f} Hz,")
            print(f"and the average amplitude is {closed_amp:.2e} μV.")
        
        if cognitive_indicators.get('frequency_shift'):
            print(f"\nFrequency shift: {cognitive_indicators['frequency_shift']:.2f} Hz")
        
        if cognitive_indicators.get('amplitude_ratio'):
            print(f"Amplitude ratio (closed/open): "
                  f"{cognitive_indicators['amplitude_ratio']:.2f}x")
        
        if cognitive_indicators.get('is_normal'):
            print("\n✓ RESULT IS NORMAL")
        else:
            print("\n⚠ POSSIBLE DEVIATIONS:")
            for deviation in cognitive_indicators.get('deviations', []):
                print(f"  - {deviation}")


def main():
    """Основная функция"""
    # Инициализация анализатора
    analyzer = EEGCognitiveAnalysis()
    
    # Примерные пути к файлам (замените на реальные)
    closed_eyes_file = "closed_eyes.csv"
    open_eyes_file = "open_eyes.csv"
    
    try:
        # Анализ испытуемого
        results = analyzer.analyze_subject(
            subject_id="S001",
            open_eyes_path=open_eyes_file,
            closed_eyes_path=closed_eyes_file,
            channel_idx=0,
            visualize=True
        )
        
        print("\n" + "=" * 60)
        print("АНАЛИЗ ЗАВЕРШЕН")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"Ошибка: Файл не найден. {e}")
        print("Пожалуйста, укажите правильные пути к файлам.")
    except Exception as e:
        print(f"Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

