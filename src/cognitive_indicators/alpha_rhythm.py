"""
Модуль анализа альфа-ритма
"""

import numpy as np


class AlphaRhythmAnalyzer:
    """Класс для анализа альфа-ритма из SSA компонентов"""
    
    def __init__(self, alpha_range=(8, 13), sampling_rate=100):
        """
        Инициализация анализатора альфа-ритма
        
        Parameters:
        -----------
        alpha_range : tuple
            Диапазон альфа-ритма (Гц)
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.alpha_range = alpha_range
        self.sampling_rate = sampling_rate
    
    def extract_alpha_components(self, grouped_components, group_frequencies):
        """
        Извлечение компонентов альфа-диапазона
        
        Parameters:
        -----------
        grouped_components : dict
            Словарь сгруппированных компонентов
        group_frequencies : dict
            Словарь частот групп
            
        Returns:
        --------
        list
            Список альфа-компонентов
        """
        alpha_components = []
        
        for group_id, freq in group_frequencies.items():
            if freq is not None and self.alpha_range[0] <= freq <= self.alpha_range[1]:
                if group_id in grouped_components:
                    alpha_components.append(grouped_components[group_id])
        
        return alpha_components
    
    def analyze_alpha_rhythm(self, alpha_components):
        """
        Анализ альфа-ритма из компонентов
        
        Parameters:
        -----------
        alpha_components : list
            Список альфа-компонентов (суммарные сигналы групп)
            
        Returns:
        --------
        tuple
            (alpha_frequency, alpha_amplitude)
        """
        if len(alpha_components) == 0:
            return None, None
        
        # Суммирование всех альфа-компонентов
        min_length = min(len(comp) for comp in alpha_components)
        alpha_signal = np.zeros(min_length)
        
        for component in alpha_components:
            alpha_signal += component[:min_length]
        
        # Оценка частоты через нули
        from ..utils.math_utils import MathUtils
        alpha_freq = MathUtils.estimate_frequency_from_zeros(
            alpha_signal, self.sampling_rate, use_median=True
        )
        
        # Оценка амплитуды через стандартное отклонение (как в статье)
        alpha_amplitude = np.std(alpha_signal)
        
        return alpha_freq, alpha_amplitude
    
    def detect_alpha_peak_ssa(self, ssa_components, component_frequencies, 
                            grouped_components, group_frequencies):
        """
        Точное определение альфа-пика по методике из статьи
        
        Parameters:
        -----------
        ssa_components : list
            Элементарные компоненты SSA
        component_frequencies : np.ndarray
            Частоты компонентов
        grouped_components : dict
            Сгруппированные компоненты
        group_frequencies : dict
            Частоты групп
            
        Returns:
        --------
        dict
            Результаты анализа альфа-ритма
        """
        # Извлечение альфа-компонентов
        alpha_components = self.extract_alpha_components(
            grouped_components, group_frequencies
        )
        
        # Анализ альфа-ритма
        alpha_freq, alpha_amplitude = self.analyze_alpha_rhythm(alpha_components)
        
        results = {
            'alpha_frequency': alpha_freq,
            'alpha_amplitude': alpha_amplitude,
            'alpha_components': alpha_components,
            'n_alpha_components': len(alpha_components)
        }
        
        return results

