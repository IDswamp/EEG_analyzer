"""
Модуль оценки частот компонентов
"""

import numpy as np
from ..utils.math_utils import MathUtils


class FrequencyEstimator:
    """Класс для оценки частот компонентов различными методами"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация оценщика частот
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def estimate_frequency(self, component, method='zero_crossing', 
                          use_median=True):
        """
        Оценка частоты компонента
        
        Parameters:
        -----------
        component : np.ndarray
            Входной компонент
        method : str
            Метод оценки ('zero_crossing' или 'extrema')
        use_median : bool
            Использовать медиану для оценки
            
        Returns:
        --------
        float
            Оценка частоты в Гц
        """
        if method == 'zero_crossing':
            return MathUtils.estimate_frequency_from_zeros(
                component, self.sampling_rate, use_median=use_median
            )
        elif method == 'extrema':
            return MathUtils.estimate_frequency_from_extrema(
                component, self.sampling_rate, use_median=use_median
            )
        else:
            raise ValueError(f"Неизвестный метод: {method}")
    
    def estimate_frequencies_batch(self, components, method='zero_crossing',
                                   use_median=True):
        """
        Пакетная оценка частот для нескольких компонентов
        
        Parameters:
        -----------
        components : list
            Список компонентов
        method : str
            Метод оценки
        use_median : bool
            Использовать медиану
            
        Returns:
        --------
        np.ndarray
            Массив оценок частот
        """
        frequencies = []
        for component in components:
            freq = self.estimate_frequency(component, method, use_median)
            frequencies.append(freq)
        
        return np.array(frequencies)

