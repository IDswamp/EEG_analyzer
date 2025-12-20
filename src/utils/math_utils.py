"""
Математические утилиты
"""

import numpy as np
from scipy.interpolate import interp1d


class MathUtils:
    """Класс с математическими утилитами для анализа сигналов"""
    
    @staticmethod
    def find_zero_crossings(signal, method='linear'):
        """
        Нахождение нулей функции через линейную интерполяцию
        (метод из статьи)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        method : str
            Метод интерполяции ('linear', 'cubic')
            
        Returns:
        --------
        np.ndarray
            Массив позиций нулей
        """
        zero_crossings = []
        for i in range(len(signal) - 1):
            if (signal[i] >= 0 and signal[i+1] < 0) or (signal[i] < 0 and signal[i+1] >= 0):
                # Линейная интерполяция для точного определения нуля
                if signal[i+1] != signal[i]:
                    zero_pos = i - signal[i] / (signal[i+1] - signal[i])
                    zero_crossings.append(zero_pos)
        
        return np.array(zero_crossings)
    
    @staticmethod
    def estimate_frequency_from_zeros(signal, sampling_rate, use_median=True):
        """
        Оценка частоты через нули функции (метод из статьи)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        sampling_rate : float
            Частота дискретизации
        use_median : bool
            Использовать медиану для оценки частоты
            
        Returns:
        --------
        float
            Оценка частоты в Гц
        """
        zero_crossings = MathUtils.find_zero_crossings(signal)
        
        if len(zero_crossings) < 2:
            return None
        
        # Вычисление полупериодов
        half_periods = np.diff(zero_crossings) / sampling_rate
        
        # Оценка частоты через полупериоды
        # f = 1 / (2 * T_half)
        frequencies = 1.0 / (2.0 * half_periods)
        
        if use_median:
            return np.median(frequencies)
        else:
            return np.mean(frequencies)
    
    @staticmethod
    def estimate_frequency_from_extrema(signal, sampling_rate, use_median=True):
        """
        Оценка частоты через точки экстремумов (альтернативный метод)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        sampling_rate : float
            Частота дискретизации
        use_median : bool
            Использовать медиану для оценки частоты
            
        Returns:
        --------
        float
            Оценка частоты в Гц
        """
        # Нахождение локальных максимумов и минимумов
        from scipy.signal import find_peaks
        
        peaks, _ = find_peaks(signal)
        troughs, _ = find_peaks(-signal)
        
        all_extrema = np.sort(np.concatenate([peaks, troughs]))
        
        if len(all_extrema) < 2:
            return None
        
        # Вычисление периодов между экстремумами
        periods = np.diff(all_extrema) / sampling_rate
        
        # Оценка частоты
        frequencies = 1.0 / periods
        
        if use_median:
            return np.median(frequencies)
        else:
            return np.mean(frequencies)
    
    @staticmethod
    def normalize_signal(signal):
        """
        Нормализация сигнала (z-score)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
            
        Returns:
        --------
        np.ndarray
            Нормализованный сигнал
        """
        mean = np.mean(signal)
        std = np.std(signal)
        
        if std == 0:
            return signal - mean
        
        return (signal - mean) / std

