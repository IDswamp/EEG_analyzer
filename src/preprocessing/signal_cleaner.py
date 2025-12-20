"""
Модуль очистки и предобработки сигналов ЭЭГ
"""

import numpy as np
from scipy.signal import butter, filtfilt, detrend


class SignalPreprocessor:
    """Класс для предобработки сигналов ЭЭГ"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация предобработчика
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def preprocess_eeg(self, signal_data):
        """
        Полная предобработка сигнала ЭЭГ
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Исходный сигнал (может быть 1D или 2D)
            
        Returns:
        --------
        np.ndarray
            Обработанный сигнал
        """
        # Если 2D массив (многоканальный), обрабатываем каждый канал
        if signal_data.ndim == 2:
            processed = np.zeros_like(signal_data)
            for i in range(signal_data.shape[1]):
                processed[:, i] = self.preprocess_eeg(signal_data[:, i])
            return processed
        
        # 1. Удаление линейного тренда
        signal = detrend(signal_data)
        
        # 2. Фильтрация для удаления сетевой помехи 50 Гц
        signal = self._remove_line_noise(signal)
        
        # 3. Полосовая фильтрация 1-40 Гц
        signal = self._bandpass_filter(signal, low=1, high=40)
        
        return signal
    
    def _remove_line_noise(self, signal, freq=50, bandwidth=2):
        """
        Удаление сетевой помехи (50 Гц)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        freq : float
            Частота помехи (Гц)
        bandwidth : float
            Ширина полосы подавления (Гц)
            
        Returns:
        --------
        np.ndarray
            Отфильтрованный сигнал
        """
        nyquist = self.sampling_rate / 2
        low = (freq - bandwidth/2) / nyquist
        high = (freq + bandwidth/2) / nyquist
        
        if low > 0 and high < 1:
            b, a = butter(4, [low, high], btype='bandstop')
            signal = filtfilt(b, a, signal)
        
        return signal
    
    def _bandpass_filter(self, signal, low=1, high=40):
        """
        Полосовая фильтрация
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        low : float
            Нижняя частота среза (Гц)
        high : float
            Верхняя частота среза (Гц)
            
        Returns:
        --------
        np.ndarray
            Отфильтрованный сигнал
        """
        nyquist = self.sampling_rate / 2
        low_norm = low / nyquist
        high_norm = high / nyquist
        
        if low_norm > 0 and high_norm < 1:
            b, a = butter(4, [low_norm, high_norm], btype='band')
            signal = filtfilt(b, a, signal)
        
        return signal
    
    def normalize_signal(self, signal):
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

