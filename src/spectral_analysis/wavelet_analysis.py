"""
Модуль вейвлет-анализа
"""

import numpy as np
try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False
    print("Warning: pywavelets not available. Using simplified wavelet implementation.")


class WaveletAnalyzer:
    """Класс для выполнения вейвлет-анализа сигналов ЭЭГ"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация анализатора
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def morlet_wavelet_analysis(self, signal_data, scales=None):
        """
        Вейвлет-анализ с использованием вейвлета Морле
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
        scales : np.ndarray, optional
            Масштабы для анализа
            
        Returns:
        --------
        np.ndarray
            Матрица вейвлет-коэффициентов
        """
        if scales is None:
            # Автоматический выбор масштабов для диапазона 1-40 Гц
            scales = np.arange(1, 50)
        
        coefficients = []
        
        for scale in scales:
            # Простой вейвлет Морле
            wavelet = np.exp(2j * np.pi * scale * 
                           np.linspace(-1, 1, len(signal_data)))
            coeff = np.convolve(signal_data, wavelet, mode='same')
            coefficients.append(np.abs(coeff))
        
        return np.array(coefficients)
    
    def continuous_wavelet_transform(self, signal_data, wavelet='morl', 
                                   scales=None):
        """
        Непрерывное вейвлет-преобразование (CWT)
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
        wavelet : str
            Тип вейвлета ('morl', 'cmor', 'cgau')
        scales : np.ndarray, optional
            Масштабы для анализа
            
        Returns:
        --------
        tuple
            (coefficients, scales, frequencies)
        """
        if not PYWT_AVAILABLE:
            # Упрощенная реализация
            return self.morlet_wavelet_analysis(signal_data, scales), scales, None
        
        if scales is None:
            # Автоматический выбор масштабов
            scales = np.arange(1, 50)
        
        # Вычисление CWT
        coefficients, frequencies = pywt.cwt(
            signal_data, scales, wavelet, 
            1.0/self.sampling_rate
        )
        
        return coefficients, scales, frequencies
    
    def analyze_signal(self, signal_data, method='morlet'):
        """
        Полный вейвлет-анализ сигнала
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
        method : str
            Метод анализа ('morlet' или 'cwt')
            
        Returns:
        --------
        dict
            Словарь с результатами анализа
        """
        if method == 'morlet':
            coefficients = self.morlet_wavelet_analysis(signal_data)
            scales = np.arange(1, coefficients.shape[0] + 1)
            frequencies = None
        else:
            coefficients, scales, frequencies = self.continuous_wavelet_transform(
                signal_data
            )
        
        # Вычисление средних мощностей по масштабам
        mean_powers = np.mean(np.abs(coefficients)**2, axis=1)
        
        results = {
            'coefficients': coefficients,
            'scales': scales,
            'frequencies': frequencies,
            'mean_powers': mean_powers
        }
        
        return results

