"""
Модуль Фурье-анализа
"""

import numpy as np


class FourierAnalyzer:
    """Класс для выполнения Фурье-анализа сигналов ЭЭГ"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация анализатора
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def compute_fft_spectrum(self, signal_data):
        """
        Вычисление спектра Фурье (DFT)
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
            
        Returns:
        --------
        tuple
            (frequencies, power_spectrum) - частоты и спектр мощности
        """
        n = len(signal_data)
        freq = np.fft.fftfreq(n, d=1/self.sampling_rate)
        
        # Вычисление FFT
        fft_values = np.fft.fft(signal_data)
        power_spectrum = np.abs(fft_values[:n//2])**2
        freq_pos = freq[:n//2]
        
        return freq_pos, power_spectrum
    
    def compute_amplitude_spectrum(self, signal_data):
        """
        Вычисление амплитудного спектра (0-40 Гц)
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
            
        Returns:
        --------
        tuple
            (frequencies, amplitude_spectrum)
        """
        freq, power = self.compute_fft_spectrum(signal_data)
        
        # Ограничение диапазона 0-40 Гц
        mask = (freq >= 0) & (freq <= 40)
        freq_filtered = freq[mask]
        amplitude_spectrum = np.sqrt(power[mask])
        
        return freq_filtered, amplitude_spectrum
    
    def detect_alpha_peak(self, freq, power, alpha_range=(8, 13)):
        """
        Обнаружение альфа-пика в спектре
        
        Parameters:
        -----------
        freq : np.ndarray
            Массив частот
        power : np.ndarray
            Спектр мощности
        alpha_range : tuple
            Диапазон альфа-ритма (Гц)
            
        Returns:
        --------
        tuple
            (peak_frequency, peak_power) или (None, None)
        """
        # Определение индексов альфа-диапазона
        alpha_mask = (freq >= alpha_range[0]) & (freq <= alpha_range[1])
        
        if not np.any(alpha_mask):
            return None, None
        
        alpha_freq = freq[alpha_mask]
        alpha_power = power[alpha_mask]
        
        # Нахождение максимума в альфа-диапазоне
        if len(alpha_power) > 0:
            peak_idx = np.argmax(alpha_power)
            peak_freq = alpha_freq[peak_idx]
            peak_power = alpha_power[peak_idx]
            
            return peak_freq, peak_power
        
        return None, None
    
    def analyze_signal(self, signal_data, alpha_range=(8, 13)):
        """
        Полный Фурье-анализ сигнала
        
        Parameters:
        -----------
        signal_data : np.ndarray
            Входной сигнал
        alpha_range : tuple
            Диапазон альфа-ритма
            
        Returns:
        --------
        dict
            Словарь с результатами анализа
        """
        freq, power = self.compute_fft_spectrum(signal_data)
        alpha_freq, alpha_power = self.detect_alpha_peak(freq, power, alpha_range)
        
        # Вычисление мощности в различных диапазонах
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45)
        }
        
        band_powers = {}
        for band_name, (low, high) in bands.items():
            mask = (freq >= low) & (freq <= high)
            if np.any(mask):
                band_powers[band_name] = np.sum(power[mask])
            else:
                band_powers[band_name] = 0
        
        results = {
            'frequencies': freq,
            'power_spectrum': power,
            'alpha_frequency': alpha_freq,
            'alpha_power': alpha_power,
            'total_power': np.sum(power),
            'alpha_ratio': alpha_power / np.sum(power) if alpha_power else 0,
            'band_powers': band_powers
        }
        
        return results

