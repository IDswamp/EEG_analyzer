"""
Модуль анализа частотных смещений
"""

import numpy as np


class FrequencyShiftAnalyzer:
    """Класс для анализа частотных смещений между состояниями"""
    
    def __init__(self, normal_range=(8, 13), min_amplitude_ratio=1.5):
        """
        Инициализация анализатора
        
        Parameters:
        -----------
        normal_range : tuple
            Нормальный диапазон альфа-ритма (Гц)
        min_amplitude_ratio : float
            Минимальное отношение амплитуд (закрытые/открытые)
        """
        self.normal_range = normal_range
        self.min_amplitude_ratio = min_amplitude_ratio
    
    def compute_frequency_shift(self, closed_freq, open_freq):
        """
        Вычисление частотного смещения
        
        Parameters:
        -----------
        closed_freq : float
            Частота при закрытых глазах
        open_freq : float
            Частота при открытых глазах
            
        Returns:
        --------
        float
            Частотное смещение (Гц)
        """
        if closed_freq is None or open_freq is None:
            return None
        
        return abs(closed_freq - open_freq)
    
    def compute_amplitude_ratio(self, closed_amp, open_amp):
        """
        Вычисление отношения амплитуд
        
        Parameters:
        -----------
        closed_amp : float
            Амплитуда при закрытых глазах
        open_amp : float
            Амплитуда при открытых глазах
            
        Returns:
        --------
        float
            Отношение амплитуд (закрытые/открытые)
        """
        if closed_amp is None or open_amp is None or open_amp == 0:
            return None
        
        return closed_amp / open_amp
    
    def assess_cognitive_indicators(self, closed_results, open_results):
        """
        Оценка когнитивных показателей
        
        Parameters:
        -----------
        closed_results : dict
            Результаты анализа при закрытых глазах
        open_results : dict
            Результаты анализа при открытых глазах
            
        Returns:
        --------
        dict
            Словарь с когнитивными показателями
        """
        closed_freq = closed_results.get('alpha_frequency')
        open_freq = open_results.get('alpha_frequency')
        closed_amp = closed_results.get('alpha_amplitude')
        open_amp = open_results.get('alpha_amplitude')
        
        # Частотное смещение
        freq_shift = self.compute_frequency_shift(closed_freq, open_freq)
        
        # Отношение амплитуд
        amp_ratio = self.compute_amplitude_ratio(closed_amp, open_amp)
        
        # Оценка нормы
        deviations = []
        is_normal = True
        
        # Проверка наличия альфа-ритма
        if closed_freq is None:
            deviations.append("Отсутствие выраженного альфа-ритма при закрытых глазах")
            is_normal = False
        else:
            # Проверка частоты
            if not (self.normal_range[0] <= closed_freq <= self.normal_range[1]):
                deviations.append(
                    f"Альфа-ритм вне нормального диапазона: {closed_freq:.2f} Гц"
                )
                is_normal = False
            
            # Проверка отношения амплитуд
            if amp_ratio and amp_ratio < self.min_amplitude_ratio:
                deviations.append(
                    f"Слабое усиление альфа-ритма при закрытых глазах "
                    f"(коэффициент: {amp_ratio:.2f})"
                )
                is_normal = False
        
        indicators = {
            'frequency_shift': freq_shift,
            'amplitude_ratio': amp_ratio,
            'closed_alpha_frequency': closed_freq,
            'open_alpha_frequency': open_freq,
            'closed_alpha_amplitude': closed_amp,
            'open_alpha_amplitude': open_amp,
            'deviations': deviations,
            'is_normal': is_normal
        }
        
        return indicators

