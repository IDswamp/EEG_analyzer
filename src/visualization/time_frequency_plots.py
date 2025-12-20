"""
Модуль визуализации временных и частотных характеристик
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram


class TimeFrequencyPlotter:
    """Класс для построения графиков временных и частотных характеристик"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация визуализатора
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def plot_eeg_signal(self, signal, condition='', save_path=None):
        """
        Построение графика фрагмента ЭЭГ (1 секунда)
        Соответствует Рисунку 1 из статьи
        
        Parameters:
        -----------
        signal : np.ndarray
            Сигнал ЭЭГ
        condition : str
            Состояние ('open' или 'closed')
        save_path : str, optional
            Путь для сохранения графика
        """
        # Берем 1 секунду данных
        n_samples = min(len(signal), int(self.sampling_rate))
        time = np.arange(n_samples) / self.sampling_rate
        
        plt.figure(figsize=(12, 4))
        plt.plot(time, signal[:n_samples])
        plt.xlabel('Время (с)', fontsize=12)
        plt.ylabel('Амплитуда (мкВ)', fontsize=12)
        plt.title(f'Фрагмент ЭЭГ: {condition} глаза', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_amplitude_spectrum(self, freq, amplitude, condition='', 
                               alpha_range=(8, 13), save_path=None):
        """
        Построение амплитудного спектра (0-40 Гц)
        Соответствует Рисунку 2 из статьи
        
        Parameters:
        -----------
        freq : np.ndarray
            Массив частот
        amplitude : np.ndarray
            Амплитудный спектр
        condition : str
            Состояние
        alpha_range : tuple
            Диапазон альфа-ритма
        save_path : str, optional
            Путь для сохранения
        """
        plt.figure(figsize=(10, 6))
        plt.plot(freq, amplitude, linewidth=2)
        plt.xlabel('Частота (Гц)', fontsize=12)
        plt.ylabel('Амплитуда', fontsize=12)
        plt.title(f'Амплитудный спектр: {condition} глаза', fontsize=14)
        plt.xlim([0, 40])
        plt.grid(True, alpha=0.3)
        
        # Выделение альфа-диапазона
        alpha_mask = (freq >= alpha_range[0]) & (freq <= alpha_range[1])
        if np.any(alpha_mask):
            plt.fill_between(freq[alpha_mask], 0, amplitude[alpha_mask], 
                           alpha=0.3, color='yellow', label='Альфа-диапазон')
        
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_spectrogram(self, signal, condition='', save_path=None):
        """
        Построение спектрограммы
        
        Parameters:
        -----------
        signal : np.ndarray
            Сигнал ЭЭГ
        condition : str
            Состояние
        save_path : str, optional
            Путь для сохранения
        """
        f, t, Sxx = spectrogram(signal[:1000], self.sampling_rate)
        
        plt.figure(figsize=(12, 6))
        plt.pcolormesh(t, f, np.log(Sxx + 1), shading='gouraud')
        plt.ylabel('Частота (Гц)', fontsize=12)
        plt.xlabel('Время (с)', fontsize=12)
        plt.title(f'Спектрограмма: {condition} глаза', fontsize=14)
        plt.colorbar(label='Логарифм мощности')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_power_distribution(self, band_powers, condition='', save_path=None):
        """
        Построение распределения мощности по диапазонам
        
        Parameters:
        -----------
        band_powers : dict
            Словарь с мощностями диапазонов
        condition : str
            Состояние
        save_path : str, optional
            Путь для сохранения
        """
        bands = list(band_powers.keys())
        powers = list(band_powers.values())
        
        plt.figure(figsize=(10, 6))
        plt.bar(bands, powers, color='steelblue', alpha=0.7)
        plt.xlabel('Частотный диапазон', fontsize=12)
        plt.ylabel('Мощность', fontsize=12)
        plt.title(f'Распределение мощности: {condition} глаза', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

