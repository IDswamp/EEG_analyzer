"""
Модуль загрузки данных ЭЭГ
"""

import pandas as pd
import numpy as np
from pathlib import Path


class EEGLoader:
    """Класс для загрузки данных ЭЭГ из CSV файлов"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация загрузчика
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def load_eeg_data(self, filepath, condition='closed'):
        """
        Загрузка данных ЭЭГ из CSV файла
        
        Parameters:
        -----------
        filepath : str
            Путь к CSV файлу
        condition : str
            Состояние ('closed' или 'open')
            
        Returns:
        --------
        pd.DataFrame
            DataFrame с данными ЭЭГ
        """
        df = pd.read_csv(filepath)
        
        # Определение каналов ЭЭГ (исключаем временные метки и триггеры)
        eeg_cols = [col for col in df.columns 
                   if col.lower() not in ['time', 'trigger', 'timestamp']]
        
        eeg_data = df[eeg_cols].copy()
        
        print(f"Загружено данных: {len(df)} отсчетов, {len(eeg_cols)} каналов")
        print(f"Состояние: {condition}")
        
        return eeg_data
    
    def load_multichannel_eeg(self, filepath, condition='closed'):
        """
        Загрузка многоканальных данных ЭЭГ
        
        Parameters:
        -----------
        filepath : str
            Путь к CSV файлу
        condition : str
            Состояние ('closed' или 'open')
            
        Returns:
        --------
        np.ndarray
            Массив данных (n_samples, n_channels)
        """
        df = self.load_eeg_data(filepath, condition)
        return df.values
    
    def get_channel_names(self, filepath):
        """
        Получение имен каналов из файла
        
        Parameters:
        -----------
        filepath : str
            Путь к CSV файлу
            
        Returns:
        --------
        list
            Список имен каналов
        """
        df = pd.read_csv(filepath, nrows=1)
        eeg_cols = [col for col in df.columns 
                   if col.lower() not in ['time', 'trigger', 'timestamp']]
        return eeg_cols

