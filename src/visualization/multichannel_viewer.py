# src/visualization/multichannel_viewer.py
"""
Модуль для визуализации всех каналов ЭЭГ
Предоставляет различные способы отображения многоканальных данных
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
import warnings
warnings.filterwarnings('ignore')

class MultichannelViewer:
    """Класс для визуализации всех каналов ЭЭГ"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация просмотрщика каналов
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
        self.colors = plt.cm.Set3(np.linspace(0, 1, 64))
        
    def plot_all_channels_overlay(self, data, channel_names, 
                                 time_window=1.0, normalize=True,
                                 alpha=0.3, linewidth=0.5):
        """
        Отображение всех каналов на одном графике (наложение)
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ (n_samples, n_channels)
        channel_names : list
            Список имен каналов
        time_window : float
            Временное окно для отображения (секунды)
        normalize : bool
            Нормализовать ли сигналы (z-score)
        alpha : float
            Прозрачность линий
        linewidth : float
            Толщина линий
            
        Returns:
        --------
        matplotlib.figure.Figure
            Объект фигуры
        """
        # Преобразование в numpy array если нужно
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        time_samples = int(time_window * self.sampling_rate)
        time_samples = min(time_samples, n_samples)
        
        # Время для оси X
        time_axis = np.arange(time_samples) / self.sampling_rate
        
        # Создание фигуры
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Нормализация если нужно
        if normalize:
            display_data = stats.zscore(data_array[:time_samples, :], axis=0)
        else:
            display_data = data_array[:time_samples, :]
        
        # Построение каждого канала
        for i in range(n_channels):
            if i < len(channel_names):
                label = channel_names[i]
            else:
                label = f'Channel {i+1}'
            
            color = self.colors[i % len(self.colors)]
            ax.plot(time_axis, display_data[:, i] + i*0.5, 
                   color=color, alpha=alpha, linewidth=linewidth,
                   label=label)
        
        # Настройки графика
        ax.set_xlabel('Время (секунды)', fontsize=12)
        ax.set_ylabel('Каналы (с вертикальным смещением)', fontsize=12)
        ax.set_title(f'Все каналы ЭЭГ (первые {time_window:.1f} секунд)', 
                    fontsize=14, fontweight='bold')
        
        # Создание легенды в отдельном окошке
        if n_channels <= 20:  # Не показываем легенду если много каналов
            ax.legend(loc='upper right', fontsize=8, ncol=2)
        
        # Добавление сетки
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Добавление нулевой линии
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        
        plt.tight_layout()
        return fig
    
    def plot_all_channels_grid(self, data, channel_names, 
                              n_rows=8, n_cols=8, time_window=1.0,
                              figsize=(20, 16)):
        """
        Отображение всех каналов в виде сетки
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ (n_samples, n_channels)
        channel_names : list
            Список имен каналов
        n_rows, n_cols : int
            Размеры сетки
        time_window : float
            Временное окно (секунды)
        figsize : tuple
            Размер фигуры
            
        Returns:
        --------
        matplotlib.figure.Figure
            Объект фигуры
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        time_samples = int(time_window * self.sampling_rate)
        time_samples = min(time_samples, n_samples)
        time_axis = np.arange(time_samples) / self.sampling_rate
        
        # Создание сетки графиков
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()
        
        # Определение общих пределов для нормализации масштаба
        min_val = np.min(data_array[:time_samples, :])
        max_val = np.max(data_array[:time_samples, :])
        
        for i in range(n_channels):
            if i < len(axes):
                ax = axes[i]
                
                # Отображение данных
                ax.plot(time_axis, data_array[:time_samples, i], 
                       color='steelblue', linewidth=1)
                
                # Настройки подграфика
                if i < len(channel_names):
                    channel_name = channel_names[i]
                else:
                    channel_name = f'Ch {i+1}'
                
                ax.set_title(channel_name, fontsize=9, pad=2)
                ax.set_xlim([0, time_window])
                ax.set_ylim([min_val - 0.1*abs(min_val), max_val + 0.1*abs(max_val)])
                
                # Убираем лишние подписи для внутренних графиков
                if i // n_cols < n_rows - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel('Время (с)', fontsize=8)
                
                if i % n_cols != 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel('Амплитуда', fontsize=8)
                
                # Добавление сетки
                ax.grid(True, alpha=0.3, linestyle=':')
        
        # Скрываем лишние подграфики
        for i in range(n_channels, len(axes)):
            axes[i].set_visible(False)
        
        fig.suptitle(f'Сетка всех каналов ЭЭГ (первые {time_window:.1f} секунд)', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig
    
    def plot_channel_groups(self, data, channel_names, 
                           channels_per_page=8, time_window=1.0,
                           page=0, figsize=(14, 10)):
        """
        Отображение каналов группами с прокруткой
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        channels_per_page : int
            Количество каналов на странице
        time_window : float
            Временное окно (секунды)
        page : int
            Номер страницы (0-based)
        figsize : tuple
            Размер фигуры
            
        Returns:
        --------
        matplotlib.figure.Figure
            Объект фигуры
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        time_samples = int(time_window * self.sampling_rate)
        time_samples = min(time_samples, n_samples)
        time_axis = np.arange(time_samples) / self.sampling_rate
        
        # Определение текущей страницы
        start_idx = page * channels_per_page
        end_idx = min(start_idx + channels_per_page, n_channels)
        
        # Создание фигуры
        fig, axes = plt.subplots(channels_per_page, 1, figsize=figsize)
        
        # Если только один канал
        if channels_per_page == 1:
            axes = [axes]
        
        # Определение общих пределов для нормализации
        current_data = data_array[:time_samples, start_idx:end_idx]
        min_val = np.min(current_data)
        max_val = np.max(current_data)
        
        for i, ax in enumerate(axes):
            channel_idx = start_idx + i
            if channel_idx < n_channels:
                # Отображение данных
                ax.plot(time_axis, data_array[:time_samples, channel_idx], 
                       color='darkblue', linewidth=1.2)
                
                # Заполнение области под кривой
                ax.fill_between(time_axis, 0, data_array[:time_samples, channel_idx],
                               alpha=0.3, color='skyblue')
                
                # Настройки подграфика
                if channel_idx < len(channel_names):
                    channel_name = channel_names[channel_idx]
                else:
                    channel_name = f'Канал {channel_idx+1}'
                
                ax.set_ylabel(f'{channel_name}\nАмплитуда', fontsize=10, 
                            rotation=0, ha='right', va='center')
                ax.set_xlim([0, time_window])
                ax.set_ylim([min_val - 0.1*abs(min_val), max_val + 0.1*abs(max_val)])
                
                # Добавление сетки
                ax.grid(True, alpha=0.3, linestyle='--')
                
                # Добавление нулевой линии
                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
                
                # Убираем подписи X для всех кроме последнего
                if i < channels_per_page - 1 and channel_idx < n_channels - 1:
                    ax.set_xticklabels([])
            else:
                ax.set_visible(False)
        
        # Общая подпись X для последнего графика
        if n_channels > 0:
            axes[-1].set_xlabel('Время (секунды)', fontsize=12)
        
        fig.suptitle(f'Каналы {start_idx+1}-{end_idx} из {n_channels} '
                    f'(первые {time_window:.1f} секунд)', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig
    
    def detect_problematic_channels(self, data, channel_names, 
                                   noise_threshold=3.0, 
                                   artifact_threshold=50.0,
                                   zero_signal_threshold=1e-6):
        """
        Обнаружение проблемных каналов
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ (n_samples, n_channels)
        channel_names : list
            Список имен каналов
        noise_threshold : float
            Порог для отношения сигнал/шум (стандартное отклонение)
        artifact_threshold : float
            Порог для обнаружения артефактов (максимальная амплитуда)
        zero_signal_threshold : float
            Порог для обнаружения нулевого сигнала
            
        Returns:
        --------
        dict
            Словарь с информацией о проблемных каналах
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        
        problematic_channels = {
            'high_noise': [],      # Высокий уровень шума
            'artifacts': [],       # Артефакты (резкие скачки)
            'zero_signal': [],     # Нулевой или почти нулевой сигнал
            'flat_signal': [],     # Плоский сигнал (малая дисперсия)
            'out_of_range': [],    # Сигнал вне диапазона
            'all_channels': []     # Все каналы с оценкой качества
        }
        
        for i in range(n_channels):
            channel_data = data_array[:, i]
            channel_name = channel_names[i] if i < len(channel_names) else f'Channel_{i+1}'
            
            # Статистика канала
            channel_mean = np.mean(channel_data)
            channel_std = np.std(channel_data)
            channel_max = np.max(np.abs(channel_data))
            channel_var = np.var(channel_data)
            
            # Оценка качества
            quality_score = 1.0  # Начальная оценка (максимум 1.0)
            issues = []
            
            # Проверка 1: Нулевой сигнал
            if channel_var < zero_signal_threshold:
                problematic_channels['zero_signal'].append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'variance': channel_var
                })
                issues.append('нулевой сигнал')
                quality_score *= 0.1
            
            # Проверка 2: Высокий уровень шума
            elif channel_std > noise_threshold * np.median([np.std(data_array[:, j]) 
                                                          for j in range(n_channels) 
                                                          if j != i]):
                problematic_channels['high_noise'].append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'std': channel_std
                })
                issues.append('высокий шум')
                quality_score *= 0.5
            
            # Проверка 3: Артефакты (резкие скачки)
            diff_signal = np.diff(channel_data)
            max_diff = np.max(np.abs(diff_signal))
            if max_diff > artifact_threshold:
                problematic_channels['artifacts'].append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'max_diff': max_diff,
                    'artifact_position': np.argmax(np.abs(diff_signal))
                })
                issues.append('артефакты')
                quality_score *= 0.3
            
            # Проверка 4: Плоский сигнал (малая дисперсия)
            elif channel_std < 0.1:  # Эмпирический порог
                problematic_channels['flat_signal'].append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'std': channel_std
                })
                issues.append('плоский сигнал')
                quality_score *= 0.7
            
            # Проверка 5: Сигнал вне диапазона
            if channel_max > 500:  # Эмпирический порог для мкВ
                problematic_channels['out_of_range'].append({
                    'channel_idx': i,
                    'channel_name': channel_name,
                    'max_amplitude': channel_max
                })
                issues.append('вне диапазона')
                quality_score *= 0.4
            
            # Сохраняем информацию о канале
            problematic_channels['all_channels'].append({
                'channel_idx': i,
                'channel_name': channel_name,
                'mean': channel_mean,
                'std': channel_std,
                'variance': channel_var,
                'max_amplitude': channel_max,
                'quality_score': quality_score,
                'issues': issues,
                'is_problematic': len(issues) > 0
            })
        
        return problematic_channels
    
    def plot_channel_quality_heatmap(self, data, channel_names, 
                                    figsize=(14, 8)):
        """
        Визуализация качества каналов в виде тепловой карты
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        figsize : tuple
            Размер фигуры
            
        Returns:
        --------
        matplotlib.figure.Figure
            Объект фигуры
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        
        # Вычисляем статистики для каждого канала
        means = np.mean(data_array, axis=0)
        stds = np.std(data_array, axis=0)
        variances = np.var(data_array, axis=0)
        max_vals = np.max(np.abs(data_array), axis=0)
        
        # Создаем DataFrame для тепловой карты
        stats_df = pd.DataFrame({
            'Среднее': means,
            'Стд. отклонение': stds,
            'Дисперсия': variances,
            'Макс. амплитуда': max_vals
        }, index=channel_names[:n_channels])
        
        # Создаем фигуру
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # 1. Средние значения
        im1 = axes[0].imshow(stats_df['Среднее'].values.reshape(1, -1), 
                            cmap='coolwarm', aspect='auto')
        axes[0].set_title('Средние значения по каналам', fontsize=12)
        axes[0].set_yticks([])
        axes[0].set_xticks(range(len(channel_names)))
        axes[0].set_xticklabels(channel_names[:n_channels], rotation=90, fontsize=8)
        plt.colorbar(im1, ax=axes[0])
        
        # 2. Стандартные отклонения
        im2 = axes[1].imshow(stats_df['Стд. отклонение'].values.reshape(1, -1), 
                            cmap='viridis', aspect='auto')
        axes[1].set_title('Стандартные отклонения', fontsize=12)
        axes[1].set_yticks([])
        axes[1].set_xticks(range(len(channel_names)))
        axes[1].set_xticklabels(channel_names[:n_channels], rotation=90, fontsize=8)
        plt.colorbar(im2, ax=axes[1])
        
        # 3. Дисперсии
        im3 = axes[2].imshow(stats_df['Дисперсия'].values.reshape(1, -1), 
                            cmap='plasma', aspect='auto')
        axes[2].set_title('Дисперсии', fontsize=12)
        axes[2].set_yticks([])
        axes[2].set_xticks(range(len(channel_names)))
        axes[2].set_xticklabels(channel_names[:n_channels], rotation=90, fontsize=8)
        plt.colorbar(im3, ax=axes[2])
        
        # 4. Максимальные амплитуды
        im4 = axes[3].imshow(stats_df['Макс. амплитуда'].values.reshape(1, -1), 
                            cmap='hot', aspect='auto')
        axes[3].set_title('Максимальные амплитуды', fontsize=12)
        axes[3].set_yticks([])
        axes[3].set_xticks(range(len(channel_names)))
        axes[3].set_xticklabels(channel_names[:n_channels], rotation=90, fontsize=8)
        plt.colorbar(im4, ax=axes[3])
        
        fig.suptitle('Статистика по каналам ЭЭГ', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig, stats_df
    
    def create_summary_report(self, data, channel_names):
        """
        Создание сводного отчета по качеству данных
        
        Parameters:
        -----------
        data : pd.DataFrame или np.ndarray
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
            
        Returns:
        --------
        dict
            Словарь с сводной статистикой
        """
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = data
        
        n_samples, n_channels = data_array.shape
        
        # Обнаружение проблемных каналов
        problematic = self.detect_problematic_channels(data_array, channel_names)
        
        # Сводная статистика
        summary = {
            'total_channels': n_channels,
            'total_samples': n_samples,
            'duration_seconds': n_samples / self.sampling_rate,
            'sampling_rate': self.sampling_rate,
            'problematic_channels': {
                'high_noise': len(problematic['high_noise']),
                'artifacts': len(problematic['artifacts']),
                'zero_signal': len(problematic['zero_signal']),
                'flat_signal': len(problematic['flat_signal']),
                'out_of_range': len(problematic['out_of_range']),
                'total': (len(problematic['high_noise']) + 
                         len(problematic['artifacts']) + 
                         len(problematic['zero_signal']) + 
                         len(problematic['flat_signal']) + 
                         len(problematic['out_of_range']))
            },
            'channel_quality': {
                'excellent': len([c for c in problematic['all_channels'] 
                                 if c['quality_score'] >= 0.9]),
                'good': len([c for c in problematic['all_channels'] 
                            if 0.7 <= c['quality_score'] < 0.9]),
                'fair': len([c for c in problematic['all_channels'] 
                            if 0.5 <= c['quality_score'] < 0.7]),
                'poor': len([c for c in problematic['all_channels'] 
                            if c['quality_score'] < 0.5])
            },
            'overall_quality_score': np.mean([c['quality_score'] 
                                             for c in problematic['all_channels']]),
            'detailed_problems': problematic
        }
        
        return summary