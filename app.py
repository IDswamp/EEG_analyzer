"""
Веб-приложение для анализа ЭЭГ
Streamlit приложение для загрузки CSV файлов и анализа когнитивных показателей
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
warnings.filterwarnings('ignore')

# Импорт модулей анализа - теперь БЕЗ заглушек
try:
    from src.preprocessing import EEGLoader, SignalPreprocessor
    from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
    from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
    from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
    from src.visualization.multichannel_viewer import MultichannelViewer
    from src.utils import ConfigLoader
    MODULES_AVAILABLE = True
except ImportError as e:
    MODULES_AVAILABLE = False
    st.error(f"Ошибка импорта модулей анализа: {e}")
    st.error("Убедитесь, что все модули из папки 'src' доступны.")
    st.stop()

# Настройка страницы
st.set_page_config(
    page_title="EEG Cognitive Analysis",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/IDswamp/EEG_analyzer',
        'Report a bug': "https://github.com/IDswamp/EEG_analyzer/issues",
        'About': "# Анализ ЭЭГ для определения когнитивных показателей\nМногоканальный анализ электроэнцефалограмм"
    }
)

# CSS для научного стиля
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 600;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
        border-bottom: 3px solid #34495e;
        padding-bottom: 1rem;
        font-family: 'Georgia', serif;
    }
    .stButton>button {
        width: 100%;
        background-color: #34495e;
        color: white;
        font-weight: 500;
        border: none;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #2c3e50;
    }
    .info-box {
        padding: 1.2rem;
        border-radius: 2px;
        background-color: #f8f9fa;
        border-left: 4px solid #34495e;
        margin: 1rem 0;
        font-size: 0.95rem;
    }
    .formula-box {
        padding: 1.2rem;
        border-radius: 2px;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
    .help-section {
        padding: 1.5rem;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 2px;
        margin: 1rem 0;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #ecf0f1;
        padding-bottom: 0.5rem;
    }
    .subsection-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #34495e;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .error-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #ffeaea;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .success-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 2px;
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #2c3e50;
    }
    .channel-card {
        padding: 1rem;
        border-radius: 8px;
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .channel-card:hover {
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .plotly-toolbar {
        background-color: white;
        border: 1px solid #dee2e6;
        border-radius: 4px;
        padding: 5px;
    }
    </style>
""", unsafe_allow_html=True)


class AmplitudeAnalyzer:
    """Класс для анализа амплитудных характеристик"""
    
    def __init__(self, sampling_rate=100):
        self.sampling_rate = sampling_rate
    
    def analyze_selected_region(self, data, channel_names, start_time, end_time, normalize=True):
        """
        Анализ амплитудных характеристик в выбранном временном окне
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        start_time, end_time : float
            Начальное и конечное время выделенной области (в секундах)
        normalize : bool
            Нормализовать ли сигналы
            
        Returns:
        --------
        dict
            Результаты анализа амплитуд
        """
        # Преобразуем время в индексы
        start_idx = int(start_time * self.sampling_rate)
        end_idx = int(end_time * self.sampling_rate)
        
        # Ограничиваем индексы
        start_idx = max(0, start_idx)
        end_idx = min(len(data), end_idx)
        
        if start_idx >= end_idx:
            return None
        
        results = {
            'time_range': (start_time, end_time),
            'duration': end_time - start_time,
            'samples_count': end_idx - start_idx,
            'channels': {}
        }
        
        for channel in channel_names:
            if channel not in data.columns:
                continue
                
            # Извлекаем данные для выбранного интервала
            signal_segment = data[channel].iloc[start_idx:end_idx].values
            
            # Нормализация при необходимости
            if normalize:
                signal_segment = (signal_segment - np.mean(signal_segment)) / (np.std(signal_segment) + 1e-10)
            
            # Вычисляем амплитудные характеристики
            stats = {
                'mean': float(np.mean(signal_segment)),
                'std': float(np.std(signal_segment)),
                'max': float(np.max(signal_segment)),
                'min': float(np.min(signal_segment)),
                'range': float(np.ptp(signal_segment)),
                'rms': float(np.sqrt(np.mean(signal_segment**2))),
                'peak_to_peak': float(np.max(signal_segment) - np.min(signal_segment)),
                'skewness': float(pd.Series(signal_segment).skew()),
                'kurtosis': float(pd.Series(signal_segment).kurtosis()),
                'variance': float(np.var(signal_segment))
            }
            
            results['channels'][channel] = stats
        
        return results
    
    def create_amplitude_summary_plot(self, results, channel_names):
        """
        Создание визуализации результатов анализа амплитуд
        
        Parameters:
        -----------
        results : dict
            Результаты анализа
        channel_names : list
            Список имен каналов
            
        Returns:
        --------
        plotly.graph_objects.Figure
            График с результатами
        """
        if not results:
            return None
        
        # Подготавливаем данные для визуализации
        metrics = ['mean', 'std', 'max', 'min', 'range', 'rms']
        metrics_labels = ['Среднее', 'Стд. отклонение', 'Максимум', 'Минимум', 'Размах', 'СКЗ']
        
        # Создаем подграфики
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=metrics_labels,
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        colors = px.colors.qualitative.Set3
        
        for i, (metric, label) in enumerate(zip(metrics, metrics_labels)):
            row = i // 3 + 1
            col = i % 3 + 1
            
            values = []
            valid_channels = []
            
            for channel in channel_names:
                if channel in results['channels']:
                    values.append(results['channels'][channel][metric])
                    valid_channels.append(channel)
            
            if values:
                fig.add_trace(
                    go.Bar(
                        x=valid_channels,
                        y=values,
                        name=label,
                        marker_color=colors[i % len(colors)],
                        text=[f'{v:.3f}' for v in values],
                        textposition='auto',
                        showlegend=False
                    ),
                    row=row, col=col
                )
            
            # Настройка осей
            fig.update_xaxes(
                title_text="Каналы",
                tickangle=45,
                tickfont=dict(size=8),
                row=row, col=col
            )
            
            fig.update_yaxes(
                title_text=label,
                row=row, col=col
            )
        
        # Обновление макета
        fig.update_layout(
            title=dict(
                text=f"Амплитудные характеристики в интервале {results['time_range'][0]:.2f}-{results['time_range'][1]:.2f} с",
                x=0.5,
                font=dict(size=14)
            ),
            height=700,
            showlegend=False,
            hovermode='closest'
        )
        
        return fig


class InteractiveEEGViewer:
    """Класс для интерактивной визуализации всех каналов ЭЭГ с использованием Plotly"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация интерактивного просмотрщика
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
        
    def create_interactive_overlay(self, data, channel_names, time_window=1.0, normalize=True):
        """
        Создание интерактивного графика с наложением всех каналов
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        time_window : float
            Временное окно для отображения (секунды)
        normalize : bool
            Нормализовать ли сигналы
            
        Returns:
        --------
        plotly.graph_objects.Figure
            Интерактивная фигура Plotly
        """
        # Вычисляем количество отсчетов для отображения
        n_samples = int(time_window * self.sampling_rate)
        n_samples = min(n_samples, len(data))
        
        # Время для оси X
        time = np.arange(n_samples) / self.sampling_rate
        
        # Создаем фигуру
        fig = go.Figure()
        
        # Цветовая схема для каналов
        colors = px.colors.qualitative.Set3 + px.colors.qualitative.Set1
        
        # Добавляем каждый канал
        for i, channel in enumerate(channel_names):
            if i >= len(data.columns):
                break
                
            signal = data[channel].values[:n_samples]
            
            # Нормализация при необходимости
            if normalize:
                signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-10)
            
            # Добавляем вертикальное смещение для лучшей визуализации
            y_offset = i * 10 if normalize else i * 50
            
            fig.add_trace(go.Scatter(
                x=time,
                y=signal + y_offset,
                mode='lines',
                name=channel,
                line=dict(
                    width=1,
                    color=colors[i % len(colors)]
                ),
                opacity=0.8,
                visible=True if i < 10 else 'legendonly',  # Показываем первые 10 каналов
                hovertemplate=(
                    f"<b>{channel}</b><br>" +
                    "Время: %{x:.3f} с<br>" +
                    "Амплитуда: %{y:.2f} мкВ<br>" +
                    "<extra></extra>"
                )
            ))
        
        # Настройка макета
        fig.update_layout(
            title=dict(
                text=f"Интерактивный просмотр всех каналов ЭЭГ (первые {time_window:.1f} секунд)",
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                title="Время (секунды)",
                showgrid=True,
                gridwidth=1,
                gridcolor='LightGray',
                rangeslider=dict(
                    visible=True,
                    thickness=0.05
                ),
                rangeselector=dict(
                    buttons=list([
                        dict(count=0.1, label="0.1с", step="second", stepmode="backward"),
                        dict(count=0.5, label="0.5с", step="second", stepmode="backward"),
                        dict(count=1, label="1с", step="second", stepmode="backward"),
                        dict(count=5, label="5с", step="second", stepmode="backward"),
                        dict(step="all", label="Все данные")
                    ]),
                    bgcolor='rgba(150, 200, 250, 0.4)'
                )
            ),
            yaxis=dict(
                title="Амплитуда (мкВ) с вертикальным смещением" if not normalize else "Нормализованная амплитуда со смещением",
                showgrid=True,
                gridwidth=1,
                gridcolor='LightGray'
            ),
            hovermode='x unified',
            height=600,
            showlegend=True,
            legend=dict(
                title="Каналы",
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.02,
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='Gray',
                borderwidth=1
            ),
            margin=dict(l=50, r=150, t=50, b=50),
            plot_bgcolor='white'
        )
        
        # Добавляем кнопки для управления видимостью каналов
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="right",
                    x=0.02,
                    y=1.15,
                    showactive=True,
                    buttons=[
                        dict(
                            label="Показать все каналы",
                            method="update",
                            args=[{"visible": [True] * len(channel_names)}]
                        ),
                        dict(
                            label="Только первые 10",
                            method="update",
                            args=[{"visible": [True if i < 10 else False for i in range(len(channel_names))]}]
                        ),
                        dict(
                            label="Скрыть все",
                            method="update",
                            args=[{"visible": [False] * len(channel_names)}]
                        ),
                        dict(
                            label="Только проблемные",
                            method="update",
                            args=[{"visible": ['legendonly'] * len(channel_names)}]  # В реальности нужно определить проблемные
                        )
                    ]
                )
            ]
        )
        
        # Добавляем аннотации с инструкциями
        fig.add_annotation(
            x=0.5,
            y=-0.15,
            xref="paper",
            yref="paper",
            text="ИНСТРУКЦИЯ: Используйте колесико мыши для масштабирования, перетаскивайте для панорамирования, двойной клик для сброса",
            showarrow=False,
            font=dict(size=10, color="gray"),
            align="center"
        )
        
        return fig
    
    def create_interactive_grid(self, data, channel_names, time_window=1.0, n_rows=8, n_cols=8):
        """
        Создание интерактивной сетки графиков
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        time_window : float
            Временное окно (секунды)
        n_rows, n_cols : int
            Размеры сетки
            
        Returns:
        --------
        plotly.graph_objects.Figure
            Интерактивная фигура Plotly
        """
        # Вычисляем количество отсчетов для отображения
        n_samples = int(time_window * self.sampling_rate)
        n_samples = min(n_samples, len(data))
        time = np.arange(n_samples) / self.sampling_rate
        
        # Ограничиваем количество каналов для сетки
        n_channels = min(len(channel_names), n_rows * n_cols)
        
        # Создаем подграфики
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=channel_names[:n_channels],
            vertical_spacing=0.05,
            horizontal_spacing=0.05,
            shared_xaxes=True,
            shared_yaxes=True
        )
        
        # Добавляем данные в каждый подграфик
        for i in range(n_channels):
            row = i // n_cols + 1
            col = i % n_cols + 1
            channel = channel_names[i]
            
            signal = data[channel].values[:n_samples]
            
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=signal,
                    mode='lines',
                    line=dict(width=1, color='steelblue'),
                    showlegend=False,
                    name=channel,
                    hovertemplate=(
                        f"<b>{channel}</b><br>" +
                        "Время: %{x:.3f} с<br>" +
                        "Амплитуда: %{y:.2f} мкВ<br>" +
                        "<extra></extra>"
                    )
                ),
                row=row, col=col
            )
            
            # Настройка осей
            if row == n_rows:
                fig.update_xaxes(title_text="Время (с)", row=row, col=col)
            if col == 1:
                fig.update_yaxes(title_text="Амплитуда", row=row, col=col)
        
        # Настройка макета
        fig.update_layout(
            title=dict(
                text=f"Интерактивная сетка каналов ЭЭГ ({n_channels} каналов)",
                x=0.5,
                font=dict(size=16)
            ),
            height=1000,
            showlegend=False,
            hovermode='x unified'
        )
        
        # Обновляем заголовки подграфиков
        for i in range(n_channels):
            fig.layout.annotations[i].update(font=dict(size=9))
        
        return fig
    
    def create_interactive_heatmap(self, data, channel_names):
        """
        Создание интерактивной тепловой карты статистик каналов
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
            
        Returns:
        --------
        plotly.graph_objects.Figure
            Интерактивная фигура Plotly
        """
        # Вычисляем статистики для каждого канала
        stats_data = []
        stat_names = ['Среднее', 'Стандартное отклонение', 'Максимум', 'Минимум', 'Динамический диапазон']
        
        for channel in channel_names:
            signal = data[channel].values
            stats_data.append([
                np.mean(signal),
                np.std(signal),
                np.max(signal),
                np.min(signal),
                np.ptp(signal)  # Размах (макс - мин)
            ])
        
        stats_array = np.array(stats_data).T  # Транспонируем для правильной ориентации
        
        # Создаем тепловую карту
        fig = go.Figure(data=go.Heatmap(
            z=stats_array,
            x=channel_names,
            y=stat_names,
            colorscale='Viridis',
            colorbar=dict(title="Значение"),
            hoverongaps=False,
            hovertemplate=(
                "Канал: %{x}<br>" +
                "Статистика: %{y}<br>" +
                "Значение: %{z:.2f}<br>" +
                "<extra></extra>"
            )
        ))
        
        # Настройка макета
        fig.update_layout(
            title=dict(
                text="Интерактивная тепловая карта статистик каналов",
                x=0.5,
                font=dict(size=16)
            ),
            xaxis=dict(
                title="Каналы",
                tickangle=45,
                tickfont=dict(size=9)
            ),
            yaxis=dict(title="Статистики"),
            height=500,
            margin=dict(l=50, r=50, t=50, b=150)
        )
        
        return fig
    
    def create_interactive_scrollable(self, data, channel_names, time_window=1.0, channels_per_page=8):
        """
        Создание интерактивного прокручиваемого просмотрщика
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        time_window : float
            Временное окно (секунды)
        channels_per_page : int
            Количество каналов на странице
            
        Returns:
        --------
        plotly.graph_objects.Figure
            Интерактивная фигура Plotly
        """
        # Вычисляем количество отсчетов для отображения
        n_samples = int(time_window * self.sampling_rate)
        n_samples = min(n_samples, len(data))
        time = np.arange(n_samples) / self.sampling_rate
        
        # Создаем подграфики
        n_pages = (len(channel_names) + channels_per_page - 1) // channels_per_page
        
        fig = make_subplots(
            rows=channels_per_page, 
            cols=1,
            subplot_titles=channel_names[:channels_per_page],
            vertical_spacing=0.03,
            shared_xaxes=True,
            shared_yaxes=False
        )
        
        # Определяем общий диапазон для масштабирования
        all_signals = []
        for channel in channel_names[:channels_per_page]:
            all_signals.extend(data[channel].values[:n_samples])
        y_min, y_max = np.min(all_signals), np.max(all_signals)
        y_padding = (y_max - y_min) * 0.1
        
        # Добавляем данные в каждый подграфик
        for i in range(min(channels_per_page, len(channel_names))):
            channel = channel_names[i]
            signal = data[channel].values[:n_samples]
            
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=signal,
                    mode='lines',
                    line=dict(width=1.5, color='darkblue'),
                    fill='tozeroy',
                    fillcolor='rgba(70, 130, 180, 0.1)',
                    showlegend=False,
                    name=channel,
                    hovertemplate=(
                        f"<b>{channel}</b><br>" +
                        "Время: %{x:.3f} с<br>" +
                        "Амплитуда: %{y:.2f} мкВ<br>" +
                        "<extra></extra>"
                    )
                ),
                row=i+1, col=1
            )
            
            # Настройка осей для каждого подграфика
            fig.update_yaxes(
                range=[y_min - y_padding, y_max + y_padding],
                row=i+1, col=1,
                title_text=f"{channel}<br>Амплитуда" if i % 2 == 0 else ""
            )
            
            # Скрываем подписи X для всех кроме последнего
            if i < channels_per_page - 1:
                fig.update_xaxes(showticklabels=False, row=i+1, col=1)
        
        # Настройка макета
        fig.update_layout(
            title=dict(
                text=f"Интерактивный прокручиваемый просмотр (каналы 1-{channels_per_page})",
                x=0.5,
                font=dict(size=16)
            ),
            height=800,
            showlegend=False,
            hovermode='x unified',
            xaxis=dict(
                title="Время (секунды)",
                rangeslider=dict(visible=True)
            )
        )
        
        # Обновляем заголовки подграфиков
        for i in range(min(channels_per_page, len(channel_names))):
            fig.layout.annotations[i].update(font=dict(size=10))
        
        return fig
    
    def create_3d_surface_plot(self, data, channel_names, time_window=1.0):
        """
        Создание 3D поверхности для визуализации пространственно-временных данных
        
        Parameters:
        -----------
        data : pd.DataFrame
            Данные ЭЭГ
        channel_names : list
            Список имен каналов
        time_window : float
            Временное окно (секунды)
            
        Returns:
        --------
        plotly.graph_objects.Figure
            Интерактивная 3D фигура Plotly
        """
        # Вычисляем количество отсчетов для отображения
        n_samples = int(time_window * self.sampling_rate)
        n_samples = min(n_samples, len(data))
        n_channels = min(len(channel_names), 32)  # Ограничиваем для производительности
        
        # Создаем сетку для 3D поверхности
        time = np.arange(n_samples) / self.sampling_rate
        channels_idx = np.arange(n_channels)
        
        # Подготавливаем данные для поверхности
        Z = np.zeros((n_channels, n_samples))
        for i, channel in enumerate(channel_names[:n_channels]):
            signal = data[channel].values[:n_samples]
            # Нормализуем для лучшей визуализации
            Z[i, :] = (signal - np.mean(signal)) / (np.std(signal) + 1e-10)
        
        # Создаем 3D поверхность
        fig = go.Figure(data=[go.Surface(
            z=Z,
            x=time,
            y=channels_idx,
            colorscale='Viridis',
            contours={
                "z": {"show": True, "usecolormap": True, "highlightcolor": "limegreen", "project": {"z": True}}
            },
            hovertemplate=(
                "Время: %{x:.3f} с<br>" +
                "Канал: %{y}<br>" +
                "Амплитуда: %{z:.2f}<br>" +
                "<extra></extra>"
            )
        )])
        
        # Настройка макета
        fig.update_layout(
            title=dict(
                text="3D визуализация пространственно-временных данных ЭЭГ",
                x=0.5,
                font=dict(size=16)
            ),
            scene=dict(
                xaxis=dict(title="Время (с)"),
                yaxis=dict(
                    title="Каналы",
                    ticktext=channel_names[:n_channels],
                    tickvals=channels_idx
                ),
                zaxis=dict(title="Нормализованная амплитуда"),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            height=700,
            margin=dict(l=0, r=0, t=50, b=0)
        )
        
        return fig


class WebEEGAnalyzer:
    """Класс для веб-анализа ЭЭГ"""
    
    def __init__(self):
        """Инициализация анализатора"""
        self.sampling_rate = 100
        self.initialize_analyzers()
    
    def initialize_analyzers(self):
        """Инициализация всех анализаторов"""
        self.loader = EEGLoader(self.sampling_rate)
        self.preprocessor = SignalPreprocessor(self.sampling_rate)
        self.fourier_analyzer = FourierAnalyzer(self.sampling_rate)
        self.wavelet_analyzer = WaveletAnalyzer(self.sampling_rate)
        self.ssa_analyzer = SSAAnalyzer(window_size=100, sampling_rate=self.sampling_rate)
        
        self.alpha_analyzer = AlphaRhythmAnalyzer(
            alpha_range=(8, 13), sampling_rate=self.sampling_rate
        )
        self.component_grouper = ComponentGrouper(epsilon=0.5)
        self.freq_shift_analyzer = FrequencyShiftAnalyzer(
            normal_range=(8, 13), min_amplitude_ratio=1.5
        )
    
    def analyze_single_channel(self, open_data, closed_data, channel_idx=0):
        """
        Анализ данных ЭЭГ для одного канала
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        channel_idx : int
            Индекс канала для анализа (0-based)
            
        Returns:
        --------
        dict
            Результаты анализа
        """
        # Проверка корректности индекса канала
        if channel_idx < 0 or channel_idx >= len(open_data.columns):
            raise IndexError(f"Индекс канала {channel_idx} находится вне диапазона. "
                           f"Доступные каналы: 0-{len(open_data.columns)-1}")
        
        # Предобработка
        open_signal = self.preprocessor.preprocess_eeg(
            open_data.iloc[:, channel_idx].values
        )
        closed_signal = self.preprocessor.preprocess_eeg(
            closed_data.iloc[:, channel_idx].values
        )
        
        # Фурье-анализ
        fourier_results = {}
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            result = self.fourier_analyzer.analyze_signal(signal)
            fourier_results[condition] = result
        
        # SSA анализ
        ssa_results = {}
        n_components = 50  # Уменьшено для веб-версии
        
        for condition, signal in [('open', open_signal), ('closed', closed_signal)]:
            # SSA разложение
            elementary_components = self.ssa_analyzer.decompose(
                signal, n_components=n_components
            )
            
            # Оценка частот
            component_frequencies = self.ssa_analyzer.estimate_frequencies(
                elementary_components, method='zero_crossing', use_median=True
            )
            
            # Группировка
            grouped_components_dict = self.ssa_analyzer.group_components(
                elementary_components, component_frequencies, epsilon=0.5
            )
            
            # Суммирование групп
            grouped_components = {}
            group_frequencies = {}
            for group_id, indices in grouped_components_dict.items():
                summed = self.ssa_analyzer.sum_grouped_components(
                    elementary_components, indices
                )
                grouped_components[group_id] = summed
                group_freqs = [component_frequencies[i] for i in indices 
                              if component_frequencies[i] is not None]
                group_frequencies[group_id] = np.mean(group_freqs) if group_freqs else None
            
            # Альфа-ритм
            alpha_result = self.alpha_analyzer.detect_alpha_peak_ssa(
                elementary_components, component_frequencies,
                grouped_components, group_frequencies
            )
            
            ssa_results[condition] = {
                'elementary_components': elementary_components[:20],  # Первые 20 для визуализации
                'component_frequencies': component_frequencies,
                'alpha_frequency': alpha_result['alpha_frequency'],
                'alpha_amplitude': alpha_result['alpha_amplitude'],
                'singular_values': self.ssa_analyzer.singular_values
            }
        
        # Когнитивные показатели
        cognitive_indicators = self.freq_shift_analyzer.assess_cognitive_indicators(
            ssa_results['closed'], ssa_results['open']
        )
        
        # Сравнение методов
        comparison = self._compare_methods(fourier_results, ssa_results)
        
        return {
            'fourier': fourier_results,
            'ssa': ssa_results,
            'cognitive_indicators': cognitive_indicators,
            'comparison': comparison,
            'open_signal': open_signal,
            'closed_signal': closed_signal,
            'sampling_rate': self.sampling_rate,
            'selected_channel': channel_idx,
            'channel_name': open_data.columns[channel_idx] if channel_idx < len(open_data.columns) else f"Channel_{channel_idx}"
        }
    
    def analyze_channels_range(self, open_data, closed_data, start_channel=0, end_channel=None):
        """
        Анализ диапазона каналов ЭЭГ
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        start_channel : int
            Начальный канал (включительно, 0-based)
        end_channel : int, optional
            Конечный канал (не включается, 0-based). Если None, то до конца
            
        Returns:
        --------
        dict
            Результаты анализа всех каналов в диапазоне
        """
        if end_channel is None:
            end_channel = min(len(open_data.columns), len(closed_data.columns))
        
        # Проверка корректности диапазона
        if start_channel < 0 or start_channel >= len(open_data.columns):
            raise IndexError(f"Начальный канал {start_channel} находится вне диапазона. "
                           f"Доступные каналы: 0-{len(open_data.columns)-1}")
        
        if end_channel <= start_channel:
            raise ValueError(f"Конечный канал ({end_channel}) должен быть больше начального ({start_channel})")
        
        if end_channel > len(open_data.columns):
            end_channel = len(open_data.columns)
        
        results_by_channel = []
        summary_stats = {
            'channels': [],
            'open_frequencies': [],
            'closed_frequencies': [],
            'frequency_shifts': [],
            'amplitude_ratios': [],
            'is_normal': [],
            'channel_names': [],
            'original_indices': []  # Сохраняем оригинальные индексы
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        total_channels = end_channel - start_channel
        
        for i in range(start_channel, end_channel):
            channel_idx = i
            channel_name = open_data.columns[i] if i < len(open_data.columns) else f"Channel_{i}"
            
            current_progress = (i - start_channel + 1) / total_channels
            status_text.text(f"Анализ канала {i+1-start_channel}/{total_channels}: {channel_name} (исходный индекс: {i+1})")
            
            try:
                # Анализ одного канала
                result = self.analyze_single_channel(open_data, closed_data, channel_idx)
                
                # Сохраняем результаты
                results_by_channel.append({
                    'channel_idx': channel_idx,
                    'channel_name': channel_name,
                    'result': result
                })
                
                # Собираем статистику
                summary_stats['channels'].append(channel_idx)
                summary_stats['channel_names'].append(channel_name)
                summary_stats['original_indices'].append(i + 1)  # 1-based индекс для пользователя
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                if open_freq is not None:
                    summary_stats['open_frequencies'].append(open_freq)
                if closed_freq is not None:
                    summary_stats['closed_frequencies'].append(closed_freq)
                if freq_shift is not None:
                    summary_stats['frequency_shifts'].append(freq_shift)
                if amp_ratio is not None:
                    summary_stats['amplitude_ratios'].append(amp_ratio)
                
                summary_stats['is_normal'].append(is_normal)
                
            except Exception as e:
                st.warning(f"Ошибка при анализе канала {i+1} ({channel_name}): {str(e)}")
                results_by_channel.append({
                    'channel_idx': channel_idx,
                    'channel_name': channel_name,
                    'error': str(e)
                })
                summary_stats['original_indices'].append(i + 1)
            
            progress_bar.progress(current_progress)
        
        progress_bar.empty()
        status_text.empty()
        
        # Рассчитываем общую статистику
        overall_stats = self._calculate_overall_statistics(summary_stats)
        
        return {
            'results_by_channel': results_by_channel,
            'summary_stats': summary_stats,
            'overall_stats': overall_stats,
            'total_channels_analyzed': total_channels,
            'successful_channels': len([r for r in results_by_channel if 'result' in r]),
            'start_channel': start_channel,
            'end_channel': end_channel
        }
    
    def _calculate_overall_statistics(self, summary_stats):
        """Расчет общей статистики по всем каналам"""
        stats = {}
        
        # Статистика по частотам
        if summary_stats['open_frequencies']:
            stats['open_freq_mean'] = np.mean(summary_stats['open_frequencies'])
            stats['open_freq_std'] = np.std(summary_stats['open_frequencies'])
            stats['open_freq_min'] = np.min(summary_stats['open_frequencies'])
            stats['open_freq_max'] = np.max(summary_stats['open_frequencies'])
            stats['open_freq_median'] = np.median(summary_stats['open_frequencies'])
        
        if summary_stats['closed_frequencies']:
            stats['closed_freq_mean'] = np.mean(summary_stats['closed_frequencies'])
            stats['closed_freq_std'] = np.std(summary_stats['closed_frequencies'])
            stats['closed_freq_min'] = np.min(summary_stats['closed_frequencies'])
            stats['closed_freq_max'] = np.max(summary_stats['closed_frequencies'])
            stats['closed_freq_median'] = np.median(summary_stats['closed_frequencies'])
        
        # Статистика по смещениям
        if summary_stats['frequency_shifts']:
            stats['freq_shift_mean'] = np.mean(summary_stats['frequency_shifts'])
            stats['freq_shift_std'] = np.std(summary_stats['frequency_shifts'])
            stats['freq_shift_min'] = np.min(summary_stats['frequency_shifts'])
            stats['freq_shift_max'] = np.max(summary_stats['frequency_shifts'])
        
        # Статистика по амплитудам
        if summary_stats['amplitude_ratios']:
            stats['amp_ratio_mean'] = np.mean(summary_stats['amplitude_ratios'])
            stats['amp_ratio_std'] = np.std(summary_stats['amplitude_ratios'])
            stats['amp_ratio_min'] = np.min(summary_stats['amplitude_ratios'])
            stats['amp_ratio_max'] = np.max(summary_stats['amplitude_ratios'])
        
        # Статистика по нормальности
        if summary_stats['is_normal']:
            stats['normal_count'] = np.sum(summary_stats['is_normal'])
            stats['abnormal_count'] = len(summary_stats['is_normal']) - stats['normal_count']
            stats['normal_percentage'] = (stats['normal_count'] / len(summary_stats['is_normal'])) * 100
        
        return stats
    
    def _compare_methods(self, fourier_results, ssa_results):
        """Сравнение методов"""
        fourier_shift = None
        if (fourier_results['open']['alpha_frequency'] and 
            fourier_results['closed']['alpha_frequency']):
            fourier_shift = abs(
                fourier_results['closed']['alpha_frequency'] - 
                fourier_results['open']['alpha_frequency']
            )
        
        ssa_shift = None
        if (ssa_results['open']['alpha_frequency'] and 
            ssa_results['closed']['alpha_frequency']):
            ssa_shift = abs(
                ssa_results['closed']['alpha_frequency'] - 
                ssa_results['open']['alpha_frequency']
            )
        
        comparison = {
            'frequency_shift': {'fourier': fourier_shift, 'ssa': ssa_shift},
            'more_accurate': 'ssa' if (ssa_shift and fourier_shift and ssa_shift < fourier_shift) else 'fourier'
        }
        
        return comparison


def show_help_section():
    """Отображение раздела справки с теоретическими данными"""
    st.markdown('<div class="section-title">Теоретическая справка</div>', unsafe_allow_html=True)
    
    # Создаем вкладки для разных разделов справки
    help_tab1, help_tab2, help_tab3, help_tab4, help_tab5 = st.tabs([
        "Электроэнцефалография",
        "Методология анализа",
        "Математические формулы",
        "Методы обработки сигналов",
        "Интерпретация результатов"
    ])
    
    with help_tab1:
        st.markdown("""
        ### Электроэнцефалография (ЭЭГ)
        
        **Электроэнцефалография (ЭЭГ)** — это метод регистрации электрической активности головного мозга 
        с помощью электродов, размещенных на поверхности головы.
        
        #### Основные характеристики:
        
        - **Частота дискретизации**: обычно 100-1000 Гц
        - **Разрешение**: микровольты (мкВ)
        - **Количество каналов**: от 1 до 256
        - **Временное разрешение**: миллисекунды
        
        #### Частотные диапазоны ЭЭГ:
        
        | Диапазон | Частота (Гц) | Характеристика |
        |----------|--------------|----------------|
        | Дельта (δ) | 0.5 - 4 | Глубокий сон, патология |
        | Тета (θ) | 4 - 8 | Сонливость, медитация |
        | **Альфа (α)** | **8 - 13** | **Расслабленное бодрствование, закрытые глаза** |
        | Бета (β) | 13 - 30 | Активное мышление, концентрация |
        | Гамма (γ) | 30 - 100 | Когнитивная обработка, связь между областями |
        
        #### Альфа-ритм
        
        **Альфа-ритм** — это доминирующий ритм ЭЭГ в состоянии расслабленного бодрствования с закрытыми глазами.
        
        - **Частота**: 8-13 Гц (обычно 9-11 Гц)
        - **Амплитуда**: 20-60 мкВ
        - **Локализация**: затылочная и теменная области
        - **Усиление**: при закрытых глазах
        - **Ослабление**: при открывании глаз, умственной активности
        
        #### Клиническое значение
        
        Анализ альфа-ритма используется для:
        - Оценки функционального состояния мозга
        - Диагностики неврологических расстройств
        - Исследования когнитивных процессов
        - Мониторинга эффективности лечения
        """)
    
    with help_tab2:
        st.markdown("""
        ### Методология анализа ЭЭГ
        
        Наша система использует комбинированный подход для точного определения когнитивных показателей:
        
        #### 1. Предобработка сигнала
        
        **Этапы предобработки:**
        
        1. **Удаление линейного тренда** — устранение медленных дрейфов
        2. **Подавление сетевой помехи** — фильтрация 50 Гц (60 Гц в США)
        3. **Полосовая фильтрация** — выделение диапазона 1-40 Гц
        4. **Нормализация** — приведение к единому масштабу
        
        #### 2. Сингулярный спектральный анализ (SSA)
        
        **SSA** — это метод разложение временного ряда на элементарные компоненты без предположений 
        о периодичности сигнала.
        
        **Преимущества SSA:**
        - Точная оценка частоты без привязки к сетке частот
        - Разделение сигнала на информативные компоненты
        - Устойчивость к шуму
        - Адаптивность к нестационарным сигналам
        
        #### 3. Преобразование Фурье (DFT)
        
        **Дискретное преобразование Фурье** — классический метод спектрального анализа.
        
        **Характеристики:**
        - Быстрое вычисление (FFT алгоритм)
        - Четкое разделение частотных компонентов
        - Ограничение: привязка к сетке частот
        
        #### 4. Вейвлет-анализ
        
        **Вейвлет-преобразование** — анализ временно-частотных характеристик сигнала.
        
        **Применение:**
        - Определение локализации частотных компонентов во времени
        - Анализ нестационарных процессов
        - Выделение кратковременных событий
        
        #### 5. Определение когнитивных показателей
        
        **Ключевые показатели:**
        
        - **Частота альфа-пика** — доминирующая частота в альфа-диапазоне
        - **Амплитуда альфа-ритма** — мощность сигнала (стандартное отклонение)
        - **Частотное смещение** — разница частот между состояниями
        - **Отношение амплитуд** — усиление при закрытых глазах
        
        #### 6. Многоканальный анализ
        
        **Полный анализ всех каналов позволяет:**
        - Оценить пространственное распределение альфа-ритма
        - Выявить асимметрию между полушариями мозга
        - Определить доминирующие области альфа-активности
        - Получить более надежные статистические данные
        """)
    
    with help_tab3:
        st.markdown(r"""
        ### Математические формулы
        
        #### 1. Дискретное преобразование Фурье (DFT)
        
        Преобразование сигнала из временной области в частотную:
        
        $$
        X(k) = \sum_{n=0}^{N-1} x(n) e^{-j2\pi kn/N}
        $$
        
        где:
        - $x(n)$ — дискретный сигнал
        - $N$ — количество отсчетов
        - $k$ — индекс частоты
        - $X(k)$ — комплексный спектр
        
        **Спектр мощности:**
        
        $$
        P(k) = |X(k)|^2
        $$
        
        **Частота:**
        
        $$
        f_k = \frac{k \cdot f_s}{N}
        $$
        
        где $f_s$ — частота дискретизации.
        
        ---
        
        #### 2. Сингулярный спектральный анализ (SSA)
        
        **Шаг 1: Вложение (Embedding)**
        
        Построение траекторной матрицы $X$ размером $L \times K$:
        
        $$
        X = \begin{bmatrix}
        x_1 & x_2 & \cdots & x_K \\
        x_2 & x_3 & \cdots & x_{K+1} \\
        \vdots & \vdots & \ddots & \vdots \\
        x_L & x_{L+1} & \cdots & x_N
        \end{bmatrix}
        $$
        
        где $K = N - L + 1$, $L$ — размер окна.
        
        **Шаг 2: SVD разложение**
        
        $$
        X = U \Sigma V^T
        $$
        
        где:
        - $U$ — левые сингулярные векторы ($L \times L$)
        - $\Sigma$ — диагональная матрица сингулярных значений
        - $V$ — правые сингулярные векторы ($K \times K$)
        
        **Шаг 3: Элементарные компоненты**
        
        $$
        X_i = \sigma_i \mathbf{u}_i \mathbf{v}_i^T
        $$
        
        где $\sigma_i$ — $i$-е сингулярное значение.
        
        **Шаг 4: Восстановление (Hankelization)**
        
        Диагональное усреднение для восстановления сигнала:
        
        $$
        \tilde{x}_j = \frac{1}{w_j} \sum_{i+l=j+1} X_{i,l}
        $$
        
        где $w_j$ — количество элементов на диагонали $j$.
        
        ---
        
        #### 3. Статистика многоканального анализа
        
        **Средняя частота по каналам:**
        
        $$
        \bar{f} = \frac{1}{N} \sum_{i=1}^{N} f_i
        $$
        
        **Стандартное отклонение:**
        
        $$
        \sigma_f = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (f_i - \bar{f})^2}
        $$
        
        **Коэффициент вариации:**
        
        $$
        CV = \frac{\sigma_f}{\bar{f}} \times 100\%
        $$
        
        **Процент нормальных каналов:**
        
        $$
        P_{norm} = \frac{N_{norm}}{N_{total}} \times 100\%
        $$
        """)
    
    with help_tab4:
        st.markdown(r"""
        ### Методы обработки сигналов
        
        #### 1. Фильтрация Баттерворта
        
        **Полосовой фильтр:**
        
        Передаточная функция фильтра Баттерворта $n$-го порядка:
        
        $$
        H(s) = \frac{1}{1 + (s/s_c)^{2n}}
        $$
        
        где $s_c$ — частота среза.
        
        **Нормализованные частоты:**
        
        $$
        f_{norm} = \frac{f}{f_s/2}
        $$
        
        где $f_s$ — частота дискретизации.
        
        ---
        
        #### 2. Удаление тренда
        
        **Линейный тренд:**
        
        $$
        y = ax + b
        $$
        
        Удаление:
        
        $$
        x_{detrended} = x - (ax + b)
        $$
        
        ---
        
        #### 3. Нормализация (Z-score)
        
        $$
        z = \frac{x - \mu}{\sigma}
        $$
        
        где:
        - $\mu$ — среднее значение
        - $\sigma$ — стандартное отклонение
        
        ---
        
        #### 4. Вейвлет Морле
        
        **Вейвлет Морле:**
        
        $$
        \psi(t) = e^{j\omega_0 t} e^{-t^2/2}
        $$
        
        **Вейвлет-преобразование:**
        
        $$
        W(a, b) = \frac{1}{\sqrt{a}} \int_{-\infty}^{\infty} x(t) \psi^*\left(\frac{t-b}{a}\right) dt
        $$
        
        где:
        - $a$ — масштаб (соответствует частоте)
        - $b$ — сдвиг (соответствует времени)
        - $\omega_0$ — центральная частота
        """)
    
    with help_tab5:
        st.markdown("""
        ### Интерпретация результатов
        
        #### Нормальные показатели альфа-ритма
        
        | Параметр | Нормальное значение |
        |----------|---------------------|
        | Частота (закрытые глаза) | 8-13 Гц |
        | Частота (открытые глаза) | 8-13 Гц (снижение на 1-2 Гц) |
        | Амплитуда (закрытые) | 20-60 мкВ |
        | Отношение амплитуд | > 1.5x |
        
        ---
        
        #### Критерии оценки
        
        **Норма для одного канала:**
        - Выраженный альфа-ритм при закрытых глазах
        - Частота в диапазоне 8-13 Гц
        - Усиление амплитуды при закрытых глазах > 1.5x
        - Частотное смещение < 2 Гц
        
        **Норма для многоканального анализа:**
        - >70% каналов показывают нормальные результаты
        - Низкая вариабельность между каналами (CV < 20%)
        - Согласованность частот между симметричными каналами
        
        ---
        
        #### Пространственная интерпретация
        
        **Затылочные каналы (O1, O2, Oz):**
        - Ожидается наиболее выраженный альфа-ритм
        - Высокие амплитуды (30-60 мкВ)
        
        **Теменные каналы (P3, P4, Pz):**
        - Умеренный альфа-ритм
        - Средние амплитуды (20-40 мкВ)
        
        **Лобные каналы (F3, F4, Fz):**
        - Слабый альфа-ритм
        - Низкие амплитуды (10-30 мкВ)
        
        ---
        
        #### Клиническая интерпретация многоканальных данных
        
        **Очаговая патология:**
        - Отклонения только в отдельных каналах
        - Асимметрия между полушариями > 2 Гц
        
        **Диффузная патология:**
        - Отклонения во многих каналах
        - Низкая согласованность между каналами
        
        **Нормальная картина:**
        - Высокая согласованность между каналами
        - Плавное градиентное распределение амплитуд
        - Симметрия между левым и правым полушариями
        """)

def show_interactive_viewer():
    """Интерфейс для интерактивного просмотра всех каналов ЭЭГ"""
    
    st.markdown('<h1 class="main-header">Интерактивный просмотр всех каналов ЭЭГ</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>Возможности интерактивного просмотрщика:</h3>
    <ul style="line-height: 1.8;">
        <li><strong>Приближение и отдаление</strong> с помощью колесика мыши или жестов на тачпаде</li>
        <li><strong>Панорамирование</strong> перетаскиванием графика</li>
        <li><strong>Выделение областей</strong> для детального изучения</li>
        <li><strong>Включение/выключение каналов</strong> в легенде</li>
        <li><strong>Подсказки при наведении</strong> с детальной информацией</li>
        <li><strong>Сохранение текущего вида</strong> в различные форматы</li>
        <li><strong>Сравнение сигналов</strong> в реальном времени</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Инициализация session state для сохранения выбора каналов
    if 'selected_channels_analysis' not in st.session_state:
        st.session_state.selected_channels_analysis = []
    if 'spectral_channel_selected' not in st.session_state:
        st.session_state.spectral_channel_selected = None
    
    # Боковая панель для настроек
    with st.sidebar:
        st.markdown("### Настройки просмотра")
        
        # Загрузка файла
        uploaded_file = st.file_uploader(
            "Загрузите CSV файл с данными ЭЭГ", 
            type=['csv'],
            help="Файл должен содержать данные ЭЭГ по каналам в колонках",
            key="interactive_viewer"
        )
        
        if uploaded_file:
            try:
                # Чтение данных
                data = pd.read_csv(uploaded_file)
                channel_names = list(data.columns)
                
                st.success(f"Файл загружен: {len(data)} отсчетов, {len(channel_names)} каналов")
                
                # Настройки отображения
                st.markdown("---")
                st.markdown("#### Параметры визуализации")
                
                view_mode = st.selectbox(
                    "Режим отображения",
                    ["Интерактивное наложение каналов", 
                     "Интерактивная сетка каналов", 
                     "Интерактивная тепловая карта",
                     "Интерактивный прокручиваемый вид",
                     "3D визуализация поверхности"],
                    key="interactive_view_mode"
                )
                
                if view_mode in ["Интерактивное наложение каналов", "Интерактивный прокручиваемый вид"]:
                    # Увеличиваем максимальное время до 60 секунд или до всей длины сигнала
                    max_time = min(60.0, len(data) / 100)  # Предполагаем частоту 100 Гц
                    time_window = st.slider(
                        "Временное окно (секунды)",
                        min_value=0.1, 
                        max_value=max_time, 
                        value=min(1.0, max_time), 
                        step=0.1,
                        help=f"Количество секунд данных для отображения (максимум {max_time:.1f} с)",
                        key="interactive_time_window"
                    )
                
                if view_mode == "Интерактивное наложение каналов":
                    normalize = st.checkbox("Нормализовать сигналы", value=True, key="interactive_normalize")
                else:
                    normalize = False
                
                if view_mode == "Интерактивная сетка каналов":
                    grid_size = st.selectbox(
                        "Размер сетки",
                        ["4x4 (16 каналов)", "6x6 (36 каналов)", "8x8 (64 каналов)"],
                        key="grid_size"
                    )
                
                if view_mode == "Интерактивный прокручиваемый вид":
                    channels_per_page = st.slider(
                        "Каналов на странице",
                        min_value=4,
                        max_value=16,
                        value=8,
                        step=2,
                        key="interactive_channels_per_page"
                    )
                
                st.markdown("---")
                st.markdown("#### Инструменты анализа")
                
                enable_tools = st.checkbox(
                    "Включить расширенные инструменты анализа", 
                    value=True,
                    key="enable_tools"
                )
                
                if enable_tools:
                    st.info("Используйте панель инструментов на графике для:")
                    st.write("- Измерения расстояний")
                    st.write("- Выделения областей")
                    st.write("- Сравнения каналов")
                
                st.markdown("---")
                st.markdown("#### Экспорт данных")
                
                # Выбор форматов для экспорта
                export_formats = st.multiselect(
                    "Выберите форматы для экспорта",
                    ["PNG", "SVG", "PDF", "HTML", "CSV", "JSON"],
                    default=["PNG"],
                    key="export_formats"
                )
                
                # Кнопка экспорта
                if st.button("Выполнить экспорт", key="export_button", use_container_width=True):
                    if export_formats:
                        st.session_state.do_export = True
                        st.session_state.export_formats = export_formats
                    else:
                        st.warning("Выберите хотя бы один формат для экспорта")
                
                # Инициализация флага экспорта
                if 'do_export' not in st.session_state:
                    st.session_state.do_export = False
                
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
                return
    
    # Основная область
    if uploaded_file:
        try:
            # Создание интерактивного просмотрщика
            viewer = InteractiveEEGViewer(sampling_rate=100)
            
            # Вкладки для различных представлений
            tab1, tab2, tab3 = st.tabs(["Интерактивная визуализация", "Инструменты анализа", "Экспорт и отчет"])
            
            with tab1:
                st.markdown('<div class="section-title">Интерактивная визуализация данных ЭЭГ</div>', 
                          unsafe_allow_html=True)
                
                # Создание визуализации в зависимости от выбранного режима
                if view_mode == "Интерактивное наложение каналов":
                    fig = viewer.create_interactive_overlay(
                        data, channel_names, time_window, normalize
                    )
                    
                    # Отображение интерактивного графика
                    st.plotly_chart(
                        fig, 
                        use_container_width=True,
                        config={
                            'displayModeBar': True,
                            'modeBarButtonsToAdd': [
                                'drawline',
                                'drawopenpath',
                                'drawclosedpath',
                                'drawcircle',
                                'drawrect',
                                'eraseshape'
                            ],
                            'scrollZoom': True,
                            'displaylogo': False,
                            'toImageButtonOptions': {
                                'format': 'png',
                                'filename': 'eeg_interactive_plot',
                                'height': 600,
                                'width': 1200,
                                'scale': 2
                            }
                        }
                    )
                    
                    # Информация о взаимодействии
                    with st.expander("Инструкция по использованию интерактивного графика"):
                        st.markdown("""
                        **Основные возможности:**
                        
                        1. **Приближение/отдаление:**
                           - Используйте колесико мыши
                           - На мобильных устройствах: жесты щипком
                           - Или используйте инструменты на панели
                        
                        2. **Панорамирование:**
                           - Зажмите левую кнопку мыши и перемещайте график
                           - На мобильных: перетаскивание пальцем
                        
                        3. **Выделение областей:**
                           - Нажмите на иконку "Выделение прямоугольной области" на панели инструментов
                           - Выделите интересующую область на графике
                        
                        4. **Управление каналами:**
                           - Щелкните по названию канала в легенде, чтобы скрыть/показать
                           - Используйте кнопки над графиком для группового управления
                        
                        5. **Подсказки:**
                           - Наведите курсор на линию, чтобы увидеть детали
                           - В режиме "x unified" подсказки показываются для всех каналов одновременно
                        
                        6. **Сброс вида:**
                           - Двойной щелчок для сброса масштаба
                           - Или используйте кнопку "Сбросить оси" на панели инструментов
                        """)
                    
                elif view_mode == "Интерактивная сетка каналов":
                    # Определяем размер сетки
                    if grid_size == "4x4 (16 каналов)":
                        n_rows, n_cols = 4, 4
                    elif grid_size == "6x6 (36 каналов)":
                        n_rows, n_cols = 6, 6
                    else:  # 8x8 (64 каналов)
                        n_rows, n_cols = 8, 8
                    
                    fig = viewer.create_interactive_grid(
                        data, channel_names, 
                        time_window=1.0,
                        n_rows=n_rows, n_cols=n_cols
                    )
                    
                    # Отображение интерактивного графика
                    st.plotly_chart(
                        fig, 
                        use_container_width=True,
                        config={
                            'displayModeBar': True,
                            'scrollZoom': True,
                            'displaylogo': False
                        }
                    )
                    
                elif view_mode == "Интерактивная тепловая карта":
                    fig = viewer.create_interactive_heatmap(data, channel_names)
                    
                    # Отображение интерактивного графика
                    st.plotly_chart(
                        fig, 
                        use_container_width=True,
                        config={
                            'displayModeBar': True,
                            'scrollZoom': True,
                            'displaylogo': False
                        }
                    )
                    
                elif view_mode == "Интерактивный прокручиваемый вид":
                    fig = viewer.create_interactive_scrollable(
                        data, channel_names, 
                        time_window=time_window,
                        channels_per_page=channels_per_page
                    )
                    
                    # Отображение интерактивного графика
                    st.plotly_chart(
                        fig, 
                        use_container_width=True,
                        config={
                            'displayModeBar': True,
                            'scrollZoom': True,
                            'displaylogo': False
                        }
                    )
                    
                elif view_mode == "3D визуализация поверхности":
                    fig = viewer.create_3d_surface_plot(data, channel_names, time_window=1.0)
                    
                    # Отображение интерактивного графика
                    st.plotly_chart(
                        fig, 
                        use_container_width=True,
                        config={
                            'displayModeBar': True,
                            'scrollZoom': True,
                            'displaylogo': False
                        }
                    )
                
                # Статистика данных
                with st.expander("Статистика загруженных данных"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Общая информация:**")
                        st.write(f"- Количество отсчетов: {len(data):,}")
                        st.write(f"- Количество каналов: {len(channel_names)}")
                        st.write(f"- Частота дискретизации: 100 Гц")
                        st.write(f"- Длительность: {len(data)/100:.1f} секунд")
                        
                        # Основные статистики
                        st.markdown("**Основные статистики:**")
                        if len(data) > 0:
                            desc = data.describe()
                            st.write(f"- Минимальное значение: {desc.iloc[3].min():.2f}")
                            st.write(f"- Максимальное значение: {desc.iloc[7].max():.2f}")
                            st.write(f"- Среднее значение: {desc.iloc[1].mean():.2f}")
                            st.write(f"- Стандартное отклонение: {desc.iloc[2].mean():.2f}")
                    
                    with col2:
                        st.markdown("**Первые 10 каналов:**")
                        for i, name in enumerate(channel_names[:10]):
                            st.write(f"{i+1}. {name}")
                        
                        if len(channel_names) > 10:
                            st.write(f"... и еще {len(channel_names) - 10} каналов")
                        
                        # Предпросмотр данных
                        st.markdown("**Предпросмотр данных:**")
                        st.dataframe(data.head(5), use_container_width=True)
            
            with tab2:
                st.markdown('<div class="section-title">Инструменты анализа данных</div>', 
                          unsafe_allow_html=True)
                
                if enable_tools:
                    # Инструменты для анализа
                    st.markdown("### Интерактивные инструменты анализа")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        if st.button("Анализ амплитудных характеристик", use_container_width=True, 
                                   key="amplitude_analysis"):
                            # Устанавливаем флаг, что нужно показать анализ амплитуд
                            st.session_state.show_amplitude_analysis = True
                        
                        # Показываем анализ амплитуд только если была нажата кнопка
                        if st.session_state.get('show_amplitude_analysis', False):
                            st.markdown("### Анализ амплитудных характеристик")
                            
                            # Создаем анализатор амплитуд
                            amplitude_analyzer = AmplitudeAnalyzer(sampling_rate=100)
                            
                            # Выбор временного интервала
                            max_time = len(data) / 100
                            time_range = st.slider(
                                "Выберите временной интервал (секунды)",
                                min_value=0.0,
                                max_value=float(max_time),
                                value=(0.0, min(2.0, max_time)),
                                step=0.1,
                                key="amplitude_time_range"
                            )
                            
                            # Выбор каналов для анализа
                            selected_channels = st.multiselect(
                                "Выберите каналы для анализа",
                                channel_names,
                                default=channel_names[:10] if len(channel_names) > 10 else channel_names,
                                key="amplitude_channels_select"
                            )
                            
                            if st.button("Выполнить анализ амплитуд", key="run_amplitude_analysis"):
                                with st.spinner("Выполняется анализ амплитуд..."):
                                    # Анализ выбранного интервала
                                    results = amplitude_analyzer.analyze_selected_region(
                                        data, selected_channels, time_range[0], time_range[1], normalize=True
                                    )
                                    
                                    if results:
                                        # Визуализация результатов
                                        st.markdown(f"#### Амплитудные характеристики в интервале {time_range[0]:.2f}-{time_range[1]:.2f} с")
                                        
                                        fig_amplitude = amplitude_analyzer.create_amplitude_summary_plot(
                                            results, selected_channels
                                        )
                                        
                                        if fig_amplitude:
                                            st.plotly_chart(fig_amplitude, use_container_width=True)
                                        
                                        # Таблица с детальной статистикой
                                        st.markdown("#### Детальная статистика по каналам")
                                        
                                        # Создаем DataFrame для отображения
                                        stats_data = []
                                        for channel in selected_channels:
                                            if channel in results['channels']:
                                                stats = results['channels'][channel]
                                                stats_data.append({
                                                    'Канал': channel,
                                                    'Среднее': f"{stats['mean']:.4f}",
                                                    'Стд. отклонение': f"{stats['std']:.4f}",
                                                    'Максимум': f"{stats['max']:.4f}",
                                                    'Минимум': f"{stats['min']:.4f}",
                                                    'Размах': f"{stats['range']:.4f}",
                                                    'СКЗ (RMS)': f"{stats['rms']:.4f}",
                                                    'Асимметрия': f"{stats['skewness']:.4f}",
                                                    'Эксцесс': f"{stats['kurtosis']:.4f}",
                                                    'Дисперсия': f"{stats['variance']:.4f}"
                                                })
                                        
                                        if stats_data:
                                            df_stats = pd.DataFrame(stats_data)
                                            st.dataframe(df_stats, use_container_width=True)
                                            
                                            # Экспорт результатов
                                            csv_stats = df_stats.to_csv(index=False).encode('utf-8')
                                            st.download_button(
                                                label="Скачать статистику как CSV",
                                                data=csv_stats,
                                                file_name="amplitude_statistics.csv",
                                                mime="text/csv",
                                                key="download_amplitude_stats"
                                            )
                                    else:
                                        st.error("Не удалось выполнить анализ. Проверьте выбранный временной интервал.")
                    
                    with col2:
                        if st.button("Сравнение выбранных каналов", use_container_width=True,
                                   key="compare_channels_button"):
                            # Устанавливаем флаг, что нужно показать выбор каналов
                            st.session_state.show_channel_comparison = True
                        
                        # Показываем выбор каналов только если была нажата кнопка
                        if st.session_state.get('show_channel_comparison', False):
                            # Используем сохраненные выбранные каналы или инициализируем
                            if 'selected_channels_analysis' not in st.session_state:
                                st.session_state.selected_channels_analysis = channel_names[:3] if len(channel_names) >= 3 else channel_names
                            
                            selected_channels = st.multiselect(
                                "Выберите каналы для сравнения",
                                channel_names,
                                default=st.session_state.selected_channels_analysis,
                                key="channel_comparison_select"
                            )
                            
                            # Сохраняем выбор
                            st.session_state.selected_channels_analysis = selected_channels
                            
                            if selected_channels:
                                # Создаем график сравнения
                                fig_compare = go.Figure()
                                
                                for channel in selected_channels:
                                    signal = data[channel].values[:1000]  # Первые 1000 отсчетов
                                    time = np.arange(len(signal)) / 100
                                    
                                    fig_compare.add_trace(go.Scatter(
                                        x=time,
                                        y=signal,
                                        mode='lines',
                                        name=channel,
                                        line=dict(width=1.5)
                                    ))
                                
                                fig_compare.update_layout(
                                    title="Сравнение выбранных каналов",
                                    xaxis_title="Время (с)",
                                    yaxis_title="Амплитуда (мкВ)",
                                    height=400,
                                    showlegend=True
                                )
                                
                                st.plotly_chart(fig_compare, use_container_width=True)
                    
                    with col3:
                        if st.button("Корреляционный анализ", use_container_width=True, 
                                   key="correlation_analysis"):
                            # Устанавливаем флаг для корреляционного анализа
                            st.session_state.show_correlation_analysis = True
                        
                        if st.session_state.get('show_correlation_analysis', False):
                            st.markdown("### Корреляционный анализ каналов ЭЭГ")
                            
                            # Вычисляем корреляционную матрицу
                            corr_matrix = data.corr()
                            
                            # Создаем тепловую карту корреляций
                            fig_corr = go.Figure(data=go.Heatmap(
                                z=corr_matrix.values,
                                x=channel_names,
                                y=channel_names,
                                colorscale='RdBu',
                                zmid=0,
                                colorbar=dict(title="Корреляция")
                            ))
                            
                            fig_corr.update_layout(
                                title="Корреляционная матрица каналов ЭЭГ",
                                height=600,
                                xaxis=dict(tickangle=45, tickfont=dict(size=8)),
                                yaxis=dict(tickfont=dict(size=8))
                            )
                            
                            st.plotly_chart(fig_corr, use_container_width=True)
                            
                            # Анализ наиболее коррелированных пар
                            st.markdown("#### Наиболее коррелированные пары каналов")
                            
                            # Находим пары с высокой корреляцией (исключая диагональ)
                            correlations = []
                            for i in range(len(channel_names)):
                                for j in range(i+1, len(channel_names)):
                                    corr = corr_matrix.iloc[i, j]
                                    if abs(corr) > 0.7:  # Порог высокой корреляции
                                        correlations.append({
                                            'Канал 1': channel_names[i],
                                            'Канал 2': channel_names[j],
                                            'Корреляция': corr
                                        })
                            
                            if correlations:
                                df_corr_pairs = pd.DataFrame(correlations)
                                df_corr_pairs = df_corr_pairs.sort_values('Корреляция', ascending=False)
                                st.dataframe(df_corr_pairs, use_container_width=True)
                            else:
                                st.info("Нет пар каналов с корреляцией > 0.7")
                    
                    # Анализ частотных характеристик
                    st.markdown("### Анализ частотных характеристик")
                    
                    if st.button("Спектральный анализ выбранного канала", 
                               key="spectral_analysis_button"):
                        st.session_state.show_spectral_analysis = True
                    
                    if st.session_state.get('show_spectral_analysis', False):
                        # Используем сохраненный выбор канала или инициализируем
                        if 'spectral_channel_selected' not in st.session_state:
                            st.session_state.spectral_channel_selected = channel_names[0] if channel_names else None
                        
                        selected_channel = st.selectbox(
                            "Выберите канал для спектрального анализа",
                            channel_names,
                            key="spectral_channel_select",
                            index=channel_names.index(st.session_state.spectral_channel_selected) 
                            if st.session_state.spectral_channel_selected in channel_names else 0
                        )
                        
                        # Сохраняем выбор
                        st.session_state.spectral_channel_selected = selected_channel
                        
                        if selected_channel:
                            signal = data[selected_channel].values
                            
                            # Простой спектральный анализ (FFT)
                            from scipy import fftpack
                            
                            # Вычисляем FFT
                            N = len(signal)
                            T = 1.0 / 100.0  # Интервал дискретизации
                            yf = fftpack.fft(signal)
                            xf = np.linspace(0.0, 1.0/(2.0*T), N//2)
                            
                            # Вычисляем спектр мощности
                            psd = (2.0/N) * np.abs(yf[:N//2])
                            
                            # Нормализуем для лучшего отображения
                            psd_norm = psd / np.max(psd) if np.max(psd) > 0 else psd
                            
                            # Создаем график спектра
                            fig_spectrum = go.Figure()
                            
                            # Основной график спектра
                            fig_spectrum.add_trace(go.Scatter(
                                x=xf,
                                y=psd_norm,
                                mode='lines',
                                line=dict(width=2, color='darkblue'),
                                fill='tozeroy',
                                fillcolor='rgba(70, 130, 180, 0.3)',
                                name='Спектр мощности'
                            ))
                            
                            # Добавляем линии для основных частотных диапазонов с правильными координатами
                            # Тета-ритм (4-8 Гц)
                            fig_spectrum.add_vrect(
                                x0=4, x1=8,
                                fillcolor="orange", opacity=0.2,
                                layer="below", line_width=0,
                                annotation_text="Тета-ритм (4-8 Гц)",
                                annotation_position="top left"
                            )
                            
                            # Альфа-ритм (8-13 Гц)
                            fig_spectrum.add_vrect(
                                x0=8, x1=13,
                                fillcolor="green", opacity=0.2,
                                layer="below", line_width=0,
                                annotation_text="Альфа-ритм (8-13 Гц)",
                                annotation_position="top left"
                            )
                            
                            # Бета-ритм (13-30 Гц)
                            fig_spectrum.add_vrect(
                                x0=13, x1=30,
                                fillcolor="red", opacity=0.2,
                                layer="below", line_width=0,
                                annotation_text="Бета-ритм (13-30 Гц)",
                                annotation_position="top left"
                            )
                            
                            # Находим пик в альфа-диапазоне
                            alpha_mask = (xf >= 8) & (xf <= 13)
                            if np.any(alpha_mask):
                                alpha_peak_idx = np.argmax(psd_norm[alpha_mask])
                                alpha_peak_freq = xf[alpha_mask][alpha_peak_idx]
                                alpha_peak_power = psd_norm[alpha_mask][alpha_peak_idx]
                                
                                # Добавляем маркер пика
                                fig_spectrum.add_trace(go.Scatter(
                                    x=[alpha_peak_freq],
                                    y=[alpha_peak_power],
                                    mode='markers',
                                    marker=dict(size=12, color='red', symbol='diamond'),
                                    name=f'Пик альфа-ритма: {alpha_peak_freq:.2f} Гц'
                                ))
                            
                            fig_spectrum.update_layout(
                                title=f"Спектр мощности канала {selected_channel}",
                                xaxis_title="Частота (Гц)",
                                yaxis_title="Нормализованная мощность",
                                height=400,
                                showlegend=True,
                                xaxis=dict(range=[0, 40])  # Показываем до 40 Гц
                            )
                            
                            st.plotly_chart(fig_spectrum, use_container_width=True)
                            
                            # Статистика спектра
                            st.markdown("#### Статистика спектральных характеристик")
                            col_stat1, col_stat2, col_stat3 = st.columns(3)
                            
                            with col_stat1:
                                if np.any(alpha_mask):
                                    st.metric(
                                        "Пик альфа-ритма",
                                        f"{alpha_peak_freq:.2f} Гц"
                                    )
                                
                                # Общая мощность
                                total_power = np.sum(psd)
                                st.metric(
                                    "Общая мощность",
                                    f"{total_power:.2e}"
                                )
                            
                            with col_stat2:
                                # Средняя частота
                                if total_power > 0:
                                    mean_freq = np.sum(xf * psd) / total_power
                                    st.metric(
                                        "Средняя частота",
                                        f"{mean_freq:.2f} Гц"
                                    )
                                
                                # Мощность в альфа-диапазоне
                                alpha_power = np.sum(psd[alpha_mask])
                                st.metric(
                                    "Мощность альфа",
                                    f"{alpha_power:.2e}"
                                )
                            
                            with col_stat3:
                                # Относительная мощность альфа
                                if total_power > 0:
                                    alpha_relative = (alpha_power / total_power) * 100
                                    st.metric(
                                        "Отн. мощность альфа",
                                        f"{alpha_relative:.1f}%"
                                    )
                                
                                # Полоса пропускания
                                if np.any(alpha_mask):
                                    alpha_bandwidth = xf[alpha_mask][-1] - xf[alpha_mask][0]
                                    st.metric(
                                        "Полоса альфа",
                                        f"{alpha_bandwidth:.2f} Гц"
                                    )
                
                else:
                    st.info("Включите расширенные инструменты анализа в боковой панели")
            
            with tab3:
                st.markdown('<div class="section-title">Экспорт и создание отчетов</div>', 
                          unsafe_allow_html=True)
                
                # Экспорт графика
                st.markdown("### Экспорт текущего вида")
                
                col_export1, col_export2, col_export3 = st.columns(3)
                
                with col_export1:
                    if st.button("Сохранить график как PNG", use_container_width=True, 
                               key="export_png"):
                        if 'fig' in locals():
                            import plotly.io as pio
                            pio.write_image(fig, "eeg_interactive_plot.png", width=1200, height=600)
                            st.success("График сохранен как 'eeg_interactive_plot.png'")
                            st.download_button(
                                label="Скачать PNG",
                                data=open("eeg_interactive_plot.png", "rb").read(),
                                file_name="eeg_interactive_plot.png",
                                mime="image/png",
                                use_container_width=True
                            )
                        else:
                            st.warning("Сначала создайте график на вкладке 'Интерактивная визуализация'")
                
                with col_export2:
                    if st.button("Экспорт данных в CSV", use_container_width=True, 
                               key="export_csv_button"):
                        # Экспорт выбранных каналов
                        export_channels = st.multiselect(
                            "Выберите каналы для экспорта",
                            channel_names,
                            default=channel_names[:10],
                            key="export_channels_select"
                        )
                        
                        if export_channels:
                            export_df = data[export_channels]
                            csv = export_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="Скачать CSV",
                                data=csv,
                                file_name="eeg_selected_channels.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="download_csv"
                            )
                
                with col_export3:
                    if st.button("Создать HTML отчет", use_container_width=True, 
                               key="export_html"):
                        # Создаем HTML файл с графиком
                        if 'fig' in locals():
                            html_content = fig.to_html(include_plotlyjs='cdn', full_html=False)
                            
                            # Создаем полноценный HTML документ
                            full_html = f"""
                            <!DOCTYPE html>
                            <html>
                            <head>
                                <title>Интерактивный просмотр ЭЭГ</title>
                                <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
                                <style>
                                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                                    .header {{ text-align: center; padding: 20px; background-color: #f0f0f0; }}
                                    .info {{ margin: 20px 0; padding: 15px; background-color: #f8f9fa; border-left: 4px solid #34495e; }}
                                </style>
                            </head>
                            <body>
                                <div class="header">
                                    <h1>Интерактивный просмотр данных ЭЭГ</h1>
                                    <p>Создано: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                                </div>
                                
                                <div class="info">
                                    <h3>Информация о данных:</h3>
                                    <p>Количество каналов: {len(channel_names)}</p>
                                    <p>Количество отсчетов: {len(data)}</p>
                                    <p>Длительность: {len(data)/100:.1f} секунд</p>
                                </div>
                                
                                <div id="plot"></div>
                                
                                <script>
                                    var plotDiv = document.getElementById('plot');
                                    var figure = {fig.to_json()};
                                    Plotly.newPlot(plotDiv, figure.data, figure.layout);
                                </script>
                                
                                <div style="margin-top: 30px; font-size: 12px; color: #666; text-align: center;">
                                    <p>Создано с помощью EEG Analyzer</p>
                                </div>
                            </body>
                            </html>
                            """
                            
                            st.download_button(
                                label="Скачать HTML отчет",
                                data=full_html,
                                file_name="eeg_interactive_report.html",
                                mime="text/html",
                                use_container_width=True,
                                key="download_html"
                            )
                
                # Экспорт в несколько форматов (из боковой панели)
                if st.session_state.get('do_export', False):
                    st.markdown("---")
                    st.markdown("### Экспорт в выбранных форматах")
                    
                    export_formats = st.session_state.get('export_formats', [])
                    
                    for fmt in export_formats:
                        if fmt == "PNG" and 'fig' in locals():
                            st.markdown(f"**{fmt}:**")
                            import plotly.io as pio
                            pio.write_image(fig, f"eeg_export.{fmt.lower()}", width=1200, height=600)
                            st.download_button(
                                label=f"Скачать {fmt}",
                                data=open(f"eeg_export.{fmt.lower()}", "rb").read(),
                                file_name=f"eeg_export.{fmt.lower()}",
                                mime=f"image/{fmt.lower()}" if fmt == "PNG" else f"application/{fmt.lower()}",
                                key=f"download_{fmt.lower()}"
                            )
                        
                        elif fmt == "CSV":
                            st.markdown(f"**{fmt}:**")
                            csv_data = data.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label=f"Скачать {fmt}",
                                data=csv_data,
                                file_name="eeg_data.csv",
                                mime="text/csv",
                                key="download_full_csv"
                            )
                        
                        elif fmt == "JSON":
                            st.markdown(f"**{fmt}:**")
                            # Конвертируем данные в JSON
                            json_data = data.to_json(orient='records', indent=2)
                            st.download_button(
                                label=f"Скачать {fmt}",
                                data=json_data,
                                file_name="eeg_data.json",
                                mime="application/json",
                                key="download_json"
                            )
                    
                    # Сбрасываем флаг экспорта
                    st.session_state.do_export = False
                
                # Генерация отчета
                st.markdown("### Генерация текстового отчета")
                
                if st.button("Создать текстовый отчет", use_container_width=True, 
                           key="text_report"):
                    # Собираем информацию для отчета
                    report_data = {
                        "Дата создания": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "Файл данных": uploaded_file.name,
                        "Количество каналов": len(channel_names),
                        "Количество отсчетов": len(data),
                        "Длительность записи": f"{len(data)/100:.1f} секунд",
                        "Частота дискретизации": "100 Гц",
                        "Режим отображения": view_mode,
                        "Список каналов": channel_names[:20] + (["..."] if len(channel_names) > 20 else [])
                    }
                    
                    # Создаем текстовый отчет
                    report_text = "ОТЧЕТ О ПРОСМОТРЕ ДАННЫХ ЭЭГ\n"
                    report_text += "=" * 50 + "\n\n"
                    
                    for key, value in report_data.items():
                        if isinstance(value, list):
                            report_text += f"{key}:\n"
                            for item in value:
                                report_text += f"  - {item}\n"
                        else:
                            report_text += f"{key}: {value}\n"
                    
                    report_text += "\n" + "=" * 50 + "\n"
                    report_text += "Создано с помощью EEG Analyzer\n"
                    
                    st.text_area("Текстовый отчет", report_text, height=300)
                    
                    st.download_button(
                        label="Скачать текстовый отчет",
                        data=report_text,
                        file_name="eeg_viewer_report.txt",
                        mime="text/plain",
                        use_container_width=True,
                        key="download_text_report"
                    )
        
        except Exception as e:
            st.error(f"Ошибка при обработке данных: {e}")
            st.exception(e)
    
    else:
        st.info("Загрузите CSV файл с данными ЭЭГ в боковой панели для начала просмотра.")
        
        # Пример формата данных
        st.markdown("""
        <div class="info-box">
        <h4>Ожидаемый формат CSV файла:</h4>
        <ul>
            <li>Каждый столбец представляет один канал ЭЭГ</li>
            <li>Названия каналов в первой строке (заголовки)</li>
            <li>Каждая строка - отсчеты во времени</li>
            <li>Частота дискретизации: 100 Гц</li>
            <li>Пример названий каналов: Fc5., Fc3., Fc1., Fcz., и т.д.</li>
        </ul>
        <h4>Пример структуры данных:</h4>
        <pre>
Fc5.,Fc3.,Fc1.,Fcz.,Fc2.,Fc4.,Fc6.,C5..
0.12,0.08,0.05,0.03,0.06,0.09,0.11,0.07
0.14,0.09,0.06,0.04,0.07,0.10,0.13,0.08
0.11,0.07,0.04,0.02,0.05,0.08,0.10,0.06
...
        </pre>
        </ul>
        </div>
        """, unsafe_allow_html=True)


def read_csv_safely(file_object, max_rows_to_check=5):
    """
    Безопасное чтение CSV файла для определения количества колонок
    """
    try:
        # Сбрасываем указатель файла на начало
        file_object.seek(0)
        
        # Читаем первые несколько строк для определения структуры
        df = pd.read_csv(file_object, nrows=max_rows_to_check)
        
        # Сбрасываем указатель файла на начало для последующего использования
        file_object.seek(0)
        
        return df
    except Exception as e:
        # Сбрасываем указатель файла на начало даже при ошибке
        file_object.seek(0)
        raise e


def visualize_channels_range_results(results):
    """Визуализация результатов анализа диапазона каналов"""
    
    # Основные метрики
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Всего каналов",
            f"{results['total_channels_analyzed']}"
        )
    
    with col2:
        st.metric(
            "Успешно проанализировано",
            f"{results['successful_channels']}"
        )
    
    with col3:
        if 'overall_stats' in results and 'normal_percentage' in results['overall_stats']:
            normal_perc = results['overall_stats']['normal_percentage']
            st.metric(
                "Нормальные каналы",
                f"{normal_perc:.1f}%"
            )
        else:
            st.metric("Нормальные каналы", "N/A")
    
    with col4:
        if 'overall_stats' in results and 'open_freq_mean' in results['overall_stats']:
            mean_freq = results['overall_stats']['open_freq_mean']
            st.metric(
                "Средняя частота (открытые)",
                f"{mean_freq:.2f} Гц"
            )
        else:
            st.metric("Средняя частота", "N/A")
    
    # Вкладки для различных визуализаций
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Распределение частот", 
        "Пространственная карта", 
        "Сравнение состояний",
        "Детали по каналам",
        "Сводный отчет"
    ])
    
    with tab1:
        st.markdown('<div class="subsection-title">Распределение частот альфа-ритма по каналам</div>', unsafe_allow_html=True)
        
        # Подготовка данных для визуализации
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        
        if open_freqs and closed_freqs:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Гистограмма частот открытых глаз
            axes[0].hist(open_freqs, bins=20, alpha=0.7, color='orange', edgecolor='black')
            axes[0].axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            axes[0].axvline(x=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            axes[0].set_xlabel('Частота (Гц)')
            axes[0].set_ylabel('Количество каналов')
            axes[0].set_title('Распределение частот (открытые глаза)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Гистограмма частот закрытых глаз
            axes[1].hist(closed_freqs, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[1].axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            axes[1].axvline(x=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            axes[1].set_xlabel('Частота (Гц)')
            axes[1].set_ylabel('Количество каналов')
            axes[1].set_title('Распределение частот (закрытые глаза)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Боксплоты
            fig, ax = plt.subplots(figsize=(10, 6))
            data_plot = [open_freqs, closed_freqs]
            labels_list = ['Открытые глаза', 'Закрытые глаза']
            
            box_plot = ax.boxplot(data_plot, labels=labels_list, patch_artist=True)
            
            # Цвета для боксплотов
            colors = ['orange', 'blue']
            for patch, color in zip(box_plot['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_ylabel('Частота альфа-ритма (Гц)')
            ax.set_title('Сравнение распределения частот между состояниями')
            ax.axhline(y=8, color='red', linestyle='--', alpha=0.5, label='Нижняя граница нормы')
            ax.axhline(y=13, color='red', linestyle='--', alpha=0.5, label='Верхняя граница нормы')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Нет данных о частотах для отображения распределения.")
    
    with tab2:
        st.markdown('<div class="subsection-title">Пространственное распределение альфа-ритма</div>', unsafe_allow_html=True)
        
        # Создаем простую пространственную карту
        channel_names = results['summary_stats'].get('channel_names', [])
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        original_indices = results['summary_stats'].get('original_indices', [])
        
        if len(channel_names) > 0 and len(open_freqs) > 0:
            # Создаем DataFrame для визуализации
            df_heatmap = pd.DataFrame({
                'Канал': channel_names[:len(open_freqs)],
                'Оригинальный индекс': original_indices[:len(open_freqs)],
                'Частота_открытые': open_freqs,
                'Частота_закрытые': closed_freqs[:len(open_freqs)] if len(closed_freqs) >= len(open_freqs) else open_freqs
            })
            
            # Сортируем по оригинальным индексам
            df_heatmap = df_heatmap.sort_values('Оригинальный индекс')
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # График частот по каналам (открытые)
            x_labels = [f"{idx}\n({name})" for idx, name in zip(df_heatmap['Оригинальный индекс'], df_heatmap['Канал'])]
            axes[0].bar(range(len(df_heatmap)), df_heatmap['Частота_открытые'], 
                       color='orange', alpha=0.7, label='Открытые глаза')
            axes[0].set_xlabel('Канал (индекс и название)')
            axes[0].set_ylabel('Частота (Гц)')
            axes[0].set_title('Частота альфа-ритма по каналам (открытые глаза)')
            axes[0].set_xticks(range(len(df_heatmap)))
            axes[0].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
            axes[0].axhline(y=8, color='red', linestyle='--', alpha=0.5)
            axes[0].axhline(y=13, color='red', linestyle='--', alpha=0.5)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # График частот по каналам (закрытые)
            axes[1].bar(range(len(df_heatmap)), df_heatmap['Частота_закрытые'], 
                       color='blue', alpha=0.7, label='Закрытые глаза')
            axes[1].set_xlabel('Канал (индекс и название)')
            axes[1].set_ylabel('Частота (Гц)')
            axes[1].set_title('Частота альфа-ритма по каналам (закрытые глаза)')
            axes[1].set_xticks(range(len(df_heatmap)))
            axes[1].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
            axes[1].axhline(y=8, color='red', linestyle='--', alpha=0.5)
            axes[1].axhline(y=13, color='red', linestyle='--', alpha=0.5)
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Недостаточно данных для построения пространственной карты.")
    
    with tab3:
        st.markdown('<div class="subsection-title">Сравнение состояний по всем каналам</div>', unsafe_allow_html=True)
        
        open_freqs = results['summary_stats'].get('open_frequencies', [])
        closed_freqs = results['summary_stats'].get('closed_frequencies', [])
        freq_shifts = results['summary_stats'].get('frequency_shifts', [])
        
        if open_freqs and closed_freqs and len(open_freqs) == len(closed_freqs):
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Диаграмма рассеяния
            axes[0].scatter(open_freqs, closed_freqs, alpha=0.6, s=50)
            axes[0].plot([0, 20], [0, 20], 'r--', alpha=0.5, label='y = x')
            axes[0].set_xlabel('Частота открытые (Гц)')
            axes[0].set_ylabel('Частота закрытые (Гц)')
            axes[0].set_title('Сравнение частот между состояниями')
            axes[0].set_xlim([0, 20])
            axes[0].set_ylim([0, 20])
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Распределение частотных смещений
            if freq_shifts:
                axes[1].hist(freq_shifts, bins=20, alpha=0.7, color='green', edgecolor='black')
                axes[1].axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Порог нормы (2 Гц)')
                axes[1].set_xlabel('Частотное смещение (Гц)')
                axes[1].set_ylabel('Количество каналов')
                axes[1].set_title('Распределение частотных смещений')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            else:
                axes[1].text(0.5, 0.5, 'Нет данных о частотных смещениях', 
                           ha='center', va='center', transform=axes[1].transAxes)
                axes[1].set_title('Распределение частотных смещений')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Линейный график изменений
            if len(open_freqs) > 1:
                fig, ax = plt.subplots(figsize=(12, 6))
                channels = results['summary_stats'].get('original_indices', range(1, len(open_freqs) + 1))
                ax.plot(channels, open_freqs, 'o-', label='Открытые глаза', color='orange', markersize=5)
                ax.plot(channels, closed_freqs, 'o-', label='Закрытые глаза', color='blue', markersize=5)
                ax.set_xlabel('Номер канала (оригинальный)')
                ax.set_ylabel('Частота (Гц)')
                ax.set_title('Изменение частоты альфа-ритма по каналам')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        else:
            st.info("Недостаточно данных для сравнения состояний.")
    
    with tab4:
        st.markdown('<div class="subsection-title">Детальные результаты по каналам</div>', unsafe_allow_html=True)
        
        # Создаем таблицу с результатами
        data_table = []
        for i, channel_result in enumerate(results['results_by_channel']):
            original_idx = results['summary_stats']['original_indices'][i] if i < len(results['summary_stats']['original_indices']) else i + 1
            
            if 'result' in channel_result:
                result = channel_result['result']
                channel_name = channel_result['channel_name']
                
                open_freq = result['ssa']['open']['alpha_frequency']
                closed_freq = result['ssa']['closed']['alpha_frequency']
                freq_shift = result['cognitive_indicators'].get('frequency_shift')
                amp_ratio = result['cognitive_indicators'].get('amplitude_ratio')
                is_normal = result['cognitive_indicators'].get('is_normal', False)
                
                data_table.append({
                    'Оригинальный индекс': original_idx,
                    'Канал': channel_name,
                    'Частота (откр)': f"{open_freq:.2f}" if open_freq is not None else "N/A",
                    'Частота (закр)': f"{closed_freq:.2f}" if closed_freq is not None else "N/A",
                    'Смещение': f"{freq_shift:.2f}" if freq_shift is not None else "N/A",
                    'Отношение амплитуд': f"{amp_ratio:.2f}x" if amp_ratio is not None else "N/A",
                    'Статус': 'НОРМА' if is_normal else 'ОТКЛОНЕНИЕ'
                })
            else:
                data_table.append({
                    'Оригинальный индекс': original_idx,
                    'Канал': channel_result['channel_name'],
                    'Частота (откр)': "ОШИБКА",
                    'Частота (закр)': "ОШИБКА",
                    'Смещение': "ОШИБКА",
                    'Отношение амплитуд': "ОШИБКА",
                    'Статус': f"{channel_result.get('error', 'Ошибка анализа')}"
                })
        
        if data_table:
            # Сортируем по оригинальному индексу
            df_results = pd.DataFrame(data_table)
            df_results = df_results.sort_values('Оригинальный индекс')
            st.dataframe(df_results, use_container_width=True)
            
            # Экспорт результатов
            csv = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Скачать результаты как CSV",
                data=csv,
                file_name="eeg_channels_results.csv",
                mime="text/csv",
            )
        else:
            st.info("Нет данных для отображения.")
    
    with tab5:
        st.markdown('<div class="subsection-title">Сводный отчет</div>', unsafe_allow_html=True)
        
        # Основные статистики
        if 'overall_stats' in results:
            stats = results['overall_stats']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Основные показатели")
                if 'open_freq_mean' in stats:
                    st.write(f"- **Средняя частота (открытые):** {stats['open_freq_mean']:.2f} ± {stats.get('open_freq_std', 0):.2f} Гц")
                    st.write(f"  - Минимум: {stats.get('open_freq_min', 0):.2f} Гц")
                    st.write(f"  - Максимум: {stats.get('open_freq_max', 0):.2f} Гц")
                    st.write(f"  - Медиана: {stats.get('open_freq_median', 0):.2f} Гц")
                
                if 'closed_freq_mean' in stats:
                    st.write(f"- **Средняя частота (закрытые):** {stats['closed_freq_mean']:.2f} ± {stats.get('closed_freq_std', 0):.2f} Гц")
                    st.write(f"  - Минимум: {stats.get('closed_freq_min', 0):.2f} Гц")
                    st.write(f"  - Максимум: {stats.get('closed_freq_max', 0):.2f} Гц")
                    st.write(f"  - Медиана: {stats.get('closed_freq_median', 0):.2f} Гц")
            
            with col2:
                st.markdown("#### Статистика отклонений")
                if 'normal_percentage' in stats:
                    st.write(f"- **Нормальные каналы:** {stats['normal_percentage']:.1f}% ({stats.get('normal_count', 0)} из {results['total_channels_analyzed']})")
                    st.write(f"- **Каналы с отклонениями:** {100 - stats['normal_percentage']:.1f}% ({stats.get('abnormal_count', 0)} из {results['total_channels_analyzed']})")
                
                if 'freq_shift_mean' in stats:
                    st.write(f"- **Среднее смещение частоты:** {stats['freq_shift_mean']:.2f} ± {stats.get('freq_shift_std', 0):.2f} Гц")
                
                if 'amp_ratio_mean' in stats:
                    st.write(f"- **Среднее отношение амплитуд:** {stats['amp_ratio_mean']:.2f} ± {stats.get('amp_ratio_std', 0):.2f}x")
            
            # Интерпретация
            st.markdown("#### Клиническая интерпретация")
            
            if 'normal_percentage' in stats:
                normal_perc = stats['normal_percentage']
                
                if normal_perc >= 80:
                    st.markdown('<div class="success-box">'
                               '<strong>ОТЛИЧНЫЙ РЕЗУЛЬТАТ:</strong><br>'
                               'Большинство каналов показывают нормальные показатели альфа-ритма. '
                               'Пространственное распределение согласовано.'
                               '</div>', unsafe_allow_html=True)
                elif normal_perc >= 60:
                    st.markdown('<div class="warning-box">'
                               '<strong>УДОВЛЕТВОРИТЕЛЬНЫЙ РЕЗУЛЬТАТ:</strong><br>'
                               'Большая часть каналов в норме, но есть некоторые отклонения. '
                               'Рекомендуется обратить внимание на конкретные каналы с аномалиями.'
                               '</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="error-box">'
                               '<strong>ТРЕБУЕТСЯ ВНИМАНИЕ:</strong><br>'
                               'Значительное количество каналов показывает отклонения от нормы. '
                               'Рекомендуется дополнительное обследование и консультация специалиста.'
                               '</div>', unsafe_allow_html=True)
            else:
                st.info("Нет данных для клинической интерпретации.")
            
            # Рекомендации
            st.markdown("#### Рекомендации")
            st.write("1. Обратите внимание на каналы с наибольшими отклонениями от нормы")
            st.write("2. Проверьте симметрию между левым и правым полушариями")
            st.write("3. Учитывайте пространственное распределение альфа-ритма")
            st.write("4. Для точной диагностики рекомендуется консультация невролога")
        else:
            st.info("Нет данных для сводного отчета.")


def show_data_analysis():
    """Основной интерфейс анализа данных"""
    st.markdown('<h1 class="main-header">Анализ ЭЭГ для определения когнитивных показателей</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3 style="font-weight: 600; color: #2c3e50; margin-bottom: 0.8rem;">Инструкция по использованию:</h3>
    <ol style="line-height: 1.8; color: #2c3e50;">
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>открытых глазах</strong></li>
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>закрытых глазах</strong></li>
        <li>Выберите диапазон каналов для анализа</li>
        <li>Нажмите кнопку "Начать анализ"</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Боковая панель для загрузки файлов
    with st.sidebar:
        st.markdown("### Загрузка данных")
        
        st.markdown("**Состояние: открытые глаза**")
        open_eyes_file = st.file_uploader(
            "CSV файл (открытые глаза)",
            type=['csv'],
            key='open_eyes',
            label_visibility="collapsed"
        )
        
        st.markdown("**Состояние: закрытые глаза**")
        closed_eyes_file = st.file_uploader(
            "CSV файл (закрытые глаза)",
            type=['csv'],
            key='closed_eyes',
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("### Параметры анализа")
        
        # Инициализируем переменные для количества каналов
        open_channels = 0
        closed_channels = 0
        max_channel = 0
        
        # Если файлы загружены, пытаемся определить количество каналов
        if open_eyes_file is not None and closed_eyes_file is not None:
            try:
                # Используем безопасное чтение для определения структуры
                open_preview = read_csv_safely(open_eyes_file)
                open_channels = len(open_preview.columns)
                
                closed_preview = read_csv_safely(closed_eyes_file)
                closed_channels = len(closed_preview.columns)
                
                # Берем минимальное количество каналов из двух файлов
                max_channel = min(open_channels, closed_channels)
                
                if max_channel > 0:
                    st.info(f"Доступно каналов: **{max_channel}**\n"
                           f"(открытые глаза: {open_channels}, закрытые глаза: {closed_channels})")
                    
                    # Проверка совпадения количества каналов
                    if open_channels != closed_channels:
                        st.warning("Количество каналов в файлах не совпадает!")
                        st.warning(f"Будет использовано минимальное количество: {max_channel}")
                
            except Exception as e:
                st.error(f"Ошибка при чтении файлов: {e}")
                max_channel = 0
        elif open_eyes_file is not None:
            try:
                open_preview = read_csv_safely(open_eyes_file)
                open_channels = len(open_preview.columns)
                max_channel = open_channels
                st.info(f"В файле с открытыми глазами: **{open_channels}** каналов")
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
        elif closed_eyes_file is not None:
            try:
                closed_preview = read_csv_safely(closed_eyes_file)
                closed_channels = len(closed_preview.columns)
                max_channel = closed_channels
                st.info(f"В файле с закрытыми глазами: **{closed_channels}** каналов")
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
        
        # Единственный вариант - анализ диапазона каналов
        if max_channel > 0:
            st.info(f"Выберите диапазон каналов для анализа (от 1 до {max_channel}):")
            
            # Используем range slider с двумя ручками
            channel_range = st.slider(
                "Диапазон каналов",
                min_value=1,
                max_value=max_channel,
                value=(1, min(max_channel, 10)),  # Кортеж для диапазона
                help="Перемещайте обе ручки для выбора диапазона каналов"
            )
            
            start_channel, end_channel = channel_range
            
            # Проверяем, что диапазон минимум 1 канал
            if end_channel - start_channel < 0:
                st.error("Диапазон должен содержать минимум 1 канал!")
                st.info("Раздвиньте ползунки так, чтобы между ними был хотя бы 1 канал")
                channel_range_valid = False
            else:
                channel_range_valid = True
                channels_to_analyze = end_channel - start_channel + 1
                st.success(f"Будут проанализированы каналы с {start_channel} по {end_channel} (всего {channels_to_analyze} каналов)")
        else:
            channel_range = (1, 1)
            channel_range_valid = False
            st.warning("Сначала загрузите файлы")
        
        analyze_button = st.button("Начать анализ", type="primary", use_container_width=True, key="analyze_button")
    
    # Основная область
    if open_eyes_file is not None and closed_eyes_file is not None:
        # Загрузка данных (сбрасываем указатели файлов)
        try:
            open_eyes_file.seek(0)
            closed_eyes_file.seek(0)
            
            open_data = pd.read_csv(open_eyes_file)
            closed_data = pd.read_csv(closed_eyes_file)
            
            # Проверка на пустые файлы
            if len(open_data.columns) == 0:
                raise ValueError("Файл с открытыми глазами не содержит колонок (пустой или некорректный CSV)")
            
            if len(closed_data.columns) == 0:
                raise ValueError("Файл с закрытыми глазами не содержит колонок (пустой или некорректный CSV)")
            
            # Определяем количество каналов и берем минимальное
            open_channels = len(open_data.columns)
            closed_channels = len(closed_data.columns)
            max_channel = min(open_channels, closed_channels)
            
            if max_channel == 0:
                st.markdown(f"""
                <div class="error-box">
                <strong>Ошибка:</strong> В одном из файлов нет колонок!<br>
                Проверьте формат CSV файлов.
                </div>
                """, unsafe_allow_html=True)
                return
            
            # Проверка валидности диапазона
            if not channel_range_valid:
                st.error("Некорректный диапазон каналов! Убедитесь, что выбран хотя бы 1 канал.")
                return
            
            start_channel, end_channel = channel_range
            
            # Проверка, что выбранные каналы существуют
            if start_channel < 1 or start_channel > max_channel or end_channel > max_channel:
                st.error(f"Выбранные каналы вне допустимого диапазона (1-{max_channel})!")
                return
            
            st.success("Файлы загружены успешно")
            st.info(f"Открытые глаза: {len(open_data)} отсчетов, {open_channels} каналов | "
                   f"Закрытые глаза: {len(closed_data)} отсчетов, {closed_channels} каналов")
            
            # Если количество каналов не совпадает, показываем предупреждение
            if open_channels != closed_channels:
                st.warning(f"Количество каналов в файлах не совпадает! "
                          f"Будет проанализировано только {max_channel} каналов.")
            
            # Показ предпросмотра данных
            with st.expander("Предпросмотр данных и информация о каналам"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Открытые глаза:**")
                    st.write(f"Каналы (первые 10): {list(open_data.columns[:10])}")
                    if open_channels > 10:
                        st.write(f"... и еще {open_channels - 10} каналов")
                    st.dataframe(open_data.head())
                with col2:
                    st.write("**Закрытые глаза:**")
                    st.write(f"Каналы (первые 10): {list(closed_data.columns[:10])}")
                    if closed_channels > 10:
                        st.write(f"... и еще {closed_channels - 10} каналов")
                    st.dataframe(closed_data.head())
                
                st.write(f"**Будут проанализированы каналы с {start_channel} по {end_channel}:**")
                
                channel_names_list = []
                for i in range(start_channel, end_channel + 1):
                    if i <= len(open_data.columns):
                        channel_names_list.append(f"{i}: {open_data.columns[i-1]}")
                
                if channel_names_list:
                    st.write("Названия каналов:")
                    for name in channel_names_list:
                        st.write(f"- {name}")
            
            # Кнопка анализа
            if analyze_button:
                with st.spinner("Выполняется анализ... Это может занять некоторое время."):
                    try:
                        # Инициализация анализатора
                        analyzer = WebEEGAnalyzer()
                        
                        # Выполнение анализа диапазона каналов
                        results = analyzer.analyze_channels_range(
                            open_data, 
                            closed_data, 
                            start_channel - 1,  # Переводим в 0-based индекс
                            end_channel  # Уже правильный индекс (не включается)
                        )
                        
                        # Сохранение результатов в session state
                        st.session_state['analysis_results'] = results
                        st.session_state['analysis_type'] = 'range'
                        st.session_state['channel_range'] = channel_range
                        st.session_state['open_data'] = open_data
                        st.session_state['closed_data'] = closed_data
                        
                        st.success(f"Анализ завершен! Проанализировано {results['successful_channels']} из {results['total_channels_analyzed']} каналов.")
                        st.rerun()
                    
                    except IndexError as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка индекса канала:</strong><br>
                        {e}<br><br>
                        Пожалуйста, выберите корректный диапазон каналов от 1 до {max_channel}.
                        </div>
                        """, unsafe_allow_html=True)
                    
                    except ValueError as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка данных:</strong><br>
                        {e}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.markdown(f"""
                        <div class="error-box">
                        <strong>Ошибка при выполнении анализа:</strong><br>
                        {str(e)}
                        </div>
                        """, unsafe_allow_html=True)
                        st.exception(e)
        
        except Exception as e:
            st.markdown(f"""
            <div class="error-box">
            <strong>Ошибка при загрузке файлов:</strong><br>
            {str(e)}<br><br>
            Убедитесь, что файлы имеют корректный CSV формат и не пустые.
            </div>
            """, unsafe_allow_html=True)
            # Показываем полную трассировку только в режиме отладки
            if st.checkbox("Показать детали ошибки"):
                st.exception(e)
    
    # Отображение результатов
    if 'analysis_results' in st.session_state:
        results = st.session_state['analysis_results']
        analysis_type = st.session_state.get('analysis_type', 'range')
        
        st.markdown("---")
        st.markdown('<div class="section-title">Результаты анализа</div>', unsafe_allow_html=True)
        
        if analysis_type == 'range':
            # Отображение результатов анализа диапазона каналов
            start_channel = st.session_state.get('channel_range', (1, 1))[0]
            end_channel = st.session_state.get('channel_range', (1, 1))[1]
            
            st.info(f"**Анализируемый диапазон каналов:** с {start_channel} по {end_channel} (всего {results['total_channels_analyzed']} каналов)")
            
            # Визуализация результатов
            visualize_channels_range_results(results)
        
        # Кнопка очистки
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("Очистить результаты", use_container_width=True, key="clear_results"):
                if 'analysis_results' in st.session_state:
                    del st.session_state['analysis_results']
                if 'analysis_type' in st.session_state:
                    del st.session_state['analysis_type']
                if 'channel_range' in st.session_state:
                    del st.session_state['channel_range']
                if 'open_data' in st.session_state:
                    del st.session_state['open_data']
                if 'closed_data' in st.session_state:
                    del st.session_state['closed_data']
                st.rerun()
    
    elif open_eyes_file is not None or closed_eyes_file is not None:
        st.info("Загрузите оба CSV файла (открытые и закрытые глаза) для начала анализа.")
    else:
        st.info("Загрузите CSV файлы в боковой панели для начала анализа.")


def main():
    """Основная функция веб-приложения"""
    
    # Заголовок приложения
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem 0; border-bottom: 2px solid #34495e; margin-bottom: 1rem;">
    <h2 style="color: #2c3e50; margin: 0;">EEG Analyzer</h2>
    <p style="color: #7f8c8d; font-size: 0.9rem; margin: 0.5rem 0 0 0;">Многоканальный анализ ЭЭГ</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Главное меню - выбор между анализом и справкой
    menu_option = st.sidebar.radio(
        "Навигация",
        [
            "Анализ данных", 
            "Интерактивный просмотр всех каналов",
            "Теоретическая справка"
        ],
        index=0
    )
    
    st.sidebar.markdown("---")
    
    # Информация о системе
    st.sidebar.markdown("""
    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 5px; margin-top: 2rem;">
    <h4 style="color: #2c3e50; margin-bottom: 0.5rem;">О системе</h4>
    <p style="color: #7f8c8d; font-size: 0.85rem; margin: 0;">
    Система анализа ЭЭГ для определения когнитивных показателей. 
    Поддерживает многоканальные данные (до 64 каналов) и различные методы анализа.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Ссылки
    st.sidebar.markdown("""
    <div style="margin-top: 1rem;">
    <a href="https://github.com/IDswamp/EEG_analyzer" target="_blank" style="text-decoration: none; color: #34495e; display: block; padding: 0.5rem; border: 1px solid #dee2e6; border-radius: 5px; text-align: center; margin-bottom: 0.5rem;">
    GitHub репозиторий
    </a>
    </div>
    """, unsafe_allow_html=True)
    
    # Выбор соответствующего раздела
    if menu_option == "Теоретическая справка":
        show_help_section()
    elif menu_option == "Интерактивный просмотр всех каналов":
        show_interactive_viewer()
    else:  # "Анализ данных"
        show_data_analysis()


if __name__ == "__main__":
    main()