"""
Веб-приложение для анализа ЭЭГ
Streamlit приложение для загрузки CSV файлов и анализа когнитивных показателей
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import warnings
warnings.filterwarnings('ignore')

# Импорт модулей анализа
from src.preprocessing import EEGLoader, SignalPreprocessor
from src.spectral_analysis import FourierAnalyzer, SSAAnalyzer, WaveletAnalyzer
from src.cognitive_indicators import AlphaRhythmAnalyzer, FrequencyShiftAnalyzer, ComponentGrouper
from src.visualization import TimeFrequencyPlotter, SSAComponentVisualizer, ComparisonPlotter
from src.utils import ConfigLoader

# Настройка страницы
st.set_page_config(
    page_title="EEG Cognitive Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS для улучшения внешнего вида
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)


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
    
    def analyze_data(self, open_data, closed_data, channel_idx=0):
        """
        Анализ данных ЭЭГ
        
        Parameters:
        -----------
        open_data : pd.DataFrame
            Данные с открытыми глазами
        closed_data : pd.DataFrame
            Данные с закрытыми глазами
        channel_idx : int
            Индекс канала для анализа
            
        Returns:
        --------
        dict
            Результаты анализа
        """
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
            'sampling_rate': self.sampling_rate
        }
    
    def _compare_methods(self, fourier_results, ssa_results):
        """Сравнение методов"""
        comparison = {}
        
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


def main():
    """Основная функция веб-приложения"""
    
    # Заголовок
    st.markdown('<h1 class="main-header">🧠 Анализ ЭЭГ для определения когнитивных показателей</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>📋 Инструкция:</h3>
    <ol>
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>открытых глазах</strong></li>
        <li>Загрузите CSV файл с данными ЭЭГ при <strong>закрытых глазах</strong></li>
        <li>Выберите канал для анализа</li>
        <li>Нажмите кнопку "Начать анализ"</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Боковая панель для загрузки файлов
    with st.sidebar:
        st.header("📁 Загрузка данных")
        
        st.subheader("Открытые глаза")
        open_eyes_file = st.file_uploader(
            "Выберите CSV файл (открытые глаза)",
            type=['csv'],
            key='open_eyes'
        )
        
        st.subheader("Закрытые глаза")
        closed_eyes_file = st.file_uploader(
            "Выберите CSV файл (закрытые глаза)",
            type=['csv'],
            key='closed_eyes'
        )
        
        st.markdown("---")
        st.subheader("⚙️ Настройки анализа")
        channel_idx = st.number_input(
            "Индекс канала для анализа",
            min_value=0,
            value=0,
            help="Выберите номер канала (начиная с 0)"
        )
        
        analyze_button = st.button("🚀 Начать анализ", type="primary", use_container_width=True)
    
    # Основная область
    if open_eyes_file is not None and closed_eyes_file is not None:
        # Загрузка данных
        try:
            open_data = pd.read_csv(open_eyes_file)
            closed_data = pd.read_csv(closed_eyes_file)
            
            st.success(f"✅ Файлы загружены успешно!")
            st.info(f"📊 Открытые глаза: {len(open_data)} строк, {len(open_data.columns)} колонок | "
                   f"Закрытые глаза: {len(closed_data)} строк, {len(closed_data.columns)} колонок")
            
            # Показ предпросмотра данных
            with st.expander("👁️ Предпросмотр данных (первые 5 строк)"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Открытые глаза:**")
                    st.dataframe(open_data.head())
                with col2:
                    st.write("**Закрытые глаза:**")
                    st.dataframe(closed_data.head())
            
            # Кнопка анализа
            if analyze_button:
                with st.spinner("⏳ Выполняется анализ... Это может занять некоторое время."):
                    # Инициализация анализатора
                    analyzer = WebEEGAnalyzer()
                    
                    # Выполнение анализа
                    results = analyzer.analyze_data(open_data, closed_data, channel_idx)
                    
                    # Сохранение результатов в session state
                    st.session_state['analysis_results'] = results
                    st.session_state['open_data'] = open_data
                    st.session_state['closed_data'] = closed_data
                    
                    st.success("✅ Анализ завершен!")
                    st.rerun()
        
        except Exception as e:
            st.error(f"❌ Ошибка при загрузке файлов: {e}")
            st.exception(e)
    
    # Отображение результатов
    if 'analysis_results' in st.session_state:
        results = st.session_state['analysis_results']
        
        st.markdown("---")
        st.header("📊 Результаты анализа")
        
        # Основные показатели
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Альфа-ритм (открытые)",
                f"{results['ssa']['open']['alpha_frequency']:.2f} Гц" 
                if results['ssa']['open']['alpha_frequency'] else "N/A"
            )
        
        with col2:
            st.metric(
                "Альфа-ритм (закрытые)",
                f"{results['ssa']['closed']['alpha_frequency']:.2f} Гц"
                if results['ssa']['closed']['alpha_frequency'] else "N/A"
            )
        
        with col3:
            freq_shift = results['cognitive_indicators'].get('frequency_shift')
            st.metric(
                "Частотное смещение",
                f"{freq_shift:.2f} Гц" if freq_shift else "N/A"
            )
        
        with col4:
            amp_ratio = results['cognitive_indicators'].get('amplitude_ratio')
            st.metric(
                "Отношение амплитуд",
                f"{amp_ratio:.2f}x" if amp_ratio else "N/A"
            )
        
        # Статус
        is_normal = results['cognitive_indicators'].get('is_normal', False)
        if is_normal:
            st.success("✅ Результат в норме")
        else:
            st.warning("⚠️ Возможны отклонения")
            with st.expander("Детали отклонений"):
                for deviation in results['cognitive_indicators'].get('deviations', []):
                    st.write(f"• {deviation}")
        
        # Вкладки для различных визуализаций
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Сигналы ЭЭГ", 
            "🔊 Спектры", 
            "🧩 SSA Компоненты",
            "📊 Сравнение методов",
            "📋 Детальный отчет"
        ])
        
        with tab1:
            st.subheader("Фрагменты сигналов ЭЭГ (1 секунда)")
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # Открытые глаза
            open_signal = results['open_signal']
            sampling_rate = results.get('sampling_rate', 100)
            time_open = np.arange(min(len(open_signal), 100)) / sampling_rate
            axes[0].plot(time_open, open_signal[:100], linewidth=2, color='orange')
            axes[0].set_title('Открытые глаза', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Время (с)')
            axes[0].set_ylabel('Амплитуда (мкВ)')
            axes[0].grid(True, alpha=0.3)
            
            # Закрытые глаза
            closed_signal = results['closed_signal']
            sampling_rate = results.get('sampling_rate', 100)
            time_closed = np.arange(min(len(closed_signal), 100)) / sampling_rate
            axes[1].plot(time_closed, closed_signal[:100], linewidth=2, color='blue')
            axes[1].set_title('Закрытые глаза', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Время (с)')
            axes[1].set_ylabel('Амплитуда (мкВ)')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with tab2:
            st.subheader("Амплитудные спектры (0-40 Гц)")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Открытые глаза**")
                open_freq = results['fourier']['open']['frequencies']
                open_power = results['fourier']['open']['power_spectrum']
                mask = (open_freq >= 0) & (open_freq <= 40)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(open_freq[mask], np.sqrt(open_power[mask]), linewidth=2, color='orange')
                ax.set_xlabel('Частота (Гц)')
                ax.set_ylabel('Амплитуда')
                ax.set_title('Открытые глаза')
                ax.grid(True, alpha=0.3)
                
                # Выделение альфа-диапазона
                alpha_mask = (open_freq >= 8) & (open_freq <= 13) & mask
                if np.any(alpha_mask):
                    ax.fill_between(open_freq[alpha_mask], 0, np.sqrt(open_power[alpha_mask]), 
                                   alpha=0.3, color='yellow', label='Альфа-диапазон')
                ax.legend()
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.write("**Закрытые глаза**")
                closed_freq = results['fourier']['closed']['frequencies']
                closed_power = results['fourier']['closed']['power_spectrum']
                mask = (closed_freq >= 0) & (closed_freq <= 40)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(closed_freq[mask], np.sqrt(closed_power[mask]), linewidth=2, color='blue')
                ax.set_xlabel('Частота (Гц)')
                ax.set_ylabel('Амплитуда')
                ax.set_title('Закрытые глаза')
                ax.grid(True, alpha=0.3)
                
                # Выделение альфа-диапазона
                alpha_mask = (closed_freq >= 8) & (closed_freq <= 13) & mask
                if np.any(alpha_mask):
                    ax.fill_between(closed_freq[alpha_mask], 0, np.sqrt(closed_power[alpha_mask]), 
                                   alpha=0.3, color='yellow', label='Альфа-диапазон')
                ax.legend()
                st.pyplot(fig)
                plt.close()
        
        with tab3:
            st.subheader("SSA Компоненты")
            
            # Сингулярные значения
            st.write("**Сингулярные значения**")
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            axes[0].plot(results['ssa']['open']['singular_values'][:30], 'o-', markersize=4)
            axes[0].set_title('Открытые глаза')
            axes[0].set_xlabel('Номер компонента')
            axes[0].set_ylabel('Сингулярное значение')
            axes[0].set_yscale('log')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(results['ssa']['closed']['singular_values'][:30], 'o-', markersize=4, color='blue')
            axes[1].set_title('Закрытые глаза')
            axes[1].set_xlabel('Номер компонента')
            axes[1].set_ylabel('Сингулярное значение')
            axes[1].set_yscale('log')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Элементарные компоненты
            st.write("**Первые 10 элементарных компонентов**")
            n_components_show = min(10, len(results['ssa']['open']['elementary_components']))
            
            fig, axes = plt.subplots(2, 5, figsize=(16, 6))
            fig.suptitle('Элементарные компоненты SSA', fontsize=14, fontweight='bold')
            
            sampling_rate = results.get('sampling_rate', 100)
            time = np.arange(len(results['ssa']['open']['elementary_components'][0])) / sampling_rate
            
            for i in range(n_components_show):
                row = i // 5
                col = i % 5
                
                # Открытые глаза
                axes[0, col].plot(time, results['ssa']['open']['elementary_components'][i][:len(time)], 
                                linewidth=1, color='orange')
                axes[0, col].set_title(f'Компонент {i+1}')
                axes[0, col].grid(True, alpha=0.3)
                
                # Закрытые глаза
                axes[1, col].plot(time, results['ssa']['closed']['elementary_components'][i][:len(time)], 
                                linewidth=1, color='blue')
                axes[1, col].set_xlabel('Время (с)')
                axes[1, col].grid(True, alpha=0.3)
            
            axes[0, 0].set_ylabel('Открытые', fontweight='bold')
            axes[1, 0].set_ylabel('Закрытые', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with tab4:
            st.subheader("Сравнение методов Фурье и SSA")
            
            # Сравнение частот
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            conditions = ['Открытые', 'Закрытые']
            fourier_freqs = [
                results['fourier']['open']['alpha_frequency'],
                results['fourier']['closed']['alpha_frequency']
            ]
            ssa_freqs = [
                results['ssa']['open']['alpha_frequency'],
                results['ssa']['closed']['alpha_frequency']
            ]
            
            x = np.arange(len(conditions))
            width = 0.35
            
            axes[0].bar(x - width/2, fourier_freqs, width, label='Фурье', 
                       color='steelblue', alpha=0.7)
            axes[0].bar(x + width/2, ssa_freqs, width, label='SSA', 
                       color='coral', alpha=0.7)
            axes[0].set_ylabel('Частота альфа-пика (Гц)')
            axes[0].set_title('Сравнение частот альфа-ритма')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(conditions)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3, axis='y')
            
            # Частотное смещение
            methods = ['Фурье', 'SSA']
            shifts = [
                results['comparison']['frequency_shift']['fourier'],
                results['comparison']['frequency_shift']['ssa']
            ]
            
            axes[1].bar(methods, shifts, color=['steelblue', 'coral'], alpha=0.7)
            axes[1].set_ylabel('Частотное смещение (Гц)')
            axes[1].set_title('Смещение частоты между состояниями')
            axes[1].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            st.info(f"🎯 Более точный метод: **{results['comparison']['more_accurate'].upper()}**")
        
        with tab5:
            st.subheader("Детальный отчет")
            
            # Результаты в формате статьи
            st.markdown("### Результаты анализа (по методике из статьи)")
            st.markdown("---")
            
            open_freq = results['ssa']['open']['alpha_frequency']
            open_amp = results['ssa']['open']['alpha_amplitude']
            closed_freq = results['ssa']['closed']['alpha_frequency']
            closed_amp = results['ssa']['closed']['alpha_amplitude']
            
            if open_freq and open_amp:
                st.write(f"**Peak frequency with eyes open is {open_freq:.2f} Hz,**")
                st.write(f"and the average amplitude estimated as standard deviation "
                        f"is {open_amp:.2e} μV.")
            
            if closed_freq and closed_amp:
                st.write(f"\n**Peak frequency with eyes closed is {closed_freq:.2f} Hz,**")
                st.write(f"and the average amplitude is {closed_amp:.2e} μV.")
            
            st.markdown("---")
            
            # Дополнительная информация
            st.markdown("### Дополнительные показатели")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Фурье-анализ")
                st.write(f"- Альфа-ритм (открытые): {results['fourier']['open']['alpha_frequency']:.2f} Гц")
                st.write(f"- Альфа-ритм (закрытые): {results['fourier']['closed']['alpha_frequency']:.2f} Гц")
                st.write(f"- Отношение мощности: {results['fourier']['closed']['alpha_ratio']:.4f}")
            
            with col2:
                st.markdown("#### SSA-анализ")
                st.write(f"- Альфа-ритм (открытые): {open_freq:.2f} Гц")
                st.write(f"- Альфа-ритм (закрытые): {closed_freq:.2f} Гц")
                st.write(f"- Отношение амплитуд: {amp_ratio:.2f}x" if amp_ratio else "-")
        
        # Кнопка очистки
        if st.button("🗑️ Очистить результаты", use_container_width=True):
            if 'analysis_results' in st.session_state:
                del st.session_state['analysis_results']
            if 'open_data' in st.session_state:
                del st.session_state['open_data']
            if 'closed_data' in st.session_state:
                del st.session_state['closed_data']
            st.rerun()
    
    else:
        st.info("👆 Пожалуйста, загрузите CSV файлы в боковой панели для начала анализа.")


if __name__ == "__main__":
    main()

