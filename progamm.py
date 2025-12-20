import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.fft
from scipy.signal import welch, butter, filtfilt, detrend, spectrogram
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class EEGAlphaAnalyzer:
    def __init__(self, sampling_rate=100):
        """
        Инициализация анализатора ЭЭГ
        sampling_rate: частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
        self.alpha_band = (8, 13)  # Альфа-диапазон
        self.eeg_channels = None
        
    def load_eeg_data(self, filepath, condition='closed'):
        """
        Загрузка данных ЭЭГ
        condition: 'closed' или 'open' (глаза)
        """
        df = pd.read_csv(filepath)
        
        # Определение каналов ЭЭГ (исключаем временные метки и триггеры)
        eeg_cols = [col for col in df.columns if col not in ['time', 'trigger']]
        self.eeg_channels = df[eeg_cols]
        
        print(f"Загружено данных: {len(df)} отсчетов, {len(eeg_cols)} каналов")
        print(f"Состояние: {condition}")
        
        return self.eeg_channels
    
    def preprocess_eeg(self, data, channel_idx=0):
        """
        Предобработка сигнала ЭЭГ
        """
        # Выбор канала для анализа (по умолчанию центральный)
        eeg_signal = data.iloc[:, channel_idx].values
        
        # 1. Удаление линейного тренда
        eeg_signal = detrend(eeg_signal)
        
        # 2. Фильтрация для удаления сетевой помехи 50 Гц
        b, a = butter(4, [49/(self.sampling_rate/2), 51/(self.sampling_rate/2)], 
                     btype='bandstop')
        eeg_signal = filtfilt(b, a, eeg_signal)
        
        # 3. Полосовая фильтрация 1-40 Гц
        b, a = butter(4, [1/(self.sampling_rate/2), 40/(self.sampling_rate/2)], 
                     btype='band')
        eeg_signal = filtfilt(b, a, eeg_signal)
        
        return eeg_signal
    
    def compute_fft_spectrum(self, signal_data):
        """
        Вычисление спектра Фурье
        """
        n = len(signal_data)
        freq = np.fft.fftfreq(n, d=1/self.sampling_rate)
        
        # Вычисление FFT
        fft_values = np.fft.fft(signal_data)
        power_spectrum = np.abs(fft_values[:n//2])**2
        freq_pos = freq[:n//2]
        
        return freq_pos, power_spectrum
    
    def detect_alpha_peak(self, freq, power, method='fft'):
        """
        Обнаружение альфа-пика
        """
        # Определение индексов альфа-диапазона
        alpha_mask = (freq >= self.alpha_band[0]) & (freq <= self.alpha_band[1])
        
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
    
    def wavelet_analysis(self, signal_data, scales=np.arange(1, 50)):
        """
        Вейвлет-анализ для более точного определения частот
        """
        # Используем вейвлет Морле
        coefficients = []
        
        for scale in scales:
            # Простой вейвлет Морле
            wavelet = np.exp(2j * np.pi * scale * 
                           np.linspace(-1, 1, len(signal_data)))
            coeff = np.convolve(signal_data, wavelet, mode='same')
            coefficients.append(np.abs(coeff))
        
        return np.array(coefficients)
    
    def singular_spectrum_analysis(self, signal_data, window_size=100):
        """
        Анализ сингулярного спектра (SSA)
        """
        n = len(signal_data)
        k = n - window_size + 1
        
        # 1. Вложение: создание траекторной матрицы
        X = np.zeros((window_size, k))
        for i in range(k):
            X[:, i] = signal_data[i:i+window_size]
        
        # 2. Сингулярное разложение
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        
        # 3. Реконструкция (берем первые 5 компонент для анализа)
        num_components = 5
        reconstructed = np.zeros_like(X)
        
        for i in range(num_components):
            reconstructed += s[i] * np.outer(U[:, i], Vt[i, :])
        
        # 4. Восстановление сигнала
        reconstructed_signal = np.zeros(n)
        count = np.zeros(n)
        
        for i in range(window_size):
            for j in range(k):
                reconstructed_signal[i+j] += reconstructed[i, j]
                count[i+j] += 1
        
        reconstructed_signal /= np.where(count > 0, count, 1)
        
        return reconstructed_signal, s
    
    def analyze_eeg_condition(self, filepath, condition='closed', 
                            channel_idx=0, visualize=True):
        """
        Полный анализ для одного состояния
        """
        # Загрузка и предобработка
        data = self.load_eeg_data(filepath, condition)
        processed_signal = self.preprocess_eeg(data, channel_idx)
        
        # FFT анализ
        freq, power = self.compute_fft_spectrum(processed_signal)
        alpha_freq, alpha_power = self.detect_alpha_peak(freq, power)
        
        # SSA анализ
        ssa_signal, singular_values = self.singular_spectrum_analysis(
            processed_signal[:1000]  # Берем первые 1000 отсчетов для SSA
        )
        
        # Вейвлет анализ
        wavelet_coeffs = self.wavelet_analysis(processed_signal[:500])
        
        results = {
            'condition': condition,
            'alpha_frequency': alpha_freq,
            'alpha_power': alpha_power,
            'total_power': np.sum(power),
            'alpha_ratio': alpha_power / np.sum(power) if alpha_power else 0,
            'singular_values': singular_values[:10],  # Первые 10 сингулярных значений
            'signal_variance': np.var(processed_signal)
        }
        
        if visualize:
            self._visualize_results(processed_signal, freq, power, 
                                  alpha_freq, alpha_power, condition)
        
        return results
    
    def compare_conditions(self, closed_eyes_file, open_eyes_file, 
                         channel_idx=0):
        """
        Сравнение состояний с открытыми и закрытыми глазами
        """
        print("=" * 50)
        print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ ЭЭГ")
        print("=" * 50)
        
        # Анализ закрытых глаз
        closed_results = self.analyze_eeg_condition(
            closed_eyes_file, 'closed', channel_idx, visualize=True
        )
        
        # Анализ открытых глаз
        open_results = self.analyze_eeg_condition(
            open_eyes_file, 'open', channel_idx, visualize=True
        )
        
        # Сравнение результатов
        comparison = self._compare_results(closed_results, open_results)
        
        # Визуализация сравнения
        self._visualize_comparison(closed_results, open_results)
        
        return closed_results, open_results, comparison
    
    def _compare_results(self, closed_results, open_results):
        """
        Сравнение результатов и определение отклонений
        """
        comparison = {
            'alpha_freq_difference': abs(closed_results['alpha_frequency'] - 
                                       open_results['alpha_frequency']) 
                                       if closed_results['alpha_frequency'] and 
                                          open_results['alpha_frequency'] else None,
            'alpha_power_ratio': closed_results['alpha_power'] / open_results['alpha_power'] 
                               if closed_results['alpha_power'] and 
                                  open_results['alpha_power'] else None,
            'alpha_ratio_difference': closed_results['alpha_ratio'] - open_results['alpha_ratio']
        }
        
        # Критерии для определения нормы/отклонений
        deviations = []
        
        # 1. Проверка наличия альфа-пика при закрытых глазах
        if closed_results['alpha_frequency'] is None:
            deviations.append("Отсутствие выраженного альфа-ритма при закрытых глазах")
        else:
            # 2. Проверка частоты альфа-ритма
            if not (8 <= closed_results['alpha_frequency'] <= 13):
                deviations.append(f"Альфа-ритм вне нормального диапазона: "
                                f"{closed_results['alpha_frequency']:.2f} Гц")
            
            # 3. Проверка соотношения мощности при закрытых/открытых глазах
            if comparison['alpha_power_ratio'] and comparison['alpha_power_ratio'] < 1.5:
                deviations.append(f"Слабое усиление альфа-ритма при закрытых глазах "
                                f"(коэффициент: {comparison['alpha_power_ratio']:.2f})")
            
            # 4. Проверка доминирующей частоты
            if closed_results['alpha_frequency'] < 8:
                deviations.append("Низкочастотный альфа-ритм (возможна патология)")
            elif closed_results['alpha_frequency'] > 13:
                deviations.append("Высокочастотный альфа-ритм (возможна патология)")
        
        comparison['deviations'] = deviations
        comparison['is_normal'] = len(deviations) == 0
        
        return comparison
    
    def _visualize_results(self, signal, freq, power, 
                          alpha_freq, alpha_power, condition):
        """
        Визуализация результатов для одного состояния
        """
        fig, axes = plt.subplots(3, 2, figsize=(15, 10))
        fig.suptitle(f'Анализ ЭЭГ: {condition} глаза', fontsize=16)
        
        # 1. Исходный сигнал
        time = np.arange(len(signal)) / self.sampling_rate
        axes[0, 0].plot(time[:500], signal[:500])
        axes[0, 0].set_xlabel('Время (с)')
        axes[0, 0].set_ylabel('Амплитуда (мкВ)')
        axes[0, 0].set_title('Обработанный сигнал ЭЭГ')
        axes[0, 0].grid(True)
        
        # 2. Спектр мощности
        axes[0, 1].plot(freq, power)
        axes[0, 1].set_xlabel('Частота (Гц)')
        axes[0, 1].set_ylabel('Мощность')
        axes[0, 1].set_title('Спектр мощности')
        axes[0, 1].set_xlim([0, 40])
        axes[0, 1].grid(True)
        
        # Выделение альфа-диапазона
        alpha_range = (freq >= 8) & (freq <= 13)
        axes[0, 1].fill_between(freq[alpha_range], 0, power[alpha_range], 
                               alpha=0.3, color='yellow', label='Альфа-диапазон')
        
        if alpha_freq:
            axes[0, 1].plot(alpha_freq, alpha_power, 'ro', 
                          label=f'Альфа-пик: {alpha_freq:.2f} Гц')
        axes[0, 1].legend()
        
        # 3. Спектрограмма
        f, t, Sxx = spectrogram(signal[:1000], self.sampling_rate)
        im = axes[1, 0].pcolormesh(t, f, np.log(Sxx + 1), shading='gouraud')
        axes[1, 0].set_ylabel('Частота (Гц)')
        axes[1, 0].set_xlabel('Время (с)')
        axes[1, 0].set_title('Спектрограмма')
        plt.colorbar(im, ax=axes[1, 0])
        
        # 4. Распределение мощности по диапазонам
        bands = {
            'Дельта (0.5-4 Гц)': (0.5, 4),
            'Тета (4-8 Гц)': (4, 8),
            'Альфа (8-13 Гц)': (8, 13),
            'Бета (13-30 Гц)': (13, 30),
            'Гамма (30-45 Гц)': (30, 45)
        }
        
        band_powers = []
        band_labels = []
        for label, (low, high) in bands.items():
            mask = (freq >= low) & (freq <= high)
            if np.any(mask):
                band_powers.append(np.sum(power[mask]))
                band_labels.append(label)
        
        axes[1, 1].bar(band_labels, band_powers)
        axes[1, 1].set_title('Распределение мощности по частотным диапазонам')
        axes[1, 1].set_ylabel('Мощность')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 5. Вейвлет-анализ
        scales = np.arange(1, 50)
        wavelet_coeffs = self.wavelet_analysis(signal[:500])
        im2 = axes[2, 0].imshow(wavelet_coeffs, aspect='auto', 
                               extent=[0, 5, scales[-1], scales[0]],
                               cmap='viridis')
        axes[2, 0].set_xlabel('Время (с)')
        axes[2, 0].set_ylabel('Масштаб (частота)')
        axes[2, 0].set_title('Вейвлет-анализ')
        plt.colorbar(im2, ax=axes[2, 0])
        
        # 6. Статистика
        stats_text = f"""
        Статистика:
        Длина сигнала: {len(signal)} отсчетов
        Длительность: {len(signal)/self.sampling_rate:.1f} сек
        Дисперсия: {np.var(signal):.2f}
        Среднее: {np.mean(signal):.2f}
        """
        
        if alpha_freq:
            stats_text += f"""
        Альфа-ритм:
        Частота: {alpha_freq:.2f} Гц
        Мощность: {alpha_power:.2e}
        Доля в общем спектре: {alpha_power/np.sum(power)*100:.1f}%
        """
        
        axes[2, 1].text(0.1, 0.5, stats_text, fontsize=10, 
                       verticalalignment='center')
        axes[2, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def _visualize_comparison(self, closed_results, open_results):
        """
        Визуализация сравнения двух состояний
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Сравнение ЭЭГ при открытых и закрытых глазах', fontsize=16)
        
        # 1. Сравнение частот альфа-ритма
        conditions = ['Закрытые', 'Открытые']
        alpha_freqs = [closed_results['alpha_frequency'], 
                      open_results['alpha_frequency']]
        
        axes[0, 0].bar(conditions, alpha_freqs, color=['blue', 'orange'])
        axes[0, 0].set_ylabel('Частота альфа-пика (Гц)')
        axes[0, 0].set_title('Сравнение частоты альфа-ритма')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Добавление значений на столбцы
        for i, v in enumerate(alpha_freqs):
            if v:
                axes[0, 0].text(i, v + 0.1, f'{v:.2f}', 
                              ha='center', va='bottom')
        
        # 2. Сравнение мощности альфа-ритма
        alpha_powers = [closed_results['alpha_power'], 
                       open_results['alpha_power']]
        
        axes[0, 1].bar(conditions, alpha_powers, color=['blue', 'orange'])
        axes[0, 1].set_ylabel('Мощность альфа-пика')
        axes[0, 1].set_title('Сравнение мощности альфа-ритма')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Сравнение отношения альфа/общая мощность
        alpha_ratios = [closed_results['alpha_ratio'], 
                       open_results['alpha_ratio']]
        
        axes[1, 0].bar(conditions, alpha_ratios, color=['blue', 'orange'])
        axes[1, 0].set_ylabel('Доля альфа-ритма в спектре')
        axes[1, 0].set_title('Относительная мощность альфа-ритма')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Текст с заключением
        comparison = self._compare_results(closed_results, open_results)
        
        conclusion_text = "ЗАКЛЮЧЕНИЕ:\n\n"
        
        if closed_results['alpha_frequency'] and open_results['alpha_frequency']:
            freq_diff = comparison['alpha_freq_difference']
            power_ratio = comparison['alpha_power_ratio']
            
            conclusion_text += f"Частотное смещение: {freq_diff:.2f} Гц\n"
            conclusion_text += f"Усиление мощности при закрытых глазах: {power_ratio:.2f}x\n\n"
            
            # Оценка нормы
            if comparison['is_normal']:
                conclusion_text += "✓ РЕЗУЛЬТАТ В НОРМЕ\n"
                conclusion_text += "- Выраженный альфа-ритм при закрытых глазах\n"
                conclusion_text += "- Частота в диапазоне 8-13 Гц\n"
                conclusion_text += "- Усиление при закрытых глазах > 1.5x"
            else:
                conclusion_text += "⚠ ВОЗМОЖНЫ ОТКЛОНЕНИЯ:\n"
                for deviation in comparison['deviations']:
                    conclusion_text += f"- {deviation}\n"
        else:
            conclusion_text += "Не удалось обнаружить альфа-ритм в одном из состояний"
        
        axes[1, 1].text(0.1, 0.5, conclusion_text, fontsize=11,
                       verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Вывод текстового заключения
        print("\n" + "="*50)
        print("ИТОГОВОЕ ЗАКЛЮЧЕНИЕ")
        print("="*50)
        print(conclusion_text)

# Пример использования
def main():
    # Инициализация анализатора
    analyzer = EEGAlphaAnalyzer(sampling_rate=100)
    
    # Примерные пути к файлам (замените на реальные)
    closed_eyes_file = "closed_eyes.csv"  # Файл с закрытыми глазами
    open_eyes_file = "open_eyes.csv"      # Файл с открытыми глазами
    
    try:
        # Сравнительный анализ
        closed_res, open_res, comparison = analyzer.compare_conditions(
            closed_eyes_file,
            open_eyes_file,
            channel_idx=0  # Анализ первого канала
        )
        
        # Дополнительная детальная информация
        print("\nДЕТАЛЬНАЯ ИНФОРМАЦИЯ:")
        print(f"Альфа-ритм при закрытых глазах: {closed_res['alpha_frequency']:.2f} Гц")
        print(f"Альфа-ритм при открытых глазах: {open_res['alpha_frequency']:.2f} Гц")
        print(f"Смещение частоты: {comparison['alpha_freq_difference']:.2f} Гц")
        
    except FileNotFoundError as e:
        print(f"Ошибка: Файл не найден. {e}")
        print("Пожалуйста, укажите правильные пути к файлам.")
        
    except Exception as e:
        print(f"Произошла ошибка: {e}")
        print("Убедитесь, что данные в правильном формате.")

if __name__ == "__main__":
    main()