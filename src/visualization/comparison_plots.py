"""
Модуль визуализации сравнения результатов
"""

import numpy as np
import matplotlib.pyplot as plt


class ComparisonPlotter:
    """Класс для визуализации сравнения результатов анализа"""
    
    def plot_method_comparison(self, fourier_results, ssa_results, save_path=None):
        """
        Сравнение методов Фурье и SSA
        
        Parameters:
        -----------
        fourier_results : dict
            Результаты Фурье-анализа
        ssa_results : dict
            Результаты SSA-анализа
        save_path : str, optional
            Путь для сохранения
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Сравнение методов Фурье и SSA', fontsize=16)
        
        conditions = ['Открытые', 'Закрытые']
        
        # 1. Сравнение частот
        fourier_freqs = [
            fourier_results['open'].get('alpha_frequency'),
            fourier_results['closed'].get('alpha_frequency')
        ]
        ssa_freqs = [
            ssa_results['open'].get('alpha_frequency'),
            ssa_results['closed'].get('alpha_frequency')
        ]
        
        x = np.arange(len(conditions))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, fourier_freqs, width, label='Фурье', 
                      color='steelblue', alpha=0.7)
        axes[0, 0].bar(x + width/2, ssa_freqs, width, label='SSA', 
                      color='coral', alpha=0.7)
        axes[0, 0].set_ylabel('Частота альфа-пика (Гц)', fontsize=12)
        axes[0, 0].set_title('Сравнение частот альфа-ритма', fontsize=12)
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(conditions)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. Сравнение амплитуд
        fourier_amps = [
            fourier_results['open'].get('alpha_power'),
            fourier_results['closed'].get('alpha_power')
        ]
        ssa_amps = [
            ssa_results['open'].get('alpha_amplitude'),
            ssa_results['closed'].get('alpha_amplitude')
        ]
        
        axes[0, 1].bar(x - width/2, fourier_amps, width, label='Фурье', 
                      color='steelblue', alpha=0.7)
        axes[0, 1].bar(x + width/2, ssa_amps, width, label='SSA', 
                      color='coral', alpha=0.7)
        axes[0, 1].set_ylabel('Амплитуда', fontsize=12)
        axes[0, 1].set_title('Сравнение амплитуд', fontsize=12)
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(conditions)
        axes[0, 1].set_yscale('log')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. Частотное смещение
        freq_shift_fourier = abs(fourier_freqs[1] - fourier_freqs[0]) if all(fourier_freqs) else None
        freq_shift_ssa = abs(ssa_freqs[1] - ssa_freqs[0]) if all(ssa_freqs) else None
        
        methods = ['Фурье', 'SSA']
        shifts = [freq_shift_fourier, freq_shift_ssa]
        
        axes[1, 0].bar(methods, shifts, color=['steelblue', 'coral'], alpha=0.7)
        axes[1, 0].set_ylabel('Частотное смещение (Гц)', fontsize=12)
        axes[1, 0].set_title('Смещение частоты между состояниями', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. Отношение амплитуд
        amp_ratio_fourier = (fourier_amps[1] / fourier_amps[0] 
                           if all(fourier_amps) and fourier_amps[0] != 0 else None)
        amp_ratio_ssa = (ssa_amps[1] / ssa_amps[0] 
                        if all(ssa_amps) and ssa_amps[0] != 0 else None)
        
        ratios = [amp_ratio_fourier, amp_ratio_ssa]
        
        axes[1, 1].bar(methods, ratios, color=['steelblue', 'coral'], alpha=0.7)
        axes[1, 1].set_ylabel('Отношение амплитуд', fontsize=12)
        axes[1, 1].set_title('Усиление при закрытых глазах', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].axhline(y=1.5, color='r', linestyle='--', 
                          label='Минимальный порог')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_cognitive_indicators(self, indicators, save_path=None):
        """
        Визуализация когнитивных показателей
        
        Parameters:
        -----------
        indicators : dict
            Словарь с когнитивными показателями
        save_path : str, optional
            Путь для сохранения
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Когнитивные показатели', fontsize=16)
        
        # 1. Частоты
        conditions = ['Открытые', 'Закрытые']
        freqs = [
            indicators.get('open_alpha_frequency'),
            indicators.get('closed_alpha_frequency')
        ]
        
        axes[0].bar(conditions, freqs, color=['orange', 'blue'], alpha=0.7)
        axes[0].set_ylabel('Частота альфа-ритма (Гц)', fontsize=12)
        axes[0].set_title('Частота альфа-ритма', fontsize=12)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Добавление значений
        for i, v in enumerate(freqs):
            if v:
                axes[0].text(i, v + 0.1, f'{v:.2f}', ha='center', va='bottom')
        
        # 2. Амплитуды
        amps = [
            indicators.get('open_alpha_amplitude'),
            indicators.get('closed_alpha_amplitude')
        ]
        
        axes[1].bar(conditions, amps, color=['orange', 'blue'], alpha=0.7)
        axes[1].set_ylabel('Амплитуда (мкВ)', fontsize=12)
        axes[1].set_title('Амплитуда альфа-ритма', fontsize=12)
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

