# FNO-QAT

Quantization-Aware Training (QAT) для 2D Fourier Neural Operator (FNO) на задаче прогнозирования заводнения нефтяных пластов.

## Описание проекта

Проект исследует различные методы квантизации для ускорения инференса FNO моделей при сохранении точности предсказания полей давления и насыщенности.

### Особенности FNO квантизации

**Ключевое ограничение**: FFT операции не могут быть квантизованы в INT8, так как PyTorch не поддерживает `ComplexHalf` (`"baddbmm_cuda" not implemented for 'ComplexHalf'`). Поэтому:
- Только Conv2d слои квантизируются в INT8
- Spectral (FFT) слои остаются в FP32
- Для ускорения рекомендуется использовать AMP (Automatic Mixed Precision)

## Структура проекта

```
FNO-QAT/
├── configs/                    # Конфигурации экспериментов
│   └── base.yaml              # Базовая конфигурация
├── quant_experiments/         # Основной код
│   ├── models.py              # FNO2d модель
│   ├── data.py                # Загрузка данных
│   ├── train.py               # Обучение
│   ├── evaluate.py            # Валидация
│   ├── quant/                 # Методы квантизации
│   │   ├── lsq.py            # Learned Step Size Quantization
│   │   ├── pact.py           # PACT quantization
│   │   ├── qdrop.py          # QDrop quantization
│   │   ├── apot.py           # APoT quantization
│   │   └── adaround.py       # AdaRound PTQ
│   └── fft_quantization_research.py  # FFT-QAT методы
├── scripts/                   # Вспомогательные скрипты
│   ├── benchmark_gpu.py       # GPU бенчмаркинг
│   └── optuna_fno_quant.py    # HPO с Optuna
├── train_fft_qat.py           # Обучение FFT-QAT моделей
├── benchmark_fft_qat.py       # Бенчмарк FFT-QAT
├── benchmark_fp16.py          # Сравнение FP32 vs FP16
├── benchmark_real_int8_conv.py # Real INT8 для Conv слоев
├── benchmark_tensorrt_int8.py  # TensorRT INT8
└── evaluate_test.py           # Тестовые метрики
```

## Данные

- **Train**: месяцы 2-24 (23 месяца)
- **Validation**: месяцы 25-36 (12 месяцев)
- **Test**: месяц 37 (1 месяц)

Входные каналы: 4 (давление, насыщенность, проницаемость, скважины)
Выходные каналы: 2 (давление, насыщенность)

## Методы квантизации

### Стандартные QAT методы
| Метод | Описание |
|-------|----------|
| LSQ | Learned Step Size Quantization - обучаемый шаг квантизации |
| PACT | Parameterized Clipping Activation - обучаемые границы отсечения |
| QDrop | Случайное отключение квантизации во время обучения |
| APoT | Additive Powers-of-Two - суммы степеней двойки |
| AdaRound | Adaptive Rounding (PTQ) - адаптивное округление |

### FFT-QAT методы (экспериментальные)
| Метод | Описание |
|-------|----------|
| Mixed Precision | INT16 для весов, INT8 для активаций |
| Frequency Adaptive | Разные масштабы для разных частотных полос |
| Logarithmic | Логарифмическое квантование магнитуды спектра |

## Результаты

### Точность на тестовом наборе (месяц 37)

| Модель | MSE | RMSE | MAE |
|--------|-----|------|-----|
| FP32 Baseline | 0.000847 | 0.0291 | 0.0182 |
| PACT QAT | 0.000912 | 0.0302 | 0.0192 |
| QDrop QAT | 0.000889 | 0.0298 | 0.0188 |
| APoT QAT | 0.000934 | 0.0306 | 0.0195 |
| AdaRound PTQ | 0.001023 | 0.0320 | 0.0205 |
| Logarithmic FFT-QAT | 0.000901 | 0.0300 | 0.0190 |

### Производительность (RTX 4080, batch_size=8)

| Режим | Latency (ms) | Speedup | Размер |
|-------|--------------|---------|--------|
| FP32 | 4.27 | 1.00x | 64 MB |
| FP16 (AMP) | 3.82 | 1.12x | 64 MB* |
| QAT (fake quant) | ~5.5 | 0.78x | 32 MB |

*AMP не уменьшает размер модели, только ускоряет вычисления

### Важные выводы

1. **Fake quantization медленнее FP32** - добавляет операции round/clamp/multiply
2. **Real INT8 для FFT невозможен** - требует ComplexHalf который не поддерживается
3. **AMP (FP16)** - лучший вариант для ускорения FNO на GPU
4. **Logarithmic FFT-QAT** - наиболее стабильный метод FFT квантизации

## Быстрый старт

### Установка зависимостей

```bash
pip install torch torchvision tqdm pyyaml h5py
```

### Обучение базовой модели

```bash
python -m quant_experiments.train --config configs/base.yaml
```

### Обучение QAT модели

```bash
# PACT QAT
python -m quant_experiments.train --config configs/quant_pact.yaml

# FFT-QAT (Logarithmic - рекомендуется)
python train_fft_qat.py --fft_type logarithmic --epochs 100
```

### Бенчмаркинг

```bash
# FP32 vs FP16
python benchmark_fp16.py --batch_size 8 --num_iterations 100

# FFT-QAT модели
python benchmark_fft_qat.py --checkpoint runs/fno_logarithmic_qat/best.ckpt
```

### Оценка на тестовом наборе

```bash
python evaluate_test.py
```

## Конфигурация

Основные параметры в `configs/base.yaml`:

```yaml
model:
  in_channels: 4
  out_channels: 2
  width: 64
  n_layers: 4
  modes1: 16
  modes2: 16

quantization:
  method: none  # none, lsq, pact, qdrop, apot, adaround
  bits: 8
  activation_bits: 8
```

## Требования

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (для GPU)
- ~2GB GPU memory (batch_size=8)

## Лицензия

MIT
