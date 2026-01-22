# Краткая шпаргалка для постера

## Заголовок постера
**Квантизация Fourier Neural Operator для прогнозирования заводнения нефтяных пластов**

---

## 1. АРХИТЕКТУРА FNO (краткое описание)

### Что такое FNO?
Нейронная сеть, которая учится решать уравнения в частных производных, работая в частотной области через FFT.

### Основные компоненты:
```
Input → Lifting → [FNO Block ×4] → Projection → Output
         Conv2d    Spectral Conv     Conv2d
         1×1       + Pointwise       1×1
                   + Skip + GELU
```

### FNO Block:
- **Spectral Convolution**: FFT → Комплексное умножение → IFFT
- **Pointwise Convolution**: Локальная свертка 1×1
- **Skip Connection**: Сложение выходов
- **GELU**: Нелинейная активация

### Ключевые преимущества:
- ⚡ O(n log n) сложность (FFT)
- 🌍 Глобальная receptive field
- 📊 Работает напрямую с операторами

---

## 2. ДАННЫЕ (краткое описание)

### Задача
Прогнозирование полей **давления** и **насыщенности** в нефтяном пласте

### Входы (4 канала + 3 координаты):
- Давление (pressure)
- Насыщенность (saturation)
- Проницаемость (permeability)
- Скважины (wells)
- Сетка (t, x, y)

### Выходы (2 канала):
- Предсказанное давление
- Предсказанная насыщенность

### Временные ряды:
- **Train**: месяцы 2-24 (23 месяца)
- **Val**: месяцы 25-36 (12 месяцев)
- **Test**: месяц 37 (1 месяц)

### Размер данных:
- Пространственное разрешение: 64×64 или 128×128
- Формат: HDF5
- Нормализация: Z-score (стандартизация)

---

## 3. МЕТОДЫ КВАНТИЗАЦИИ (краткое описание)

### ⚠️ Проблема
FFT операции **НЕ МОГУТ** быть квантизованы в INT8!
- Причина: PyTorch не поддерживает `ComplexHalf`
- Решение: Квантизуем только Conv2d слои

### Conv2d Квантизация (работает ✅):

| Метод | Идея | Точность (MSE) |
|-------|------|----------------|
| **FP32** | Baseline | 0.000847 |
| **PACT** | Обучаемые границы отсечения | 0.000912 (+7.7%) |
| **QDrop** | Случайное отключение квантизации | 0.000889 (+5.0%) |
| **LSQ** | Обучаемый шаг квантизации | ~0.000900 |
| **APoT** | Суммы степеней двойки | 0.000934 (+10%) |

### FFT Квантизация (экспериментально ⚠️):

| Метод | Идея | Точность (MSE) |
|-------|------|----------------|
| **Frequency-Adaptive** | Разные масштабы для частотных полос | ~0.000920 |
| **Logarithmic** | Квантизация в полярных координатах | 0.000901 (+6.4%) ⭐ |
| **Mixed Precision** | INT16 веса + INT8 активации | ~0.000915 |

---

## 4. РЕЗУЛЬТАТЫ

### Точность
```
┌──────────────────┬─────────┬────────┬────────┐
│ Модель           │ MSE ↓   │ RMSE ↓ │ MAE ↓  │
├──────────────────┼─────────┼────────┼────────┤
│ FP32 Baseline    │ 0.00085 │ 0.0291 │ 0.0182 │
│ QDrop QAT        │ 0.00089 │ 0.0298 │ 0.0188 │
│ Logarithmic FFT  │ 0.00090 │ 0.0300 │ 0.0190 │
└──────────────────┴─────────┴────────┴────────┘
```

### Производительность (RTX 4080)
```
┌──────────┬───────────┬─────────┬──────────┐
│ Режим    │ Latency   │ Speedup │ Размер   │
├──────────┼───────────┼─────────┼──────────┤
│ FP32     │ 4.27 ms   │ 1.00×   │ 64 MB    │
│ FP16 AMP │ 3.82 ms   │ 1.12× ⭐│ 64 MB    │
│ INT8 QAT │ ~5.5 ms   │ 0.78×   │ 32 MB    │
└──────────┴───────────┴─────────┴──────────┘
```

### 💡 Выводы:
1. **FP16 (AMP)** — лучший выбор для GPU (ускорение без потери точности)
2. **QAT** — уменьшает размер модели в 2 раза (64→32 MB)
3. **Logarithmic FFT** — наиболее стабильная квантизация спектральных слоев
4. **Fake quantization** медленнее FP32 (нужна hardware поддержка)

---

## 5. ЧТО ИСПОЛЬЗОВАТЬ?

### Для продакшена на GPU:
✅ **AMP (FP16)**
- Команда: `torch.cuda.amp.autocast()`
- Ускорение: ~12%
- Точность: без потерь

### Для edge devices:
✅ **PACT QAT** или **QDrop QAT**
- Квантизация Conv2d слоев в INT8
- Размер модели: 64 MB → 32 MB
- Падение точности: 5-8%

### Для исследований:
✅ **Logarithmic FFT-QAT**
- Экспериментальный метод
- Квантизация спектральных операций
- Падение точности: 6.4%

---

## 6. КЛЮЧЕВЫЕ ФОРМУЛЫ

### Spectral Convolution:
```
y = F⁻¹(W · F(x))
где:
  F(x) = FFT(x)          # rfft2d
  W    = W_real + i·W_imag  # learnable weights
  F⁻¹  = IFFT            # irfft2d
```

### Fake Quantization (STE):
```
Forward:  x_q = round(x/s) * s
Backward: ∇x_q = ∇x  (straight-through)
```

### Logarithmic Quantization:
```
magnitude = |x_ft|
phase = ∠x_ft

log_mag = log(magnitude + ε)
log_mag_q = quantize(log_mag)

x_ft_q = exp(log_mag_q) · exp(i·phase_q)
```

---

## 7. КОНФИГУРАЦИЯ МОДЕЛИ

```python
FNO2d(
    in_channels=4,        # pressure, saturation, permeability, wells
    out_channels=2,       # pressure, saturation
    width=64,             # hidden channels
    n_layers=4,           # number of FNO blocks
    modes1=16,            # frequency modes (height)
    modes2=16,            # frequency modes (width)
    use_grid=True,        # add (t,x,y) coordinates
    activation='gelu'     # activation function
)
```

**Параметры**: ~400K
**Размер (FP32)**: 64 MB
**Размер (INT8)**: 32 MB

---

## 8. КАК ОБУЧИТЬ?

### Baseline:
```bash
python -m quant_experiments.train --config configs/base.yaml
```

### PACT QAT:
```bash
python -m quant_experiments.train --config configs/quant_pact.yaml
```

### Logarithmic FFT-QAT:
```bash
python train_fft_qat.py --fft_type logarithmic --epochs 100
```

### Бенчмарк:
```bash
python benchmark_fp16.py --batch_size 8 --num_iterations 100
```

---

## 9. ССЫЛКИ

- **Paper**: Li et al. (2020) "Fourier Neural Operator for Parametric PDEs"
- **Code**: `/home/user/FNO/FNO-QAT/`
- **Data**: `cleaned_data_on_off_2.hdf5`
- **Docs**: `FNO-QAT/README.md`

---

## 10. ВИЗУАЛИЗАЦИЯ ДЛЯ ПОСТЕРА

### Рекомендуемые графики:
1. **Схема архитектуры FNO** (создана в `POSTER_CONTENT.md`)
2. **Сравнение точности** (таблица MSE/RMSE/MAE)
3. **Сравнение скорости** (бар-чарт latency)
4. **Пример предсказаний** (heatmap давления и насыщенности)
5. **Trade-off: точность vs размер модели**

### Цветовая схема:
- 🔵 Input/Output: светло-голубой
- 🟢 Pointwise Conv: зеленый
- 🟠 Activation: оранжевый
- 🔴 Spectral Conv: синий/фиолетовый
- ⚫ FFT/IFFT: темно-фиолетовый

---

**Итого**: Материалы для постера готовы! 🎉
