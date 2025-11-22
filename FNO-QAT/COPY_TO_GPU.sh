#!/bin/bash

# Цвета для вывода
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Создание архива для RTX 4080${NC}"
echo -e "${BLUE}========================================${NC}"

# Создать архив
echo -e "\n${GREEN}Создаю архив fft_qat_full.tar.gz...${NC}"
tar -czf fft_qat_full.tar.gz \
    train_fft_qat.py \
    benchmark_fft_qat.py \
    train_all_fft_qat.sh \
    benchmark_all.sh \
    QUICKSTART.md \
    RUN_ON_GPU.md \
    FFT_QAT_README.md \
    FFT_QUANTIZATION_RESEARCH.md \
    FILES_CREATED.md \
    quant_experiments/fft_quantization_research.py \
    quant_experiments/__init__.py \
    quant_experiments/data.py \
    quant_experiments/models.py \
    quant_experiments/utils.py \
    configs/ \
    runs/fno_fp32/ \
    2>/dev/null

echo -e "${GREEN}✓ Архив создан: fft_qat_full.tar.gz${NC}"

# Размер архива
SIZE=$(du -h fft_qat_full.tar.gz | cut -f1)
echo -e "${GREEN}Размер: ${SIZE}${NC}"

echo -e "\n${BLUE}========================================${NC}"
echo -e "${BLUE}Копирование на GPU машину${NC}"
echo -e "${BLUE}========================================${NC}"

echo -e "\nВыполни на GPU машине:"
echo -e "${GREEN}scp user@this-machine:$(pwd)/fft_qat_full.tar.gz .${NC}"
echo -e "${GREEN}tar -xzf fft_qat_full.tar.gz${NC}"
echo -e "${GREEN}chmod +x train_all_fft_qat.sh benchmark_all.sh${NC}"
echo -e "${GREEN}./train_all_fft_qat.sh${NC}"

echo -e "\nИли напрямую через scp:"
echo -e "${GREEN}scp fft_qat_full.tar.gz user@gpu-machine:/path/to/destination/${NC}"

echo -e "\n${BLUE}========================================${NC}"
echo -e "${BLUE}Готово!${NC}"
echo -e "${BLUE}========================================${NC}"
