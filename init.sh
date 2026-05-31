#!/bin/bash
# ===================================================================
# Docker container initialization — environment check only
# Model will be trained FROM SCRATCH at runtime (reproducible).
# ===================================================================
set -e

echo "============================================"
echo "  BDC2026 Baseline — Container Initialized  "
echo "============================================"

# Python version
echo "==> Python: $(python3 --version)"

# Detect device
echo "==> Checking device availability..."
python3 -c "
import torch
if torch.cuda.is_available():
    print(f'   CUDA GPU: {torch.cuda.get_device_name(0)}')
    print(f'   CUDA version: {torch.version.cuda}')
    print(f'   GPU count: {torch.cuda.device_count()}')
    print(f'   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
elif torch.backends.mps.is_available():
    print('   Using Apple MPS')
else:
    print('   Using CPU only')
print(f'   PyTorch: {torch.__version__}')
"

# TA-Lib check
python3 -c "import talib; print('   TA-Lib: OK')" 2>/dev/null || echo "   TA-Lib: MISSING!"

# RAM available
echo "==> System resources:"
free -h 2>/dev/null | grep Mem || echo "   (free not available)"
echo "   CPUs: $(nproc 2>/dev/null || python3 -c 'import os; print(os.cpu_count())')"

echo "==> Data files:"
ls -lh /app/data/*.csv 2>/dev/null || echo "   No CSV files in /app/data!"
echo "==> Training will start FROM SCRATCH with fixed seed."
echo "============================================"
