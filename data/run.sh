#!/bin/bash
# ===================================================================
# Docker container entry point for competition scoring
#
# Competition requirements:
#   - Train from scratch with fixed seeds (reproducible)
#   - Predict top-5 stocks → /app/output/result.csv
#   - No internet access at runtime
#   - Max: 8h train + 5min predict, 10GB image, 16GB RAM, 8GB VRAM
# ===================================================================
set -e

echo "============================================"
echo "  BDC2026 — Training & Prediction Pipeline   "
echo "  Started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

# -------------------------------------------------------------------
# Step 0: Environment check
# -------------------------------------------------------------------
/bin/bash /app/init.sh

# -------------------------------------------------------------------
# Step 1: Train from scratch (MANDATORY for reproducibility)
# -------------------------------------------------------------------
echo ""
echo "==> Step 1/2: Training model from scratch..."
echo "    Hardware: i7-13650H, 16GB RAM, RTX 4060 8GB VRAM"
echo "    Time limit: 8 hours"
echo ""

START_TIME=$(date +%s)
/bin/bash /app/train.sh
END_TIME=$(date +%s)
TRAIN_MINUTES=$(( (END_TIME - START_TIME) / 60 ))
echo ""
echo "==> Training completed in ${TRAIN_MINUTES} minutes."

# -------------------------------------------------------------------
# Step 2: Predict (max 5 minutes)
# -------------------------------------------------------------------
echo ""
echo "==> Step 2/2: Running prediction (5 min limit)..."
echo ""

START_TIME=$(date +%s)
/bin/bash /app/test.sh
END_TIME=$(date +%s)
PREDICT_SECONDS=$(( END_TIME - START_TIME ))
echo ""
echo "==> Prediction completed in ${PREDICT_SECONDS} seconds."

# -------------------------------------------------------------------
# Step 3: Verify output
# -------------------------------------------------------------------
echo ""
echo "============================================"
if [ -f /app/output/result.csv ]; then
    echo "  SUCCESS: Prediction saved!"
    echo "  File: /app/output/result.csv"
    echo "  Contents:"
    cat /app/output/result.csv
else
    echo "  ERROR: No result.csv generated!"
    exit 1
fi
echo "============================================"
echo "  Finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"
