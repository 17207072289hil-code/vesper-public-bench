#!/usr/bin/env bash
# Generic Public Cloud Dispatch Entrypoint (deep_relabel / cloud_train / selfplay / boomerang)
# Usage: bash scripts/cloud_dispatch.sh "$MODE" "$SHARD" "$GAMES" "$NODES" "$EXTRA_ARGS"
set -euo pipefail

MODE="${1:-deep_relabel}"
SHARD="${2:-1}"
GAMES="${3:-200}"
NODES="${4:-8192}"
EXTRA_ARGS="${5:-}"
RUN_NO="${GITHUB_RUN_NUMBER:-0}"

mkdir -p out_pkg
rm -rf out_pkg/*

if [[ "$EXTRA_ARGS" == *"--boomerang"* ]]; then
  echo "[cloud_dispatch] routing to sanitized boomerang MIT cloud runner: run=${RUN_NO} wave=${NODES} shard=${SHARD} games=${GAMES}"
  export MODE="nnue_sample"
  export GAMES_PER_SHARD="${GAMES}"
  export WAVE_ID="${NODES}"
  export SHARD="${SHARD}"
  export RUN_NO="${RUN_NO}"
  chmod +x scripts/boomerang_cloud_run.sh
  exec bash scripts/boomerang_cloud_run.sh
fi

EXTRA_ARR=()
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_ARGS)
fi

case "$MODE" in
  deep_relabel)
    echo "[cloud_dispatch] mode=deep_relabel run=${RUN_NO} shard=${SHARD} games=${GAMES} nodes=${NODES}"
    g++ -O3 -std=c++20 -march=native -Wall -Wextra -Werror -pthread -Iinclude \
      src/public_deep_teacher.cpp -o public_deep_teacher
    SEED=$((2026120600 + RUN_NO * 100 + SHARD))
    RAW_OUT="out_pkg/deep_${NODES}n_shard_${SHARD}.jsonl"
    ./public_deep_teacher \
      --nodes "${NODES}" \
      --games "${GAMES}" \
      --seed "${SEED}" \
      --out "${RAW_OUT}" \
      "${EXTRA_ARR[@]}" | tee "out_pkg/summary_${SHARD}.txt"
    gzip -6 "${RAW_OUT}"
    GZ_NAME="deep_${NODES}n_shard_${SHARD}.jsonl.gz"
    (
      cd out_pkg
      sha256sum "${GZ_NAME}" > "deep_${NODES}n_shard_${SHARD}.sha256"
      cp "deep_${NODES}n_shard_${SHARD}.sha256" SHA256SUMS.txt
    )
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      cat "out_pkg/summary_${SHARD}.txt" >> "${GITHUB_STEP_SUMMARY}"
    fi
    ;;

  cloud_train)
    echo "[cloud_dispatch] mode=cloud_train run=${RUN_NO} shard=${SHARD} games=${GAMES} nodes=${NODES}"
    mkdir -p train_data
    TAG="${TRAIN_RELEASE_TAG:-}"
    REPO="${GITHUB_REPOSITORY:-}"
    PASS_ARGS=()
    i=0
    while [[ $i -lt ${#EXTRA_ARR[@]} ]]; do
      tok="${EXTRA_ARR[$i]}"
      if [[ "$tok" == "--tag" && $((i + 1)) -lt ${#EXTRA_ARR[@]} ]]; then
        TAG="${EXTRA_ARR[$((i + 1))]}"
        i=$((i + 2))
      elif [[ "$tok" == "--repo" && $((i + 1)) -lt ${#EXTRA_ARR[@]} ]]; then
        REPO="${EXTRA_ARR[$((i + 1))]}"
        i=$((i + 2))
      else
        PASS_ARGS+=("$tok")
        i=$((i + 1))
      fi
    done

    if [[ -n "$TAG" ]]; then
      echo "[cloud_dispatch] Downloading corpus from release tag=${TAG}"
      if [[ -n "$REPO" ]]; then
        gh release download "$TAG" --repo "$REPO" --pattern "*.jsonl.gz" --dir train_data --clobber
      else
        gh release download "$TAG" --pattern "*.jsonl.gz" --dir train_data --clobber
      fi
    fi

    if [[ ! -f src/cloud_train_v5.cpp ]]; then
      echo "[cloud_dispatch] ERROR: src/cloud_train_v5.cpp not found yet (hook ready)." | tee "out_pkg/summary_${SHARD}.txt"
      exit 1
    fi

    g++ -O3 -std=c++20 -march=native -Wall -Wextra -Werror -pthread -Iinclude \
      src/cloud_train_v5.cpp -o cloud_train_v5
    ./cloud_train_v5 \
      --shard "${SHARD}" \
      --data-dir train_data \
      --out-dir out_pkg \
      "${PASS_ARGS[@]}" | tee "out_pkg/summary_${SHARD}.txt"

    (
      cd out_pkg
      find . -maxdepth 1 -type f ! -name "SHA256SUMS.txt" -printf "%f\n" | sort | xargs -r sha256sum > SHA256SUMS.txt
    )
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      cat "out_pkg/summary_${SHARD}.txt" >> "${GITHUB_STEP_SUMMARY}"
    fi
    ;;

  selfplay)
    echo "[cloud_dispatch] mode=selfplay run=${RUN_NO} shard=${SHARD} games=${GAMES} nodes=${NODES}"
    g++ -O3 -std=c++20 -march=native -Wall -Wextra -Werror -pthread -Iinclude \
      src/public_selfplay_bench.cpp -o public_selfplay
    SEED=$((2026120500 + RUN_NO * 100 + SHARD))
    RAW_OUT="out_pkg/shard_${SHARD}.jsonl"
    ./public_selfplay \
      --games "${GAMES}" \
      --nodes "${NODES}" \
      --seed "${SEED}" \
      --out "${RAW_OUT}" \
      "${EXTRA_ARR[@]}" | tee "out_pkg/summary_${SHARD}.txt"
    gzip -6 "${RAW_OUT}"
    (
      cd out_pkg
      sha256sum "shard_${SHARD}.jsonl.gz" > "shard_${SHARD}.sha256"
      cp "shard_${SHARD}.sha256" SHA256SUMS.txt
    )
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      cat "out_pkg/summary_${SHARD}.txt" >> "${GITHUB_STEP_SUMMARY}"
    fi
    ;;

  *)
    echo "[cloud_dispatch] Unknown mode: ${MODE} (expected: deep_relabel | cloud_train | selfplay)" >&2
    exit 2
    ;;
esac
