#!/bin/bash
# Headless demo: semantic vs. plain ORB matching + ORB-SLAM2 map initialisation on the
# bundled KITTI 00 pair (frames 000000 -> 000010), compared with the bundled ground truth.
#
# Pass criterion (fixed before the first run):
#   both initialisations (semantic and plain) succeed, and the semantic one has
#   rotation error < 1 deg and translation-direction error < 5 deg.
# Whether semantic <= plain is reported for information only (one pair cannot test the
# paper's statistical claim).
#
# Env: DEMO_DATA (default /opt/sgfm/src/sample_input_directory)
#      DEMO_SUPERPOINT=1 also runs the SuperPoint extractor (informational)
set -u
SRC=/opt/sgfm/src
DATA="${DEMO_DATA:-$SRC/sample_input_directory}"
BIN=/opt/sgfm/bin
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$SRC" || exit 1   # SPextractor loads ./weights/superpoint.pt

value() { grep -m1 "^$1:" "$2" | awk '{print $NF}'; }

echo "[demo] data: $DATA"
"$BIN/main_pair" "$DATA" 2>&1 | tee "$WORK/orb.log"
rc=${PIPESTATUS[0]}

if [ "${DEMO_SUPERPOINT:-0}" = "1" ]; then
  mkdir -p "$WORK/sp"
  ln -s "$DATA/images" "$WORK/sp/images"
  ln -s "$DATA/semantic_images" "$WORK/sp/semantic_images"
  ln -s "$DATA/groundtruth.txt" "$WORK/sp/groundtruth.txt"
  sed -e 's/^featureExtractorType.*/featureExtractorType = 1/' \
      -e 's/^iniThFAST.*/iniThFAST = 0.015/' -e 's/^minThFAST.*/minThFAST = 0.007/' \
      -e 's/^featureDistThreshold.*/featureDistThreshold = 0.30/' \
      "$DATA/config.txt" > "$WORK/sp/config.txt"
  echo "[demo] SuperPoint run (informational)"
  "$BIN/main_pair" "$WORK/sp" 2>&1 | tee "$WORK/sp.log"
  echo "[demo] SuperPoint exit code: ${PIPESTATUS[0]}"
fi

if [ "$rc" -ne 0 ]; then
  echo "[demo] RESULT: FAIL (main_pair exit code $rc)"
  exit 1
fi
sem_ok=$(value "Sem success" "$WORK/orb.log")
nor_ok=$(value "Normal success" "$WORK/orb.log")
sem_r=$(value rmse_rot_sem "$WORK/orb.log")
sem_t=$(value rmse_trans_sem "$WORK/orb.log")
nor_r=$(value rmse_rot_normal "$WORK/orb.log")
nor_t=$(value rmse_trans_normal "$WORK/orb.log")
summary="semantic: ok=$sem_ok rot=${sem_r} deg trans=${sem_t} deg | plain ORB: ok=$nor_ok rot=${nor_r} deg trans=${nor_t} deg"
if awk -v so="$sem_ok" -v no="$nor_ok" -v r="$sem_r" -v t="$sem_t" \
     'BEGIN { exit !(so >= 1 && no >= 1 && r == r + 0 && t == t + 0 && r < 1.0 && t < 5.0) }'; then
  echo "[demo] RESULT: PASS ($summary)"
else
  echo "[demo] RESULT: FAIL ($summary)"
  exit 1
fi
