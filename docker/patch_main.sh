#!/bin/sh
# Make build-time copies of main.cc that compile and behave as intended.
# The tracked main.cc is never modified; the copies go to the build tree.
#   $1 = upstream main.cc, $2 = output dir
# Produces:
#   main_fixed.cc  full evaluation (250 reference frames x intervals 5/10/15, needs a
#                  KITTI-sized sequence with semantic images)
#   main_pair.cc   same code, 1 reference frame x interval 1 (runs on the bundled
#                  2-image sample: frames 000000 and 000010 of KITTI 00)
#   SPextractor.cc src/SPextractor.cc with the TorchScript model loaded into an allocated
#                  shared_ptr (upstream dereferences a null pointer: segfault)
set -eu
src="$1"
out="$2"
mkdir -p "$out"

sed \
  -e 's/^ORB = 0 ;/const int ORB = 0;/' \
  -e 's/^SUPERPOINT = 1;/const int SUPERPOINT = 1;/' \
  -e 's/^SIFT = 2;/const int SIFT = 2;/' \
  -e 's/^const float FEATURE_DIST_TRESHOLD ;.*/float FEATURE_DIST_TRESHOLD; \/\/ set in main()/' \
  -e 's/^\( *\)float FEATURE_DIST_TRESHOLD = static_cast/\1FEATURE_DIST_TRESHOLD = static_cast/' \
  -e 's/ORB_SLAM2::SPextractor extractor(nFeatures, fScaleFactor, nLevels, iniThFAST, minThFAST);/extractor_ptr = new ORB_SLAM2::SPextractor(nFeatures, fScaleFactor, nLevels, iniThFAST, minThFAST);/' \
  -e 's/ORB_SLAM2::SIFTextractor extractor(nFeatures, fScaleFactor, nLevels, iniThFAST, minThFAST);/extractor_ptr = new ORB_SLAM2::SIFTextractor(nFeatures, fScaleFactor, nLevels, iniThFAST, minThFAST);/' \
  -e '/extractor_ptr = &extractor;/d' \
  -e 's/GTPoses.row(idx)/GTPoses.row(std::stoi(vstrImageFilenames[idx].stem().string()))/' \
  -e 's/GTPoses.row(idx + INTERVALS\[j\])/GTPoses.row(std::stoi(vstrImageFilenames[idx + INTERVALS[j]].stem().string()))/' \
  -e 's/^\( *\)int match_num_normal = matcher(frame1, frame2, matches_normal, false);/&\n\1std::cout << std::endl << "[pair] " << vstrImageFilenames[idx].filename() << " -> " << vstrImageFilenames[idx + INTERVALS[j]].filename() << " keypoints " << frame1.N << "\/" << frame2.N << " matches semantic " << match_num_sem << " normal " << match_num_normal << std::endl;/' \
  "$src" > "$out/main_fixed.cc"

sed \
  -e 's/^const int NUMBER_OF_REFERENCES = 250;.*/const int NUMBER_OF_REFERENCES = 1; \/\/ pair mode (upstream: 250)/' \
  -e 's/^const std::vector<int> INTERVALS{5, 10, 15};.*/const std::vector<int> INTERVALS{1}; \/\/ pair mode (upstream: 5, 10, 15)/' \
  "$out/main_fixed.cc" > "$out/main_pair.cc"

sed -e 's|^\( *\)\*model = torch::jit::load(net_fn);|\1model = std::make_shared<torch::jit::script::Module>(torch::jit::load(net_fn));|' \
  "$(dirname "$src")/src/SPextractor.cc" > "$out/SPextractor.cc"
grep -q 'make_shared<torch::jit::script::Module>' "$out/SPextractor.cc" || { echo "patch failed: SPextractor" >&2; exit 1; }

# every edit must have applied
for pat in 'const int ORB = 0;' 'float FEATURE_DIST_TRESHOLD; // set in main()' \
           'new ORB_SLAM2::SPextractor' 'new ORB_SLAM2::SIFTextractor' 'stem().string()' '"\[pair\] "'; do
  grep -q "$pat" "$out/main_fixed.cc" || { echo "patch failed: $pat" >&2; exit 1; }
done
grep -q 'INTERVALS{1}' "$out/main_pair.cc" || { echo "patch failed: pair mode" >&2; exit 1; }
if grep -q '^ *float FEATURE_DIST_TRESHOLD = ' "$out/main_fixed.cc"; then
  echo "patch failed: local FEATURE_DIST_TRESHOLD still shadows the global" >&2; exit 1
fi
echo "patched -> $out/main_fixed.cc, $out/main_pair.cc, $out/SPextractor.cc"
