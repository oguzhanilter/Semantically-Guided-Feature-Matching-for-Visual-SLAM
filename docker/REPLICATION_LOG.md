---
venue: ICRA
year: 2024
repo: oguzhanilter__Semantically-Guided-Feature-Matching-for-Visual-SLAM
url: https://github.com/oguzhanilter/Semantically-Guided-Feature-Matching-for-Visual-SLAM
commit: 0244180
paper: Semantically Guided Feature Matching for Visual SLAM
languages: C++
ros: none
upstream_docker: Dockerfile broken (lowercase `dockerfile` clones OpenCV's default branch unpinned, now 5.x without opencv2/features2d.hpp that the code includes; judged by inspection, not built; and the tracked main.cc does not compile with any OpenCV)
replication_files: .dockerignore, docker/Dockerfile.demo, docker/CMakeLists.txt, docker/patch_main.sh, docker/run_demo.sh
base_image: ubuntu:22.04
gpu_required: "no"
data: bundled (2 KITTI odometry 00 frames 000000/000010 with semantic label images, KITTI 00 ground-truth poses)
demo: semantic vs plain ORB matching + ORB-SLAM2 map initialisation on the bundled KITTI 00 pair (0 -> 10), rotation and translation-direction errors against ground truth; optional SuperPoint run
run_command: docker build -f docker/Dockerfile.demo -t osrr/sgfm:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sgfm:demo
result: partial
result_detail: "builds after 3 build-time code fixes; bundled ORB config (500 features, thr 30) gives 6 semantic / 5 plain matches on the bundled pair, both initialisations fail -> pre-set criterion FAIL (6 identical runs); SuperPoint (null-pointer fix) 5 of 7 runs: semantic rot 1.31-1.33 / trans 3.01-3.21 deg vs plain 1.33 / 3.43 deg, 2 runs 0 matches; paper's 250-frame KITTI evaluation not run (KITTI needs registration), paper PDF not obtained, no paper comparison"
fixes: own Dockerfile on Ubuntu 22.04 OpenCV 4.5.4 + LibTorch 1.9.1 CPU (upstream clones OpenCV 5.x); main.cc copy - extractor-type constants declared const int, FEATURE_DIST_TRESHOLD made a global set in main (local shadowed it, so the matcher threshold would be 0); SuperPoint/SIFT extractors heap-allocated (dangling stack pointers); GT row taken from the image file name; pair mode (1 reference x interval 1) for the 2-image sample; SPextractor.cc copy loads TorchScript into an allocated shared_ptr (null dereference segfault); libtorch URL via download-r2.pytorch.org
image_size: 2.2 GB
build_minutes: 2
work_minutes: 60
date: "2026-12-20"
---

## Summary

The repository publishes only the map-initialisation part of the authors' semantic ORB-SLAM2 (README: the rest depends on unreleased VSO code). It compares, frame pair by frame pair, ORB matching with and without the semantic descriptor, then runs ORB-SLAM2's `Initializer` and reports rotation and translation-direction errors against ground truth. The tracked `main.cc` does not compile; the evaluation needs ≥ 235 consecutive KITTI frames with semantic label images, while only 2 are bundled and KITTI needs registration. I built the code in Docker with build-time patched copies of `main.cc` and `src/SPextractor.cc`, and ran a pair mode on the bundled KITTI 00 frames 0 → 10. With the bundled ORB configuration, both semantic and plain matching give too few matches (6 and 5) for the initialiser, so the pass criterion fails. With SuperPoint (after fixing a null-pointer crash), 5 of 7 runs initialise, and the semantic variant is slightly better than plain (rot 1.31 vs 1.33°, trans 3.01 vs 3.43°). This is one pair, and there are no paper numbers to compare with. Result: **partial**.

## Repository

- C++ (CMake), OpenCV, LibTorch; no ROS. Commit 0244180 (2024-09-03).
- `main.cc`: evaluation driver. It picks 250 reference frames evenly spaced over the sequence and, for intervals of 5/10/15 frames, runs `matcher(..., withSemantic)` (Eq. 6: `0.9·d_visual + 0.1·d_max/n_classes·d_semantic`, `main.cc:293-296`) and `Initializer::Initialize`. It then reports RMS rotation error, RMS translation-direction error (degrees) and the success counts (`main.cc:236-244`).
- `src/Frame.cc:78-109`: semantic descriptor. It is a binary 19-bin histogram of the classes covering ≥ 10 % of the keypoint's circular patch.
- `sample_input_directory/`: KITTI 00 frames `000000.png`, `000010.png`, their semantic label images (values 0–13), `config.txt` (ORB, 500 features, 1 level, `featureDistThreshold = 30`) and `groundtruth.txt` (4541 KITTI 3×4 pose rows, despite the README calling it TUM format).
- `weights/superpoint.pt`: a TorchScript SuperPoint.
- `dockerfile` (lowercase): the upstream dev image.

## Steps

1. **Paper.** I identified it as Ilter, Armeni, Pollefeys, Barath, ICRA 2024, pp. 12013–12019 (DBLP conf/icra/IlterAPB24). arXiv search found no preprint, and web searches found no open PDF. So I have **no paper numbers** to compare with. The README says that only the initialisation module is released.
2. **Triage.** It is classical C++ with an optional pretrained SuperPoint (inference only), so it is not `skipped_nn`. KITTI odometry needs registration and was not used beyond the 2 bundled frames and the bundled GT file.
3. **Upstream dockerfile (not built).** It clones `opencv` and `opencv_contrib` without pinning a version. HEAD is now the 5.x branch (version.hpp says 5.2), which no longer has `modules/features2d/include/opencv2/features2d.hpp` (HTTP 404; `opencv2/features.hpp` replaces it). `include/Extractor.h` includes `opencv2/features2d.hpp`. Also, `main.cc` itself does not compile (step 5). I did not spend the ~1 h 3-core OpenCV source build to confirm the failure. It also uses `make -j$(nproc)`.
4. **Own image** (`docker/Dockerfile.demo`): `ubuntu:22.04` + apt `libopencv-dev` (4.5.4) + LibTorch 1.9.1 CPU, the same version the upstream file downloads; the URL now redirects to `download-r2.pytorch.org`. I put it in `docker/` because a root `Dockerfile` next to the upstream `dockerfile` would clash on case-insensitive file systems. The build uses `cmake --build -j3` (`BUILD_JOBS=3`), the containers ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`, and the image runs as the non-root user `sgfm` (uid 1000, checked with `id`). A build takes about 2 min.
5. **The tracked `main.cc` does not compile** (compiler output with the upstream file):
   ```
   main.cc:20:1: error: 'ORB' does not name a type
   main.cc:48:13: error: uninitialized 'const FEATURE_DIST_TRESHOLD' [-fpermissive]
   main.cc:131:35: error: 'ORB' was not declared in this scope; did you mean 'cv::ORB'?
   ```
   `docker/patch_main.sh` (run by `docker/CMakeLists.txt` at configure time) writes fixed copies to the build tree:
   - `const int ORB/SUPERPOINT/SIFT`.
   - The global `FEATURE_DIST_TRESHOLD` is made mutable and assigned in `main()`. Upstream declares a *local* `float FEATURE_DIST_TRESHOLD` at `main.cc:84` that shadows the global used by `matcher` (`main.cc:335`). Fixing only the compile error would leave the threshold at 0 and give no matches at all.
   - The SuperPoint and SIFT extractors are allocated with `new` instead of as stack objects whose address escapes their `if` block (`main.cc:139-146`).
   - The GT row comes from the image file stem instead of the image's position (identical for a full KITTI folder, required for the bundled 0/10 pair).
   - A `[pair]` line prints keypoint and match counts.
   - `main_pair.cc` is the same file with `NUMBER_OF_REFERENCES = 1`, `INTERVALS{1}`. The unchanged values (250; 5/10/15) are in `main_fixed.cc` for full sequences.

   The script checks that every edit applied.
6. **Pass criterion** (written in `docker/run_demo.sh` before the first run): on the bundled pair with the bundled config, both initialisations (semantic and plain) succeed, *and* the semantic one has rotation error < 1° and translation-direction error < 5°. Whether semantic ≤ plain is reported for information only.
7. **Run 1**: 6 semantic / 5 plain matches; neither initialisation succeeded. My script printed a wrong PASS because its parser took the word `success:` as the value. I fixed the parser (`awk '{print $NF}'`); runs 2–5 report FAIL. The criterion was not changed.
8. **Informational sweep** (own configs, not the criterion): feature count and threshold on the same pair, ORB.

   | features / thr | matches sem / plain | sem rot / trans (°) | plain rot / trans (°) |
   | --- | --- | --- | --- |
   | 500 / 30 (bundled) | 6 / 5 | – (fail) | – (fail) |
   | 500 / 50 | 8 / 8 | – (fail) | – (fail) |
   | 1000 / 50 | 15 / 16 | 10.73 / 24.32 | 1.42 / 3.00 |
   | 2000 / 30 | 21 / 14 | 1.72 / 3.74 | 67.08 / 120.98 |
   | 2000 / 50 | 34 / 29 | 2.32 / 4.89 | 1.72 / 3.40 |

   With 10–30 matches the RANSAC initialisation is fragile, and neither variant is consistently better. Is the low match count caused by `nLevels = 1` (single scale over a ~8.6 m forward motion) and the 0.7 ratio plus orientation checks? Not confirmed.
9. **SuperPoint.** The first run crashed with exit 139 inside the extractor constructor: `src/SPextractor.cc:34` does `*model = torch::jit::load(net_fn);` on a null `std::shared_ptr` (`include/SPextractor.h:83`). This matches the README remark that SuperPoint "fails to run on docker". `patch_main.sh` writes a copy with `model = std::make_shared<torch::jit::script::Module>(torch::jit::load(net_fn));`. After that, SuperPoint runs on CPU with the bundled weights (SuperPoint config values from the comments in `config.txt`: 0.015 / 0.007 / thr 0.30).
10. **Repeats.** I made 6 runs of the default ORB demo across the image rebuilds (runs 1–6). All gave 501/501 keypoints and 6 / 5 matches with 0 successes. The 7 SuperPoint runs (2 single runs and a 5-run repeat) are not deterministic. Keypoint counts vary between 498 and 502. In 5 runs: 16 semantic / 11 plain matches, semantic rot 1.309–1.332° / trans 3.011–3.215°, plain rot 1.329–1.331° (1.3288–1.3310) / trans 3.427–3.428°. In 2 runs: 0 matches, no initialisation. Cause not identified (uninitialised memory or threading in the SuperPoint path?).
11. SIFT was not run. `DescriptorDistance` (`main.cc:434-459`) has no SIFT branch and falls off the end of a non-void function.

## Result

Default demo (run 6, final image):
```
[demo] data: /opt/sgfm/src/sample_input_directory
Feature extractor 0 has been set.
[pair] "000000.png" -> "000010.png" keypoints 501/501 matches semantic 6 normal 5
rmse_rot_sem: -nan
Sem success: 0
Normal success: 0
[demo] RESULT: FAIL (semantic: ok=0 rot=-nan deg trans=-nan deg | plain ORB: ok=0 rot=-nan deg trans=-nan deg)
```
SuperPoint (first run of the 5-run repeat):
```
[pair] "000000.png" -> "000010.png" keypoints 502/500 matches semantic 16 normal 11 rmse_rot_sem: 1.30911 rmse_trans_sem: 3.01097 rmse_rot_normal: 1.33009 rmse_trans_normal: 3.42788 Sem success: 1 Normal success: 1
```

| Quantity | Paper | Ours (bundled pair 0→10) |
| --- | --- | --- |
| ORB, bundled config: initialisation | not available (paper PDF not obtained; paper uses the full KITTI sequences) | sem 0/1, plain 0/1 (6 / 5 matches) |
| SuperPoint: rot / trans error (°) | not available | sem 1.31–1.33 / 3.01–3.21, plain 1.33 / 3.43 (5 of 7 runs) |

Pass criterion: **FAIL** (bundled ORB config, no initialisation).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/oguzhanilter__Semantically-Guided-Feature-Matching-for-Visual-SLAM.git
cd oguzhanilter__Semantically-Guided-Feature-Matching-for-Visual-SLAM
docker build -f docker/Dockerfile.demo -t osrr/sgfm:demo .
docker run --rm --cpus=3 osrr/sgfm:demo                         # ORB pair demo, prints [demo] RESULT
docker run --rm --cpus=3 -e DEMO_SUPERPOINT=1 osrr/sgfm:demo    # also SuperPoint (CPU)
# full evaluation (250 references x 5/10/15) on a sequence laid out as in README.md
# (images/, semantic_images/, config.txt, groundtruth.txt in KITTI 3x4 pose rows):
docker run --rm -v <data>:/data:ro osrr/sgfm:demo /opt/sgfm/bin/main_fixed /data
```
On a host whose default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is needed.

## Limitations / notes

- I did not run the paper's evaluation: it needs a full KITTI odometry sequence (≥ 235 frames) plus 19-class semantic segmentations, and KITTI requires registration. Generating semantic images for another public sequence would also need a segmentation network and was out of the time box.
- The released code covers map initialisation only. Tracking, mapping and loop closure with semantic map points (the paper's headline SLAM results) are not public.
- The paper PDF was not obtained, so I compare no numbers with the paper.
- The results come from a single image pair. The SuperPoint advantage of the semantic variant (about 0.4° in translation direction) is not evidence for or against the paper's claim.
- The SuperPoint path is not deterministic (2 of 7 runs gave 0 matches).
- `Frame.cc:78` reads `sem.at<int>` from an 8-bit image (the class ID read is wrong, but `mvKeysClasses` is not used by the matcher). Upstream builds in Debug mode, and I kept Debug.
- The upstream `dockerfile` was not built (reasoning in Steps 3). If it were pinned to an OpenCV 4.x tag, `main.cc` would still need the fixes above.
- The build and run logs cited above stayed on the replication machine and are not included here; the relevant output is quoted in this file.

## Reviewer note (2026-12-20)

Checked: `main.cc:20-21` assigns `ORB = 0;` and `SUPERPOINT = 1;` at namespace scope, `main.cc:48` declares an uninitialised `const float FEATURE_DIST_TRESHOLD`, and `main.cc:84` shadows it with a local that the matcher (`main.cc:335`) never sees, as described. `src/SPextractor.cc:34` assigns through `*model` after loading. Runs 2-6 print `[demo] RESULT: FAIL` with 0 successful initialisations; run 1's PASS line is the parser bug the log describes (it took `success:` as the value) and is not a result. The SuperPoint numbers (semantic rot 1.31 vs plain 1.33 deg) are in the SuperPoint run logs.

The result stays `partial`, at the low end: the matcher and initialiser build and run only after code fixes, the bundled ORB configuration fails the pre-set criterion on the one bundled frame pair, the SuperPoint variant gives a small improvement on that pair in 5 of 7 runs, and the paper's KITTI evaluation and numbers were not available.
