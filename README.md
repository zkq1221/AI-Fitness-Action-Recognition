# Upload package notice

Uploaded to the private GitHub repository. Keep it private pending owner approval and rights review.
Raw video, demo, faces/screenshots, professor source and rights-uncleared poses are absent.
The commands below require authorized poses/tensors at the documented relative paths.
Restore E06/E07/E08 NPZs to verify stored predictions; or rebuild them from authorized raw
poses in a separate reproduction copy. Missing data is intentional, not a successful rerun.
The local complete archive supplies reproducibility assets but is NOT approved for public upload.
PortableMLP removes the need to redistribute professor source. Local equivalence was verified.
Repository: https://github.com/zkq1221/AI-Fitness-Action-Recognition
Full project tests use analytic fixtures only when assets are absent.

# AI-Based Fitness Action Recognition System — course_v4_final

Private repository uploaded; final course submission is still pending.
Original v2/v3 folders are unchanged. Historical documentation is retained in the local backup.

## Actual results

Classes: 0 Jumping Jack, 1 Squat, 2 Lunge. Lunge replaced Arm Raise because verified
independent arm-raise footage was insufficient. UCF lunges include weighted variants.

15 development candidates screened: 7 numeric rejects, 2 visual/source exclusions,
6 approved additions (3 training squats and one validation clip per class).
Development: 18 training videos (5/8/5), 6 validation videos (2/class), all different groups.
E06 original 15 training videos on expanded validation: 3/6, macro F1 41.27%.
E07 expanded training, same validation/settings: 5/6, macro F1 82.22%.
E08 adds action geometry/speed/support: 5/6, macro F1 82.22%, no incremental gain.
Select E07 on the simpler-input tie. Improvement over E06: 33.33 percentage points.
Earlier E01–E05 scored 2/3 on a DIFFERENT three-video validation set; retain all negatives.

All nine exposed test groups and their clips remain excluded from development.
Fresh reserved JumpingJack g13 failed detection (0%). Squat g15 and Lunge g16 were
both correct. **2/2 covers only two classes, not complete three-class accuracy.**
Group separation does not prove participant separation. No final-test tuning occurred.
Final supplement: unused JumpingJack g09 passes unchanged numeric gates and review of
all 93 frames. Frozen E07 predicts Jumping Jack correctly (71.22% uncalibrated softmax).
g23 fails visual review due to clipped shoes, BEFORE prediction, despite numeric pass.
The cumulative frozen-model test is 3/3 (one video/class), macro precision/recall/F1=1.0.
This combines the earlier 2-video evaluation and one later video, NOT a wholly new cohort.
Three videos cannot establish reliable generalization. All results, including failures,
remain preserved. No training or model selection took place in final preparation.
Demo: 100.28 seconds, H.264, 1280×720/25fps, 16 clips/12 groups: 3 frozen-model
holdouts and 13 historical clips, visibly distinguished. Genuine offline prediction errors.
Never use pooled demo metrics as generalization evidence.

## Week 14 evidence (historical baseline)

The original E01 professor MLP used three classes, 15 training videos and 3 validation
videos. Validation accuracy was 2/3 (66.67%). Its original six-video test scored
4/6 (66.67%), macro F1 66.67%. These test groups have since been exposed in analysis.
Keep their historical status. Do not substitute E07's cumulative 3/3 for Week 14 results.
Archived E01 metrics and confusion matrices are retained for the repository screenshot.

## Python and installation

Python 3.12.16, PyTorch 2.8.0 CPU, MediaPipe 0.10.21, NumPy 1.26.4.
Create the virtual environment in an ASCII path on your data drive.
Run inside the project; commands do not depend on a fixed drive:

```powershell
New-Item -ItemType Directory -Force cache/tmp,cache/pip | Out-Null
$env:TEMP=(Resolve-Path cache/tmp).Path; $env:TMP=$env:TEMP
$env:PIP_CACHE_DIR=(Resolve-Path cache/pip).Path
$env:PYTHONPYCACHEPREFIX=(Join-Path (Get-Location) 'cache/pycache')
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Do not recreate the already working shared environment here. run.ps1 uses local .venv,
otherwise the existing sibling project interpreter, without modifying v2.
Replace python below with your venv Python, or use run.ps1 on this computer.
Installed environment passes pip check; a separate clean installation was not tested.

## Verification and reproduction from saved keypoints

```powershell
python -m unittest discover -s tests -v
python scripts/verify_v4.py
python scripts/verify_final.py
python scripts/rebuild_v4.py --run E07_expanded --output data/reproduction/E07.npz
```

29 local tests pass. verify_v4 recomputes 18 validation and 2 fresh-test decisions
with confidence rtol1e-6/atol1e-7 and hash/group checks. Rebuilt arrays match originals.
A relocated directory WITHOUT professor source reproduced full E07 training and
identical validation predictions. PortableMLP matches the reference architecture.
Cross-platform bitwise equality is not promised.
verify_final checks the three cumulative test predictions and preserves all 15 previous
demo predictions. No evaluation command trains or changes weights. E07 is FINAL.
Archived training syntax, ONLY for a separate authorized reproduction copy, not to run
on this final project: `python scripts/p3_train.py --dataset data/reproduction/E07.npz --output results/reproduction`.
Training was verified in the earlier course_v4 run and was NOT repeated in final preparation.

The full LOCAL archive contains poses. GitHub staging omits rights-uncleared poses.
Restore authorized NPZs at relative keypoints_path entries in development_manifest.json,
new_test_manifest.json, final_test_update/manifest.json and demo_manifest.json before verification.
For E06/E08 reproduction, change --run and use different new output names.
Do not remove selection.json to tune on exposed tests. Reproduction is not a new experiment.

## Pipeline

Raw extraction:
`python scripts/p1_extract.py --video path/to/authorized.avi --output data/new_raw/clip.npz`

Preserve all frames, timestamps, 33-point estimated hip-relative XYZ (Y up), image XY,
visibility and source hash. ≥95% detection and ≥80% reliable left OR right
shoulder/elbow/wrist/hip/knee/ankle chain, visibility≥.5 and in-frame XY.
Only bounded gaps≤.12s interpolate; persistent uncertainty is masked.
Review actual motion separately. 30-frame windows at25Hz, stride15, no invalid-run
bridging. Mean/std fit on training only. No per-frame ground anchoring:
hip-relative coordinates cannot measure absolute jump height.
Archived SG uses odd windows up to11, order3, reliable runs only.
E06–E08 add no SG; MediaPipe internal smoothing is common.

Professor MLP: flatten30×99, Linear2970→128, ReLU, Linear128→64, ReLU, Linear64→3.
Adam.001, batch16, 30epochs, seed42, unweightedCE. Earliest best video validation epoch.
E08: 10 features +10support flags per frame (30×119). Knee/hip/arm angles,
knee asymmetry, ankle spacing/height difference, joint speed. Torso normalization.
Feature statistics fit observed training only. Unsupported normalized values zero
with explicit support flags. No extra network added. Analytic test fixtures are not experiments.

## Demo

Provide original videos privately at paths in results/course_v4/final_test_update/demo_manifest.json:
normally ../private_videos/UCF101/selected_verified/UCF-101/<class>/<video_id>.avi.

```powershell
python scripts/demo_v4.py --workspace .. --results results/course_v4/final_test_update --test-manifest data/course_v4/final_test_update/manifest.json --output ../Final_Submission/course_v4_final/demo_reproduction.mp4
```

This verifies source hashes and uses recomputed frozen-E07 predictions. It refuses
existing output. Original end-to-end render and all-frame decode completed.
Offline whole-clip prediction is not causal real-time recognition.
The 13 historical scenes cannot count as wholly fresh evaluation.

## File map and safety

data/course_v4: screening, source manifests, raw candidates and tensor datasets.
results/course_v4/E06_control, E07_expanded, E08_features: weights/config/history/metrics.
selection.json: frozen choice/hash. experiment_comparison.json: four-part records.
portability_check.json: relocated training receipt. demo_provenance.json: actual timeline.
../Final_Submission/course_v4_final: final 19-slide PPT, PDF (17 body pages), MP4, local ZIP and clean GitHub staging.
../Final_Submission/course_v4 remains unchanged as the previous delivered backup.
Older scripts remain historical; do not run their packagers against earlier delivery paths.
Use v4 scripts above. Full local backup is NOT a GitHub upload.

## Sources and unresolved submission requirements

UCF101: https://www.crcv.ucf.edu/research/data-sets/ucf101/
Soomro, Zamir and Shah (2012), UCF101: A Dataset of 101 Human Action Classes From Videos in The Wild.
Official documentation warns same-group clips originate from one long video.
This is a custom three-class subset, not the official UCF benchmark protocol.
Research availability does not establish blanket rights to redistribute footage,
screenshots, derived poses or professor source. Do not apply Zenodo's CC license.

No self-recorded tests were supplied. Benchmark footage addresses the shortage;
no personal excuse was invented. Instructor acceptance and media/derivative sharing
permissions remain pending. A supplementary JumpingJack group now supplies minimal class coverage.
GitHub repository uploaded as Private: https://github.com/zkq1221/AI-Fitness-Action-Recognition
Private visibility is not a copyright license.
Guide requests Public at final submission; owner approval and rights review are required.
Submission instructions are retained locally and excluded from GitHub because they contain personal information. Week 14 requires a real repository screenshot; final submission requires the report PDF, demo MP4 and a public repository after rights review. No course submission is claimed here.
Latest student-provided deadline: 20 December2026 23:59 (updates old PDF date).
PDF uses rendered pages; PPT text/tables are editable. The final update passed the
presentation finalizer and all-page visual review. Earlier v4 had a reference-font
inheritance validator limitation, documented in its preserved historical receipt.
