GeoTRACE: Token Relevance Attribution through Coordinate Evidence
=======================================================

GeoTRACE explains image-geolocation predictions of frozen vision-language
models. It probes random combinations of SAM regions, measures reference-token
support and geographic consistency, removes their linear association with
perturbation area, and selects positively associated tokens. Their weighted
log-probabilities guide continuous-mask optimization adapted from RAW/iGOS++.

This repository is the independent GeoToken_FinalRun_2 experiment project.
It includes Distance (GeoTRACE), RAW(IGOS++[w]), LLaVA-CAM, AttnLRP, TAM, a matched plain-TF
control, and shared evaluation. Model checkpoints, images, SAM masks and
experiment results are not prerequisites to importing the command parsers,
but are required for model runs. Other GeoToken project directories are not
runtime dependencies.



<img width="4153" height="1413" alt="distance_vs_area_en" src="https://github.com/user-attachments/assets/5efd825a-8e7f-4e3d-b008-86df529adee0" />



Current objective: fixed W1
---------------------------
For the selected set S, K = |S| and positive area-adjusted correlations rho_t:

    a_t = K * rho_t / sum_{s in S}(rho_s)
    J(image) = sum_{t in S} a_t * log p(y_t | image, prompt, y_<t)

The selected coefficients have mean one and sum K. W1 is fixed, not an option.
There is no multiplication by 100 and no division of the final token sum by K.
token_selection.json retains the corr values and their unit-sum normalized
values; tf_target.json/effective_coefficients records the actual mean-one
coefficients used for attribution. Do not confuse these two normalizations.
The full answer prefix remains available during teacher forcing; selection
changes scored positions and their coefficients, not the intervening context.
RAW retains its own visual-token selection and unweighted token sum.
The plain-TF control scores all eligible answer tokens with equal coefficients.

Removed CLI flags: --weight, --weight_mode, --normalize_token_loss, --task_weight.
Old commands must omit these flags. Saved metadata still records weight,
normalize_token_loss=0 and task_weight=1 to identify the objective explicitly;
these fields are not switches. RAW's native first-answer-token exclusion is
retained. Distance/TF keep the first token and coordinate tokens by default;
--exclude_coordinate_tokens 1 excludes parsed coordinates from their scored
positions while retaining the original prefix.

The abandoned adaptive-regularizer experiment is also removed, including
--adaptive_regularization and --reg_ratio_L1/--reg_ratio_L2/--reg_ratio_L3.
Attribution uses fixed L1/L2/L3 coefficients and their original RAW formulas.
The native --token_threshold and unused --reference_only flags are removed;
geographic selection uses positive area-residual covariance. iGOS++ is the
only supported optimization method in the production launchers. Upstream
baseline sources remain available for provenance.

Single-value arguments such as --regularizer raw, --probe_mask_type sam,
--probe_area_mode target and --probe_sides deletion remain accepted to keep
existing command blocks readable. They cannot select a different algorithm.
--enable_thinking accepts only 0; these native adapters do not implement a
separate thinking-mode experiment.
RAW's native prefix exclusion is fixed to one; Distance/TF retain the first
token. --exclude_coordinate_tokens remains an explicit coordinate ablation.

Shared optimization settings
----------------------------
GeoRound/recipes.py contains one optimization preset per backbone, shared by
Distance, RAW and matched TF. CLI overrides have identical precedence for all
three. Define learning rate and regularizers once in MODEL_OPT, then pass that
same array to each command. There is no separate RAW numerical preset and no
Distance-only learning-rate multiplier. The existing iGOS++ averaging of the
independent/combined task gradients remains unchanged in both implementations.
Equal hyperparameters do not imply equal gradients or equal mask areas.

Shared defaults: iGOS++, grid size 32, 5 updates, 10 IG samples, momentum 5,
gamma 0.2. The model-specific lr/L1/L2/L3 values retain the previous Distance
presets; this refactor does not establish new optimal settings for 32x32 masks.
Use your selected model parameters in MODEL_OPT or edit the central presets.
L1 controls area, L2 the decaying squared-strength penalty, and L3 bilateral
spatial smoothness. L2 is not an endpoint-polarization term.
Adaptive regularization remains an optional Distance/TF experiment, off by
default; leave it off for fixed-coefficient comparisons with RAW.

Backbones and environments
--------------------------
Public --model names:
  Qwen8B           Qwen3-VL-8B-Instruct
  Qwen32B          Qwen3-VL-32B-Instruct
  OV7B             LLaVA-OneVision-Qwen2-7B-OV
  InternVL35_8B    InternVL3.5-8B-Instruct
  Mistral32_24B    Mistral-Small-3.2-24B-Instruct-2506
  Gemma12B         Gemma-3-12B-IT
  Gemma27B         Gemma-3-27B-IT

Use a working CUDA/PyTorch/Transformers environment for the chosen checkpoint.
The supplied commands retain the experiment environment names IGOS
(Qwen/Gemma), RAW_OV (native OneVision), GEOSCALE_NEW (Mistral) and GEOSCALE_IVL
(InternVL). These names are local examples, not downloadable environments.
Do not assume that one Transformers release supports every native adapter.
OneVision uses float16; other examples use bfloat16. Attention implementation,
tiling and preprocessing must stay fixed within a comparison.

Auxiliary dependencies are listed in GeoToken_Weight/sources/v3/requirements.txt.
Check the native checkpoint requirements as well: for example, Mistral loading
requires MistralCommonBackend, Mistral3ForConditionalGeneration and mistral-common.
AttnLRP/TAM/CAM use the retained model adapters and upstream source files.
A CPU-only test suite is included; it does not replace checkpoint-level CUDA
validation on your experiment machine.

Data and prompts
----------------
--data_path is a JSONL index, one image per line, for example:

    {"id": "892", "image_path": "892.jpg"}

--image_folder supplies the image root. --image_key defaults to image_path.
SAM files are precomputed at SAM_ROOT/<image_stem>/masks.npz; the masks array
has shape [number_of_regions, height, width] and matches the image resolution.
No ground-truth coordinates are needed for geographic consistency evaluation.
A JSONL file containing only 100 images cannot sample from the full GSV corpus;
use an index covering the whole intended dataset.

--start_sample is zero based. --max_samples is the number from that start;
--max_samples 0 means all remaining samples (not -1). --random_samples N draws
N images from the supplied dataset using --seed, overriding the sequential
range. Use identical data, seed and sampling options across compared methods.

Edit GeoScale/prompt.py:
  GEO_PROMPT              full reference answer and its teacher forcing
  COORDINATE_PROMPT       geographic response during token screening
  GEO_EVAL_PROMPT         geographic evaluation

Each has its corresponding *_MAX_NEW_TOKENS constant. The current prompts
are identical: coordinates first, exactly four decimal places including
trailing zeros, followed by a concise explanation. COORDINATE_EARLY_STOP
applies to geographic screening/evaluation generation, not the full answer.
Prompt changes require a separate compatible experiment output. Historical
outputs are never rewritten to impose a new prompt or coordinate precision.

Running experiments
-------------------
RUN_COMMANDS.txt contains complete copy-paste Bash commands, including cd,
conda activation, the seven model blocks, all methods, matched TF and reporting.
Paste the common block, ONE model block and the desired run commands. Do not
paste every model block in sequence: shell variables would select the last one.
GPU selection is explicit CUDA_VISIBLE_DEVICES=0; there is no hidden scheduler.

The key pattern is:

    MODEL_OPT=(--lr 0.055 --L1 80 --L2 0.01 --L3 1000)

    CUDA_VISIBLE_DEVICES=0 python run.py \
      --model "$MODEL" "${COMMON[@]}" "${BACKBONE[@]}" \
      "${OPT[@]}" "${MODEL_OPT[@]}" --core distance --probe_area "$AREA" \
      --output_dir "$OUT/${MODEL}_distance_L50"

    CUDA_VISIBLE_DEVICES=0 python run.py \
      --model "$MODEL" "${COMMON[@]}" "${BACKBONE[@]}" \
      "${OPT[@]}" "${MODEL_OPT[@]}" --core raw --selection_from "$TARGET" \
      --output_dir "$OUT/${MODEL}_raw"

This excerpt assumes the variables from RUN_COMMANDS.txt; the numbers above
illustrate a shared explicit override, not a newly selected optimum.
--dry_run prints the native command without loading a checkpoint.
Default --phase both performs attribution and evaluation. --phase attribution
only constructs masks; --phase evaluation only evaluates existing masks.

Representations and controls
----------------------------
Distance and matched TF support --mask_type grid and --mask_type sam. For each
representation keep lr, regularizers, initialization, updates, prompts, data,
seed, backend, checkpoint choice and evaluation settings identical; only the
task objective changes. Last-iterate masks are used, not metric-selected masks.
Report grid and SAM comparisons separately. Do not add model calls solely to
make control runtimes equal; report attribution and evaluation costs separately.

In SAM attribution, the total task-plus-regularizer gradient is divided by
each disjoint region's pixel fraction before the existing NAG update. Grid
updates and RAW's native SAM optimizer are unchanged. Consequently, a grid
learning rate is not automatically suitable for SAM attribution, and a SAM
Distance/RAW comparison is not solely a token-objective ablation. Use the
matched TF implementation to isolate the objective within SAM representation.

Historical token reuse and resume
---------------------------------
--reuse_selection_from reads a historical Distance attribution/run directory
or compatible single-model area-experiment directory. It reuses the saved
answer, answer prompt, selected positions and corr values, skipping reference
generation and screening calls. It still optimizes a new mask. Historical
W100/WN selections can supply these records; the new objective is always W1.
Missing/mismatched records fail explicitly rather than silently rescreening.
See REUSE_SELECTION.txt for complete commands and compatibility requirements.

--selection_from has a different role: it chooses the shared reference and
token set for EVALUATION. It does not replace RAW/CAM/LRP/TAM attribution
objectives and does not itself skip Distance screening.

--resume skips completed samples only under compatible settings. A W100/WN
attribution directory or a directory with different lr, regularizers or update
settings cannot be resumed as a new W1 experiment. Use a separate output
folder, optionally reusing the old selection. Old masks remain available for
standalone evaluation through --phase evaluation --input_dir OLD/attribution.
Synchronize the entire project to the server, not just GeoScale/run.py.

Resume also checks the checkpoint, seed, backend, input layout, screening
area/count/distance scale and saved prompts. New runs record the dataset file
hash to detect later changes in the same JSONL path. A prompt mismatch never
overwrites the saved prompt file. RAW and GeoTC metadata defer evaluation
definitions to experiment.json, which records the actual GeoScale protocol.

SAM area calibration uses explicit --probe_areas, with --probe_count probes
per image per target (default 32). The obsolete --area_paths, --area_step and
--area_bin_width scan switches are removed. With --resume, adding targets
preserves completed targets and runs only missing targets; an interrupted
target restarts without duplicating its observation log. All other screening
settings must remain compatible.

Evaluation verifies checkpoint size and actual grid ordering before reusing
cached curve points. Explicit historical blur settings must match scale 1.
New cached points also record their input signature. Old curves without a
saved grid cannot be verified and need curve re-evaluation; attribution masks
are not recomputed. Use a separate output directory when changing input_dir
or selection_from. Changing only the reported taus/p recomputes scores from
cached answers, without new model calls.

Evaluation
----------
GeoScale/run.py performs these post-hoc evaluations in the normal workflow:

1. Token Insertion/Deletion AUC (area under the curve).
   Equal geometric mean of probabilities on the shared evaluation token set,
   computed with the full fixed answer prefix. AUC is normalized by original
   and blur endpoints: (AUC_raw - support_blur)/(support_original-support_blur).
   Invalid/nonpositive endpoint gaps are missing, and normalized AUC is not
   clipped. This endpoint normalization applies to Token AUC only. Token_full
   is not a separate evaluation branch.

2. Geographic Insertion/Deletion AUC.
   Free-generated coordinates are compared with the original model prediction
   using WGS84 geodesic distance d in km. Evaluation uses 1/(1+(d/tau)^p), with
   tau=25,50,100,200 km and p=2 by default. Screening instead uses L/(L+d), L=50
   km by default. These are different stages. Geo AUC has no endpoint
   normalization and is not geolocation accuracy against ground truth.

3. Native continuous-mask insertion/deletion.
   Use the stored strengths directly, without binarization or a general
   post-hoc min-max transform. Insertion and deletion components are retained
   separately in the output tables.

4. Histogram-preserving random control.
   Average mask strengths onto a shared 32x32 grid, shuffle the grid values,
   and compare native (I-D) with mean random (I-D), using 16 draws by default.
   The grid value multiset is preserved exactly; source-pixel strengths are
   approximated by the grid. --num_random and --random_grid_size configure
   this evaluation. --num_random 0 skips random model calls.

5. Additive effective-area score.
   A_eff=(sum m)^2/(number_of_pixels * sum m^2).
   Score=0.5*((I-D+1)/2 + 1-A_eff).
   It combines normalized native effect and strength concentration with equal
   weight. Effective area measures concentration, not spatial connectedness.

Geo AUC and native geographic scores share the same invalid/default-output
rules. Completed explicit None outputs and registered model-default coordinates
score zero; other invalid answers and invalid references remain missing.
Coverage and valid-pair counts are saved. Compare common samples and compatible
protocols, rather than silently mixing historical metric versions.

Outputs
-------
A run writes attribution/, evaluation/ and summary/ under --output_dir.
Saved numerical masks include source_mask.npy and model_masks.npz (lossless);
legacy model_masks.npy is also readable. Reference, token-selection and
configuration JSON files preserve experiment provenance and support re-use.

Visual outputs retain overlay.png, heatmap.png, insertion.png and deletion.png.
Original-image, blur-image and mask.png copies are not saved. The shared
renderer uses a fixed 0-to-1 color scale, without per-image display stretching.
TAM retains its own sentence-map aggregation/min-max adaptation; that is not
a general min-max switch applied to all methods. --record_updates is opt-in
and saves per-step gradient/mask diagnostics; omit it for compact formal runs.

report.py writes comparison.csv, native_comparison.csv, samples.csv, costs.csv
and common_samples.json. Reporting does not run models. Per-sample evaluation
caches permit filling missing evaluations without repeating attribution.
report.py accepts only --inputs and --output; it has no start/count arguments.
For each backbone and representation, use all saved Distance evaluation
samples and match the other methods by sample ID. If multiple Distance runs
are listed, the first defines the sample set. With no Distance input (for
example a single baseline or CAM calibration), use the available saved results.
Sampling metadata does not further filter the files already in the directories.

Project map and source attribution
----------------------------------
GeoScale/                  entry points, prompts, evaluation and reporting
GeoRound/                  shared recipes, adapters and runtime utilities
GeoToken_Weight/sources/v3/ Distance, plain TF, screening and mask optimization
GeoToken_Weight/sources/raw/ RAW selection and optimization adaptation
GeoTC/                     LLaVA-CAM, AttnLRP and TAM adaptations
GeoTC/upstream/             retained upstream baseline source and notices
BaselineCalibration/       LLaVA-CAM layer/noise calibration tools
GeoPromptAccuracy/         first/last-coordinate prompt comparison tool
tests/                     parser, objective, optimizer and evaluation checks

RAW/iGOS++ provide the optimization foundation; LLaVA-CAM, AttnLRP and TAM
provide the baseline algorithms. GeoTC/upstream/EAGLE/llavacam.py records the
implementation source used for noisy-CAM aggregation. Keep upstream notices
and licenses with copied code; this README does not relicense third-party work.
Repository URLs and retained commit IDs are recorded in GeoTC/SOURCES.json.
  RAW:       https://github.com/bytedance/LVLM_Interpretation
  LLaVA-CAM: https://github.com/zhangbaijin/From-Redundancy-to-Relevance
  AttnLRP:   https://github.com/rachtibat/LRP-eXplains-Transformers
  TAM:       https://github.com/xmed-lab/TAM
Model checkpoints and GSV imagery have their own distribution requirements.
Historical audit/tuning documents describe earlier experiments and may contain
removed flags. Use RUN_COMMANDS.txt for the current interface. Do not upload
local results, checkpoints or image datasets as source code.

The refactor was checked with 86 relevant CPU tests and real objective-gradient
checks. Full checkpoint/GPU experiments were not run as part of this change.
No new performance numbers or benchmark superiority are asserted here.
