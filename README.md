# GeoTRACE

**Token Relevance Attribution through Coordinate Evidence**

GeoTRACE identifies visual evidence associated with geolocation predictions in large vision-language models. It uses the geographic response to image perturbations to select and weight answer tokens, then maps these tokens back to image regions through continuous mask optimization.

## Perturbation area and geographic displacement

On a Google Street View subset, larger random SAM-region perturbations generally produce greater displacement from the model's original location prediction. This observation motivates using geographic responses to identify relevant answer tokens.

![Perturbation area versus geographic displacement across seven backbones.](assets/distance_vs_area.png)

*Distance from the original predicted location (km): mean on the left, median on the right.*

## Method overview

![GeoTRACE: SAM perturbations, geographic token selection and weighting, and continuous mask optimization.](assets/geotrace_overview.png)

GeoTRACE samples combinations of SAM regions near a target area. For each perturbed image, the frozen model provides token support through teacher forcing and a location prediction through free generation. After removing the linear effect of perturbation area, we select tokens with positive covariance with geographic consistency and weight them by their correlation. The weighted tokens guide iGOS++ mask optimization.

## Quick start

Activate a CUDA-enabled PyTorch/Transformers environment that supports your backbone. From the repository root, install the supporting dependencies:

```bash
python -m pip install -r GeoToken_Weight/sources/v3/requirements.txt
cd GeoScale
```

Prepare an image list in JSONL format, e.g. `{"image_path": "0001.jpg"}`, and precomputed SAM masks at `SAM_ROOT/0001/masks.npz` (key `masks`, shape `regions × height × width`). Set the paths below to your local files. Prompts are configured in [GeoScale/prompt.py](GeoScale/prompt.py).

This Qwen3-VL-8B example runs attribution and all evaluations. GeoTRACE uses fixed W1 weighting and RAW regularization; learning rate and regularization coefficients are specified once in `MODEL_OPT`.

```bash
unset MODEL_PATH
OUT="$PWD/outputs"
COMMON=(
  --model Qwen8B --model_path /path/to/Qwen3-VL-8B-Instruct
  --data_path /path/to/samples.jsonl --image_key image_path
  --image_folder /path/to/images --sam_masks_dir /path/to/SAM_ROOT
  --dtype bfloat16 --attn_implementation sdpa
  --mask_type grid --start_sample 0 --max_samples 30 --seed 42
  --eval_grid_size 32 --eval_steps 10 --taus 25 50 100 200 --p 2
  --num_random 16 --random_grid_size 32 --resume
)
MODEL_OPT=(
  --method iGOS++ --size 32 --iterations 5 --ig_iter 10
  --lr 0.055 --L1 80 --L2 0.01 --L3 1000 --momentum 5 --gamma 0.2
)

CUDA_VISIBLE_DEVICES=0 python run.py \
  "${COMMON[@]}" "${MODEL_OPT[@]}" \
  --core distance \
  --probe_count 32 --probe_area 0.20 --geo_length_km 50 \
  --output_dir "$OUT/Qwen8B_distance"
```

Results include Token and Geo insertion/deletion AUC, native-mask insertion/deletion, strength-preserving grid shuffles, and the effective-area composite score. Visualizations and masks are in `attribution/`; per-image scores are in `evaluation/`; aggregate CSVs are in `summary/`.

<details>
<summary>Compare with RAW and the matched TF control</summary>

Reuse the arrays above to share optimization settings and the evaluation token target:

```bash
TARGET="$OUT/Qwen8B_distance/attribution"

CUDA_VISIBLE_DEVICES=0 python run.py \
  "${COMMON[@]}" "${MODEL_OPT[@]}" \
  --core raw --selection_from "$TARGET" \
  --output_dir "$OUT/Qwen8B_raw"

CUDA_VISIBLE_DEVICES=0 python run.py \
  "${COMMON[@]}" "${MODEL_OPT[@]}" \
  --core tf --selection_from "$TARGET" \
  --probe_count 32 --probe_area 0.20 --geo_length_km 50 \
  --output_dir "$OUT/Qwen8B_tf"

python report.py \
  --inputs "$OUT/Qwen8B_distance" "$OUT/Qwen8B_raw" "$OUT/Qwen8B_tf" \
  --output "$OUT/comparison_Qwen8B"
```

For SAM-region attribution, change `--mask_type grid` to `--mask_type sam` and use a separate output root for all three runs. Additional baseline cores are `llavacam`, `attnlrp`, and `tam`.

</details>

## Acknowledgments

GeoTRACE builds on RAW's LVLM adaptation and iGOS++ mask optimization. We also include adapted LLaVA-CAM, AttnLRP, and TAM baselines; their source repositories and adaptation details are recorded in [GeoTC/SOURCES.json](GeoTC/SOURCES.json).

## Citation

If you find GeoTRACE useful, please cite our paper. The final paper metadata will be added here; the entry below is a **template**, not a published reference.

```bibtex
@misc{geotrace,
  title  = {What Visual Evidence Guides Geolocation in Large Vision-Language Models?},
  author = {Siyuan Yuan},
  year   = {YEAR},
  url    = {PAPER_URL}
}
```
