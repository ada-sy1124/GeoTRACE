# 按 COMMON、一个模型块、运行块三段复制执行；不要把四个模型块连续执行。

cd "/root/autodl-tmp/GeoToken_FinalRun_1/GeoPromptAccuracy"
unset MODEL_PATH
OUT="$PWD/outputs"
COMMON=(
  --model_cache /root/autodl-tmp/model_cache
  --data_path /root/autodl-tmp/GSV/geolocation-inference-dataset/img_coordinates_final_v1.csv
  --image_key filename
  --image_folder /root/autodl-tmp/GSV/geolocation-inference-dataset
  --lat_key lat --lon_key lng
  --start_sample 0
  --max_samples 30
  --prompt_order both
  --seed 42
  --resume
)

# Qwen3-VL-8B
conda activate /root/autodl-tmp/conda_envs/IGOS
MODEL=Qwen8B
BACKBONE=(
  --model_path /root/autodl-tmp/model_cache/modelscope/models/Qwen--Qwen3-VL-8B-Instruct/snapshots/master
  --dtype bfloat16 --attn_implementation sdpa
)

# Gemma3-12B
conda activate /root/autodl-tmp/conda_envs/IGOS
MODEL=Gemma12B
BACKBONE=(
  --model_path /root/autodl-tmp/model_cache/gemma-3-12b-it
  --dtype bfloat16 --attn_implementation sdpa
)

# LLaVA-OneVision-7B
conda activate /root/autodl-tmp/conda_envs/RAW_OV
export HF_ENDPOINT=https://hf-mirror.com
MODEL=OV7B
BACKBONE=(
  --model_path /root/autodl-tmp/model_cache/llava-onevision-qwen2-7b-ov
  --dtype float16 --attn_implementation sdpa
)

# Mistral-Small-3.2-24B
conda activate /root/autodl-tmp/conda_envs/GEOSCALE_NEW
MODEL=Mistral32_24B
BACKBONE=(
  --model_path /root/autodl-tmp/model_cache/modelscope/models/mistralai--Mistral-Small-3.2-24B-Instruct-2506/snapshots/master
  --dtype bfloat16 --attn_implementation sdpa
)

# 运行选定模型；一次加载，两种prompt均运行。
CUDA_VISIBLE_DEVICES=0 python run.py \
  --model "$MODEL" "${COMMON[@]}" "${BACKBONE[@]}" \
  --output_dir "$OUT/$MODEL"

# 本模型所有已运行区间汇总。
python report.py \
  --inputs "$OUT/$MODEL" \
  --output "$OUT/comparison_$MODEL"

# 四个模型完成后汇总到同一张表；未运行的目录会被略过。
python report.py \
  --inputs "$OUT/Qwen8B" "$OUT/Gemma12B" "$OUT/OV7B" "$OUT/Mistral32_24B" \
  --output "$OUT/comparison_all_models"

# 上面按CSV行序运行。--max_samples 0 表示从 start_sample 起全部运行。
# 若要沿用历史train.jsonl样本顺序，可在运行块末尾覆盖以下参数：
# --data_path /root/autodl-tmp/train.jsonl --image_key image_path
# --image_folder /root/autodl-tmp/GSV/geolocation-inference-dataset/imgs_final_v1
# --ground_truth_path /root/autodl-tmp/GSV/geolocation-inference-dataset/img_coordinates_final_v1.csv
# --gt_image_key filename
# 两种输入顺序的分段任务使用不同输出目录。
