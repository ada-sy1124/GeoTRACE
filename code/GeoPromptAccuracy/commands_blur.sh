# 第一段：公共设置。与已有原图实验使用同一GSV顺序，只新增blur-first回答。
cd "/root/autodl-tmp/GeoToken_FinalRun_1/GeoPromptAccuracy"
unset MODEL_PATH
export HF_ENDPOINT=https://hf-mirror.com
OUT="$PWD/outputs_blur"
START=0
COUNT=30
COMMON=(
  --model_cache /root/autodl-tmp/model_cache
  --data_path /root/autodl-tmp/GSV/geolocation-inference-dataset/img_coordinates_final_v1.csv
  --image_key filename
  --image_folder /root/autodl-tmp/GSV/geolocation-inference-dataset
  --lat_key lat --lon_key lng
  --start_sample "$START"
  --max_samples "$COUNT"
  --prompt_order first
  --image_condition blur
  --blur_mode gaussian --blur_scale 1
  --max_new_tokens 512
  --seed 42
  --resume
)

# 第二段：选择一个模型块执行。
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

# 第三段：运行所选模型，保留完整解释，不启用早停。
CUDA_VISIBLE_DEVICES=0 python run.py \
  --model "$MODEL" "${COMMON[@]}" "${BACKBONE[@]}" \
  --output_dir "$OUT/$MODEL"

# 原图和blur使用上面设置的相同样本区间；只重新读取JSON，不调用模型。
python report.py \
  --inputs "$PWD/outputs/$MODEL" "$OUT/$MODEL" \
  --prompt_order first --start_sample "$START" --max_samples "$COUNT" \
  --output "$OUT/comparison_$MODEL"

# 四个模型完成后：原图/blur的first输出放在同一组表中。
python report.py \
  --inputs \
    "$PWD/outputs/Qwen8B" "$OUT/Qwen8B" \
    "$PWD/outputs/Gemma12B" "$OUT/Gemma12B" \
    "$PWD/outputs/OV7B" "$OUT/OV7B" \
    "$PWD/outputs/Mistral32_24B" "$OUT/Mistral32_24B" \
  --prompt_order first --start_sample "$START" --max_samples "$COUNT" \
  --output "$OUT/comparison_all_models"
