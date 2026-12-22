export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=src

models=(
    audio_a2_video_v4_audio_anchor
    audio_a2_video_v4_text_t10_audio_anchor
)

for model in "${models[@]}"; do
    for fold in {0..4}; do
        .venv/bin/chimera-ml sweep \
            -b "configs/fusion/${model}_fold${fold}.yaml" \
            -s configs/fusion/sweeps/regularization.yaml \
            --sweep-name "${model}_regularization_fold${fold}" \
            || exit 1
    done
done