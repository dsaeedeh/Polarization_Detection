#!/bin/bash
# Runs every step in order. Each step can also be run on its own (see README.md).
# Finished models are skipped, so the script can be stopped and restarted.
set -e
SEEDS="42 43 44"     # seeds for steps 2, 3 and 4

python step0_prepare_sources.py
python step1_dataset_stats.py

# Steps 2-4 on two GPUs at once: each GPU gets its own models (one GPU per job keeps batch size 32).
# $1 = GPU, $2 = models for steps 2 and 3, $3 = multilingual models for step 4
part() {
    for seed in $SEEDS; do CUDA_VISIBLE_DEVICES=$1 python step2_untrained_heads.py --seed $seed --model $2; done
    for seed in $SEEDS; do CUDA_VISIBLE_DEVICES=$1 python step3_finetune.py --seed $seed --model $2; done
    for seed in $SEEDS; do CUDA_VISIBLE_DEVICES=$1 python step4_crosslingual.py --seed $seed --model $3; done
}
# RemBERT is about three times slower than the others, so its GPU gets the smaller models.
part 0 "rembert mbert parsbert albert-fa distilbert-fa" "rembert mbert" > log_gpu0.txt 2>&1 &
pid0=$!
part 1 "xlm-r-base infoxlm-base mdeberta labse roberta-fa" "xlm-r-base infoxlm-base mdeberta labse" > log_gpu1.txt 2>&1 &
pid1=$!
echo "Steps 2-4 running on GPUs 0 and 1. Progress: tail -f log_gpu0.txt log_gpu1.txt"
wait $pid0 || failed=1
wait $pid1 || failed=1
[ -z "$failed" ] || { echo "A GPU job failed; see log_gpu0.txt and log_gpu1.txt"; exit 1; }

python step5_llm_zero_shot.py    # Needs GEMINI_API_KEY and OPENAI_API_KEY
python step6_results_and_figures.py
python step7_svm_lexical_cues.py
