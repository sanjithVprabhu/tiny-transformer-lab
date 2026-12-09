#!/usr/bin/env bash
# Run the GPU test suite (docs/GPU_TEST_PLAN.md).   Usage:  bash run_suite.sh [TESTS] [PROFILE]
#   TESTS   : any of G1 ... G11, space-separated in quotes (default: "G2 G9 G10 G1 G4 G5 G6 G7 G8 G11 G3")
#   PROFILE : colab  -> one free T4 (Colab / Kaggle): small models, 3 seeds          (about 20-30 GPU-hours in total)
#             full   -> a bigger GPU or several: larger models, 5 seeds              (about 3-5x that)
# Every run writes results/<run>/final.json and is skipped if that file exists, so a disconnected session simply resumes.
# Several GPUs: GPUS="0 1 2 3" bash run_suite.sh   (runs are spread across them).
set -uo pipefail
TESTS=${1:-"G2 G9 G10 G1 G4 G5 G6 G7 G8 G11 G3"}; PROFILE=${2:-colab}; GPUS=${GPUS:-0}; read -ra G <<< "$GPUS"
mkdir -p results logs
if [ "$PROFILE" = "full" ]; then SEEDS="0 1 2 3 4"; G2SIZE=medium; G1SIZE=medium; G1STEPS=20000; G4TASKS="modadd clock weekday plain"; G4FFN="gelu swiglu bilinear cglu"; LM=gpt2-medium
  G5TASKS="modadd clock weekday plain"; G5ARCH="real-gelu real-swiglu cplx-rope-cmul cplx-phase-cmul cplx-rope-split"; G5D=384
  G9TASKS="$G5TASKS"; G9ALL="potri fairy pot4"; G10ARGS="--d 384 --layers 6 --ctx 256 --steps 20000"; G11ARGS="--d 256 --layers 4 --steps 6000"
else                            SEEDS="0 1 2";     G2SIZE=small;  G1SIZE=small;  G1STEPS=5000;  G4TASKS="modadd clock plain";        G4FFN="gelu bilinear cglu";        LM=gpt2
  G5TASKS="modadd weekday plain"; G5ARCH="real-swiglu cplx-rope-cmul cplx-phase-cmul cplx-rope-split"; G5D=256
  G9TASKS="modadd plain"; G9ALL="potri"; G10ARGS="--d 256 --layers 4 --ctx 128 --steps 5000"; G11ARGS="--d 128 --layers 2 --steps 4000"; fi

i=0
run() {   # run <logname> <command...> : one job per GPU at a time
  local name=$1; shift; local gpu=${G[$((i % ${#G[@]}))]}
  echo "[$(date +%H:%M)] $name on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu "$@" > "logs/$name.log" 2>&1 &
  i=$((i+1)); if (( i % ${#G[@]} == 0 )); then wait; fi
}

for T in $TESTS; do case $T in
  G2)  # adaptive mixing on the 7-skill mixture, clean and with an unlearnable flavour
    for s in $SEEDS; do for arm in uniform hybrid gated plateau loss hedge; do
      run "g2_${arm}_clean_s$s" python mix_skills.py --arm $arm --size $G2SIZE --seed $s; done
      for arm in uniform hybrid gated plateau; do
      run "g2_${arm}_noise_s$s" python mix_skills.py --arm $arm --size $G2SIZE --seed $s --noise; done; done; wait ;;
  G4)  # complex multiplication inside a transformer, cyclic tasks vs a non-cyclic control
    for t in $G4TASKS; do for f in $G4FFN; do for s in $SEEDS; do
      run "g4_${t}_${f}_s$s" python complex_cyclic.py --task $t --ffn $f --seed $s; done; done; done
    for f in $G4FFN; do run "g4_modadd_${f}_wd1_s0" python complex_cyclic.py --task modadd --ffn $f --wd 1.0 --seed 0; done; wait ;;
  G5)  # fully complex transformer (complex from embedding to last layer, real logits) vs a parameter-matched real one
    for t in $G5TASKS; do for ar in $G5ARCH; do for s in $SEEDS; do
      run "g5_${t}_${ar}_s$s" python complex_full.py --task $t --arch $ar --d $G5D --seed $s; done; done
      for s in $SEEDS; do run "g5_${t}_impen_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --im_pen 1.0 --d $G5D --seed $s
        # G7's conditions inside the transformer: output-size penalty for both models, conjugate-mirror readout, digits on a 10-step clock
        run "g5_${t}_real_outpen_s$s" python complex_full.py --task $t --arch real-swiglu --out_pen 0.1 --d $G5D --seed $s
        run "g5_${t}_cplx_outpen_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --out_pen 0.1 --d $G5D --seed $s
        run "g5_${t}_conj_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --readout conj --d $G5D --seed $s
        run "g5_${t}_conj_outpen_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --readout conj --out_pen 0.1 --d $G5D --seed $s
        run "g5_${t}_conj_dfour_outpen_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --readout conj --digit_fourier 1e-3 --out_pen 0.1 --d $G5D --seed $s; done; done; wait ;;
  G6)  # how the complex embedding is parametrised: Cartesian, polar, magnitude + direction, phase only (tiny; minutes)
    for p in cart polar unit phase real; do for s in 0 1 2 3 4; do run "g6_${p}_s$s" python polar_param.py --param $p --seed $s; done; done
    # the 'imaginary part of the output must be zero' condition, its magnitude-penalty control, and the same control on the real network
    for p in cart unit; do for s in 0 1 2 3 4; do run "g6_${p}_impen_s$s" python polar_param.py --param $p --readout re_pen --seed $s; done; done
    for p in cart real; do for l in 0.1 1; do for s in 0 1 2 3 4; do run "g6_${p}_mag${l}_s$s" python polar_param.py --param $p --readout re_magpen --pen $l --seed $s; done; done; done; wait ;;
  G7)  # conditions complex numbers supply: conjugate tying, half-spectrum (Fourier) parametrisation, phase-only weights; p = 59 and 97
    for p in 59 97; do for ar in C C-conj C-same R R-tied R-four R-four-L1 C-phaseW; do for pen in 0.0 0.1; do for s in 0 1 2 3 4; do
      run "g7_${ar}_pen${pen}_p${p}_s$s" python complex_math.py --arm $ar --pen $pen --p $p --seed $s; done; done; done; done; wait ;;
  G8)  # cheap-arithmetic weights: power-of-two (shift), ternary, complex {+-1,+-i} (swap), complex power-of-two; with and without the conjugate readout
    for p in 59 97; do for ar in R R-pot R-tern C C-fairy C-pot4 C-potri C-conj C-conj-fairy C-conj-pot4 C-conj-potri; do for pen in 0.0 0.1; do for s in 0 1 2 3 4; do
      run "g8_${ar}_pen${pen}_p${p}_s$s" python cheap_math.py --arm $ar --pen $pen --p $p --seed $s; done; done; done; done; wait ;;
  G9)  # G8's cheap weights inside the transformer: complex shift-only (potri), {+-1,+-i} (fairy), 2^e i^k (pot4); real power-of-two (pot)
    for t in $G9TASKS; do for s in $SEEDS; do
      for ar in real-swiglu cplx-rope-cmul; do run "g9_${t}_${ar}_float_s$s" python complex_full.py --task $t --arch $ar --d $G5D --seed $s; done   # float controls (skipped if G5 made them)
      for q in $G9ALL; do run "g9_${t}_cplx_${q}_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --wq $q --d $G5D --seed $s; done
      run "g9_${t}_real_pot_s$s" python complex_full.py --task $t --arch real-swiglu --wq pot --d $G5D --seed $s
      # iFairy / BitNet practice: round only the blocks, embeddings and output head stay float; iFairy's two-scale {+-1,+-i} vs real ternary
      for q in fairy2 potri; do run "g9_${t}_cplx_${q}_blk_s$s" python complex_full.py --task $t --arch cplx-rope-cmul --wq $q --wq_scope blocks --d $G5D --seed $s; done
      for q in tern pot; do run "g9_${t}_real_${q}_blk_s$s" python complex_full.py --task $t --arch real-swiglu --wq $q --wq_scope blocks --d $G5D --seed $s; done; done; done; wait ;;
  G10) # cheap weights on real text (the iFairy question): 2-bit complex vs ternary real, shift-only complex vs power-of-two real, vs float
    [ -f data/prose/train.bin ] || python prepare_data.py || python prepare_data.py --local
    for s in $SEEDS; do for ar in real real-tern real-pot cplx cplx-fairy2 cplx-potri; do
      run "g10_${ar}_s$s" python text_cheap.py --arm $ar --seed $s $G10ARGS; done; done; wait ;;
  G11) # loss-surface shape (curvature over training + a 2-D slice), float vs rounded, rotation task vs plain addition
    for t in modadd plain; do for s in $SEEDS; do
      run "g11_${t}_real_s$s"       python landscape.py --task $t --arch real-swiglu --seed $s $G11ARGS
      run "g11_${t}_real_pot_s$s"   python landscape.py --task $t --arch real-swiglu --wq pot --seed $s $G11ARGS
      run "g11_${t}_cplx_s$s"       python landscape.py --task $t --arch cplx-rope-cmul --seed $s $G11ARGS
      run "g11_${t}_cplx_potri_s$s" python landscape.py --task $t --arch cplx-rope-cmul --wq potri --seed $s $G11ARGS; done; done; wait ;;
  G3)  # merging single-skill fine-tunes of a real pretrained LM (one GPU at a time: stages depend on each other)
    for s in 0 1; do python merge_lm.py --stage finetune --model $LM --seed $s > logs/g3_finetune_s$s.log 2>&1; done
    python merge_lm.py --stage merges --model $LM --seed 0 > logs/g3_merges.log 2>&1
    for g in neuron attn mlp random tensor early late; do python merge_lm.py --stage mix --gran $g --model $LM --seed 0 > logs/g3_mix_$g.log 2>&1; done
    python merge_lm.py --stage knockout --model $LM --seed 0 > logs/g3_knockout.log 2>&1
    if [ "$PROFILE" = "full" ]; then for s in 1 2; do for g in neuron attn mlp random; do
      python merge_lm.py --stage mix --gran $g --model $LM --seed $s > logs/g3_mix_${g}_s$s.log 2>&1; done; done; fi ;;
  G1)  # real-text mixing with a reference model and the plateau-aware rule
    [ -f data/prose/train.bin ] || python prepare_data.py --local
    GPUS="$GPUS" bash run_all.sh $G1SIZE $G1STEPS "$SEEDS" ;;
esac; done
wait
python analyze_suite.py
