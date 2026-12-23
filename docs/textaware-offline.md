# TextAware pilot | Can the right question choose more useful patches?

Registered before looking at any saved caption model’s grounded predictions. This is a development replay of the [eight #59 arms](https://github.com/engichang1467/softwhere/pull/59#issuecomment-7918092376). Both selectors completed 600 updates. Both seeds of A (image-only MLP), C (question MLP), B (image-only gated) and D (question gated) stopped at **128 of 2,000** alignment updates. Use the original receipts at 8,192 microbatches, accumulation 64. Reject missing or inconsistent identities, tensors, steps, or hashes. No resume, retraining, renamed checkpoints or changes to the confirmation evaluator.

## Data and target

- Use only authorized training-side data for development. Keep the official ADE validation labels, COCO-Stuff and fresh confirmation scenes sealed. Use the frozen training partition and honor its quarantine when using ADE. Match the original 518 center crop and 37 × 37 target coordinates. Screen duplicate and linked scenes, including caption exposure where measurable. Record the source, split, exclusions and immutable selection digest before inference.
- Primary diagnostic is coordinate-free paired visual recognition. Ask for an observable property of two distinct named objects (color) when reliable mask interiors exist, or use grounded relations if preregistered separately. Use different answers, disjoint nonempty target sets, no answer word in its prompt, identical formatting within image and no coordinates or mask labels supplied as features. Record the annotation process, ambiguity and any review limitations. Automated questions are development probes only. Do not combine coordinate drafts or synthetic controls with the primary panel.
- Reserve a separate engineering smoke panel. Target 64 scene-disjoint image pairs for the main pilot, two questions per image. Choose deterministically without model outcomes. Freeze the panel and rule for any shortfall before measuring. Hold out separate scenes for any later localized fit. Keep prompts, pixels, sites per request, references and model outputs private.
- [GQA](https://openaccess.thecvf.com/content_CVPR_2019/html/Hudson_GQA_A_New_Dataset_for_Real-World_Visual_Reasoning_and_Compositional_CVPR_2019_paper.html) motivates grounded questions. [SwapMix](https://www.openaccess.thecvf.com/content/CVPR2022/papers/Gupta_SwapMix_Diagnosing_and_Regularizing_the_Over-Reliance_on_Visual_Context_in_CVPR_2022_paper.pdf) motivates interventions on visual evidence. Neither is a benchmark result here. A class name may evoke a color prior, so question-only answers are essential.

## One change at a time

1. Score all eight unmodified checkpoints on the same examples. Freeze the crop, low-resolution prefix, model and decoder prompt. Form each ordered set without the answer. Require exact budget, range and uniqueness. A and B must return identical ordered sites for both questions on an image.
2. For C and D, replay only the other question’s ordered sites on the same image. Recompute visual features at those positions. Keep the recipient’s decoder question and answer. Include unchanged selections in every denominator. Check native versus replay selection, visual features and logits on the smoke panel. Reject numerical faults, incomplete pairs and missing ranks.
3. K72, MLP, both seeds are primary. Use any target-site hit and normalized exact greedy answers, including blanks as failures, up to 16 new tokens. Keep reference log probability separate. Record changed sites, overlap, changed answers, discordance and question-only performance. Add dense controls where feasible. Gated D−B, D−swap, connector interaction and fresh K16/128/136 are secondary.
4. Report C−A and C−swapped for each endpoint and seed. Use 20,000 shared paired whole-image bootstrap draws (seed 42), nominal 95% and eight two-sided Bonferroni intervals (99.375% each). Report paired counts and a 5 percentage point planning sensitivity. Independent confirmation requires all eight adjusted lower bounds above zero on separately reviewed, powered fresh images with the complete model schedule.

If either endpoint lacks reproducible gains, first test localized supervision against the caption control and the same localized batches with selector-only question swaps. Measure input delivery, gradient clipping and utilization independently. No automatic extension to 2,000 updates, serving claim or scaled RL follows from this pilot.

## Operations

Use the existing four-chip v6e host with a single study lock. Separate unprofiled scoring from three warm and five active XProf steps. Require clean launches, four complete shards, aggregate W&B readback and verifiable figures. Log only aggregate evidence and explicit limitations in the public report.

## Reproduce the registered replay

Use a locked TorchTPU environment and an offline model cache on one four-rank host. The private files must already have passed the [enrollment procedure](https://github.com/engichang1467/softwhere/pull/60#issuecomment-7920577186). Keep both training-only crops and ranks private. Supply environment variables for the run directory, pilot, teacher file, model cache, saved smoke digest and approved CPU interpreter. Use a fresh, private output root containing verified copies of the frozen inputs. The original run paths are reserved for readback. The development CLI defaults to only K72. To reproduce the published panel, pass every flag shown, including the order of the budgets.

```bash
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
exec 9>"$P/tpu-study.lock"
flock -n 9 || exit 77
CPU_ENV=(env SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1)
PANEL="$O/private/locked"
COLOR=4ea9ef758fc1d7823ea81bc45b7d55ac667eaa9e31f9aa86e68b7bc86735d532
RELATION=a56cf15fa69a0129c75fe362f4c83b97e7342b569deb62ab098af5aa78eb16f9
SMOKE=a34954f9c71814f0b10249c64f51ea3348c282f16418b896c7c8c33cf03d029b
"${CPU_ENV[@]}" "$CPU" -m tools.audit_textaware_panels --folder "$O/private"

replay() {
    local name=$1 mode=$2 manifest=$3 digest=$4
    shift 4
    ./tpu/run_tpu_dist.sh -m tools.replay_textaware \
      --pilot "$PILOT" --root "$O/private/ade" --manifest "$O/private/$manifest.jsonl" \
      --manifest-sha256 "$digest" --cache-dir "$CACHE" --lookwhere-checkpoint "$TEACHER" \
      --mode "$mode" --output "$O/$name" "$@"
}

replay smoke1 smoke smoke "$SMOKE" --arms A C B D --budgets 72
replay prefill1 profile smoke "$SMOKE" --arms C A D B --budgets 72
replay smokedense1 smoke smoke "$SMOKE" --seeds 42 --arms C D --budgets 72 16 128 136 --dense
replay main1 score locked/color "$COLOR" --arms A C B D --budgets 72 16 128 136 --dense
replay relations1 score locked/relation "$RELATION" --arms A C B D --budgets 72 --dense

"${CPU_ENV[@]}" "$CPU" -m tools.report_textaware_replay \
   --pilot "$PILOT" --panels "$PANEL" --output "$O/estimates" \
   --color "$O/main1" --color-sha256 "$COLOR" \
   --relation "$O/relations1" --relation-sha256 "$RELATION"
"${CPU_ENV[@]}" "$CPU" -m tools.plot_textaware_replay \
   --stats "$O/estimates" --output "$O/figures60"

for tag in A42 C42 B42 D42 D43 B43 C43 A43; do
    "${CPU_ENV[@]}" "$PY" tools/textaware_profile_figures.py "$O/prefill1/$tag/prefill" \
       --output "$O/figxp/$tag" --arm "${tag:0:1}" --seed "${tag:1:2}"
done
```

The score jobs run without profiling. A duration covers the whole block of alternate layouts, full raster and question-only requests plus teacher-forced reference scoring. There is no single-request latency estimate. XProf profiles a different operation on the reserved smoke images. Every rank processes a pair of prompts on one image, including visual selection, extraction and the language model prefill. Each of the five timed markers after three warmups includes synchronization. Neither greedy decoding nor training is inside those markers.

The controlled swap only identifies the contribution of ordered high-resolution sites given the same prefix and recipient prompt. Target recall means a hit anywhere on the discrete target. A relation hit does not require hitting its anchor. Two color judgments per image share pixels. The smaller relation study and secondary budgets cannot override a failed primary comparison. A blank is a miss. A synonym, longer phrase or different spelling can also miss under normalized exact match. Likelihood excludes the stop sequence. Zero observed discordances can produce a degenerate empirical bootstrap interval and do not demonstrate equivalence.
