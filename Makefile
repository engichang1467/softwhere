SHELL := /usr/bin/env bash

PY ?= $(CURDIR)/.venv/bin/python
REFCOCO_DIR ?= /mnt/data/refcoco
REFCOCO_ARCHIVE ?= $(REFCOCO_DIR)/refcoco.zip
COCO_TRAIN2014_DIR ?= /mnt/data/coco/train2014
LLAVA_PRETRAIN_DIR ?= /mnt/data/llava-pretrain
ZONE ?= europe-west4-a

.EXPORT_ALL_VARIABLES:

export PY

# Resolve the recipe name at execution time, including for individual study targets.
export SOFTWHERE_MAKE_TARGET = $@

.PHONY: help prepare prepare-tpu prepare-cuda prepare-cpu prepare-refcoco download-llava-pretrain verify-tpu \
        tpu-top tpu-top-window tpu-tmux xprof xprof-remote wandb-login wandb-sync test \
        benchmark cuda-micro all coverage e2e exp1 exp2 exp3 exp4 exp5 exp6 exp7

help:
	@echo "  Controlled ADE replay and training-only checks are in docs/dense-replay.md"
	@echo "  ImageNet TPU pilots and W&B sweep commands are in docs/imagenet-throughput.md"
	@echo "  ImageNet H5 training and recovery are in docs/imagenet-h5.md"
	@echo "SoftWhere experiment & TPU runners"
	@echo
	@echo "Environment & verification:"
	@echo "  make prepare          Sync uv env (from softwhere_config.py) & prepare data"
	@echo "  make prepare-tpu      Sync uv env with --extra tpu & prepare data"
	@echo "  make prepare-cuda     Sync uv env with --extra cuda & prepare data"
	@echo "  make prepare-cpu      Sync uv env with --extra cpu & prepare data"
	@echo "  make prepare-refcoco          Prepare UNC RefCOCO from REFCOCO_ARCHIVE and COCO_TRAIN2014_DIR"
	@echo "  make download-llava-pretrain   Download and extract LLaVA-Pretrain (override LLAVA_PRETRAIN_DIR)"
	@echo "  make verify-tpu       Run TorchTPU device/bf16/TokenLearner smoke test"
	@echo "  make test             Run pytest unit & TorchTPU compatibility tests"
	@echo
	@echo "TPU monitoring, W&B, & XProf (set VM_NAME=<vm> or configure tpu/config.env):"
	@echo "  make tpu-top          Attach live tpu-top dashboard in current terminal"
	@echo "  make tpu-top-window   Open tpu-top in a dedicated local terminal window"
	@echo "  make tpu-tmux         Attach/create split tmux session with live tpu-top"
	@echo "  make xprof            Launch local interactive XProf UI (http://localhost:6006)"
	@echo "  make xprof-remote     Launch XProf on TPU VM with SSH port forwarding"
	@echo "  make wandb-login      Log into W&B and persist credentials on /mnt/data"
	@echo "  make wandb-sync       Upload any offline W&B runs in personal/wandb"
	@echo
	@echo "Experiments:"
	@echo "  make cuda-micro       Two-GPU coverage diagnostic (CUDA_MICRO_ARGS=--dry-run)"
	@echo "  make benchmark        Phase 2 eager/compiled training and ADE20K comparisons"
	@echo "  make exp1             Resolution-parity TokenLearner-SR"
	@echo "  make exp2             Selection-policy ablation"
	@echo "  make exp3             NMS robustness sweep for div1"
	@echo "  make exp4             Diversity and fovea-count sweeps"
	@echo "  make exp5             Main div0 head sanity check"
	@echo "  make exp6             Mini end-to-end CLS training"
	@echo "  make exp7             Mini E2E CLS head sanity check"
	@echo "  make coverage         Run experiments 1-5"
	@echo "  make e2e              Run experiments 6-7"
	@echo "  make all              Run experiments 1-7"
	@echo
	@echo "Examples:"
	@echo "  make prepare-tpu SKIP_ADE20K=1"
	@echo "  make prepare-cuda"
	@echo "  make benchmark        Phase 2 eager/compiled training and ADE20K comparisons"
	@echo "  make exp1 SOFTWHERE_BACKEND=cuda CUDA_VISIBLE_DEVICES=0"
	@echo "  make tpu-top-window VM_NAME=softwhere-spot-1t ZONE=europe-west4-a"
	@echo "  make exp6 STEPS=500"

prepare:
	./experiment_env.sh prepare

prepare-tpu:
	BACKEND=tpu ./experiment_env.sh prepare

prepare-cuda:
	BACKEND=cuda ./experiment_env.sh prepare

prepare-cpu:
	BACKEND=cpu ./experiment_env.sh prepare

prepare-refcoco:
	"$(PY)" -m tools.prepare_refcoco --archive "$(REFCOCO_ARCHIVE)" --photos "$(COCO_TRAIN2014_DIR)" --output "$(REFCOCO_DIR)" $(REFCOCO_FLAGS)

download-llava-pretrain:
	"$(PY)" tools/download_llava_pretrain.py --output-dir "$(LLAVA_PRETRAIN_DIR)"

verify-tpu:
	"$(PY)" tpu/verify_tpu.py

.PHONY: dense-audit dense-overlap dense-smoke dense-input-check dense-pilot dense-replay

dense-audit:
	uv run --no-sync python -m lookwhere.dense_audit --dataset ade --root personal/dense-data --assets personal/dense-assets --output personal/ade-audit

dense-overlap:
	uv run --no-sync python -m lookwhere.dense_overlap --dataset ade --root personal/dense-data --audit personal/ade-audit --output personal/ade-neighbors

dense-smoke:
	SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled uv run --no-sync python -m lookwhere.dense_replay smoke --common --output "$(or $(DENSE_OUTPUT),personal/dense-smoke)"

dense-input-check:
	RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_USAGE_STATS_ENABLED=0 uv run --no-sync python -m lookwhere.dense_input_check --output "$(or $(DENSE_OUTPUT),personal/dense-input-check.json)"

dense-pilot:
	./tpu/run_dense_replay.sh pilot

dense-replay:
	./tpu/run_dense_replay.sh study-a

tpu-top:
	./tpu/watch_tpu_top.sh

tpu-top-window:
	./tpu/watch_tpu_top.sh --window

tpu-tmux:
	./tpu/attach_tmux.sh

xprof:
	./tpu/view_xprof.sh

xprof-remote:
	./tpu/view_xprof.sh --remote

wandb-login:
	"$(CURDIR)/.venv/bin/wandb" login
	@if [[ -d /mnt/data && -f "$$HOME/.netrc" ]]; then \
		cp "$$HOME/.netrc" /mnt/data/.wandb_netrc && chmod 600 /mnt/data/.wandb_netrc && \
		echo "Persisted W&B credentials to /mnt/data/.wandb_netrc (survives Spot preemptions)."; \
	fi

wandb-sync:
	@shopt -s nullglob; dirs=(personal/wandb/offline-run-* personal/wandb/wandb/offline-run-*); \
	if [[ $${#dirs[@]} -eq 0 ]]; then \
		echo "No offline W&B runs found under personal/wandb."; \
	else \
		"$(CURDIR)/.venv/bin/wandb" sync "$${dirs[@]}"; \
	fi

test:
	uv run --no-sync pytest

all: exp1 exp2 exp3 exp4 exp5 exp6 exp7

coverage: exp1 exp2 exp3 exp4 exp5

e2e: exp6 exp7

cuda-micro:
	"$(PY)" gpu/run_cuda_micro.py $(CUDA_MICRO_ARGS)

benchmark:
	uv run --no-sync lookwhere/benchmark.py $(BENCH_ARGS)

# Disposable PR #41 work. Configuration stays in the environment and the study
# directory. Keep secrets out of make's parser, shell tracing and process args.
.PHONY: benchmark-imagenet benchmark-imagenet-smoke benchmark-imagenet-batch \
        benchmark-imagenet-sync benchmark-imagenet-prefetch benchmark-imagenet-compile \
        benchmark-imagenet-profile sweep-imagenet report-imagenet

benchmark-imagenet:
	uv run --env-file .env --no-sync bash tpu/throughput41.sh all --max-seconds 43200

benchmark-imagenet-smoke benchmark-imagenet-batch benchmark-imagenet-sync \
benchmark-imagenet-prefetch benchmark-imagenet-compile benchmark-imagenet-profile:
	uv run --env-file .env --no-sync bash tpu/throughput41.sh $(@:benchmark-imagenet-%=%)

sweep-imagenet:
	uv run --env-file .env --no-sync python -m tools.imagenet_sweep41 create

report-imagenet:
	uv run --no-sync python -m tools.imagenet_report41 --root "$${STUDY41_ROOT:?Set STUDY41_ROOT}" --output "$${STUDY41_ROOT}/report" --history40 "$${HISTORY40:?Set HISTORY40}"
	uv run --no-sync python -m tools.imagenet_observations41 --root "$${STUDY41_ROOT}"

exp1:
	./run_exp1_resolution_parity.sh

exp2:
	./run_exp2_selection_policy_ablation.sh

exp3:
	./run_exp3_nms_robustness_div1.sh

exp4:
	./run_exp4_diversity_and_s_sweeps.sh

exp5:
	./run_exp5_main_div0_sanity_check.sh

exp6:
	./run_exp6_mini_e2e_cls.sh

exp7:
	./run_exp7_e2e_head_sanity_check.sh

.PHONY: imagenet-h5-smoke imagenet-h5-profile imagenet-h5-train
imagenet-h5-smoke imagenet-h5-profile imagenet-h5-train:
	IMAGENET_RECIPE=h5-b128 uv run --env-file .env --no-sync bash tpu/run_imagenet_study.sh $(@:imagenet-h5-%=%)
