VERSION ?= latest
IMAGE_NAME ?= us-central1-docker.pkg.dev/vcm-ml/full-model/ufs-replay-ingest-dataflow:$(VERSION)
LOCAL_ENVIRONMENT ?= ufs-replay-ingest
DATE := $(shell date +%Y-%m-%d)
DATASET_NAME ?= ufs-replay-ocean-1deg-19level-1994-2023
DATASET_NAME_FOUR_DEGREE ?= ufs-replay-ocean-4deg-19level-1994-2023

# Production run parameters
# Ocean (MOM6): 1993-12-31 18:00 to 2023-12-31 00:00
# Atmo  (FV3):  1993-12-31 18:00 to 2023-10-13 03:00
# Use the overlap: 1994-01-01 to 2023-10-12 (atmo is the binding constraint)
# Start at 00Z so native 6-hourly groups are (00,06,12,18) per day, which
# keeps any downstream daily/N-day coarsening (see `make coarsen_daily`)
# cleanly aligned to day boundaries.
START_TIME=1994-01-01T00:00:00
END_TIME=2023-10-12T18:00:00
OUTPUT_PATH_ONE_DEGREE=gs://vcm-ml-intermediate/$(DATE)-$(DATASET_NAME).zarr
OUTPUT_GRID_ONE_DEGREE=F90
# 4-degree product on the F22.5 Gaussian grid, the grid of the CM4 4-degree
# stores (gs://vcm-ml-intermediate/2026-07-15-om4-picontrol-4deg-ocean-5daily.zarr).
OUTPUT_PATH_FOUR_DEGREE=gs://vcm-ml-intermediate/$(DATE)-$(DATASET_NAME_FOUR_DEGREE).zarr
OUTPUT_GRID_FOUR_DEGREE=F22.5

# Test run parameters (Dataflow)
START_TIME_TEST_RUN ?= 2023-10-01T00:00:00
END_TIME_TEST_RUN ?= 2023-10-12T18:00:00
OUTPUT_PATH_TEST_RUN ?= gs://vcm-ml-scratch/$(DATE)-ufs-replay-test/ocean-1deg.zarr
OUTPUT_GRID_TEST_RUN ?= F90

# Local debug parameters (just 1 day = 4 native 6-hourly outputs)
START_TIME_LOCAL ?= 2023-10-01T00:00:00
END_TIME_LOCAL ?= 2023-10-01T18:00:00
OUTPUT_PATH_LOCAL ?= /tmp/ufs-replay-local-test.zarr

create_environment:
	conda env create -f environment.yaml
	conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) pip install -r dataflow-requirements.txt
	conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) pip install jupyterlab matplotlib

build_dataflow:
	docker build --platform=linux/amd64 -t $(IMAGE_NAME) .

push_dataflow: build_dataflow
	docker push $(IMAGE_NAME)

enter:
	docker run --rm -v $$(pwd):/ufs-replay -w /ufs-replay --entrypoint "/bin/bash" -it $(IMAGE_NAME)

.PHONY: ufs_replay_dataflow
ufs_replay_dataflow: ufs_replay_dataflow_one_degree

.PHONY: ufs_replay_dataflow_one_degree
ufs_replay_dataflow_one_degree:
	cd pipeline && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		./run-dataflow.sh \
		DataflowRunner \
		$(OUTPUT_PATH_ONE_DEGREE) \
		$(OUTPUT_GRID_ONE_DEGREE) \
		$(START_TIME) \
		$(END_TIME)

.PHONY: ufs_replay_dataflow_four_degree
ufs_replay_dataflow_four_degree:
	cd pipeline && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		./run-dataflow.sh \
		DataflowRunner \
		$(OUTPUT_PATH_FOUR_DEGREE) \
		$(OUTPUT_GRID_FOUR_DEGREE) \
		$(START_TIME) \
		$(END_TIME)

.PHONY: ufs_replay_dataflow_both
ufs_replay_dataflow_both: ufs_replay_dataflow_one_degree ufs_replay_dataflow_four_degree

.PHONY: ufs_replay_dataflow_test_run
ufs_replay_dataflow_test_run:
	cd pipeline && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		./run-dataflow.sh \
		DataflowRunner \
		$(OUTPUT_PATH_TEST_RUN) \
		$(OUTPUT_GRID_TEST_RUN) \
		$(START_TIME_TEST_RUN) \
		$(END_TIME_TEST_RUN)

# Local test run with DirectRunner (referenced in README)
.PHONY: ufs_replay_direct_test_run
ufs_replay_direct_test_run: ufs_replay_local_debug

# Minimal local test: 1 day of data, runs on a laptop with DirectRunner
.PHONY: ufs_replay_local_debug
ufs_replay_local_debug:
	rm -rf $(OUTPUT_PATH_LOCAL)
	cd pipeline && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		python ufs-replay-pipeline.py \
		$(OUTPUT_PATH_LOCAL) \
		$(START_TIME_LOCAL) \
		$(END_TIME_LOCAL) \
		--output_grid F90 \
		--runner DirectRunner \
		--save_main_session \
		--job_server_timeout=3600

# Compute normalization stats from the processed zarr via data_process pipeline
.PHONY: compute_stats
compute_stats:
	cd ../data_process && \
		./compute_stats.sh --config configs/ufs-replay-ocean-1deg-19level.yaml

.PHONY: compute_stats_four_degree
compute_stats_four_degree:
	cd ../data_process && \
		./compute_stats.sh --config configs/ufs-replay-ocean-4deg-19level.yaml

# Time-coarsen the raw 6-hourly output to 5-day (the SamudrACE ocean step):
# state variables snapshotted, forcing/flux variables window-averaged, same
# classification as the daily config. The run name in each config must match
# the dated production output; update it whenever the pipeline is re-run.
.PHONY: coarsen_5day coarsen_5day_four_degree
coarsen_5day:
	cd ../data_process && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		python time_coarsen.py configs/ufs-replay-ocean-1deg-19level-5day.yaml 0
coarsen_5day_four_degree:
	cd ../data_process && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		python time_coarsen.py configs/ufs-replay-ocean-4deg-19level-5day.yaml 0

# Time-coarsen the raw 6-hourly output to daily via data_process/time_coarsen.py:
# ocean/sea-ice state variables are snapshotted, forcing/flux variables are
# window-averaged (see configs/ufs-replay-ocean-1deg-19level-daily.yaml for
# the classification). Requires `pip install dacite xpartition` in
# $(LOCAL_ENVIRONMENT) (xpartition is optional; falls back to an eager write
# without it).
.PHONY: coarsen_daily
coarsen_daily:
	cd ../data_process && \
		conda run --no-capture-output -n $(LOCAL_ENVIRONMENT) \
		python time_coarsen.py configs/ufs-replay-ocean-1deg-19level-daily.yaml 0

# Record extension from the raw per-cycle files (1980-1993); see README.md,
# "Extending the record beyond NOAA's zarrs".
.PHONY: raw_ingest_year extended_record test_pipeline
raw_ingest_year:
	YEAR=$(YEAR) ./launch-raw-ingest.sh
extended_record:
	WORK=$(WORK) ./build-extended-record.sh
test_pipeline:
	cd pipeline && python -m pytest --rootdir . -c /dev/null \
		test_raw_ingest.py test_extension.py test_vertical_levels.py
