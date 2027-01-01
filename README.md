# koopa-luigi
A functional implementation of koopa in luigi with multi-environment support for different model versions.

## Quick Start

### 1. Setup Environments (One Time)
```bash
# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup both environments
./setup_envs.sh
```

This creates:
- `venv_modern/` - TensorFlow 2.17+ for recent models
- `venv_legacy/` - TensorFlow 2.13 for older models (model_fish.h5)

### 2. Run the Pipeline

**For recent models:**
```bash
./run_modern.sh --config koopa.cfg --workers 4
```

**For older models (model_fish.h5):**
```bash
./run_legacy.sh --config koopa.cfg --workers 4
```

**Skip incompatible models (any environment):**
```bash
koopa-luigi --config koopa.cfg --skip-incompatible --workers 4
```
The run names each skipped channel at the end. Its spots are missing in the summary,
they are not zero. The next run in the same output folder detects these channels again.
With colocalization, the run also names the files without a result for a channel pair;
their `coloc_particle_*` column is empty (0 means "no partner").
Results that version 0.1.1 or older made with this option have no such mark: run the analysis
again in a new output folder.

### 3. Check Environment

```bash
# Show environment info and installed packages
koopa-luigi --env-info

# Check model compatibility with your config
python check_environment.py --config koopa.cfg

# Verbose mode with detailed compatibility info
koopa-luigi --config koopa.cfg --verbose-compatibility
```

## Configuration

Use standard koopa configuration files. The pipeline automatically detects:
- Input file formats (ND2, CZI, TIFF, etc.)
- Model compatibility with current environment
- Required segmentation methods

Cellpose models are read from `~/.cellpose`. Set `CELLPOSE_MODELS_PATH` to use another folder,
for example a shared one.

**One output folder per set of settings:** a run in a folder with results uses them again.
If a setting changed since then, the run stops and lists it: set a new `output_path`.
Moving the images, the models or the output folder is no change.

## Running on HPC

### SLURM
```bash
# GPU workflow
sbatch gpu.sh

# CPU workflow  
sbatch cpu.sh

# Chain GPU then CPU
gpu_id=$(sbatch --parsable gpu.sh)
sbatch -d afterok:$gpu_id cpu.sh
```

### Local/Xenon (CPU only)
```bash
sh cpu.sh
```

`cpu.sh` and `gpu.sh` start with the legacy environment. They try the modern environment
only when nothing but a model does not load (exit code 3). Any other failure stops the job.

## Troubleshooting

**Missing final summaries:**
The CPU pipeline succeeds only when Luigi completes successfully and both
`summary.csv` and `summary_cells.csv` exist. GPU runs check `.gpu_complete`;
run the CPU stage afterward to generate the CSVs. Completed outputs can be
reused when resuming a run. An incomplete build exits non-zero and prints
Luigi's execution summary. Check `koopa.log` for Luigi warnings and tracebacks.
A file that failed stays listed as failed in later runs until it is processed.

**Old configurations with `cellpose_resample`:**
When the installed koopa version has removed this option, the pipeline warns
and ignores it because Cellpose resampling is always enabled. Remove
`cellpose_resample` from `[SegmentationCells]` to silence the warning.

**Model compatibility errors:**
- Use `./run_legacy.sh` for older models
- Use `./run_modern.sh` for recent models
- Add `--skip-incompatible` to skip problematic models

**Missing image format support:**
```bash
# Install specific readers as needed
uv pip install nd2reader  # For Nikon ND2
uv pip install czifile    # For Zeiss CZI
```

## Static analysis

`make lint-dead` runs the same checks as CI (vulture, deptry, jscpd). It needs the dev extra
(`uv pip install -e ".[dev]"`) and Node for `npx`.

## Documentation
* Slides [here](https://docs.google.com/presentation/d/1NnMhKKv6QjvK3uVa6e8yZHLHRFyKN9We8xGsiD1sIcY/edit?usp=sharing)
* Video [here](https://youtu.be/R6RBIBuJDGI)
