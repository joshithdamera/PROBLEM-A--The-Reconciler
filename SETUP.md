# Offline setup

The matcher requires CPython 3.10+ and the pinned dependency in
`requirements.txt`. It uses no network calls at runtime and does not require
SciPy or any other package. The checked-in model is already trained; the run
command never trains or downloads anything.

## Install on an offline Linux machine

On a connected Linux x86_64 staging machine, download the exact Linux wheel
into a directory that you copy with this repository. This command targets
CPython 3.10 and `manylinux2014_x86_64` explicitly:

```sh
rm -rf wheels
mkdir wheels
python3.10 -m pip download -r requirements.txt -d wheels/ \
  --platform manylinux2014_x86_64 \
  --python-version 3.10 \
  --implementation cp \
  --abi cp310 \
  --only-binary=:all:
```

Copy this repository and `wheels/` to the offline Linux machine. From the
repository directory, create a clean environment and install only from that
local wheel directory, with network access disabled:

```sh
python3.10 -m venv .venv
PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
  .venv/bin/python -m pip install --no-index --find-links ./wheels -r requirements.txt
PIP_NO_INDEX=1 .venv/bin/python -c "import numpy; print(numpy.__version__)"
```

Run the required three-argument command with the virtual environment first on
`PATH`:

```sh
env PATH="$PWD/.venv/bin:/usr/bin:/bin" \
  ./run.sh register_a.csv register_b.csv matches.csv
```

The command writes a headerless, comma-separated file containing exactly two
columns: `a_record_id,b_record_id`. It also writes timing information to
`pipeline_profile.json` beside `run.sh`. Check the output with the supplied
checker:

```sh
.venv/bin/python check_format.py matches.csv
```

The same installation test can be forced to fail if any network access is
attempted:

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
  .venv/bin/python -m pip install --no-index --find-links ./wheels -r requirements.txt
```

For CPython 3.11 or another Linux architecture, change `--python-version`,
`--abi`, and `--platform` together on the connected staging machine. Do not
run `pip install` without `--no-index` on the offline host.

`run.sh` forces `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and
`MKL_NUM_THREADS=1` for deterministic single-threaded execution. On Linux,
pin the process as well when benchmarking:

```sh
taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv
```
