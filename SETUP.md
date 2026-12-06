# Offline setup

The matcher requires CPython 3.10+ and NumPy. It uses no network calls at
runtime and does not require SciPy or any other package. The checked-in model
is already trained; the run command never trains or downloads anything.

## Install on an offline Linux machine

On a connected staging machine with the same Python major/minor and target
Linux architecture, download the exact wheel into a directory that you copy
with this repository. NumPy 2.2.6 is the version used for the validation run:

```text
mkdir offline_wheels
python3 -m pip download --only-binary=:all: --dest offline_wheels numpy==2.2.6
```

Copy this repository and `offline_wheels/` to the offline machine. From the
repository directory, create a clean environment and install only from that
local directory:

```text
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links ./offline_wheels numpy==2.2.6
.venv/bin/python -c "import numpy; print(numpy.__version__)"
```

Run the required three-argument command with the virtual environment first on
`PATH`:

```text
env PATH="$PWD/.venv/bin:/usr/bin:/bin" ./run.sh register_a.csv register_b.csv matches.csv
```

The command writes a headerless, comma-separated file containing exactly two
columns: `a_record_id,b_record_id`. It also writes timing information to
`pipeline_profile.json` beside `run.sh`. Check the output with the supplied
checker:

```text
.venv/bin/python check_format.py matches.csv
```

For a no-network installation check, this must also succeed without contacting
an index:

```text
PIP_NO_INDEX=1 .venv/bin/python -c "import numpy; print(numpy.__version__)"
```

If the target uses a different Python minor version or CPU architecture,
download the corresponding NumPy 2.2.6 wheel on the staging machine instead;
do not run `pip install` without `--no-index` on the offline host.
