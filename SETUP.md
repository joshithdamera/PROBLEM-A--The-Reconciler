# Offline setup

The matcher uses Python 3.10 or newer and NumPy. It has no network calls and
does not require SciPy or any other package.

Check the runtime:

```text
python3 --version
python3 -c "import numpy; print(numpy.__version__)"
```

If NumPy is not already installed, obtain a compatible wheel on a connected
machine, copy it to the offline machine, and install it from that local file:

```text
python3 -m pip install --no-index /path/to/numpy-<compatible-version>-<python-tag>-<platform>.whl
```

Then run the complete pipeline from this directory:

```text
./run.sh register_a.csv register_b.csv matches.csv
```

The shipped `hybrid_model.json` contains the pretrained NumPy logistic model;
`run.sh` does not download or train anything. The run writes its timing
profile to `pipeline_profile.json` and writes one `A record_id,B record_id`
pair per output line.
