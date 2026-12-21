# Preprocessing

Tools for splitting and preprocessing video datasets into training frames and test clips.

## Workflow

1. **Split** — run the interactive tool to define train/test temporal windows and parameters:
   ```bash
   uv run preprocessing/data_split_tool.py --config dataconfig.toml --output split.toml
   ```
   Or point at a directory of videos:
   ```bash
   uv run preprocessing/data_split_tool.py --dir /path/to/videos --output split.toml
   ```

2. **Preprocess train set** — extract random frames from train videos, saved as `{seconds_offset}.jpeg`:
   ```bash
   # locally (single shard)
   uv run preprocessing/train_prepro.py 1 0 split.toml

   # on cluster (8 shards via HTCondor)
   ./preprocessing/dispatch_train.sh split.toml 8
   ```

3. **Preprocess test set** — extract clips into `test_after/` and `test_dispersed/` subdirectories:
   ```bash
   # locally
   uv run preprocessing/test_prepro.py 1 0 split.toml

   # on cluster
   ./preprocessing/dispatch_test.sh split.toml
   ```

4. **Preprocess test_within** — extract in-distribution clips from the train videos into `test_within/`:
   ```bash
   # locally
   uv run preprocessing/test_within_prepro.py split.toml

   # on cluster
   ./preprocessing/dispatch_test_within.sh split.toml
   ```

## Output Structure

```
<output_path>/
    train/
        26380800.jpeg       # filename = seconds since starting_date
        26380921.jpeg
        ...
    test_within/            # N clips sampled from the train videos (in-distribution)
        26380800/
            0.jpeg
            1.jpeg
            ...
    test_after/             # N clips from videos right after train window
        52761600/
            0.jpeg
            1.jpeg
            ...
    test_dispersed/         # N clips evenly spaced across test window
        54892800/
            0.jpeg
            1.jpeg
            ...
```

## Split TOML Format

```toml
output_path = "data/timescale/"
starting_date = "2020-01-01T00:00:00"

[train]
total_frames = 250000
files = ["/path/to/video1.mp4", ...]

[test]
frames_per_clip = 1000
total_clips = 4
files = ["/path/to/video2.mp4", ...]
```

## Files

| File | Description |
|---|---|
| `data_split_tool.py` | Interactive TUI for configuring train/test split by weeks |
| `train_prepro.py` | Extracts random frames from train videos (shardable) |
| `test_prepro.py` | Extracts clips from test videos (both modes) |
| `dispatch_train.sh` | HTCondor dispatcher for sharded train preprocessing |
| `dispatch_test.sh` | HTCondor dispatcher for test preprocessing |
| `run_train.sh` | Shell wrapper executed by each train shard |
| `run_test.sh` | Shell wrapper executed by test job |
| `test_within_prepro.py` | Extracts in-distribution clips from train videos into `test_within/` |
| `dispatch_test_within.sh` | HTCondor dispatcher for test_within preprocessing |
| `run_test_within.sh` | Shell wrapper executed by test_within job |
| `virat_prepro.py` | VIRAT dataset preprocessing (separate pipeline) |
