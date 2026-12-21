#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "flask",
#     "tomli",
#     "tomli-w",
# ]
# ///

"""
Interactive web tool for splitting video datasets into train/test by temporal range.

Reads a TOML config (with a filelist) or scans a directory for videos.
Parses YYMMDD_HHMMSS{location}.mp4 timestamps to determine temporal bounds.
Serves a local web UI with density visualization and sliders for train/test weeks.

Usage:
    uv run data_split_tool.py --config input.toml --output split.toml
    uv run data_split_tool.py --dir /path/to/videos --output split.toml
"""

import argparse
import json
import webbrowser
from datetime import datetime
from pathlib import Path

import tomli
import tomli_w
from flask import Flask, request, jsonify

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Data Split Tool</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #1a1a2e; color: #e0e0e0; padding: 24px; max-width: 900px; margin: 0 auto; }
  h1 { font-size: 1.4em; margin-bottom: 4px; color: #fff; }
  .subtitle { color: #888; font-size: 0.9em; margin-bottom: 20px; }
  .card { background: #16213e; border-radius: 8px; padding: 20px; margin-bottom: 16px; }
  .card h2 { font-size: 1em; color: #aaa; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 1px; font-weight: 500; }
  canvas { width: 100%; height: 140px; border-radius: 4px; cursor: crosshair; }
  .legend { display: flex; gap: 16px; margin-top: 8px; font-size: 0.85em; color: #888; }
  .legend span { display: flex; align-items: center; gap: 4px; }
  .legend .dot { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .control { display: flex; flex-direction: column; gap: 4px; }
  .control.wide { grid-column: 1 / -1; }
  .control label { font-size: 0.85em; color: #888; }
  .control input[type=range] { width: 100%; accent-color: #4ade80; }
  .control input[type=number], .control input[type=text] {
    background: #0f3460; border: 1px solid #333; border-radius: 4px;
    color: #e0e0e0; padding: 6px 10px; font-size: 0.95em; width: 100%;
  }
  .range-row { display: flex; align-items: center; gap: 12px; }
  .range-row input[type=range] { flex: 1; }
  .range-row .range-val { min-width: 80px; text-align: right; font-variant-numeric: tabular-nums; font-size: 0.95em; }
  .summary { line-height: 1.7; font-size: 0.95em; }
  .summary .train { color: #4ade80; }
  .summary .test { color: #f87171; }
  .summary .dim { color: #666; }
  .btn { padding: 10px 28px; border: none; border-radius: 6px; font-size: 1em; cursor: pointer; font-weight: 500; }
  .btn-save { background: #4ade80; color: #1a1a2e; }
  .btn-save:hover { background: #22c55e; }
  .actions { display: flex; gap: 12px; justify-content: flex-end; }
  .toast { position: fixed; bottom: 24px; right: 24px; background: #4ade80; color: #1a1a2e; padding: 12px 20px; border-radius: 6px; font-weight: 500; opacity: 0; transition: opacity 0.3s; }
  .toast.show { opacity: 1; }
  .test-range { accent-color: #f87171; }
</style>
</head>
<body>

<h1>Data Split Tool</h1>
<div class="subtitle" id="info"></div>

<div class="card">
  <h2>Video Density</h2>
  <canvas id="chart" height="140"></canvas>
  <div class="legend">
    <span><div class="dot" style="background:#4ade80"></div> Train</span>
    <span><div class="dot" style="background:#f87171"></div> Test</span>
    <span><div class="dot" style="background:#333"></div> Unused</span>
  </div>
</div>

<div class="card">
  <h2>Train Window</h2>
  <div class="controls">
    <div class="control">
      <label>Start (week)</label>
      <div class="range-row">
        <input type="range" id="train-start" min="0" step="1">
        <span class="range-val" id="train-start-val"></span>
      </div>
    </div>
    <div class="control">
      <label>End (week)</label>
      <div class="range-row">
        <input type="range" id="train-end" min="1" step="1">
        <span class="range-val" id="train-end-val"></span>
      </div>
    </div>
  </div>
</div>

<div class="card">
  <h2>Test After</h2>
  <p style="color:#888;font-size:0.85em;margin-bottom:12px">Clips from videos right after the train window</p>
  <div class="controls">
    <div class="control wide">
      <label>Weeks after train end</label>
      <div class="range-row">
        <input type="range" id="test-weeks" min="1" step="1" class="test-range">
        <span class="range-val" id="test-weeks-val"></span>
      </div>
    </div>
    <div class="control">
      <label>Total clips</label>
      <input type="number" id="after-clips" value="4">
    </div>
    <div class="control">
      <label>Frames per clip</label>
      <input type="number" id="after-fpc" value="1000">
    </div>
  </div>
</div>

<div class="card">
  <h2>Test Dispersed</h2>
  <p style="color:#888;font-size:0.85em;margin-bottom:12px">Clips uniformly distributed across all non-train videos</p>
  <div class="controls">
    <div class="control">
      <label>Total clips</label>
      <input type="number" id="dispersed-clips" value="16">
    </div>
    <div class="control">
      <label>Frames per clip</label>
      <input type="number" id="dispersed-fpc" value="1000">
    </div>
  </div>
</div>

<div class="card">
  <h2>Parameters</h2>
  <div class="controls">
    <div class="control">
      <label>Total train frames</label>
      <input type="number" id="total-frames" value="250000">
    </div>
    <div class="control wide">
      <label>Video directory (prepended to bare filenames)</label>
      <input type="text" id="video-dir" value="">
    </div>
    <div class="control wide">
      <label>Output path</label>
      <input type="text" id="output-path" value="data/timescale/">
    </div>
  </div>
</div>

<div class="card">
  <h2>Summary</h2>
  <div class="summary" id="summary"></div>
</div>

<div class="actions">
  <button class="btn btn-save" onclick="save()">Save TOML</button>
</div>

<div class="toast" id="toast"></div>

<script>
const DATA = __DATA__;
const videos = DATA.videos;
const dtMin = DATA.dt_min;
const dtMax = DATA.dt_max;
const totalWeeks = (dtMax - dtMin) / (7 * 86400);
const maxWeek = Math.ceil(totalWeeks);
const N_BINS = 120;
const binSec = (dtMax - dtMin) / N_BINS;
const WEEK = 7 * 86400;

const counts = new Array(N_BINS).fill(0);
for (const v of videos) {
  let idx = Math.floor((v.ts - dtMin) / binSec);
  idx = Math.min(idx, N_BINS - 1);
  counts[idx]++;
}
const peak = Math.max(...counts, 1);

const trainStartSlider = document.getElementById('train-start');
const trainEndSlider = document.getElementById('train-end');
const testWeeksSlider = document.getElementById('test-weeks');

trainStartSlider.max = maxWeek - 1;
trainEndSlider.max = maxWeek;
testWeeksSlider.max = maxWeek;

trainStartSlider.value = 0;
trainEndSlider.value = Math.floor(totalWeeks * 0.8);
testWeeksSlider.value = Math.floor(totalWeeks * 0.2);

document.getElementById('info').textContent =
  `${videos.length} videos | ${totalWeeks.toFixed(1)} weeks | ${fmtDate(dtMin)} → ${fmtDate(dtMax)}`;

function fmtDate(ts) {
  return new Date(ts * 1000).toISOString().slice(0, 10);
}

function getTrainStart() { return parseInt(trainStartSlider.value) || 0; }
function getTrainEnd() { return Math.max(getTrainStart() + 1, parseInt(trainEndSlider.value) || 1); }
function getTestWeeks() { return parseInt(testWeeksSlider.value) || 1; }

function trainStartTs() { return dtMin + getTrainStart() * WEEK; }
function trainEndTs() { return dtMin + getTrainEnd() * WEEK; }
function testEndTs() { return trainEndTs() + getTestWeeks() * WEEK; }

// clamp train-end min to train-start + 1
trainStartSlider.addEventListener('input', () => {
  const s = getTrainStart();
  if (parseInt(trainEndSlider.value) <= s) trainEndSlider.value = s + 1;
  update();
});

function drawChart() {
  const canvas = document.getElementById('chart');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  const chartTop = 16, chartH = H - chartTop;

  ctx.clearRect(0, 0, W, H);

  const tsBinStart = (trainStartTs() - dtMin) / (dtMax - dtMin) * N_BINS;
  const tsBinTrainEnd = (trainEndTs() - dtMin) / (dtMax - dtMin) * N_BINS;
  const tsBinTestEnd = (testEndTs() - dtMin) / (dtMax - dtMin) * N_BINS;
  const barW = W / N_BINS;
  const pad = 1;

  for (let i = 0; i < N_BINS; i++) {
    const h = (counts[i] / peak) * (chartH - 4);
    let color;
    if (i >= tsBinStart && i < tsBinTrainEnd) color = '#4ade80';
    else if (i >= tsBinTrainEnd && i < tsBinTestEnd) color = '#f87171';
    else color = '#333';
    ctx.fillStyle = color;
    ctx.fillRect(i * barW + pad, chartTop + chartH - h, barW - pad * 2, h);
  }

  // boundary lines
  function drawLine(bin, color, label) {
    const x = bin * barW;
    if (x > 0 && x < W) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x, chartTop);
      ctx.lineTo(x, H);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.font = '10px system-ui';
      ctx.fillText(label, x + 3, chartTop + 10);
    }
  }
  drawLine(tsBinStart, '#4ade80', fmtDate(trainStartTs()));
  drawLine(tsBinTrainEnd, '#4ade80', fmtDate(trainEndTs()));
  drawLine(tsBinTestEnd, '#f87171', fmtDate(testEndTs()));

  // year labels at top
  ctx.fillStyle = '#555';
  ctx.font = '11px system-ui';
  const years = new Set();
  for (let i = 0; i < N_BINS; i++) {
    const dt = new Date((dtMin + i * binSec) * 1000);
    const y = dt.getFullYear();
    if (!years.has(y)) {
      years.add(y);
      ctx.fillText(y.toString(), i * barW, 12);
    }
  }
}

function updateSummary() {
  const ts = getTrainStart(), te = getTrainEnd(), tw = getTestWeeks();
  document.getElementById('train-start-val').textContent = `wk ${ts} (${fmtDate(trainStartTs())})`;
  document.getElementById('train-end-val').textContent = `wk ${te} (${fmtDate(trainEndTs())})`;
  document.getElementById('test-weeks-val').textContent = `${tw} wk → ${fmtDate(testEndTs())}`;

  const trainStart = trainStartTs(), trainEnd = trainEndTs(), testEnd = testEndTs();
  const trainVids = videos.filter(v => v.ts >= trainStart && v.ts <= trainEnd);
  const afterVids = videos.filter(v => v.ts > trainEnd && v.ts <= testEnd);
  const nonTrainVids = videos.filter(v => v.ts < trainStart || v.ts > trainEnd);

  const totalFrames = parseInt(document.getElementById('total-frames').value) || 0;
  const afterClips = parseInt(document.getElementById('after-clips').value) || 0;
  const afterFpc = parseInt(document.getElementById('after-fpc').value) || 0;
  const dispClips = parseInt(document.getElementById('dispersed-clips').value) || 0;
  const dispFpc = parseInt(document.getElementById('dispersed-fpc').value) || 0;
  const fpv = trainVids.length > 0 ? Math.floor(totalFrames / trainVids.length) : 0;

  const trainRange = trainVids.length > 0
    ? `${fmtDate(trainVids[0].ts)} → ${fmtDate(trainVids[trainVids.length-1].ts)}`
    : 'none';
  const afterRange = afterVids.length > 0
    ? `${fmtDate(afterVids[0].ts)} → ${fmtDate(afterVids[afterVids.length-1].ts)}`
    : 'none';

  let html = `<span class="train">Train:</span> ${trainVids.length} videos | ${trainRange} | ${totalFrames.toLocaleString()} frames (${fpv}/video)<br>`;
  html += `<span class="test">Test after:</span> ${afterVids.length} videos | ${afterRange} | ${afterClips} clips uniform &times; ${afterFpc} frames<br>`;
  html += `<span class="test">Test dispersed:</span> ${nonTrainVids.length} non-train videos | ${dispClips} clips uniform &times; ${dispFpc} frames`;

  document.getElementById('summary').innerHTML = html;
}

function update() { drawChart(); updateSummary(); }

trainEndSlider.addEventListener('input', update);
testWeeksSlider.addEventListener('input', update);
['total-frames', 'after-clips', 'after-fpc', 'dispersed-clips', 'dispersed-fpc'].forEach(
  id => document.getElementById(id).addEventListener('input', updateSummary)
);
window.addEventListener('resize', drawChart);

function save() {
  fetch('/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      video_dir: document.getElementById('video-dir').value,
      output_path: document.getElementById('output-path').value,
      total_frames: parseInt(document.getElementById('total-frames').value) || 250000,
      after_clips: parseInt(document.getElementById('after-clips').value) || 4,
      after_fpc: parseInt(document.getElementById('after-fpc').value) || 1000,
      dispersed_clips: parseInt(document.getElementById('dispersed-clips').value) || 16,
      dispersed_fpc: parseInt(document.getElementById('dispersed-fpc').value) || 1000,
      train_start_ts: trainStartTs(),
      train_end_ts: trainEndTs(),
      test_end_ts: testEndTs(),
    })
  }).then(r => r.json()).then(r => {
    const toast = document.getElementById('toast');
    toast.textContent = r.message;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 2500);
  });
}

update();
</script>
</body>
</html>"""


def parse_video_timestamp(filename: str) -> datetime:
    base = Path(filename).stem
    return datetime.strptime(base[:13], '%y%m%d_%H%M%S')


def load_videos(config_path: str | None, dir_path: str | None) -> list[str]:
    if config_path:
        p = Path(config_path)
        if p.suffix == '.txt':
            lines = [x.strip() for x in p.read_text().splitlines() if x.strip()]
            return [x for x in lines if x.endswith('.mp4')]
        with open(config_path, 'rb') as f:
            config = tomli.load(f)
        return config['filelist']
    assert dir_path, 'must provide --config or --dir'
    p = Path(dir_path)
    return sorted(str(f) for f in p.glob('*.mp4'))


def parse_and_sort(videos: list[str]) -> list[tuple[str, datetime]]:
    parsed = []
    for v in videos:
        try:
            dt = parse_video_timestamp(v)
            parsed.append((v, dt))
        except ValueError:
            pass
    parsed.sort(key=lambda x: x[1])
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description='Interactive train/test split tool')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--config', type=str, help='Input TOML with filelist')
    group.add_argument('--dir', type=str, help='Directory of .mp4 files')
    parser.add_argument('--output', type=str, default='split.toml', help='Output TOML path')
    parser.add_argument('--port', type=int, default=5050)
    args = parser.parse_args()

    raw_videos = load_videos(args.config, args.dir)
    assert raw_videos, 'no videos found'

    starting_date = None
    if args.config and not args.config.endswith('.txt'):
        with open(args.config, 'rb') as f:
            cfg = tomli.load(f)
        starting_date = cfg.get('starting_date')

    parsed = parse_and_sort(raw_videos)
    assert parsed, 'no videos with parseable timestamps'

    dt_min = parsed[0][1]
    video_data = [{'path': p, 'ts': dt.timestamp()} for p, dt in parsed]
    data_json = json.dumps(
        {
            'videos': video_data,
            'dt_min': dt_min.timestamp(),
            'dt_max': parsed[-1][1].timestamp(),
        }
    )

    app = Flask(__name__)

    @app.route('/')
    def index():
        return HTML.replace('__DATA__', data_json)

    @app.route('/save', methods=['POST'])
    def save():
        body = request.json
        train_start_ts = body['train_start_ts']
        train_end_ts = body['train_end_ts']
        test_end_ts = body['test_end_ts']

        train_files = [p for p, dt in parsed if train_start_ts <= dt.timestamp() <= train_end_ts]
        after_files = [p for p, dt in parsed if dt.timestamp() > train_end_ts and dt.timestamp() <= test_end_ts]
        non_train_files = [p for p, dt in parsed if dt.timestamp() < train_start_ts or dt.timestamp() > train_end_ts]

        out: dict = {}
        if body.get('video_dir'):
            out['video_dir'] = body['video_dir']
        out['output_path'] = body['output_path']
        if starting_date:
            out['starting_date'] = starting_date
        else:
            out['starting_date'] = datetime(dt_min.year, 1, 1).isoformat()

        out['train'] = {
            'total_frames': body['total_frames'],
            'files': train_files,
        }
        out['test_after'] = {
            'total_clips': body['after_clips'],
            'frames_per_clip': body['after_fpc'],
            'files': after_files,
        }
        out['test_dispersed'] = {
            'total_clips': body['dispersed_clips'],
            'frames_per_clip': body['dispersed_fpc'],
            'files': non_train_files,
        }

        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'wb') as f:
            tomli_w.dump(out, f)

        return jsonify({'message': f'Saved to {args.output}'})

    print(f'Opening http://localhost:{args.port}')
    webbrowser.open(f'http://localhost:{args.port}')
    app.run(port=args.port, debug=False)


if __name__ == '__main__':
    main()
