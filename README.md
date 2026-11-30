# omnisurg-4d-scene-graph

This repository turns a clip, a stretch of a video of minimally invasive
surgery, into a **4D** (3D + time) scene graph. The pipeline places each
frame in 3D and follows the regions of the first frame through time. A
frame's scene graph lists its regions and says where each lies from the
others: right, above, in front, and so on. No model is trained; the
pipeline combines existing ones. The repository accompanies the paper
*Toward 4D Surgical Scene Understanding Beyond Cholecystectomy: An
Assessment of 4D Scene Graph Construction and Validation*, submitted to
IPCAI 2027.

![Fig. 1 of the paper. Top: prior work built 4D scene graphs on one procedure, cholecystectomy, shown by eight CholecSeg8k clips. Below: this work builds them on the 14 procedures of ATLAS-120k, cholecystectomy among them; the other 13 are cells on a drawing of the body: esophagectomy, liver resection, colectomy, hemicolectomy, appendectomy, radical prostatectomy, adrenalectomy, splenectomy, gastric surgery, gastrojejunostomy, sigmoid colectomy, low anterior resection and rectopexy; each cell shows three frames of a clip and its point cloud with the camera path.](docs/figures/paper_procedures.png)

## Contents

- [From a clip to a scene graph](#from-a-clip-to-a-scene-graph): how a
  graph is built, and how each component of it is scored
- [Where to start](#where-to-start): which page to read for what
- [What is where](#what-is-where): the folders, by what they do
- [Install](#install) and [Tests](#tests)
- [Run it on your own clip](#run-it-on-your-own-clip): your frames and
  masks, through depth, tracking and scene graphs, to the viewer
- [Paper](#paper) and [What this release holds](#what-this-release-holds)
- [License](#license)

## From a clip to a scene graph

![Fig. 2 of the paper. (a) How a graph is built: a clip; its depth and camera poses; the first frame's regions, here the reference masks, tracked through the clip; a graph per frame; and the graphs linked through time, drawn with schematic grey cameras that are not the estimated path. (b) How each component is scored, without reprojection in the upper row and with it in the lower row. Geometry: depth against stereo depth and scans, and the camera path against kinematics and an optical tracker, on StereoMIS and D4D; reprojection consistency without ground truth. Nodes: tracking one class mask against the reference masks of ATLAS-120k and CholecSeg8k; reference masks reprojected 2.7 s later, by class group. Graph: the graph read as 2D, temporal, 3D and camera statements; exits told from tracking losses by projecting a node's last position with the camera poses.](docs/figures/paper_method.png)

The figure is the paper's. Its panel (b) shows how the paper scores each
component. Each component is scored against the reference that exists for
it; no dataset has a reference for a whole 4D graph. Two of those scorers
run in this repository:

- `evalkit`, the evaluator, compares the tracked regions with the masks
  drawn by hand, in ATLAS-120k and CholecSeg8k.
- `trajectory_eval`, the camera trajectory scorer, compares the camera's
  path with the true path, in StereoMIS and D4D.

The figure's other measurements are not in this repository.
[What this release holds](#what-this-release-holds) lists them.

## Where to start

- To see what is measured: [`evalkit/README.md`](evalkit/README.md) puts
  the three questions on one drawn scene, and
  [`docs/evaluation.md`](docs/evaluation.md) gives the full rules.
- To run the pipeline: [Install](#install) below, then
  [`docs/pipeline.md`](docs/pipeline.md), which lists the stages in the
  order they run.
- To see your own video in 3D: [Run it on your own clip](#run-it-on-your-own-clip).
- To change the code: [`docs/review.md`](docs/review.md), the rules a
  change is reviewed against.

## What is where

### Make the scene graphs

![A clip, its depth and camera poses from recon3d_wrapper, its regions through time from sam3_wrapper, and a scene graph per frame; pipeline runs the steps, and surgical_core holds the code they share](docs/figures/folders_make.png)

[`docs/pipeline.md`](docs/pipeline.md) says how to run each stage.

| folder | what it holds |
|---|---|
| [`pipeline/`](pipeline/) | the stages; each runs as `python -m pipeline.<stage>` |
| [`recon3d_wrapper/`](recon3d_wrapper/) | the depth models, Depth Anything 3 and Pi3X |
| [`sam3_wrapper/`](sam3_wrapper/) | SAM 3, which follows the regions through time |
| [`surgical_core/`](surgical_core/) | code the stages and the tools share: dataset readers, geometry, the viewer's data model; the evaluator uses none of it |

### Score the results

![evalkit compares the regions with masks drawn by hand and writes a score file with eval_code_sha, which evalkit/tools read; trajectory_eval compares the camera's path with the true path and writes a score with trajectory_code_sha, which its tools turn into the StereoMIS table](docs/figures/folders_score.png)

[`evalkit/README.md`](evalkit/README.md) says how the regions are scored.
[`docs/pipeline.md`, "The StereoMIS camera trajectory scores"](docs/pipeline.md#the-stereomis-camera-trajectory-scores)
and ["The D4D camera trajectory scores"](docs/pipeline.md#the-d4d-camera-trajectory-scores)
say how the camera's path is scored.

| folder | what it holds |
|---|---|
| [`evalkit/`](evalkit/) | the evaluator, which scores the regions |
| [`evalkit/tools/`](evalkit/tools/) | tools that read the scores or the regions: comparisons, tables, statistics |
| [`trajectory_eval/`](trajectory_eval/) | the camera trajectory scorer, which scores the camera's path; its `tools/` run it on StereoMIS and D4D and read the scores |

Each scorer records a hash of its own code with every score:
`eval_code_sha` and `trajectory_code_sha`. Two scores are compared only
when their hashes match. The tools are not part of either hash.

### Describe the datasets

![A dataset's video with the clips measured marked on it, kept as clips.txt, and a frame with its crop rectangle, kept as crop_rects.json; the folder holds no video, frame or point cloud](docs/figures/folders_datasets.png)

Each folder's README says how its files were made. None holds the data
itself: no video, frame or point cloud.

| folder | what it holds |
|---|---|
| [`atlas120k_meta/`](atlas120k_meta/) | ATLAS-120k: the clips measured, their crop rectangles and frame ratios |
| [`cholecseg8k_meta/`](cholecseg8k_meta/) | CholecSeg8k: the clips measured and their crop rectangles |
| [`d4d_meta/`](d4d_meta/) | D4D: the clips the census measures, and the sides the measurements score |
| [`stereomis_meta/`](stereomis_meta/) | StereoMIS: the clips the camera trajectory result measures, and each frame's place in the video, ground truth row, time and tissue mask |

### Show and explain

![The viewer, a web page that steps through a clip's clouds, regions and scene graphs; and docs, with evaluation.md, pipeline.md and review.md](docs/figures/folders_show.png)

[`viewer/README.md`](viewer/README.md) says how to run the page and
publish it.

| folder | what it holds |
|---|---|
| [`viewer/`](viewer/) | the web page that shows a clip's scene graphs |
| [`docs/`](docs/) | the specifications, and [`docs/review.md`](docs/review.md), the rules a change is reviewed against |

## Install

The evaluation toolkit needs Python 3.12 or newer; `pip` brings the rest:

```bash
pip install -e .
```

The pipeline needs a Linux machine with an NVIDIA GPU and its driver, and
Python 3.12. Python 3.12 is the newest Python it supports, because Depth
Anything 3 (DA3) requires `numpy` below 2. On a newer Python the install fails
while resolving packages, and the error does not name the Python version as
the reason. A machine without a GPU can run the depth stage slowly;
`docs/pipeline.md` gives the steps.

```bash
git clone https://github.com/TaiToTo/omnisurg-4d-scene-graph.git
cd omnisurg-4d-scene-graph
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[recon3d]"
python -m pipeline.depth --input-dir /path/to/clips --clips <clip>
python -m pipeline.pi3x --input-dir /path/to/clips --clips <clip>
```

The model weights download from Hugging Face on first use: about 1.4 GB for
DA3-LARGE and 5.1 GB for Pi3X. Both are licensed CC BY-NC 4.0, for
non-commercial use only, unlike this repository's code. `docs/pipeline.md`
describes a clip and the files each stage writes.

The D4D census, the depth stage and the trajectory command's `select` and
`prepare` read the dataset through D4D's own loader, which pip cannot
install. Clone the loader at the commit that `surgical_core.d4d` checks, and
put the clone on `PYTHONPATH`. They refuse to run without the loader, or with
files other than that commit's.

```bash
git clone https://github.com/reubendocea/d4d.git /path/to/d4d
git -C /path/to/d4d checkout efe12d26
pip install -e ".[d4d]"
export PYTHONPATH=/path/to/d4d
```

## Run it on your own clip

A clip of your own video goes through the same stages as a dataset's clip.
You need the frames as images, cut to the endoscope's view, and, if you
have them, masks with a class table. The commands below take a clip from
its frames to the viewer; each stage's section in
[`docs/pipeline.md`](docs/pipeline.md) says what it reads, writes and
refuses. The tracking stage of step 3 needs the `track` extra besides the
install above:

```bash
pip install -e ".[recon3d,track]"
```

```bash
# 1. Import the frames, and the masks with their class table.
python -m pipeline.import_clip --frames my_frames/ --fps 2 --out clips --name my_clip \
    --masks my_masks/ --mask-encoding id --classes classes.csv --procedure "Esophagectomy"
# 2. Depth and camera poses.
python -m pipeline.depth --input-dir clips --clips my_clip
python -m pipeline.point_clouds --input-dir clips --clips my_clip
python -m pipeline.pi3x --input-dir clips --clips my_clip
# 3. Carry the mask of the centre frame through the clip with SAM 3.
python -m pipeline.seed_from_masks --input-dir clips --clips my_clip --seeds-root seeds \
    --rule both_ways_from_centre
python -m pipeline.track --input-dir clips --clips my_clip --tracks-root tracks --tag mine \
    --rule both_ways_from_centre --sam-input rgb --track-base rgb --seed-labels seeds
# 4. The scene graphs: of the masked frames, and of the masks carried to every frame.
python -m pipeline.export --input-dir clips --clips my_clip --track annotation
python -m pipeline.export --input-dir clips --clips my_clip --track gt_tracked \
    --tracks-root tracks --tag track_rgb_mine
# 5. The viewer, at http://localhost:5180.
python -m pipeline.viewer_bundle --input-dir clips --out site/data --clips my_clip \
    --tracks gt_tracked annotation --geometry pi3x
cd viewer && npm ci && VIEWER_DATA=../site/data npm run dev
```

What each input is:

- `--frames`: one image per frame, PNG or JPEG, whose names sort in time
  order. A black border around the endoscope's view becomes points, so
  cut it off first.
- `--fps`: the rate of the frames you give, not of the video. A frame
  every half second is `--fps 2`.
- `--masks`: one PNG per masked frame, with the stem of its frame. Masks
  may cover every frame or only some. `--mask-encoding id` reads each
  pixel's class id, or a palette PNG's index; `rgb` reads each pixel's
  class colour.
- `--classes`: a CSV with the header `id,name,r,g,b,instrument`. Id 0 is
  background. `instrument` is 1 for a tool, which the viewer can hide.

```csv
id,name,r,g,b,instrument
1,Instrument,184,61,245,1
6,Esophagus,253,189,0,0
27,Right recurrent laryngeal nerve,218,161,69,0
```

Step 3 seeds the frame the rule picks: the centre frame under
`both_ways_from_centre`, the first under `forward_from_first`. That frame
needs a mask. The tracking stage downloads SAM 3, `facebook/sam3`, from
Hugging Face on first use; accept its terms on the model page if Hugging
Face asks.

Without masks, import the frames alone. The tracking stage then cuts the
seed itself from the surface normals, which needs SAM's ViT-H weights
(`--sam-input normal_edge --sam-ckpt sam_vit_h_4b8939.pth`, without
`--seed-labels`). The export stage then writes the `sam3d_edge` track in
place of the two tracks of step 4.

## Tests

Run the tests with the three extras, as CI does. Without them the tests
that need matplotlib, trimesh or scipy are skipped, and the run still looks
green.

```bash
pip install -e ".[render,tools,stereomis]" pytest
pytest
```

## Paper

Yasuto Tamura, Masakazu Iwamura and Koichi Kise. *Toward 4D Surgical Scene
Understanding Beyond Cholecystectomy: An Assessment of 4D Scene Graph
Construction and Validation.* Submitted to IPCAI 2027.

Fig. 1 and Fig. 2 above are this paper's figures. The section numbers in
Fig. 2 point into the submitted manuscript, which is under review.

## What this release holds

- The pipeline's stages: the extraction of ATLAS-120k, CholecSeg8k,
  StereoMIS and D4D clips; depth and camera poses from Depth Anything 3 and
  Pi3X; the tracking of the first frame's regions with SAM 3; and the
  export of ATLAS-120k's annotation and of the tracked regions as the scene
  graphs the viewer reads.
- The two scorers: `evalkit` for the tracked regions and
  `trajectory_eval` for the camera paths. Each score records the hash of
  the code that made it, `eval_code_sha` or `trajectory_code_sha`, and two
  scores are compared only when their hashes match.
- The clip lists of the four datasets, with the crop rectangles and cut
  table of ATLAS-120k, so that a measurement reads the same clips.
- The viewer, a web page that steps through a clip's point clouds, regions
  and scene graphs.

This release leaves out parts the paper reports: the scene graphs of
CholecSeg8k's annotation; the depth scores; the reprojection measurements;
the counts of a graph's statements; the exits told from tracking losses;
and the paper's tables.
[`docs/porting.md`](docs/porting.md) says what each part was checked
against.

## License

Apache-2.0. Copyright 2026 Yasuto Tamura.
