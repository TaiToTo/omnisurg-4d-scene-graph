# The pipeline

The pipeline turns a clip of surgical video into the geometry that a 4D
scene graph is built on. It runs in stages. An extraction stage takes the
clips from a dataset's release, one stage per dataset. The depth stage
estimates depth and camera poses for every frame. Later stages segment the frames, track the segments
through time, and export what the viewer reads. Each stage is a module of
`pipeline` and runs as `python -m pipeline.<stage>`. Each stage reads what
the earlier stages wrote into the clip.

## Contents

The table lists the stages in the order they run. A stage writes into the
clip, unless the path names another directory; [A clip](#a-clip) says what
a clip holds.

| step | stage | runs as | writes |
|---|---|---|---|
| 1 · extract the clips | [re-encoding for OpenCV](#a-video-opencv-cannot-decode), only where OpenCV cannot decode an ATLAS-120k video | `pipeline.prepare_atlas120k_videos` | `--dst`: a second root for `--atlas-root`, with `video_root.json` |
| | [ATLAS-120k](#the-atlas-120k-extraction-stage) | `pipeline.extract_atlas120k` | `input_images/`, `seg_masks/`, `frame_manifest.json` |
| | [CholecSeg8k](#the-cholecseg8k-extraction-stage) | `pipeline.extract_cholecseg8k` | the same |
| | [CholecSeg8k's crop](#the-cholecseg8k-crop-stage) | `pipeline.crop_cholecseg8k` | a cropped copy, `<clip>_crop/`, with `crop_info.json` |
| | [LapEx](#the-lapex-extraction-stage) | `pipeline.extract_lapex` | `input_images/`, `seg_masks/`, `frame_manifest.json`, one frame per clip; `extraction_summary.json` beside the clips |
| | [StereoMIS](#the-stereomis-extraction-stage) | `pipeline.extract_stereomis` | `input_images/`, `frame_manifest.json`; no GT masks |
| | [a user's own clip](#the-import-stage-for-a-users-own-clip) | `pipeline.import_clip` | `input_images/`, `seg_masks/` for the frames with a mask, `frame_manifest.json` with the class table |
| | [the D4D population](#the-d4d-population) | `pipeline.d4d_census`, then `pipeline.select_d4d_population` | the census; `d4d_meta/population.json` and `clips.txt` |
| 2 · depth and camera poses | [DA3](#the-depth-stage) | `pipeline.depth` | `exports/mini_npz/results.npz`, `depth_raw/`, `depth_vis/`, `pc_vis/frame_NNNN.glb` |
| | [DA3 on every clip of a population](#every-clip-of-a-population) | `pipeline.depth_population` | DA3's files without the clouds, for every clip |
| | [the point clouds](#the-point-cloud-stage) | `pipeline.point_clouds` | `pc_vis/frame_NNNN.glb`, and each frame's cloud centroid and camera in `frame_manifest.json` |
| | [Pi3X](#the-pi3x-stage) | `pipeline.pi3x` | DA3's names, with `__pi3x` |
| | [both models on every StereoMIS clip](#every-stereomis-clip-with-both-models) | `pipeline.depth_stereomis` | DA3's and Pi3X's files, for every usable clip |
| | [D4D: DA3 on the frame nearest to each side's scan](#the-d4d-depth-and-seed-stages) | `pipeline.d4d_depth` | `--out`: `<key, / as __>__<side>.npz`, one per side |
| 3 · regions | [tracking](#the-tracking-stage): one frame segmented, its regions followed | `pipeline.track` | `<tracks-root>/<clip>/track_<base>_<tag>/`: `label_NNNN.npy`, `seed_info.json` |
| | [seeds from a user's own masks](#the-seeds-from-a-users-own-masks), for the tracking stage | `pipeline.seed_from_masks` | `<seeds-root>/<clip>/label_NNNN.npy` |
| | [per-frame](#the-per-frame-segmentation-stage): every frame segmented on its own | `pipeline.per_frame` | `<tracks-root>/<clip>/track_rgb_<tag>/`: the same files |
| | [one condition on every clip](#a-condition-on-every-clip-of-a-population) | `pipeline.condition_population` | the stage's files, for every clip |
| | [the experiment plan](#the-experiment-plan) | `pipeline.experiment_plan` | nothing: it checks the plan and prints commands |
| | [the granularity conditions](#the-granularity-conditions) | `pipeline.per_frame`, `evalkit.tools.kmerge`, `pipeline.track` | conditions merged to K regions |
| | [D4D: the seed regions of the frame nearest to each side's scan](#the-d4d-depth-and-seed-stages) | `pipeline.d4d_seed` | `--out`: the regions, `.npy`, and their record, `.json`, one pair per side |
| 4 · the scene graphs | [the export stage](#the-export-stage) | `pipeline.export` | in `pc_vis/`: each track's regions and scene graph on each frame, and its graph through time |
| 5 · the viewer | [the viewer bundle](#the-viewer-bundle-stage) | `pipeline.viewer_bundle` | `<out>/catalog.json`, `<out>/<clip>/` |

The evaluator scores the labels of step 3, apart from the D4D seed
regions, against `seg_masks/` (`docs/evaluation.md`).
`trajectory_eval.tools.score_stereomis` and `score_d4d` score the camera
poses of step 2
([The StereoMIS camera trajectory scores](#the-stereomis-camera-trajectory-scores),
[The D4D camera trajectory scores](#the-d4d-camera-trajectory-scores)).

## A clip

A clip is a directory with these files:

- `input_images/`: the frames as PNG files. Their names sort in time order.
- `seg_masks/`: the ground-truth masks of the frames that have one. An
  ATLAS-120k mask holds the class id of each pixel, as `NNNNNN_class.png`.
  A CholecSeg8k mask holds the class colour of each pixel, as
  `NNNNNN_color_mask.png`. A LapEx mask holds the grey level of each
  pixel's class, as `NNNNNN_class.png`. A user's own clip's mask holds the
  class id of each pixel, as `NNNNNN_class.png`, with the class table in
  the manifest.
- `frame_manifest.json`: the clip's record, written by the stage that took
  the clip from its dataset. Its `dataset` key names the dataset; a
  manifest without one belongs to CholecSeg8k.
- `crop_info.json`, for a CholecSeg8k clip only: the rectangle inside the
  endoscope's view that the frames were cropped to.

A clip of a population the paper measures holds, on ATLAS-120k and on
CholecSeg8k:

- a GT mask on its first frame and on its centre frame, `frames[n // 2]` of
  `n`, so that each propagation rule seeds on a GT frame;
- at least 8 frames, at the dataset's step between frames (0.52 s on
  ATLAS-120k, 15 CholecSeg8k frame numbers on CholecSeg8k).

An ATLAS-120k clip with a judged cut in its recording is split at the cut
("The ATLAS-120k extraction stage" below). CholecSeg8k's windows were not
judged, since cholec80 is one continuous recording per video.

The unit of independence is the video: the bootstrap that decides a claim
resamples videos, never clips. Two clips of one video may overlap in time.
No two ATLAS-120k clips of the population share a frame, which
`tests/test_atlas120k_meta.py` checks; CholecSeg8k's windows do, where a
video's annotated chunks lie close (`cholecseg8k_meta/README.md`). Each
dataset's metadata directory holds its population, and `tests/` checks the
population against these rules where the metadata can tell.

## The ATLAS-120k extraction stage

```bash
python -m pipeline.extract_atlas120k --atlas-root /path/to/ATLAS --out /path/to/clips \
    --clip-rects atlas120k_meta/crop_rects.json --frame-ratios atlas120k_meta/frame_ratio.json \
    --cuts atlas120k_meta/cuts.csv [--videos <procedure>/<video> ...] \
    [--population atlas120k_meta/clips.txt] [--overwrite]
```

The stage takes the annotated clips of ATLAS-120k videos from the release,
as the paper's 339 clips were taken. `--atlas-root` holds the release's
`atlas120k/` and the videos' `raw_data/`. For each clip of a video's
`clip_index.json`, the stage splits the clip into runs of consecutive
annotated frames and ends a run at each cut of `atlas120k_meta/cuts.csv`
as well. It thins each run to one frame every 0.52 s, counted from the
run's first frame; the step is 0.50 to 0.54 s, as the video's frame rate
allows. It writes each run that still has 8 frames or more as
`<procedure>__<video>__gt_<n>`. A clip with several such runs becomes
several clips, `s1`, `s2` and so on. A cut is a scene change of the mp4,
so every clip of the video is split at it, whichever clip it is listed
for. A run with the frames and rectangle of one already written is not
written again. Into each clip it writes:

- `input_images/`: the release's JPEGs, cropped to the clip's confirmed
  rectangle (`atlas120k_meta/crop_rects.json`) and resized to a long side
  of 854.
- `seg_masks/`: the class ids, read through the evaluator's class table.
- `frame_manifest.json`: every frame has ground truth and is an anchor.

Each video also gets `<procedure>__<video>__extract_report.json`, one row
per clip of its index, saying whether the clip was kept, split, a duplicate,
too short, or without masks. With no `--videos`, the stage extracts every
video whose frame ratio was measured. With `--population`, it refuses a
video whose clips to be written are not the population's clips of that
video.

The stage refuses:

- a video whose frame ratio was not measured, or whose ratio fails the
  pixel check against one of its JPEGs;
- a stride whose step is more than 20 % off 0.52 s;
- a kept clip with no confirmed rectangle, or for which the release holds
  no JPEGs;
- a frame or a mask whose size is not the mp4's;
- a cut listed for a clip that does not fall between two of its frames, or
  for a clip that has no frame to check it against;
- a mask with an id or a colour the class table lacks;
- a frame it cannot read or write;
- a video that already has output, unless `--overwrite` is given, which
  removes the video's clips and report first;
- clips to be written that are not the population's.

A refused video is left as it was: the stage writes and removes nothing
until every check has passed. The checks made while a clip is written are
the exception: the class table's on each mask, and whether each frame can
be read and written.

`python -m pipeline.extract_atlas120k --help` lists the options.

### A video OpenCV cannot decode

```bash
python -m pipeline.prepare_atlas120k_videos --src /path/to/ATLAS --dst /path/to/ATLAS_h264
```

One video of the 97, `rarp/NitKIjCcS7U`, is AV1, which some builds of
OpenCV cannot decode. This command builds a second root for the extraction
to take as `--atlas-root`. Its `atlas120k/` is a symlink to the release's.
Under its `raw_data/`, every H.264 video is a symlink to the release's
file, and every other video is converted to H.264 with FFmpeg, keeping its
size, frame rate and frame count. `video_root.json` records what was done
to each video, with the `--crf` a conversion was made at. The command
refuses:

- a release without `atlas120k/` or without an mp4;
- a video with no video stream, or whose stream does not say how many
  frames it has, since a conversion is checked by that count;
- a converted video whose size, frame rate or frame count is not the
  source's, that is not H.264, or that OpenCV cannot read a frame from;
- a converted video that is already there, unless `video_root.json`
  records it at the `--crf` given;
- a path in the new root that is already something else.

A converted video that is already there is checked, not made again. A
conversion is written under a temporary name and moved into place when
FFmpeg has finished, so a run that stops leaves no partial video. The
extraction's output does not depend on the conversion: it reads the frames
from the release's JPEGs, and takes from the mp4 only its frame rate and
size, which the conversion keeps. Its frame ratio check does read the
converted pixels, and allows for the compression.

## The CholecSeg8k extraction stage

```bash
python -m pipeline.extract_cholecseg8k --seg8k-root /path/to/CholecSeg8k --videos-root /path/to/cholec80/videos \
    --out /path/to/clips --clips VID01_s15_80 [VID25_s15_177 ...] [--count 30] [--overwrite]
```

The stage extracts the clips named, each `VID<nn>_s<stride>_<start>`:
`--count` frames of cholec80 video `nn`, numbered in CholecSeg8k from
`start` in steps of `stride`. `--seg8k-root` holds the release's
`video<nn>/` directories; `--videos-root` holds cholec80's `video<nn>.mp4`.
A frame CholecSeg8k annotated takes the image the mask was drawn on, and
the stage finds the video frame that image is by matching it against the
video. A frame CholecSeg8k did not annotate is decoded from the video, at
the frame interpolated between the clip's annotated frames, or carried on
at their rate past the first or the last. Into each clip it writes:

- `input_images/`: the annotated images and the decoded frames, as PNG.
- `seg_masks/`: the release's colour masks, on the annotated frames only.
- `frame_manifest.json`: for each frame its video frame, its CholecSeg8k
  number where it has one, and whether it is an anchor.

The stage refuses:

- a clip name that is not `VID<nn>_s<stride>_<start>`, before any video
  is read;
- a video, or a CholecSeg8k directory, that is missing;
- a video that cannot be opened or reports no frame count;
- a mask without the image it was drawn on;
- an annotated image:
  - whose search window starts past the video's last frame;
  - that is not the video's size;
  - that matches no frame of its search window;
  - that matches a frame on the window's edge;
- a video frame that cannot be decoded;
- an image or a mask it cannot write;
- a clip with fewer than two annotated frames, or whose annotated frames
  run at a rate CholecSeg8k numbers no video at;
- a clip whose frames do not rise in the video;
- a clip that already exists, unless `--overwrite` is given.

A clip is written under a temporary name and moved into place when it is
complete. A refused clip leaves the earlier clip as it was. When one clip
is refused, the others are still extracted, and the failures are listed at
the end.

`python -m pipeline.extract_cholecseg8k --help` lists the options.

## The CholecSeg8k crop stage

```bash
python -m pipeline.crop_cholecseg8k --input-dir /path/to/clips --rects cholecseg8k_meta/crop_rects.json \
    --clips VID01_s15_80 [VID25_s15_177 ...] [--overwrite]
```

The stage crops a CholecSeg8k clip to its rectangle in
`cholecseg8k_meta/crop_rects.json`. The rectangle lies inside the
endoscope's view; the README of `cholecseg8k_meta/` says how it was
found. The stage reads the clip that `python -m pipeline.extract_cholecseg8k`
wrote, named `VID<nn>_s15_<start>` as the table's keys are. It writes
`VID<nn>_s15_<start>_crop` in the same directory. Into the cropped clip it
writes:

- `input_images/`: every frame, cropped to the rectangle.
- `seg_masks/`: every colour mask, cropped to the rectangle.
- `frame_manifest.json`: the clip's manifest, with each frame's new
  `image_size` and the rectangle as `crop_info`.
- `crop_info.json`: the rectangle again, which the depth stage requires of
  a CholecSeg8k clip.

The stage refuses:

- a rectangle that lacks a key, holds a value that is not an integer, or
  is empty or reaches past its frame;
- a clip named on the command line that has no directory with
  `frame_manifest.json`, or no rectangle in the table; either stops the
  run before any clip is cropped;
- a clip without an image;
- a manifest that does not list one frame per image;
- a frame or a mask whose size is not `src_w` × `src_h`, the size of the
  frames the rectangle was found on;
- a cropped clip that already exists, unless `--overwrite` is given;
- a cropped clip that holds anything a later stage wrote, even with
  `--overwrite`: a file such as `depth_raw/`, or a key of the manifest that
  the stage does not write, such as `depth_info`. Such a clip is removed by
  hand.

The stage writes the cropped clip as `<clip>_crop.part` and renames it when
every file is written. Only then does `--overwrite` remove the earlier
cropped clip. A run that fails, on a refusal or while it writes, leaves the
clip and an earlier cropped clip as they were.

`python -m pipeline.crop_cholecseg8k --help` lists the options.

## The LapEx extraction stage

```bash
python -m pipeline.extract_lapex --lapex-root /path/to/LapEx_dataset --out /path/to/clips \
    [--cases 01 02 ...] [--overwrite]
```

The stage extracts every annotated frame of LapEx as a clip of its own.
LapEx annotates single frames of each case's video, seconds apart, so each
clip holds one frame. `--lapex-root` holds the release's `metadata/` and one
directory per case, `01` to `30`. A case holds its video's frames in
`frames/` and its masks in `seg/`, each named by its time in milliseconds.
The frame of the mask at `<ms>` becomes the clip `<case>__gt_<ms>`, which
holds:

- `input_images/000000.png`: the frame.
- `seg_masks/000000_class.png`: the mask's grey levels, each a class of the
  release's `metadata/segmented_entity.csv`. Interstitial space, level 0,
  is written as 11, a level no class uses. LapEx labels every pixel, and
  the workbench's evaluators read id 0 as background. The evaluator gives
  each pixel of 11 the class of the nearest region ("Class types" in
  `docs/evaluation.md`).
- `frame_manifest.json`: the frame's time and video frame, the class table,
  the moved level, and the levels of the instruments and of the gauze.

A run that extracts every case of the release writes
`extraction_summary.json`, which counts the clips of each case. Such a run
is given no `--cases`, or names every case with it. Any other run removes
the summary an earlier run wrote:

- a run given only some of the cases;
- a run in which a case is refused.

So a summary always counts the clips of one run over the whole release.

The frames are not cropped. They keep a thin black border, about 1.5 % of
the frame, whose pixels LapEx labels with classes, and the depth stage and
the evaluator take them whole.

The stage refuses, before any case is extracted:

- a release whose `metadata/segmented_entity.csv` is not the class table
  the stage was written for, or lists a level twice;
- a case named on the command line that is not one of the release's, `01`
  to `30`, such as `01/` or `../01`;
- a case named on the command line that has no directory.

In each case, the stage refuses:

- a case without a mask;
- a file in `seg/` whose name is not `<ms>_seg.jpg`;
- a mask whose time is not a whole frame at 25 fps;
- a mask without the frame of its time;
- a mask or a frame that cannot be read;
- a mask whose size is not its frame's;
- a mask with a level the class table lacks. The masks are JPEGs, so a
  level the compression shifted is refused too;
- a clip that already exists, unless `--overwrite` is given;
- a clip that holds anything a later stage wrote, such as `depth_raw/`,
  even with `--overwrite`. Such a clip is removed by hand.

A refused case is left as it was: the stage writes and removes nothing until
every frame of the case has been read and checked. A clip is written under a
temporary name and moved into place when it is complete. When one case is
refused, the others are still extracted, the failures are listed at the end,
and no summary is written.

`python -m pipeline.extract_lapex --help` lists the options.

## The StereoMIS clip list

```bash
python -m pipeline.select_stereomis_clips --root /path/to/StereoMIS --depth-root /path/to/StereoMIS_depth \
    --out stereomis_meta/clips.json
```

The step writes the clip list that every StereoMIS stage and score reads.
`stereomis_meta/README.md` gives the rule and the fields. `--depth-root`
holds the depth export's `<sequence>/stats.npy`, which this step alone
reads. The step refuses a list that `surgical_core.stereomis.read_clip_list`
refuses, and then leaves `--out` as it was.

## The StereoMIS extraction stage

```bash
python -m pipeline.extract_stereomis --root /path/to/StereoMIS --clips stereomis_meta/clips.json \
    --out /path/to/clips [--sequences P1 P2_0 ...] [--mask-instruments]
```

The stage writes the clips the camera trajectory result is measured on.
`--root` holds one directory per sequence, as StereoMIS ships it. The clips
are those the clip list marks usable: 112 frames, 12 positions apart, taken
from each sequence without overlap. Into each clip the stage writes:

- `input_images/`: the left view of each frame, rectified and at half
  resolution, 640x512, numbered from 0.
- `frame_manifest.json`: for each image its position in the video
  (`native_frame`), its ground truth row (`gt_row`) and its time, as the
  clip list gives them, and for the clip its sequence, stride, stratum and
  the RMS radius of its true trajectory (`span_mm`).

With `--mask-instruments`, each image is painted black outside the tissue
mask the clip list gives its frame, and `instruments_masked` counts the
images painted. A frame the list gives no mask keeps its image. The
paper's main condition reads the clips extracted without
`--mask-instruments`.

The stage decodes each sequence's frames in one pass of FFmpeg. It writes
a clip as `<clip>.partial` and renames it when its manifest is written. A
clip is not replaced, because the depth stages write into it. The stage
refuses:

- a clip list that `surgical_core.stereomis.read_clip_list` refuses;
- a sequence that `--sequences` names twice;
- a clip whose directory, or `<clip>.partial`, exists already, for every
  sequence named, before anything is decoded;
- two clips, or two places of one clip, that hold the same frame;
- a mask the clip list gives that is not there;
- an image it cannot write.

The stage needs the `stereomis` extra and FFmpeg.

## The D4D population

```bash
python -m pipeline.d4d_census --root /path/to/D4D/extracted --out /path/to/census.json
python -m pipeline.select_d4d_population --census /path/to/census.json \
    --clips d4d_meta/census_clips.txt --out d4d_meta
```

The D4D measurements score sides, not clips. The first step measures each
side's inputs, the census. It reads D4D through its loader, which the README
says how to get, and its docstring says what it refuses. The second step
selects the sides by the rule in `d4d_meta/README.md`. It writes
`population.json`, which lists the kept sides and counts the sides left out
for each reason, and `clips.txt`, which lists the clips with a kept side.

The second step refuses, before it writes anything:

- a list of clips that is empty, holds a clip twice, or holds a line that is
  not `<specimen>/<session>/<clip>`;
- a census that does not hold each clip of the list once and in its order,
  such as a census that stopped early;
- a side that carries an `error`, which the census wrote when it failed to
  measure the side;
- a field the rule reads that is missing or holds a value of the wrong kind,
  such as a `NaN`.

## The D4D depth and seed stages

```bash
python -m pipeline.d4d_depth --root /path/to/D4D/extracted --population d4d_meta/population.json \
    --out /path/to/d4d_depth [--clips <key> ...] [--shard 0 --n-shards 1] [--gpu N]
python -m pipeline.d4d_seed --depth-dir /path/to/d4d_depth --out /path/to/d4d_seed \
    --sam-ckpt sam_vit_h_4b8939.pth [--keep-edge-ring] [--shard 0 --n-shards 1] [--device cuda] [--gpu N]
```

The two stages make the inputs of the front/behind relation on the frame
nearest to each side's scan. The depth stage reads the dataset in place;
the seed stage reads the depth stage's files alone. Each writes one file per
side, `<key, / as __>__<side>`.

- The depth stage runs DA3 on 30 frames from that frame into the clip, the
  whole clip when it is shorter, and keeps the frame's depth, confidence and
  camera, with the frame's index, path and time less the scan's, as `.npz`.
  A scan is taken before the clip's first frame or after its last, so the
  frame is the first or the last, never inside the window.
- The seed stage segments the frame into regions, as the tracking stage
  segments a seed frame for the condition
  `normal-edge_da3_pps24_sam_centre`: the `normal_edge` input, edges at full
  darkness, normals unsmoothed, 24 points per side. It writes the regions
  as `.npy` and their record as `.json`: the depth file's hash, the
  settings and the SAM weights' file name.

The depth stage needs the `recon3d` and `d4d` extras and D4D's loader, as
the README says for the census. The seed stage needs the `track` extra and
the SAM ViT-H weights.

A run skips a side already made and refuses one made otherwise:

- a depth file whose frame, window or resolution differ from this run's;
- a seed record whose depth hash, settings or SAM weights' file name differ
  from this run's.

The depth stage also refuses a clip of `--clips` with no side in the
population, and a clip of the population that the dataset does not hold.

## The D4D front/behind relation

```bash
python -m evalkit.tools.d4d_front_behind --root /path/to/D4D/extracted --population d4d_meta/population.json \
    --answer mono --regions ours --depth-dir /path/to/d4d_depth --seed-dir /path/to/d4d_seed --out mono.json
python -m evalkit.tools.d4d_front_behind --root /path/to/D4D/extracted --population d4d_meta/population.json \
    --answer area --regions ours --depth-dir /path/to/d4d_depth --seed-dir /path/to/d4d_seed --out area.json
python -m evalkit.tools.d4d_front_behind_verdict --answer mono.json --floor area.json \
    --population d4d_meta/population.json --out verdict.json
```

The first command scores, on each side, which of two regions is nearer,
against the region's median depth in the scan. Its module says when a
region is scored. The regions are `ours` (the seed stage's), `kmeans` or
`voronoi`. The answers:

- `mono`: the depth stage's depth;
- `area`: the larger region is nearer, a floor that reads no geometry;
- `screen`: the region nearer the principal point is nearer, a second
  floor;
- `gt_half`: half of the scan's points, a ceiling;
- `stereo`: the dataset's stereo depth, a reference.

The output records each side's pairs, the share answered right with
intervals over clips, sessions and specimens, and `front_behind_code_sha`.
The command refuses a side it cannot score:

- a side without a scan, a pose or a calibration, or whose clip the
  dataset does not hold;
- a clip whose instrument masks are not named by its frames, or a frame
  that cannot be read;
- a depth file that is missing or was made for another frame;
- seed regions that are missing, of another shape than their depth, or
  whose record names another depth file;
- stereo depth whose file is not the frame's.

The verdict compares two outputs on the same pairs, resampling sessions,
clips and specimens, and gives `A`, `B`, `C` or `undecided`, as its module
says. It refuses outputs scored on other regions, over other answer
pixels, by other code, or on other pairs.

## The import stage for a user's own clip

```bash
python -m pipeline.import_clip --frames /path/to/frames --fps 2 --out /path/to/clips --name my_clip \
    [--masks /path/to/masks --mask-encoding id --classes classes.csv] \
    [--dataset-name "My dataset"] [--procedure "Esophagectomy"] [--video case_01] [--overwrite]
```

The stage turns a user's own frames, and masks if there are any, into a
clip that the later stages read. It is the extraction stage for a video
that belongs to no dataset this repository knows. The user gives:

- `--frames`: a directory of PNG or JPEG images, one per frame. Their names
  sort in time order. Cut the frames to the endoscope's view first: the
  depth stage turns a black border into points.
- `--fps`: the rate of the given frames, not of the video they came from.
  A frame every half second is `--fps 2`. Each frame's time is its index
  divided by this rate.
- `--masks`, optional: a directory of PNG masks. A mask has the stem of its
  frame, `t0001.png` for `t0001.jpg`, and may be given for every frame or
  for some. `--mask-encoding id` reads one channel, each pixel a class id,
  or a palette PNG's indices as ids; `rgb` reads three channels, or a
  palette PNG's colours, each pixel the colour of its class.
- `--classes`, with the masks: a CSV with the header `id,name,r,g,b` and an
  optional column `instrument`, 1 for a tool the viewer can hide. Id 0 is
  background, whether the table lists it or not. In an RGB mask, black is
  id 0 unless the table gives black to a class.

The clip holds:

- `input_images/NNNNNN.png`: the frames, numbered from 0 in name order.
- `seg_masks/NNNNNN_class.png`: each mask as class ids, 8-bit, or 16-bit
  when an id exceeds 255.
- `frame_manifest.json`: `dataset` is `custom`; the class table under
  `classes`; the dataset's name, the procedure and the video as given; and
  per frame its source file, its time in `timestamp_sec` and whether it has
  a mask in `has_gt`.

The stage refuses:

- fewer than two frames, two images with one stem, or frames of different
  sizes;
- a mask that is not a PNG, a mask without a frame of its stem, or a mask
  of another size than its frame;
- an id mask that is neither one channel nor a palette, an RGB mask that
  is neither three channels nor a palette, or a mask that holds an id or a
  colour the class table does not list;
- a class table without a column of `id,name,r,g,b`, without a class, with
  an id or a colour given twice, an id outside 0 to 65535, a colour outside
  0 to 255, or an `instrument` other than 0 or 1;
- masks without `--mask-encoding` and `--classes`, or `--classes` without
  masks;
- an `--fps` that is not positive;
- a clip already under `--out`, unless `--overwrite` is given.

The clip is written to a hidden directory and moved in only once every
file is written, so a refused import leaves no clip.

`python -m pipeline.import_clip --help` lists the options.

## The depth stage

```bash
python -m pipeline.depth --input-dir /path/to/clips [--clips <clip> ...] [--gpu N] [--overwrite] [--no-glb]
```

The stage runs Depth Anything 3 (DA3) on all frames of a clip in one call.
DA3 is the model whose depth the later stages read. Another reconstruction
model runs as a stage of its own and writes into the same directories, under
a `__<model>` suffix. The stage first resizes each frame to 504 pixels on its
longest side (`--process-res`). It writes into the clip:

- `depth_raw/depth_NNNNNN.npy`: one depth map per frame.
- `depth_vis/NNNN.jpg`: each depth map as an image, near warm and far cool.
- `exports/mini_npz/results.npz`: what the later stages read: `depth`
  (N, H, W), `conf` (N, H, W), `extrinsics` (N, 3, 4) from world to camera
  and `intrinsics` (N, 3, 3), all float32.
- `pc_vis/frame_NNNN.glb`: one point cloud per frame, for the viewer.
  `--no-glb` skips them.
- `depth_info` in the manifest: the model, the resolution and the ranges.

The stage refuses:

- a clip without `crop_info.json`, unless it is an ATLAS-120k, a StereoMIS,
  a D4D, a LapEx or a user's own clip: a CholecSeg8k clip before the crop stage;
- a clip that already holds the stage's output. `--overwrite` replaces the
  stage's own files and leaves every other file;
- an image OpenCV cannot read, unless `--no-glb` is given.

The earlier output is removed only after the model has run and every image
is read, so a run that fails before it writes leaves the clip as it was.

`python -m pipeline.depth --help` lists the options.

### Without a CUDA GPU

The stage runs on a CPU, slowly: four frames take about a minute and 6 GB
on a laptop. DA3 depends on `xformers`, which installs only with CUDA, so
install DA3 without its dependencies and add the ones it imports:

```bash
pip install -e ".[render]" torch torchvision
pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
pip install "numpy<2" addict einops evo huggingface_hub imageio moviepy==1.0.3 omegaconf plyfile pycolmap safetensors
```

### Every clip of a population

```bash
python -m pipeline.depth_population --input-dir /path/to/clips --clips atlas120k_meta/clips.txt [--gpus 0 1 2 3]
```

The command runs the depth stage on every clip of a population file, one
process per GPU, on CUDA only, at the stage's default model and resolution,
and without the point clouds. A clip whose manifest already holds
`depth_info` is skipped. A clip that holds the bundle without `depth_info`
is run again; the stage refuses it until its files are removed or
`pipeline.depth --overwrite` is run on it. Each process writes its output
to `<input-dir>/_logs/depth_gpu<N>.log`. A driver that is stopped, by
`kill`, a closed terminal or Ctrl-C, stops its processes with it. Under
`nohup`, a closed terminal does not stop the driver. The command refuses:

- before any process starts: a clip of the population that is not under
  `--input-dir` or whose manifest cannot be read; a clip whose
  `depth_info` lacks a key the stage writes, or records another model or
  resolution than the stage runs at; a GPU listed twice;
- after the run: a clip of the population that lacks `depth_info` or its
  bundle, whose bundle cannot be read, holds other keys than the stage
  writes, or has another number of depth maps than the clip has images,
  or whose `depth_info` records a filled border (a `ray_map` in the
  bundle and a filled border each mark another version of the stage);
- a population whose `depth_info` records more than one model or
  resolution;
- a process that exited non-zero; the message names its log.

## The point-cloud stage

```bash
python -m pipeline.point_clouds --input-dir /path/to/clips [--clips <clip> ...]
```

The stage writes each frame's point cloud from DA3's bundle, coloured by
the frame's image, as `pc_vis/frame_NNNN.glb`. It records each cloud's
centroid and the camera's position and axes on the frame's manifest
entry, where the viewer bundle stage reads them. A frame with no usable
depth gets no cloud. The stage refuses:

- a clip without a bundle, a manifest, or an image for a frame of the
  bundle;
- a bundle without one depth map, intrinsics and extrinsics per frame, or
  a manifest whose frames are not the bundle's;
- a clip with no usable depth in any frame, which would get no cloud at
  all.

A refused clip is left as it was. The stage runs every clip and exits with
an error if one failed. It needs the `render` extra.

## The Pi3X stage

```bash
python -m pipeline.pi3x --input-dir /path/to/clips --clips <clip> [--device auto] [--gpu N] [--overwrite]
```

The stage reconstructs a clip with a second model, Pi3X
(`recon3d_wrapper.pi3x`). Pi3X predicts each frame's points and camera pose
together. The stage resizes each frame to at most 255,000 pixels, with sides
that are multiples of 14. It writes into DA3's directories, each name
carrying the suffix `__pi3x`, and leaves DA3's files alone:

- `exports/mini_npz/results__pi3x.npz`: the same four arrays as DA3's
  bundle.
- `depth_vis/NNNN__pi3x.jpg`: the depth images, coloured as DA3's are.
- `pc_vis/frame_NNNN__pi3x.glb`: one point cloud per frame.
- `geometry_sources.pi3x` in the manifest. Each frame gets its cloud's
  centroid, its number of points and the camera's axes, under
  `frames[i].geometry_sources.pi3x`. The run gets its settings, its runtime
  and the round-trip check.

The round-trip check back-projects the stage's depth through its own poses
and compares the points with the ones Pi3X predicted. It also computes the
error under the inverted reading of the poses. The stage refuses:

- a clip that fails the round-trip check. The error must be finite, its
  99.9th percentile must be under 3 % of the median depth, and the inverted
  reading's error must be at least ten times larger.
- a clip whose manifest does not list each frame of `input_images/` once:
  `seq_idx` must run from 0 to N - 1, and `n_frames` must be N. The stage
  checks this before the model runs.
- a clip that already holds the stage's output; the refusal says what is
  there. `--overwrite` removes the stage's own files and manifest records,
  never DA3's, and writes them again.

A refused clip is left as it was: the stage writes and removes nothing
until every check has passed.

`python -m pipeline.pi3x --help` lists the options.

### Every StereoMIS clip, with both models

```bash
python -m pipeline.depth_stereomis --clips stereomis_meta/clips.json --input-dir /path/to/clips \
    [--gpus 0 1 2 3]
```

The command runs the depth stage, then the Pi3X stage, on every clip the
clip list marks usable, under `--input-dir`, one process per GPU, on CUDA only. The
depth stage writes its point clouds; the Pi3X stage keeps at most 60,000
points a cloud (`--max-points`), which leaves its poses alone. Each stage
skips a clip that holds its record (`depth_info`, `geometry_sources.pi3x`),
and writes its logs to `<input-dir>/_logs/<stage>_gpu<N>.log`. A clip that
holds a stage's bundle without its record is run again; the stage refuses
it until its files are removed or the stage is run on it with
`--overwrite`. Neither record says whether the point clouds were written,
so the command does not check them. A driver that is stopped, by `kill`,
a closed terminal or Ctrl-C, stops its processes with it. Under `nohup`,
a closed terminal does not stop the driver. The command refuses what
`pipeline.depth_population` refuses, for each stage:

- before any process starts: a usable clip that is not under
  `--input-dir`, and a clip with either stage's output made at another
  model or resolution, Pi3X clouds of more than 60,000 points included;
- after each stage: a clip without its output, with depth that records a
  filled border, or with a bundle that is not one frame per image; the
  Pi3X stage does not start after the depth stage fails.

## The tracking stage

```bash
python -m pipeline.track --input-dir /path/to/clips --tracks-root /path/to/tracks --tag <tag> \
    --rule both_ways_from_centre --sam-input normal_edge --track-base rgb --sam-ckpt sam_vit_h_4b8939.pth \
    [--clips <clip> ...] [--seed-labels DIR] [--depth-source pi3] [--keep-edge-ring] [--state-on-cpu] [--overwrite]
```

The stage segments one frame of each clip into regions and carries them
through the clip with SAM 3's video tracker (`sam3_wrapper`). SAM's
automatic mask generator segments the seed frame, prompted with the
`--sam-input` image; `--seed-labels` reads the regions from a directory
instead. The rule places
the seed:

- `both_ways_from_centre` seeds the middle frame and carries both ways.
- `forward_from_first` seeds frame 0 and carries forwards.

The evaluator refuses a condition tracked with `--seed-labels`
("Propagation rule" in `docs/evaluation.md`).

The stage reads the depth stage's bundle, and Pi3X's with
`--depth-source pi3`. It reads no GT. It writes, for each clip:

- `<tracks-root>/<clip>/track_<track-base>_<tag>/label_NNNN.npy`: one
  label map per frame, at the depth's resolution, -1 where no object is.
- `seed_info.json` beside the labels: the seed frame, whether the stage
  carried both ways (`bidir`), the frames labelled and the settings the
  seed was made with. Its `seed_source` is `sam`, or `external` when the
  seed was read with `--seed-labels`. Its `edge_ring_masked` says whether
  the stage masked the edges' ring in each input it built with burnt-in
  edges: the seed's, when the stage segmented the seed, and the tracker's.
  The ring is the edges along the image border and around invalid depth,
  which `--keep-edge-ring` keeps. The key is null when the stage built no
  input with burnt-in edges.
- `<tracks-root>/<clip>/viz/montage_track_<track-base>_<tag>.png`: every
  frame's labels, one colour per object.

The stage refuses:

- a missing image or a missing bundle.
- an unknown input mode, rule or depth source.
- seed regions from `--seed-labels` that are missing, of another shape than
  the depth, or empty.
- Pi3X depth with another number of frames than DA3's.
- a seed frame with no region of `--seed-min-area` pixels or more.
- a montage it cannot write.
- a condition an earlier run left, unless `--overwrite` is given.

A clip that fails keeps the labels an earlier run left: the stage replaces
them only once it has written every file. The stage runs every clip and
exits with an error if one failed.

The stage does not promise the same labels byte for byte on another
machine. On the seed frame every object's presence score ties, and
`np.argsort` orders more than 16 tied objects by numpy's build and the
CPU, so a label can differ where their masks overlap. Another GPU changes
the tracker's arithmetic anyway.

`--state-on-cpu` keeps the tracker's frames and the masks it stores for each
frame in host memory. On the GPU they grow with the clip's length and its
number of objects. The tracker's memory bank stays on the GPU.
The copies are exact, so the labels do not change. `seed_info.json`
therefore does not record the option.

The stage needs the `track` extra: `pip install -e ".[track]"`. The SAM
ViT-H weights, `sam_vit_h_4b8939.pth`, are downloaded by hand; SAM 3's
weights, `facebook/sam3`, download from Hugging Face on first use.

`python -m pipeline.track --help` lists the options.

## The seeds from a user's own masks

```bash
python -m pipeline.seed_from_masks --input-dir /path/to/clips --seeds-root /path/to/seeds \
    --rule both_ways_from_centre [--clips <clip> ...] [--overwrite]
python -m pipeline.track --input-dir /path/to/clips --tracks-root /path/to/tracks --tag gtseed \
    --rule both_ways_from_centre --sam-input rgb --track-base rgb --seed-labels /path/to/seeds
```

The stage turns the mask of one frame of a user's own clip into the seed
regions that the tracking stage carries through the clip. The seed frame is
the frame the rule seeds: the centre frame for `both_ways_from_centre`, the
first for `forward_from_first`. Pass the tracking stage the same rule. The
stage resamples the seed frame's mask to DA3's grid, the nearest pixel.
Each class becomes one region, whose id is the class id; background becomes
-1. It writes `<seeds-root>/<clip>/label_NNNN.npy`, which the tracking
stage reads through `--seed-labels`.

The stage refuses:

- a clip without DA3's bundle;
- a seed frame without a mask in `seg_masks/`;
- a mask with no class on DA3's grid;
- a seed file that exists, unless `--overwrite` is given.

## The per-frame segmentation stage

```bash
python -m pipeline.per_frame --input-dir /path/to/clips --tracks-root /path/to/tracks --tag <tag> \
    --sam-input normal_edge --sam-ckpt sam_vit_h_4b8939.pth \
    [--clips <clip> ...] [--depth-source pi3] [--keep-edge-ring] [--overwrite]
```

The stage segments every frame of each clip into regions with SAM's
automatic mask generator, prompted with the `--sam-input` image. It
carries nothing from one frame to the next, so an id does not follow an
object between frames. Regions under `--seed-min-area` pixels are dropped.

The stage reads the depth stage's bundle, and Pi3X's with
`--depth-source pi3`. It reads no GT. It writes, for each clip:

- `<tracks-root>/<clip>/track_rgb_<tag>/label_NNNN.npy`: one label map per
  frame, at the depth's resolution. Region `r` is written as `r + 1`, the
  id the tracking stage gives it, and -1 where no region is.
- `seed_info.json` beside the labels: `seed_source` `per_frame`, which the
  evaluator reads as the condition's rule, and the settings the labels
  were made with.

The directory is named as the tracking stage's are, and the evaluator reads
it the same way.

The stage refuses:

- a missing image or a missing bundle.
- an unknown input mode or depth source.
- Pi3X depth with another number of frames than DA3's.
- a condition an earlier run left, unless `--overwrite` is given.
- with `--overwrite`, a condition whose `seed_info.json` does not record
  `seed_source` `per_frame`, such as one the tracking stage wrote.

A clip that fails keeps the labels an earlier run left: the stage replaces
them only once it has written every file. The stage runs every clip and
exits with an error if one failed.

The stage needs the `track` extra and the SAM ViT-H weights, as the
tracking stage does.

`python -m pipeline.per_frame --help` lists the options.

## A condition on every clip of a population

```bash
python -m pipeline.condition_population track --input-dir /path/to/clips --clips atlas120k_meta/clips.txt \
    --tracks-root /path/to/tracks --tag <tag> --rule both_ways_from_centre --sam-input normal_edge \
    --track-base rgb --seed-edge-gain 1.0 --seed-no-smooth --sam-ckpt sam_vit_h_4b8939.pth --gpus 0 1 2 3
python -m pipeline.condition_population per_frame --input-dir /path/to/clips --clips atlas120k_meta/clips.txt \
    --tracks-root /path/to/tracks --tag <tag> --sam-input normal_edge --sam-ckpt sam_vit_h_4b8939.pth \
    [--points-per-side 8] [--depth-source pi3] --gpus 0 1 2 3
```

The command runs one condition of the tracking stage or of the per-frame
stage on every clip of a population file. The subcommand names the stage,
and the stage's options keep their names and defaults.

- Each GPU of `--gpus` runs one clip at a time, on CUDA.
- A clip that already has its labels is skipped, so a stopped run resumes.
- Each clip's log is `<tracks-root>/_logs/<labels>/<clip>.log`. `<labels>`
  is the label directory: `track_<track-base>_<tag>`, or `track_rgb_<tag>`
  for the per-frame stage.
- A stopped driver stops its processes. Under `nohup`, a closed terminal
  does not stop the driver.
- Labels removed by hand are removed with their montage,
  `viz/montage_<labels>.png`.

The command refuses:

- before any process starts:
  - an input a process would fail on;
  - labels made with other settings. Tracked labels whose record lacks
    `edge_ring_masked` count as such labels. Remove them with their
    montage to make them again;
- after a clip: a record of other settings, which stops the run;
- after the run: labels that are missing, incomplete or of other settings,
  and a process that exited non-zero.

## The experiment plan

```bash
python -m pipeline.experiment_plan check
python -m pipeline.experiment_plan status --dataset atlas120k --clips atlas120k_meta/clips.txt \
    --tracks-root /path/to/tracks
python -m pipeline.experiment_plan commands --dataset atlas120k --clips atlas120k_meta/clips.txt \
    --input-dir /path/to/clips --tracks-root /path/to/tracks --sam-ckpt sam_vit_h_4b8939.pth --gpus 0 1 2 3
```

`pipeline/experiment_plan.json` lists the conditions to make, by the parts
of their names (`evalkit/tools/condition_names.py`) and the stage each is
made in, and the pairs of conditions to compare, with the parts each pair
varies. `--stage` limits `status` and `commands` to one stage.

- `check` refuses a pair that varies other parts than the ones it names,
  a pair under two propagation rules that varies more than the rule
  (`docs/evaluation.md`, "Recorded with every score"), and a compared
  condition that the plan does not make for the dataset.
- `status` counts, per planned condition, the clips whose `seed_info.json`
  records the settings the name says, every key of them, and the clips
  still missing.
- `commands` prints the `condition_population` command of each condition
  still to make. It gives every setting the name says, and the edges at
  gain 1.0 on normals not smoothed, which differ from the tracking stage's
  own defaults.
- A condition's labels go to `track_rgb_<name>`.

`status` and `commands` refuse labels under a planned name whose record
cannot be read or records other settings, such as a tracking run without
the name's edge options. Both refuse a `--stage` of which the plan has no
group, and a group whose inputs, grids, or depth models under an input
that reads depth, name nothing.

## The granularity conditions

The granularity result tracks seeds merged to K regions. These three commands
make the tracked condition at K = 10. The output of `kmerge`, the per-frame
map merged to 10, is scored as a condition too, with `--gt-informed no`:
its record does not say whether the GT set K.

```bash
python -m pipeline.per_frame --input-dir /path/to/clips --tracks-root /path/to/tracks --tag rgb_per_frame \
    --sam-input rgb --points-per-side 24 --sam-ckpt sam_vit_h_4b8939.pth
python -m evalkit.tools.kmerge --dataset atlas120k --clips atlas120k_meta/clips.txt --data-root /path/to/clips \
    --tracks-root /path/to/tracks --tag track_rgb_rgb_per_frame --k 10
python -m pipeline.track --input-dir /path/to/clips --tracks-root /path/to/tracks --tag rgb_k10 \
    --rule both_ways_from_centre --sam-input rgb --track-base rgb \
    --seed-labels '/path/to/tracks/{clip}/track_rgb_rgb_per_frame_k10'
```

The floor condition tracks the unmerged seed:

```bash
python -m pipeline.track --input-dir /path/to/clips --tracks-root /path/to/tracks --tag rgb \
    --rule both_ways_from_centre --sam-input rgb --track-base rgb --points-per-side 24 \
    --sam-ckpt sam_vit_h_4b8939.pth
```

- K = 6, 8 and 12 are made the same way.
- On CholecSeg8k, `kmerge` takes `--dataset cholecseg8k --clips
  cholecseg8k_meta/clips.txt`.
- `kmerge` reads a clip as the evaluator does, so it needs the GT masks and
  valid depth at every pixel of every frame.
- The evaluator reads the seeds of a condition tracked with `--seed-labels`
  from the same directory, given as `--seeds`. It is told whether the GT
  made or informed them ("Seeds" in `docs/evaluation.md`):

  ```bash
  python -m evalkit.evaluate --dataset atlas120k --clips atlas120k_meta/clips.txt --data-root /path/to/clips \
      --tracks-root /path/to/tracks --tag track_rgb_rgb_k10 --out rgb_k10.json \
      --seeds '/path/to/tracks/{clip}/track_rgb_rgb_per_frame_k10' --gt-informed no
  ```

- A condition whose seeds or labels are merged to as many regions as the
  clip has GT objects is GT-informed, so the tools compare it only with
  other GT-informed conditions.

## The export stage

```bash
python -m pipeline.export --input-dir /path/to/clips --clips <clip> ... --track atlas_gt|annotation [--overwrite]
python -m pipeline.export --input-dir /path/to/clips --clips <clip> ... --track sam3d|sam3d_edge|gt_tracked \
    --tracks-root /path/to/tracks --tag track_rgb_<tag> [--overwrite]
```

The stage turns one track's labels into the overlays that the viewer bundle
stage reads. It reads DA3's bundle, each frame's DA3 cloud,
`pc_vis/frame_NNNN.glb`, and the cloud's `glb_centroid` in the manifest.
`--track` names the labels:

- `atlas_gt`: the clip's GT masks, read through ATLAS-120k's class table
  as the evaluator finds and reads them. Every frame is an anchor.
- `sam3d`: a condition the tracking stage wrote under
  `<tracks-root>/<clip>/<tag>/`, whose seed was cut from the normals
  (`--sam-input normal`). `--tag` is the condition's directory, as the
  evaluator's `--tag` is. The seed frame is the anchor, and every other
  frame is carried from it. The regions are renumbered from 1 across the
  clip, so a region keeps one id and one colour.
- `sam3d_edge`: the same, for a seed cut from the normals with the edges
  burnt in (`--sam-input normal_edge`).
- `annotation`: a user's own clip's masks, read with the class table its
  manifest records ([The import stage for a user's own clip](#the-import-stage-for-a-users-own-clip)).
  The frames with a mask are anchors; the others have no regions.
- `gt_tracked`: a condition seeded from the clip's own masks, either by
  `pipeline.seed_from_masks` ([The seeds from a user's own masks](#the-seeds-from-a-users-own-masks))
  or by the workbench. Its regions are renumbered as `sam3d`'s are. Each
  region is named after the class that covers most of it on the seed
  frame, numbered when one class has several regions; a region over
  background alone keeps `obj N`. Each region keeps its own colour, so two
  regions of one class stay apart through time.

`pipeline.export_labels.annotation_labels` reads a dataset's GT masks, with
one reader per dataset, chosen by the manifest's `dataset` key: `atlas120k`
or `custom`. A dataset is added there.

For each labelled frame, the stage writes into `pc_vis/`:

- `seg_frame_NNNN__<track>.json`: the frame's regions. `vertex_seg` holds
  one label per point of the frame's cloud, in the cloud's order. `classes`
  names each label present and gives its colour. `provenance` says whether
  the frame is an anchor or was carried, and from which frame. The image
  and the colour of each pixel's label are kept for the viewer's 2D panel.
- `graph_frame_NNNN__<track>.json`, for a frame with a foreground label:
  the frame's scene graph. A node is a label: its centroid in the frame's
  cloud, its size, its axes, a shape class (tube, sheet or blob), and its
  median depth over the frame's. An edge joins each ordered pair of nodes
  with the camera axis closest to the direction between them: `right`,
  `left`, `above`, `below`, `front` or `behind`. The pixels on the seam
  between two labels are left out of every node.

For the track, it writes:

- `temporal_graph__<track>.json`: the scene graphs through time. A node
  lists the frames it is on and its series; a relation lists the frames it
  holds on. Its timeline of phases, actions and tools is empty.
- `track_source__<track>.json`, for `sam3d`, `sam3d_edge` and
  `gt_tracked`: the condition's directory and its `seed_info.json`. The overlays' names do
  not say which condition they show.

The stage refuses:

- a clip without a manifest, DA3's bundle, an image of a labelled frame or
  its cloud;
- a manifest whose frames are not the bundle's, in order, or whose frames
  record a phase, a triplet or a tool, which the graph through time would
  leave out;
- `atlas_gt` or `annotation` on a clip of another dataset; a clip whose GT
  flags disagree with the masks on disk (`evalkit.inputs.gt_frames`), with
  no GT frame, or with a mask id the class table lacks; a `custom` clip
  whose manifest has no `classes` list;
- for `sam3d` and `sam3d_edge`, a condition without `seed_info.json`; whose
  seed the tracking stage did not cut with SAM, or cut from another input
  than the track's; whose seed frame is not a labelled frame; or whose label
  files are not `label_NNNN.npy` of the clip's frames, are not the frames
  its record lists, or are not integer maps on DA3's grid;
- for `gt_tracked`, the same checks of the condition, except that the seed
  must come from a mask (`seed_source` `external` or `gt`), and a seed
  frame without the clip's annotation, whose regions cannot be named;
- a labelled frame without `glb_centroid`, or whose cloud holds another
  number of points than the frame has pixels of valid depth;
- a track with no foreground label on any frame, which would have no scene
  graph;
- a track's overlays that an earlier run wrote, unless `--overwrite` is
  given. `--overwrite` replaces the track's own files and leaves every
  other file.

A clip that fails keeps the overlays an earlier run wrote: the stage writes
into a hidden directory and replaces them only once every file is written.
The stage runs every clip and exits with an error if one failed. It needs no
extra.

`python -m pipeline.export --help` lists the options.

## The viewer bundle stage

```bash
python -m pipeline.viewer_bundle --input-dir /path/to/clips --out /path/to/site/data \
    --clips <clip> ... --tracks <track> ... [--geometry da3] [--overwrite] \
    [--frame-ratios atlas120k_meta/frame_ratio.json]
```

The stage writes the static files the web viewer (`viewer/`) reads. It
reads the clouds the depth stages wrote, and the overlays the export stage
writes into `pc_vis/`:

- per track and frame, the regions, `seg_frame_NNNN__<track>.json`, and the
  scene graph, `graph_frame_NNNN__<track>.json`;
- per track, the scene graph through time, `temporal_graph__<track>.json`;
- per frame, `hierarchy_frame_NNNN.json`, which relates the regions of two
  tracks. The export stage does not write it yet.

`--tracks` names the tracks the viewer offers, in its order: `cholecseg8k`,
`atlas_gt`, `annotation`, `gt_tracked`, `sam3d` or `sam3d_edge`. `annotation`
is the masks of a user's own clip
([The import stage for a user's own clip](#the-import-stage-for-a-users-own-clip)). `--geometry` names the
reconstruction whose clouds the viewer draws, `da3` or `pi3x`. Under
`--out` the stage writes:

- `catalog.json`: the clips under `--out`, which the viewer lists.
- `<clip>/clip.json`: the clip's dataset, procedure and video; the geometry
  source and its pixel grid; per frame its time, its cloud's centroid and
  the camera's position and axes; per track its names, the class ids of its
  instruments, and the frames it has regions and graphs on; and the frames
  with a hierarchy.
- `<clip>/frames/NNNN.jpg`: the frames.
- `<clip>/clouds/NNNN.glb`: the point clouds, copied.
- `<clip>/regions/<track>/NNNN.json`: the label of each point of the cloud,
  in the cloud's order, run-length coded as `[label, count, ...]`, with the
  classes' names and colours and the frame's stage, `anchor` or
  `propagated`.
- `<clip>/graphs/<track>/NNNN.json` and `temporal.json`: the scene graphs.
- `<clip>/hierarchy/NNNN.json`: a hierarchy between two published tracks.

The export stage builds the overlays on DA3's cloud. With `--geometry pi3x`
the stage resamples each frame's labels onto Pi3X's grid, nearest pixel,
and moves each node to its region's centroid on the Pi3X cloud, with axes
from the region's spread. A node whose region kept no point on that grid
is left out. Each node keeps its DA3 position as `graph_pos`, and each
frame keeps DA3's camera axes as `graph_camera_forward` and
`graph_camera_up`. Every other number of a graph is DA3's.

A frame's time is `surgical_core.clip_time.frame_times`' value, which
applies ATLAS-120k's `frame_ratio`. An ATLAS-120k clip extracted before the
ratio was recorded in its manifest needs `--frame-ratios`, the measured
ratios.

The stage refuses:

- a clip whose manifest does not list one frame per image, or does not give
  DA3's grid, the geometry source's grid, a frame's placement, or DA3's
  camera axes under `--geometry pi3x`;
- a clip whose frames' times cannot be made, or whose dataset is not
  `atlas120k`, `cholecseg8k` or `custom`;
- a `custom` clip whose manifest has no `classes` list, or whose dataset
  name, procedure or video is not text;
- a frame without its cloud, a cloud that is not a GLB of one float32 point
  list, or a cloud without one point per pixel;
- an unknown track, a track named twice, a track of another dataset's
  classes, a track without regions, or a scene graph on a frame without
  regions;
- regions, a scene graph or a hierarchy that no frame of the clip reads:
  numbered outside the clip's frames, or not as `NNNN`;
- regions off DA3's grid, a label that is not an integer or of no listed
  class, a class without an integer id above 0, a string name and a colour
  of three numbers, a stage other than `anchor` or `propagated`, or an
  anchor frame that is no frame of the clip;
- a frame's scene graph with a node that is no region of the frame, has no
  string label or no position of three numbers, or an edge that does not
  join two of its nodes with a string relation;
- a hierarchy that does not relate two of the bundle's tracks, or whose
  nodes are not keyed `track:id` with integer ids and string labels, or
  whose edges do not join two of its nodes with a string relation;
- a graph through time that is not an object with the lists `frames`,
  `nodes` and `relations`, or that has one of these:
  - `frames` other than the frames the track has scene graphs on;
  - an entry of `nodes` without an integer id, with a frame outside
    `frames`, with frames that do not rise, or with a label that is not a
    string;
  - an entry of `relations` without integer ends or a string relation, with
    a frame outside `frames`, or with frames that do not rise;
- a clip already under `--out`, unless `--overwrite` is given.

A refused clip leaves what was under `--out` as it was: a clip replaces an
earlier copy only once every file is written. The stage runs every clip,
rewrites `catalog.json`, and exits with an error if one failed.

`python -m pipeline.viewer_bundle --help` lists the options.

## The StereoMIS camera trajectory scores

```bash
python -m trajectory_eval.tools.score_stereomis --root /path/to/StereoMIS --clips stereomis_meta/clips.json \
    --controls --out controls.json
python -m trajectory_eval.tools.score_stereomis --root /path/to/StereoMIS --clips stereomis_meta/clips.json \
    --methods da3 pi3x --clip-root /path/to/clips --shuffled --out methods.json
```

The command scores the camera trajectory of each clip the clip list marks
usable against the ground truth, at the rows and times the list gives, one
row per clip and condition. `--controls` scores the static floor, the line
floor and the stereo ceiling; the ceiling reads the tissue masks the list
gives. `--methods` scores the poses the depth stages wrote into each clip,
and `--shuffled` adds each method's poses in a shuffled order. `--masked`
names the conditions `<method>_masked`, for the clips extracted with
`--mask-instruments`. Every row records `trajectory_code_sha`, the hash of
the `trajectory_eval` modules that compute it and the controls'
trajectories, and `clip_list_sha`, the hash of the clip list.

The command refuses, before anything is scored:

- a clip list that `surgical_core.stereomis.read_clip_list` refuses;
- a sequence or a method named twice;
- a clip without a method's bundle, or without its `frame_manifest.json`;
- a clip whose manifest lists other frames than the ground truth is read at;
- `--masked` when no clip has a painted image;
- a painted image without `--masked`.

With `--controls`, the command also refuses a usable clip the ceiling
returns no trajectory for, and then writes nothing.

```bash
python -m trajectory_eval.tools.stereomis_table controls.json methods.json [--out summary.json]
```

The table prints each condition's scores, and each condition's paired
difference from `floor_static` on `ate_rel`, with its interval over
sequences and its mark. The mark counts each sequence as one video, so a
pair on fewer than six sequences is read for its sign only. The JSON of
`--out` records `trajectory_code_sha` and `clip_list_sha`.

The table refuses:

- rows that record two versions of the scorer, or none;
- rows that record two clip lists, or none;
- a clip scored twice under one condition;
- a base with no row;
- a condition scored on other clips than the base;
- a clip whose sequence, stratum or `span_mm` differs between conditions;
- a pair whose clips come from fewer than two sequences.

## The D4D camera trajectory scores

```bash
python -m trajectory_eval.tools.score_d4d select --root /path/to/D4D/extracted \
    --population d4d_meta/clips.txt --out d4d_meta/trajectory_clips.json
python -m trajectory_eval.tools.score_d4d prepare --root /path/to/D4D/extracted \
    --clips d4d_meta/trajectory_clips.json --out /path/to/clips
python -m trajectory_eval.tools.score_d4d score --root /path/to/D4D/extracted \
    --clips d4d_meta/trajectory_clips.json --clip-root /path/to/clips --methods da3 pi3x --out rows.json
```

The truth is the camera's pose that D4D's optical tracker logs, under each
session's `tf/`. The command runs in three steps:

- `select` takes 112 frames spread over the whole of each clip of the
  population, and writes the clip list. `d4d_meta/README.md` gives the rule
  that marks a clip usable, and the fields.
- `prepare` writes each usable clip's frames, through D4D's loader. The
  depth stages then write their bundles into the clips.
- `score` scores the static floor, the line floor and each method on the
  frames the tracker saw, one row per clip and condition. The rows add
  `n_tracked`, `tracked_frac` and the list's hash, `clip_list_sha`.

The command refuses:

- a population file that lists no clip or a clip twice, or a clip the
  dataset does not hold;
- a clip list that `read_clip_list` refuses, or one with no usable clip;
- a method named twice;
- with `prepare`, before anything is written: a clip that exists under
  `--out`, or a frame time the dataset does not give; then an image it
  cannot read or write;
- with `score`, before anything is scored: a clip without a method's bundle
  or its manifest, or whose manifest names another clip or other frames;
- with `score`, a clip whose session has no tracker log, or whose log marks
  other frames tracked than the list.
