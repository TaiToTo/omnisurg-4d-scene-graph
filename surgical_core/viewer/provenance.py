"""Record where a frame's labels came from: their track, and whether the frame was a seed or carried from one.

Each track has one way its seed labels were made and at most one tracker that carried them, in
`PIPELINES`. A `Provenance` names the track and the stage, and takes the source from the track's entry,
so the two cannot disagree. The export stage writes it into each frame's regions and scene graph.
"""

from dataclasses import dataclass

# A frame whose labels were made on it, and a frame whose labels a tracker carried to it from a seed frame.
ANCHOR = "anchor"
PROPAGATED = "propagated"


@dataclass(frozen=True)
class Pipeline:
    """How one track's labels were made.

    Attributes:
        anchor_origin: what made the labels of a seed frame.
        propagator: what carried them to the other frames; None for a track whose every frame is a seed.
    """
    anchor_origin: str
    propagator: str | None = None


# Each track the export stage writes, by name.
PIPELINES: dict[str, Pipeline] = {
    "atlas_gt": Pipeline(anchor_origin="atlas120k_annotation"),
    "annotation": Pipeline(anchor_origin="user_annotation"),
    "gt_tracked": Pipeline(anchor_origin="gt_seed", propagator="sam3"),
    "sam3d": Pipeline(anchor_origin="normal_map+sam", propagator="sam3"),
    "sam3d_edge": Pipeline(anchor_origin="normal_edge_map+sam", propagator="sam3"),
}


@dataclass(frozen=True)
class Provenance:
    """Say where one frame's labels came from.

    Attributes:
        track: a track of `PIPELINES`.
        stage: `ANCHOR` or `PROPAGATED`.
        anchor_frame: the seed frame the labels were carried from; None on a seed frame.

    Raises:
        ValueError: the track is not in `PIPELINES`; the stage is neither `ANCHOR` nor `PROPAGATED`; a
            seed frame names a frame it was carried from; or a carried frame names none, or belongs to a
            track that carries nothing.
    """
    track: str
    stage: str
    anchor_frame: int | None = None

    def __post_init__(self):
        if self.track not in PIPELINES:
            raise ValueError(f"unknown track {self.track!r}; one of {', '.join(PIPELINES)}")
        if self.stage not in (ANCHOR, PROPAGATED):
            raise ValueError(f"stage {self.stage!r} is neither {ANCHOR} nor {PROPAGATED}")
        if self.stage == ANCHOR and self.anchor_frame is not None:
            raise ValueError(f"{self.track}: a seed frame is carried from no frame, not {self.anchor_frame}")
        if self.stage == PROPAGATED and (self.anchor_frame is None or PIPELINES[self.track].propagator is None):
            raise ValueError(f"{self.track}: a carried frame needs a tracker and the seed frame it was carried from")

    @property
    def source(self) -> str:
        """Return what made the frame's labels: the seed's origin on a seed frame, the tracker otherwise."""
        pipeline = PIPELINES[self.track]
        return pipeline.anchor_origin if self.stage == ANCHOR else pipeline.propagator

    def to_dict(self) -> dict:
        """Return the record as the overlays store it: `track`, `stage`, `source` and `anchor_frame`."""
        return {"track": self.track, "stage": self.stage, "source": self.source, "anchor_frame": self.anchor_frame}


def seeded(track: str, frame: int, seed_frame: int) -> Provenance:
    """Return the provenance of a frame of a tracked track: a seed on the seed frame, carried from it elsewhere."""
    if int(frame) == int(seed_frame):
        return Provenance(track, ANCHOR)
    return Provenance(track, PROPAGATED, int(seed_frame))
