"""MagnaTagATune loader in mirdata format.

Expected layout (data_home):
    data_home/
    ├── annotations_final.csv
    ├── clip_info_final.csv
    ├── mp3/0/ ... mp3/f/
    └── mtat_index.json        <- created by build_index()

Usage:
    from utils import magnatagatune as mtat

    mtat.build_index(data_home)             # once
    dataset = mtat.Dataset(data_home)
    track = dataset.track("2")
    audio, sr = track.audio
    track.tags, track.artist, track.song
"""

import hashlib
import json
import os
from typing import BinaryIO, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
from mirdata import core, io

INDEX_FILENAME = "mtat_index.json"

BIBTEX = """
@inproceedings{law2009evaluation,
  title={Evaluation of algorithms using games: The case of music tagging},
  author={Law, Edith and West, Kris and Mandel, Michael I and Bay, Mert and Downie, J Stephen},
  booktitle={ISMIR},
  year={2009}
}
"""

LICENSE_INFO = "Creative Commons BY-NC-SA 1.0 (Magnatune)"


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def build_index(data_home, checksums=True):
    """Write mtat_index.json in data_home: {track_id: {"audio": [rel_path, md5]}}."""
    ann = pd.read_csv(os.path.join(data_home, "annotations_final.csv"), sep="\t")
    tracks = {}
    for clip_id, mp3_path in zip(ann["clip_id"], ann["mp3_path"]):
        rel_path = os.path.join("mp3", mp3_path)
        md5 = _md5(os.path.join(data_home, rel_path)) if checksums else None
        tracks[str(clip_id)] = {"audio": [rel_path, md5]}

    index = {"version": "1.0", "tracks": tracks}
    with open(os.path.join(data_home, INDEX_FILENAME), "w") as f:
        json.dump(index, f)
    return index


class Track(core.Track):
    """MagnaTagATune track (a ~29 s clip).

    Attributes:
        track_id (str): clip_id
        audio_path (str): path to the mp3

    Properties:
        tags (list), artist, album, title, song, segment_start, segment_end, audio
    """

    def __init__(self, track_id, data_home, dataset_name, index, metadata):
        super().__init__(track_id, data_home, dataset_name, index, metadata)
        self.audio_path = self.get_path("audio")

    @property
    def tags(self):
        return self._track_metadata.get("tags")

    @property
    def artist(self):
        return self._track_metadata.get("artist")

    @property
    def album(self):
        return self._track_metadata.get("album")

    @property
    def title(self):
        return self._track_metadata.get("title")

    @property
    def song(self):
        return self._track_metadata.get("song")

    @property
    def segment_start(self):
        return self._track_metadata.get("segment_start")

    @property
    def segment_end(self):
        return self._track_metadata.get("segment_end")

    @property
    def audio(self) -> Optional[Tuple[np.ndarray, float]]:
        """(audio signal, sample rate), mono, original sample rate (16 kHz)."""
        return load_audio(self.audio_path)


@io.coerce_to_bytes_io
def load_audio(fhandle: BinaryIO) -> Tuple[np.ndarray, float]:
    return librosa.load(fhandle, sr=None, mono=True)


class Dataset(core.Dataset):
    """The MagnaTagATune dataset."""

    def __init__(self, data_home):
        data_home = str(data_home)
        index = core.Index(filename=INDEX_FILENAME)
        index.indexes_dir = data_home  # read the index from data_home, not from the package
        super().__init__(
            data_home,
            version="default",
            name="magnatagatune",
            track_class=Track,
            bibtex=BIBTEX,
            indexes={"default": index},
            license_info=LICENSE_INFO,
        )

    @core.cached_property
    def tag_list(self):
        """The 188 tags, in the original column order of annotations_final.csv."""
        ann = pd.read_csv(os.path.join(self.data_home, "annotations_final.csv"), sep="\t", nrows=0)
        return [c for c in ann.columns if c not in ("clip_id", "mp3_path")]

    @core.cached_property
    def _metadata(self):
        ann = pd.read_csv(os.path.join(self.data_home, "annotations_final.csv"), sep="\t")
        info = pd.read_csv(os.path.join(self.data_home, "clip_info_final.csv"), sep="\t")
        tag_cols = ann.columns.drop(["clip_id", "mp3_path"])
        tags = ann[tag_cols].values.astype(bool)

        df = ann[["clip_id", "mp3_path"]].merge(
            info[["clip_id", "artist", "album", "title", "segmentStart", "segmentEnd"]],
            on="clip_id", how="left")
        # Song identifier: mp3 filename without the segment suffix "-30-59.mp3"
        songs = df["mp3_path"].str.replace(r"-\d+-\d+\.mp3$", "", regex=True)

        return {
            str(row.clip_id): {
                "tags": list(tag_cols[tags[i]]),
                "artist": row.artist,
                "album": row.album,
                "title": row.title,
                "song": songs[i],
                "segment_start": row.segmentStart,
                "segment_end": row.segmentEnd,
            }
            for i, row in enumerate(df.itertuples())
        }

    def get_random_song_splits(self, splits, seed=42, split_names=None):
        """Like get_random_track_splits, but never mixes songs across splits."""
        if not np.isclose(np.sum(splits), 1):
            raise ValueError(f"Splits should sum up to 1, got {np.sum(splits)}")
        split_names = split_names or range(len(splits))

        song = pd.Series({tid: m["song"] for tid, m in self._metadata.items()})
        songs = np.random.default_rng(seed).permutation(song.unique())
        clips_per_song = song.value_counts()[songs].values
        cut = np.searchsorted(np.cumsum(clips_per_song), np.cumsum(splits) * len(song))
        groups = np.split(songs, cut[:-1] + 1)

        return {name: song.index[song.isin(g)].to_numpy(dtype=str)
                for name, g in zip(split_names, groups)}
