"""Round-trip checks for the rollout exporter (CPU only, no simulator)."""

import contextlib
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
from scipy.spatial.transform import Rotation

from grail.data_export import export_successful_rollouts as exporter

FRAMES = 5


def _write_rollout(root, table_quat_wxyz):
    """Source library meta plus one recorded rollout whose table was placed from that meta."""
    source, eval_dir = root / "source", root / "eval"
    (source / "meta").mkdir(parents=True)
    eval_dir.mkdir()
    meta = {
        "object_name": "apple",
        "table_pos": np.array([0.6, 0.0, 0.74]),
        "table_quat": np.asarray(table_quat_wxyz, dtype=np.float64),
        "table_size": np.array([1.0, 0.6, 0.04]),
    }
    joblib.dump(meta, source / "meta" / "pick.pkl")
    # Same keys and conventions as TrajectoryRecorderTerm.close_writers (quat_format "wxyz").
    trajectory = {
        "dof_pos": np.zeros((FRAMES, 29), dtype=np.float32),
        "root_pos_w": np.tile([0.0, 0.0, 0.79], (FRAMES, 1)).astype(np.float32),
        "root_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 1)).astype(np.float32),
        "quat_format": "wxyz",
        "fps": 25.0,
        "object_pos_w": None,
        "object_quat_w": None,
        "table_pos_w": np.tile(meta["table_pos"], (FRAMES, 1)).astype(np.float32),
        "table_quat_w": np.tile(meta["table_quat"], (FRAMES, 1)).astype(np.float32),
    }
    with open(eval_dir / "000000.trajectory.pkl", "wb") as handle:
        pickle.dump(trajectory, handle)
    metrics = {"motion_keys": ["pick"], "terminated": [False], "progress": [1.0]}
    (eval_dir / "metrics_eval.json").write_text(json.dumps({"eval/all_metrics_dict": metrics}))
    return meta, source, eval_dir


class ExportTableMetaTest(unittest.TestCase):
    def test_table_quat_round_trips_as_wxyz(self):
        # The joint-axis table lives in an LFS data file and only feeds pose_aa.
        dof_axis = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (29, 1))
        for yaw_deg in (0.0, 90.0, 30.0):
            half = np.deg2rad(yaw_deg) / 2.0
            quat_wxyz = [np.cos(half), 0.0, 0.0, np.sin(half)]
            with self.subTest(yaw_deg=yaw_deg), tempfile.TemporaryDirectory() as tmp:
                meta, source, eval_dir = _write_rollout(Path(tmp), quat_wxyz)
                out = Path(tmp) / "library"
                with (
                    mock.patch.object(exporter, "_get_dof_axis", return_value=dof_axis),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    exporter.export_motions(str(eval_dir), str(source), str(out), copy_videos=False)
                exported = joblib.load(out / "meta" / "pick.pkl")

                np.testing.assert_allclose(exported["table_pos"], meta["table_pos"], atol=1e-6)
                np.testing.assert_allclose(exported["table_quat"], meta["table_quat"], atol=1e-6)
                # Read as wxyz, the way the tracking env hands it to the simulator: the table
                # must still be a pure yaw, so its top keeps facing up.
                w, x, y, z = exported["table_quat"]
                top_normal = Rotation.from_quat([x, y, z, w]).apply([0.0, 0.0, 1.0])
                np.testing.assert_allclose(top_normal, [0.0, 0.0, 1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
