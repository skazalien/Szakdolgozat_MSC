"""
lidar_sensor.py
---------------
Wraps a CARLA LiDAR sensor attached to an ego vehicle.

The sensor runs asynchronously.  The latest scan is always available via
``LidarSensor.get_scan()`` as a float32 NumPy array of shape (N, 4):
    col 0: x   (metres, vehicle-local frame)
    col 1: y
    col 2: z
    col 3: intensity  (0.0 – 1.0)

Preprocessing (applied inside the callback, before storage):
    - Points within LIDAR_MIN_RANGE_M of the sensor are removed.
    - xyz coordinates are quantised to a VOXEL_SIZE_M grid (paper §IV-B).

Usage
-----
    sensor = LidarSensor(world, vehicle)
    sensor.start()
    ...
    scan = sensor.get_scan()   # (N, 4) float32 or None if no scan yet
    ...
    sensor.stop()
"""

import math
import threading
import sys
import os

import numpy as np
import carla

sys.path.insert(0, os.path.join(os.environ.get('CARLA_ROOT', r'C:\carla'), 'PythonAPI', 'carla'))

import config as cfg


class LidarSensor:
    """Attach a LiDAR sensor to *vehicle* and stream point clouds."""

    def __init__(self, world: carla.World, vehicle: carla.Vehicle):
        self._world   = world
        self._vehicle = vehicle
        self._actor   = None
        self._lock    = threading.Lock()
        self._scan    = None          # latest preprocessed (N, 4) array

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn the LiDAR actor and register the callback."""
        bp = self._world.get_blueprint_library().find('sensor.lidar.ray_cast')
        bp.set_attribute('channels',              str(cfg.LIDAR_CHANNELS))
        bp.set_attribute('range',                 str(cfg.LIDAR_RANGE_M))
        bp.set_attribute('points_per_second',     str(cfg.LIDAR_POINTS_PER_SECOND))
        bp.set_attribute('rotation_frequency',    str(cfg.LIDAR_ROTATION_FREQUENCY))
        bp.set_attribute('upper_fov',             str(cfg.LIDAR_UPPER_FOV_DEG))
        bp.set_attribute('lower_fov',             str(cfg.LIDAR_LOWER_FOV_DEG))
        if cfg.LIDAR_NOISE_STDDEV > 0:
            bp.set_attribute('noise_stddev', str(cfg.LIDAR_NOISE_STDDEV))

        # Mount on vehicle roof, slightly forward
        transform = carla.Transform(carla.Location(x=0.0, z=2.4))
        self._actor = self._world.spawn_actor(bp, transform,
                                              attach_to=self._vehicle)
        self._actor.listen(self._callback)

    def stop(self) -> None:
        """Stop the callback and destroy the sensor actor."""
        if self._actor is not None:
            self._actor.stop()
            self._actor.destroy()
            self._actor = None
        with self._lock:
            self._scan = None

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def get_scan(self):
        """
        Return the most recent preprocessed point cloud.

        Returns
        -------
        np.ndarray of shape (N, 4) and dtype float32, or None if no scan
        has arrived yet.
        """
        with self._lock:
            return self._scan.copy() if self._scan is not None else None

    # ------------------------------------------------------------------
    # Internal callback
    # ------------------------------------------------------------------

    def _callback(self, measurement: carla.LidarMeasurement) -> None:
        """Convert raw CARLA measurement to a preprocessed NumPy array."""
        raw = np.frombuffer(measurement.raw_data, dtype=np.float32)

        # CARLA ray_cast LiDAR packs (x, y, z, intensity) per point
        if raw.size == 0 or raw.size % 4 != 0:
            return
        pts = raw.reshape(-1, 4).copy()   # (N, 4)

        # Remove points too close to the sensor (within MIN_RANGE)
        dist2 = pts[:, 0] ** 2 + pts[:, 1] ** 2 + pts[:, 2] ** 2
        pts   = pts[dist2 >= cfg.LIDAR_MIN_RANGE_M ** 2]

        if pts.shape[0] == 0:
            return

        # Quantise xyz coordinates to VOXEL_SIZE_M grid (paper §IV-B)
        v = cfg.VOXEL_SIZE_M
        pts[:, :3] = np.round(pts[:, :3] / v) * v

        with self._lock:
            self._scan = pts.astype(np.float32)
