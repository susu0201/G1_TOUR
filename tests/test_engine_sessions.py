import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from web_console.slam_monitor import SlamMonitor, _official_result
from web_console.bridge_slam_mixin import SlamBridgeMixin


class EngineSessions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mon = SlamMonitor(Path(folder.name))
        self.addCleanup(self.mon.shutdown)

    def test_rpc(self):
        for raw in ('', '{}', 'true', 'not json', '{"code":0,"success":false}', '{"header":{"code":3}}'):
            self.assertFalse(_official_result(raw)[0])
        self.assertTrue(_official_result('{"header":{"code":0}}')[0])
        with patch.object(self.mon, '_ros_attached', True), patch.object(
                self.mon.engine_manager, 'ensure_started', return_value={'success': True}), patch.object(
                self.mon, '_call_official_mapping_rpc', return_value=(False, 'timeout')) as rpc:
            self.assertFalse(self.mon.start_mapping(slam_engine='official')['success'])
            self.assertFalse(self.mon._mapping_active)
            rpc.assert_called_once()

    def test_odom_authority(self):
        m = self.mon
        m._reset_odom('official')
        m._mapping_active = True
        sec, nano = divmod(time.time_ns(), 10**9)
        msg = NS(header=NS(stamp=NS(sec=sec, nanosec=nano)), pose=NS(pose=NS(
            position=NS(x=2, y=3), orientation=NS(x=0, y=0, z=0, w=1))))
        m._on_slam_odom(msg, source='official_mapping')
        self.assertEqual(m._pose, (2, 3, 0))
        msg.pose.pose.position.x = 0
        m._on_slam_odom(msg, source='official_mapping')
        msg.header.stamp.nanosec += 1
        for src in ('official_localization', 'fast_lio', 'prior_reloc'):
            m._on_slam_odom(msg, source=src)
        self.assertEqual(m._pose, (2, 3, 0))
        msg.pose.pose.position.x = 2
        m._imu_motion_seen_mono = time.monotonic()
        m._unchanged_since -= 4
        m._on_slam_odom(msg, source='official_mapping')
        self.assertTrue(m._odom_stuck_warning)
        self.assertFalse(m.has_active_slam_odom())

    def test_real_map_and_prior_must_both_match(self):
        m = self.mon
        m._saved_grid_active = True
        m._grid_meta = {'map_version': 'v2'}
        m._active_map_name = '18F'
        m._active_prior_map_path = '/18F/cloud.npy'
        dev = NS(footprint_bounds=[0, 0, 2, 2], map_name='18F', map_version='v1',
                 room_id='1803', pose=NS(x=1., y=1., yaw=0.))
        bridge = NS(scene_graph=NS(devices={'hand': dev}), slam_monitor=m)
        with patch.object(m, '_ros_attached', True):
            self.assertFalse(m.start_localization(slam_engine='official')['success'])
            m._reset_odom('fast_lio')
            m._external_odom_source = 'prior_reloc'
            m._last_localized_odom_mono = time.monotonic()
            for ver in ('v1', 'v2', ''):
                self.assertEqual(SlamBridgeMixin.plan_device_path(bridge, 'hand', ver)['reason'], 'device_map_mismatch')
            dev.map_version = 'v2'
            self.assertEqual(SlamBridgeMixin.plan_device_path(bridge, 'hand', 'v2')['reason'], 'map_localization_unavailable')
            for path, ok in [(m._active_prior_map_path, True), ('/old/cloud.npy', False)]:
                m._on_reloc_status(NS(data=json.dumps(dict(map_path=path, relocalized=True))))
                self.assertEqual(m._reloc_status['relocalized'], ok)
            self.assertEqual(m.plan_global_path(1., 1.)['reason'], 'map_localization_unavailable')
            with patch.object(m.engine_manager, 'stop_localization', return_value={'success': True}):
                self.assertTrue(m.unload_active_map()['success'])
                self.assertFalse(m._session_engine or m._grid_engine or m._active_prior_map_path)

    def test_real_grid_has_no_straight_line_or_unknown_goal_snap(self):
        if self.mon.nav_grid is None:
            self.skipTest('NumPy required')
        import numpy as np
        m = self.mon
        m._active_prior_map_path = '/18F/cloud.npy'
        m._reset_odom('fast_lio')
        m._external_odom_source = 'prior_reloc'
        m._reloc_status = {'relocalized': True}
        m._pose = (.25, .25, 0.)
        m.nav_grid.allow_unknown = False
        gray = np.full((24, 24), 248, dtype=np.uint8)
        gray[:, 10] = 196
        m.nav_grid.load_from_grayscale_grid(gray, resolution=.1, origin_x=0., origin_y=0.)
        with patch.object(m, '_ros_attached', True), patch.object(m, '_sync_nav_grid', return_value=m.nav_grid) as sync:
            m._last_localized_odom_mono = time.monotonic()
            self.assertTrue(m.plan_global_path(.75, .25)['success'])
            self.assertEqual(m.plan_global_path(1.05, .25)['reason'], 'goal_blocked')
            self.assertEqual(m.plan_global_path(1.75, .25)['reason'], 'no_path_found')
            sync.return_value = None
            self.assertEqual(m.plan_global_path(.75, .25)['reason'], 'navigation_grid_unavailable')
