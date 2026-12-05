"""Regression tests for the MecanumDrive physics launch integration."""

import sys
import unittest
import os
import subprocess
import xml.etree.ElementTree as ET
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apply_mecanum_physics_fix import BEGIN, CONTACT_HELPER, END, patch_launch


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.launch = '''import os
from launch.launch_context import LaunchContext

def launch_setup(context: LaunchContext):
    xacro_file = 'some_file.xacro'
    drive = 'mecanum'
    depth = True
    lidar = True
    create_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', '/robot_description'],
        output='screen'
    )
'''

    def test_patch_preserves_non_mecanum(self):
        patched = patch_launch(self.launch)
        self.assertIn("if drive == 'mecanum' else ['-topic', '/robot_description']", patched)
        self.assertIn("build_mecanum_contact_sdf(xacro_file, depth, lidar)", patched)
        self.assertIn(BEGIN, patched)
        self.assertIn(END, patched)
        compile(patched, "launch.py", "exec")

    def test_patch_is_idempotent(self):
        first = patch_launch(self.launch)
        self.assertEqual(first, patch_launch(first))

    def test_patch_rejects_unknown_layout(self):
        with self.assertRaises(ValueError):
            patch_launch("def launch_setup(context: LaunchContext):\n    pass\n")

    def test_build_generated_sdf_friction(self):
        # Inspect the same XML tree the corrected launch will send to Gazebo.
        world = '<sdf version="1.10"><model name="turbopi"><link name="chassis"/>'
        for name in ('front_left_wheel', 'rear_right_wheel', 'front_right_wheel', 'rear_left_wheel'):
            world += f'<link name="{name}"><collision name="collision"><geometry><cylinder><radius>0.0325</radius><length>0.03</length></cylinder></geometry></collision></link>'
        world += '</model></sdf>'
        namespace = {'os': os}
        exec(CONTACT_HELPER, namespace)
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[0] == 'xacro':
                return subprocess.CompletedProcess(cmd, 0, stdout='<robot/>', stderr='')
            return subprocess.CompletedProcess(cmd, 0, stdout=world, stderr='')
        with patch('subprocess.run', side_effect=fake_run):
            path = Path(namespace['build_mecanum_contact_sdf']('/example/turbopi.urdf.xacro', True, True))
        try:
            result = ET.parse(path).getroot().find('model')
            expected = {'front_left_wheel':'1 -1 0', 'rear_right_wheel':'1 -1 0', 'front_right_wheel':'1 1 0', 'rear_left_wheel':'1 1 0'}
            for name, direction in expected.items():
                collision = result.find(f"link[@name='{name}']/collision")
                self.assertEqual(collision.findtext('geometry/sphere/radius'), '0.0325')
                self.assertIsNone(collision.find('geometry/cylinder'))
                self.assertEqual(collision.findtext('surface/friction/ode/mu2'), '0.0')
                fdir = collision.find('surface/friction/ode/fdir1')
                self.assertEqual(fdir.text, direction)
                self.assertEqual(fdir.attrib['{http://gazebosim.org/schema}expressed_in'], 'chassis')
            self.assertEqual(calls[0][0], 'xacro')
            self.assertEqual(calls[1][:2], ['gz', 'sdf'])
        finally:
            path.unlink(missing_ok=True)

    def test_installed_helper_is_upgradable(self):
        old_helper = CONTACT_HELPER.replace("contact_frame", "old_frame")
        installed = patch_launch(self.launch).replace(CONTACT_HELPER.strip(), old_helper.strip())
        repaired = patch_launch(installed)
        self.assertIn(CONTACT_HELPER.strip(), repaired)
        self.assertNotIn("old_frame", repaired)
        self.assertEqual(patch_launch(repaired), repaired)

    def test_chassis_frame_only_survives_sdf_conversion(self):
        self._test_merged_chassis('<frame name="chassis" attached_to="base_link"/>', 'chassis')

    def test_removed_chassis_uses_wheel_joint_parent(self):
        self._test_merged_chassis('', 'base_link')

    def _test_merged_chassis(self, frame_tag, expected_frame):
        # URDF fixed-joint reduction may remove the chassis link, or retain it as a frame.
        world = '<sdf version="1.10"><model name="turbopi"><link name="base_link"/>' + frame_tag
        for name, joint in (('front_left_wheel', 'front_left_wheel_joint'),
                            ('front_right_wheel', 'front_right_wheel_joint'),
                            ('rear_left_wheel', 'rear_left_wheel_joint'),
                            ('rear_right_wheel', 'rear_right_wheel_joint')):
            world += f'<link name="{name}"><collision name="collision"><geometry><cylinder><radius>0.0325</radius><length>0.03</length></cylinder></geometry></collision></link>'
            world += f'<joint name="{joint}" type="revolute"><parent>base_link</parent><child>{name}</child></joint>'
        world += '</model></sdf>'
        namespace = {'os': os}
        exec(CONTACT_HELPER, namespace)
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout='<robot/>' if cmd[0] == 'xacro' else world, stderr='')
        with patch('subprocess.run', side_effect=fake_run):
            path = Path(namespace['build_mecanum_contact_sdf']('/example/turbopi.urdf.xacro', True, True))
        try:
            model = ET.parse(path).getroot().find('model')
            for name in ('front_left_wheel', 'front_right_wheel', 'rear_left_wheel', 'rear_right_wheel'):
                fdir = model.find(f"link[@name='{name}']/collision/surface/friction/ode/fdir1")
                self.assertEqual(fdir.attrib['{http://gazebosim.org/schema}expressed_in'], expected_frame)
        finally:
            path.unlink(missing_ok=True)

    def test_physics_contacts_sdf(self):
        self.assertIn("'front_left_wheel': '1 -1 0'", CONTACT_HELPER)
        self.assertIn("'rear_right_wheel': '1 -1 0'", CONTACT_HELPER)
        self.assertIn("'front_right_wheel': '1 1 0'", CONTACT_HELPER)
        self.assertIn("'rear_left_wheel': '1 1 0'", CONTACT_HELPER)
        self.assertIn("'chassis'", CONTACT_HELPER)
        self.assertIn("contact_frame", CONTACT_HELPER)
        self.assertIn("'mu2', '0.0'", CONTACT_HELPER)
        self.assertIn("'sphere'", CONTACT_HELPER)


if __name__ == "__main__":
    unittest.main()
