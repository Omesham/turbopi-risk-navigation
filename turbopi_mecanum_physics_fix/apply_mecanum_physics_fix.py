"""Install Gazebo mecanum contact physics into TurboPi's existing ROS 2 launch file."""

import argparse
import logging
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

LOGGER = logging.getLogger("mecanum_physics_installer")
DEFAULT_LAUNCH = Path.home() / "turbopi-risk-navigation/sim_ws/src/turbopi_ros/launch2/ign_gazebo.launch.py"
BEGIN = "# BEGIN TURBOPI MECANUM CONTACT MODEL"
END = "# END TURBOPI MECANUM CONTACT MODEL"

# The helper is embedded into the launch file so `ros2 launch <file-path>` can load
# it without changing the package installation or Python module search path.
CONTACT_HELPER = '''# BEGIN TURBOPI MECANUM CONTACT MODEL

def build_mecanum_contact_sdf(xacro_file, depth, lidar):
    """Spawn a mecanum-capable SDF with anisotropic roller contact friction.

    The robot's URDF remains the input for robot_state_publisher. Only the
    Gazebo-spawned wheel collision surfaces are customized for roller physics.
    """
    import subprocess
    import tempfile
    import xml.etree.ElementTree as ET
    from pathlib import Path

    arguments = [
        'xacro', str(xacro_file), 'use_hardware:=ign_gazebo',
        'use_drive:=mecanum',
        'use_camera:=' + ('depth' if depth else 'default'),
        'use_lidar:=' + ('lidar' if lidar else 'default'),
        'use_version:=' + ('6' if os.path.isdir('/opt/ros/iron/') else '8'),
    ]
    urdf = subprocess.run(arguments, text=True, capture_output=True, check=True)
    with tempfile.NamedTemporaryFile('w', suffix='.urdf', prefix='turbopi_', delete=False) as handle:
        handle.write(urdf.stdout)
        urdf_path = Path(handle.name)
    try:
        generated = subprocess.run(['gz', 'sdf', '-p', str(urdf_path)], text=True, capture_output=True, check=True)
    finally:
        urdf_path.unlink(missing_ok=True)

    # Convert the existing robot description and edit only Gazebo contact data.
    start = generated.stdout.find('<sdf')
    if start < 0:
        raise RuntimeError('Gazebo did not return a valid SDF document: ' + generated.stderr[-600:])
    root = ET.fromstring(generated.stdout[start:])
    gz_namespace = 'http://gazebosim.org/schema'
    ET.register_namespace('gz', gz_namespace)
    wheels = {
        'front_left_wheel': '1 -1 0',
        'rear_right_wheel': '1 -1 0',
        'front_right_wheel': '1 1 0',
        'rear_left_wheel': '1 1 0',
    }
    model = root.find('model')
    if model is None:
        raise ValueError('Generated SDF has no top-level robot model.')
    if model.get('name') != 'turbopi':
        raise ValueError('Expected turbopi model, got ' + repr(model.get('name')))
    # SDFormat may merge a URDF fixed-joint chassis link into its parent.
    # Anchor roller directions to a frame that exists in the converted model.
    available_frames = {
        element.get('name') for element in list(model.findall('link')) + list(model.findall('frame'))
        if element.get('name')
    }
    if 'chassis' in available_frames:
        contact_frame = 'chassis'
    else:
        wheel_parents = {
            (model.find("joint[@name='" + joint + "']/parent").text or '').strip()
            for joint in (
                'front_left_wheel_joint', 'front_right_wheel_joint',
                'rear_left_wheel_joint', 'rear_right_wheel_joint',
            )
            if model.find("joint[@name='" + joint + "']/parent") is not None
        }
        valid_parents = wheel_parents & available_frames
        if len(valid_parents) == 1:
            contact_frame = next(iter(valid_parents))
        else:
            choices = [model.get('canonical_link'), 'base_link', 'base_footprint']
            contact_frame = next((name for name in choices if name in available_frames), None)
        if not contact_frame:
            raise ValueError('No usable roller contact frame. SDF links/frames: ' + repr(sorted(available_frames)))
    print('[mecanum contact] Roller friction frame:', contact_frame, flush=True)

    for link_name, direction in wheels.items():
        link = model.find("link[@name='" + link_name + "']")
        if link is None:
            raise ValueError('Missing mecanum wheel link: ' + link_name)
        collision = link.find('collision')
        if collision is None:
            raise ValueError('Missing collision geometry for ' + link_name)
        geometry = collision.find('geometry')
        if geometry is None:
            raise ValueError('Missing wheel geometry for ' + link_name)
        cylinder = geometry.find('cylinder')
        if cylinder is None:
            raise ValueError('Expected cylindrical collision for ' + link_name)
        radius = cylinder.findtext('radius')
        if not radius or float(radius) <= 0:
            raise ValueError('Invalid collision wheel radius for ' + link_name)
        geometry.remove(cylinder)
        sphere = ET.SubElement(geometry, 'sphere')
        ET.SubElement(sphere, 'radius').text = radius

        friction = collision.find('surface/friction')
        if friction is None:
            surface = collision.find('surface')
            if surface is None:
                surface = ET.SubElement(collision, 'surface')
            friction = ET.SubElement(surface, 'friction')
        ode = friction.find('ode')
        if ode is None:
            ode = ET.SubElement(friction, 'ode')
        for tag, value in [('mu', '1.0'), ('mu2', '0.0')]:
            element = ode.find(tag)
            if element is None:
                element = ET.SubElement(ode, tag)
            element.text = value
        fdir = ode.find('fdir1')
        if fdir is None:
            fdir = ET.SubElement(ode, 'fdir1')
        fdir.text = direction
        fdir.set('{' + gz_namespace + '}expressed_in', contact_frame)

    # Persist the generated model long enough for ros_gz_sim's create process.
    with tempfile.NamedTemporaryFile('wb', suffix='.sdf', prefix='turbopi_contact_', delete=False) as handle:
        handle.write(ET.tostring(root, encoding='utf-8', xml_declaration=True))
        output_path = handle.name
    print('[mecanum contact] Gazebo SDF ready:', output_path, flush=True)
    return output_path

# END TURBOPI MECANUM CONTACT MODEL
'''


def patch_launch(original: str) -> str:
    """Update only the MecanumDrive spawning path, preserving the existing launch setup."""
    if BEGIN in original:
        if original.count(BEGIN) != 1 or original.count(END) != 1:
            raise ValueError("Existing mecanum contact block is incomplete or duplicated; refusing to edit.")
        start = original.index(BEGIN)
        stop = original.index(END) + len(END)
        if start >= stop:
            raise ValueError("Mecanum contact markers are out of order.")
        # Replace only the embedded helper, retaining the installed spawn logic.
        updated = original[:start] + CONTACT_HELPER.strip() + original[stop:]
        if updated == original:
            LOGGER.info("Mecanum contact helper is already up to date.")
        return updated

    marker = "def launch_setup(context: LaunchContext):"
    if original.count(marker) != 1:
        raise ValueError("Cannot uniquely identify launch_setup in the launch file.")
    candidate = "arguments=['-topic', '/robot_description'],"
    if original.count(candidate) != 1:
        raise ValueError("Cannot uniquely identify existing robot spawning arguments.")
    if "import os" not in original:
        raise ValueError("Expected os import missing from launch file.")

    original = original.replace(marker, CONTACT_HELPER + "\n" + marker, 1)
    replacement = "arguments=(['-file', build_mecanum_contact_sdf(xacro_file, depth, lidar)] if drive == 'mecanum' else ['-topic', '/robot_description']),"
    original = original.replace(candidate, replacement, 1)
    return original


def main() -> None:
    """Create a dated backup, validate and atomically update the launch file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, default=DEFAULT_LAUNCH, help="Path to TurboPi ign_gazebo.launch.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = args.launch.expanduser().resolve()
    try:
        before = path.read_text(encoding="utf-8")
        after = patch_launch(before)
        if before == after:
            LOGGER.info("Nothing to change: %s", path)
            return
        compile(after, str(path), "exec")
        backup = path.with_name(path.name + ".backup-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        shutil.copy2(path, backup)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".launch-", delete=False) as handle:
            handle.write(after)
            temporary = Path(handle.name)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        LOGGER.info("Updated launch file: %s", path)
        LOGGER.info("Original saved at: %s", backup)
        LOGGER.info("Next: restart the complete TurboPi simulation using its existing ros2 launch command.")
    except (OSError, ValueError, SyntaxError) as exc:
        LOGGER.exception("Mecanum contact installation failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
