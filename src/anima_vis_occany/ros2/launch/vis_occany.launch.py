"""ROS2 launch file for VIS-OCCANY occupancy prediction node.

All launch-related imports are guarded so the file can be imported in
environments where ROS2 is not installed (e.g. unit-test venvs).
"""

from __future__ import annotations

try:
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument
    from launch.substitutions import LaunchConfiguration
    from launch_ros.actions import Node as LaunchNode

    HAS_LAUNCH = True
except ImportError:
    HAS_LAUNCH = False


def generate_launch_description() -> LaunchDescription:
    """Build a ``LaunchDescription`` for the VIS-OCCANY node.

    Declared launch arguments
    -------------------------
    * ``mode`` -- inference mode (``sequence`` | ``monocular`` |
      ``surround``).  Default ``sequence``.
    * ``checkpoint_id`` -- checkpoint identifier passed to the pipeline.
      Default empty (uses model default).
    * ``topic_prefix`` -- prefix for published topics.  Default
      ``/vis_occany``.
    * ``semantic_prompts`` -- comma-separated semantic class names.
      Default empty.

    Raises
    ------
    RuntimeError
        If ROS2 launch libraries are not available.
    """
    if not HAS_LAUNCH:
        raise RuntimeError(
            "ROS2 launch libraries are not installed. Install ros-jazzy-launch-ros or equivalent."
        )

    # -- Launch arguments --------------------------------------------------

    mode_arg = DeclareLaunchArgument(
        "mode",
        default_value="sequence",
        description="Inference mode: sequence | monocular | surround",
    )

    checkpoint_arg = DeclareLaunchArgument(
        "checkpoint_id",
        default_value="",
        description="Checkpoint identifier (empty = model default)",
    )

    prefix_arg = DeclareLaunchArgument(
        "topic_prefix",
        default_value="/vis_occany",
        description="Topic prefix for occupancy and semantic publishers",
    )

    prompts_arg = DeclareLaunchArgument(
        "semantic_prompts",
        default_value="",
        description="Comma-separated semantic class names to query",
    )

    # -- Node --------------------------------------------------------------

    vis_occany_node = LaunchNode(
        package="anima_vis_occany",
        executable="vis_occany_node",
        name="vis_occany_node",
        output="screen",
        parameters=[
            {
                "mode": LaunchConfiguration("mode"),
                "checkpoint_id": LaunchConfiguration("checkpoint_id"),
                "topic_prefix": LaunchConfiguration("topic_prefix"),
                "semantic_prompts": LaunchConfiguration("semantic_prompts"),
            }
        ],
    )

    return LaunchDescription(
        [
            mode_arg,
            checkpoint_arg,
            prefix_arg,
            prompts_arg,
            vis_occany_node,
        ]
    )
