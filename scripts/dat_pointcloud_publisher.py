#!/usr/bin/env python3
"""Replay the repository's binary LiDAR .dat frames as ROS1 PointCloud2."""

import glob
import os
import struct
import sys

import rospy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2
from std_msgs.msg import Header


POINT_BYTES = 4 * 8  # LidarPoint: four native doubles (x, y, z, reflectivity)


def load_dat(path):
    """Read count-prefixed LidarPoint vectors written by structIO.cpp."""
    with open(path, "rb") as stream:
        raw = stream.read()

    # The C++ writer serializes sizeof(long), which is 8 bytes on LP64 and
    # 4 bytes on Windows. Detect the header width using the exact file size.
    candidates = []
    for header_bytes, fmt in ((8, "q"), (4, "i")):
        if len(raw) < header_bytes:
            continue
        count = struct.unpack_from("=" + fmt, raw, 0)[0]
        if count >= 0 and header_bytes + count * POINT_BYTES == len(raw):
            candidates.append((header_bytes, count))
    if len(candidates) != 1:
        raise ValueError("{}: invalid or unsupported .dat point-cloud format".format(path))

    header_bytes, count = candidates[0]
    if count == 0:
        return []
    values = struct.unpack_from("=" + "d" * (count * 4), raw, header_bytes)
    return [values[i:i + 4] for i in range(0, len(values), 4)]


def main():
    rospy.init_node("dat_pointcloud_publisher")
    pattern = rospy.get_param(
        "~files", "$(find sensor_fusion_open)/show_topview and project/dat/C51_LidarPts_*.dat"
    )
    # ROS does not expand $(find ...) in ordinary params; support a direct
    # package-free path and provide a useful default relative to this script.
    if "$(find " in pattern:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pattern = os.path.join(repo, "show_topview and project", "dat", "C51_LidarPts_*.dat")
    files = sorted(glob.glob(os.path.expanduser(pattern)))
    if not files:
        rospy.logfatal("No .dat files matched: %s", pattern)
        return 1

    topic = rospy.get_param("~topic", "/front/rslidar_points")
    frame_id = rospy.get_param("~frame_id", "rslidar")
    rate_hz = rospy.get_param("~rate", 10.0)
    loop = rospy.get_param("~loop", True)
    timestamp_mode = rospy.get_param("~timestamp_mode", "ros")
    timestamp_start = rospy.get_param("~timestamp_start", 0.0)
    if timestamp_mode not in ("ros", "synthetic"):
        rospy.logfatal("~timestamp_mode must be 'ros' or 'synthetic'")
        return 1
    if rate_hz <= 0:
        rospy.logfatal("~rate must be greater than zero")
        return 1

    pub = rospy.Publisher(topic, PointCloud2, queue_size=1)
    fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("intensity", 12, PointField.FLOAT32, 1),
    ]
    rate = rospy.Rate(rate_hz)
    frame_period = 1.0 / rate_hz
    synthetic_time = rospy.Time.from_sec(timestamp_start)
    rospy.loginfo(
        "Publishing %d frames on %s at %.2f Hz (timestamp_mode=%s)",
        len(files), topic, rate_hz, timestamp_mode
    )
    while not rospy.is_shutdown():
        for path in files:
            try:
                points = load_dat(path)
            except (OSError, ValueError, struct.error) as exc:
                rospy.logerr("Skipping %s: %s", path, exc)
                continue
            stamp = rospy.Time.now() if timestamp_mode == "ros" else synthetic_time
            header = Header(stamp=stamp, frame_id=frame_id)
            msg = point_cloud2.create_cloud(header, fields, points)
            pub.publish(msg)
            if timestamp_mode == "synthetic":
                synthetic_time += rospy.Duration.from_sec(frame_period)
            rospy.loginfo_throttle(5.0, "Published %s (%d points)", os.path.basename(path), len(points))
            rate.sleep()
        if not loop:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
