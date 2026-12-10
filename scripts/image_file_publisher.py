#!/usr/bin/env python3
"""Publish a still image repeatedly as a ROS1 camera Image stream."""

import os
import sys

import cv2
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


def main():
    rospy.init_node("image_file_publisher")
    default_image = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "show_topview and project", "images", "0000000000.png"
    )
    image_path = os.path.expanduser(rospy.get_param("~image_path", default_image))
    image_topic = rospy.get_param("~image_topic", "/oak/rgb/image_raw")
    frame_id = rospy.get_param("~frame_id", "camera_00")
    rate_hz = rospy.get_param("~rate", 10.0)
    timestamp_mode = rospy.get_param("~timestamp_mode", "ros")
    timestamp_start = rospy.get_param("~timestamp_start", 0.0)
    if rate_hz <= 0:
        rospy.logfatal("~rate must be greater than zero")
        return 1
    if timestamp_mode not in ("ros", "synthetic"):
        rospy.logfatal("~timestamp_mode must be 'ros' or 'synthetic'")
        return 1

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        rospy.logfatal("Unable to read image: %s", image_path)
        return 1

    bridge = CvBridge()
    msg = bridge.cv2_to_imgmsg(image, encoding="bgr8")
    pub = rospy.Publisher(image_topic, Image, queue_size=1)
    rate = rospy.Rate(rate_hz)
    synthetic_time = rospy.Time.from_sec(timestamp_start)
    frame_period = 1.0 / rate_hz
    rospy.loginfo(
        "Publishing %s (%dx%d bgr8) on %s at %.2f Hz (timestamp_mode=%s)",
        image_path, image.shape[1], image.shape[0], image_topic, rate_hz, timestamp_mode
    )

    while not rospy.is_shutdown():
        msg.header.stamp = (
            rospy.Time.now() if timestamp_mode == "ros" else synthetic_time
        )
        msg.header.frame_id = frame_id
        pub.publish(msg)
        if timestamp_mode == "synthetic":
            synthetic_time += rospy.Duration.from_sec(frame_period)
        rate.sleep()
    return 0


if __name__ == "__main__":
    sys.exit(main())
