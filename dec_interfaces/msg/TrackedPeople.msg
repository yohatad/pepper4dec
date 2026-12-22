# TrackedPeople.msg
#
# Published on: /people_tracker/pedestrians (everyone) and
# /people_tracker/bystanders (everyone but the tour's audience), by
# pepper_social_nav's people_tracker.

# Stamp: when the positions hold. frame_id: the tracking frame (map).
std_msgs/Header header

TrackedPerson[] people
