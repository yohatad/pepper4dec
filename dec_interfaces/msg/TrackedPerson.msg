# TrackedPerson.msg
#
# One person tracked in the world by pepper_social_nav's people_tracker, in
# the frame of the enclosing TrackedPeople header. Read by pepper_social_nav's
# costmap layer and MPPI critic.

# The tracker's ID for this person; stable while the track lives.
string id

# person_detection's tracking ID last matched to this person, "" if none: the
# ID used in /person_detection/data and /face_detection/age_gender_results.
string person_label_id

# Position (x, y) in metres. theta is the direction the person faces, in
# radians, when facing_known is true, and 0 otherwise.
geometry_msgs/Pose2D pose

# Velocity in metres per second (x, y; z is 0).
geometry_msgs/Vector3 velocity

# True when pose.theta is known: the direction the person walks, or towards
# Pepper's camera while it sees their face.
bool facing_known

# Estimated age in years, from age_gender_detection; NaN when not estimated.
float32 age

# True when age is at least the publisher's older_age (60 by default).
bool older

# True while a tour runs and the person follows Pepper (close behind it).
bool audience
