# AgeGender.msg
#
# Published on: /face_detection/age_gender_results  (age_gender_detection node)
#
# One person's age and gender estimate, smoothed over that person's last
# estimates (at most 5). Sent after every new estimate; a person is estimated
# while looking at Pepper (mutual gaze) within max_depth_m.

# Stamp of the estimate that produced this message.
std_msgs/Header header

# person_detection's tracking ID of this person (the same ID in
# /face_detection/data and /person_detection/data).
string person_label_id

# Estimated age in years: the median of the last estimates.
float32 age

# "male" or "female": the more likely one by the mean probability below.
string gender

# Mean probability of that gender over the last estimates, 0.5 to 1.0.
# 0.5 means the model cannot tell.
float32 gender_confidence

# Estimates made for this person so far (all of them, not only the last 5).
uint32 estimation_count
