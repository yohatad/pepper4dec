# tablet_display

The web page on Pepper's tablet during a tour: the welcome, the tour
question with Yes/No buttons, each exhibit's name and picture, the goodbye,
and what Pepper says as subtitles. It is not a ROS package: the page is
installed on the robot, and the tablet loads it from Pepper's head.

## Install

```bash
./install_on_robot.sh <robot-ip>
```

This copies `html/` and `manifest.xml` to
`/home/nao/.local/share/PackageManager/apps/pepper4dec-tablet/` on the
robot. The tablet reaches it at `http://198.18.0.1/apps/pepper4dec-tablet/`.
`dec_launch/config/naoqi_driver.yaml` sets that URL as naoqi_driver's
`tablet_url`, so the page shows when the driver starts.

Exhibit pictures go in `html/images/` (reinstall after adding one). Each
exhibit names its picture in the environment knowledge base:

```yaml
locations:
  2:
    robot_location_description: "Roomba"
    image: "images/roomba.jpg"
```

Opened in a desktop browser, `html/index.html` has no robot to talk to: it
shows each view in turn, to check the layout (1280 x 800).

## How it fits together

| From | To | How |
|---|---|---|
| behavior_controller (`TabletDisplay`) | page | JSON on `/naoqi_driver/tablet/display` |
| text_to_speech (`tablet_subtitles`) | page | `{"subtitle": ...}` on the same topic, sentence by sentence |
| naoqi_driver | page | raises each message as the ALMemory event `Pepper4DEC/Tablet/Display` |
| page | naoqi_driver | a button raises `Pepper4DEC/Tablet/Answer` as `<sequence>:<answer>` |
| naoqi_driver | behavior_controller (`TabletAnswer`) | `<answer>` on `/naoqi_driver/tablet/answer` |

A message's fields: `view` (`idle`, `welcome`, `tour`, `exhibit`,
`question`, `goodbye`; a new view clears the fields it does not give),
`title`, `text`, `image`, `buttons` (`[{"label": "Yes", "answer": "yes"}]`)
and `subtitle` (`""` hides it). The page talks to NAOqi with QiMessaging
(`/libs/qimessaging/2/qimessaging.js`, served by the robot) and is plain
ES5 for the tablet's old web view.

To try it without a tour:

```bash
ros2 topic pub --once /naoqi_driver/tablet/display std_msgs/msg/String \
  "{data: '{\"view\": \"question\", \"text\": \"Ready?\", \"buttons\": [{\"label\": \"Yes\", \"answer\": \"yes\"}]}'}"
ros2 topic echo /naoqi_driver/tablet/answer
```

behavior_controller's `tablet` setting (default true) switches the tours'
views and buttons off when the page is not installed.
