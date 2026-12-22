/*
 * Pepper4DEC tablet page: shows what the tour sends and returns the
 * visitor's button presses.
 *
 * ROS -> page: naoqi_driver's tablet bridge raises every message on
 * /naoqi_driver/tablet/display as the ALMemory event DISPLAY_EVENT, a JSON
 * object with any of:
 *   view     "idle", "welcome", "tour", "exhibit", "question", "goodbye":
 *            a new view (fields it does not give are cleared)
 *   title, text, image (a path in this folder, e.g. "images/roomba.jpg")
 *   buttons  [{"label": "Yes", "answer": "yes"}, ...]
 *   subtitle what Pepper is saying ("" hides it); kept across views
 * Page -> ROS: a pressed button raises ANSWER_EVENT as "<sequence>:<answer>",
 * which the bridge publishes on /naoqi_driver/tablet/answer as "<answer>".
 *
 * ES5 only: the tablet's web view is old. Opened in a desktop browser
 * (no QiMessaging), the page shows each view in turn for a look at it.
 */
(function () {
  "use strict";

  var DISPLAY_EVENT = "Pepper4DEC/Tablet/Display";
  var ANSWER_EVENT = "Pepper4DEC/Tablet/Answer";
  // What the idle view says when the tour gives no title of its own
  var IDLE_TITLE = "Hello! I am Pepper.";
  var IDLE_TEXT = "Come closer and I will show you around.";

  var memory = null;
  var answerSequence = new Date().getTime();

  function byId(id) {
    return document.getElementById(id);
  }

  function setText(id, text) {
    var element = byId(id);
    element.textContent = text || "";
    element.style.display = text ? "" : "none";
  }

  function showButtons(buttons) {
    var box = byId("buttons");
    while (box.firstChild) {
      box.removeChild(box.firstChild);
    }
    if (!buttons) {
      return;
    }
    for (var i = 0; i < buttons.length; i++) {
      box.appendChild(makeButton(buttons[i]));
    }
  }

  function makeButton(spec) {
    var button = document.createElement("button");
    button.textContent = spec.label;
    button.onclick = function () {
      var all = byId("buttons").getElementsByTagName("button");
      for (var j = 0; j < all.length; j++) {
        all[j].disabled = true;   // one answer per question
      }
      button.className = "pressed";
      answer(spec.answer || spec.label);
    };
    return button;
  }

  function answer(value) {
    answerSequence += 1;
    if (memory) {
      memory.raiseEvent(ANSWER_EVENT, answerSequence + ":" + value);
    } else {
      setStatus("answered: " + value);
    }
  }

  function showView(message) {
    var view = message.view;
    byId("page").className = "view-" + view;
    var title = message.title;
    var text = message.text;
    if (view === "idle" && !title && !text) {
      title = IDLE_TITLE;
      text = IDLE_TEXT;
    }
    setText("title", title);
    setText("text", text);
    var image = byId("image");
    if (message.image) {
      image.src = message.image;
      image.style.display = "block";
    } else {
      image.removeAttribute("src");
      image.style.display = "none";
    }
    showButtons(message.buttons);
  }

  function showSubtitle(text) {
    var subtitle = byId("subtitle");
    subtitle.textContent = text || "";
    subtitle.className = text ? "shown" : "";
  }

  function handle(raw) {
    var message;
    try {
      message = typeof raw === "string" ? JSON.parse(raw) : raw;
    } catch (e) {
      setStatus("unreadable message");
      return;
    }
    if (!message) {
      return;
    }
    if (message.view) {
      showView(message);
    }
    if (message.hasOwnProperty("subtitle")) {
      showSubtitle(message.subtitle);
    }
  }

  function setStatus(text) {
    byId("status").textContent = text || "";
  }

  function connected(session) {
    setStatus("");
    session.service("ALMemory").then(function (service) {
      memory = service;
      // The last message, raised before the page loaded
      memory.getData(DISPLAY_EVENT).then(function (value) {
        if (value) {
          handle(value);
        }
      }, function () {});
      memory.subscriber(DISPLAY_EVENT).then(function (subscriber) {
        subscriber.signal.connect(handle);
      }, function (error) {
        setStatus("no display events: " + error);
      });
    }, function (error) {
      setStatus("no ALMemory: " + error);
    });
  }

  function disconnected() {
    memory = null;
    setStatus("reconnecting...");
    window.setTimeout(function () {
      window.location.reload();
    }, 3000);
  }

  // Each view in turn, in a desktop browser
  function demo() {
    setStatus("demo (no robot)");
    var views = [
      {view: "idle"},
      {view: "welcome", title: "Murakaza neza! Welcome!"},
      {view: "question", text: "Would you like me to guide you through the Robotics and AI Lab?",
        buttons: [{label: "Yes", answer: "yes"}, {label: "No", answer: "no"}],
        subtitle: "Would you like me to guide you through the Robotics and AI Lab?"},
      {view: "tour", title: "Tour with Pepper", subtitle: "Please follow me"},
      {view: "exhibit", title: "Roomba", image: "images/example.svg",
        subtitle: "This is a Roomba, a robot vacuum cleaner."},
      {view: "goodbye", title: "Murakoze! Thank you for visiting.", subtitle: ""}
    ];
    var i = 0;
    handle(views[0]);
    window.setInterval(function () {
      i = (i + 1) % views.length;
      handle(views[i]);
    }, 4000);
  }

  showView({view: "idle"});
  if (typeof QiSession === "function") {
    setStatus("connecting...");
    QiSession(connected, disconnected);
  } else {
    demo();
  }
}());
