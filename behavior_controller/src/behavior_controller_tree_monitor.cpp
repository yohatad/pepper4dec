/* behavior_controller_tree_monitor.cpp
 *
 * TreeStatePublisher: the behavior tree's structure and node status changes
 * on ROS topics, for the Groot2-style live viewer (scripts/bt_viewer.py).
 * See behavior_controller_tree_monitor.h for the topics and their JSON.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: November 29, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include "behavior_controller/behavior_controller_tree_monitor.h"

#include <behaviortree_cpp/control_node.h>
#include <behaviortree_cpp/decorator_node.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace behavior_controller
{

namespace
{

const char * kindName(BT::NodeType type)
{
  switch (type) {
    case BT::NodeType::ACTION: return "Action";
    case BT::NodeType::CONDITION: return "Condition";
    case BT::NodeType::CONTROL: return "Control";
    case BT::NodeType::DECORATOR: return "Decorator";
    case BT::NodeType::SUBTREE: return "SubTree";
    default: return "Undefined";
  }
}

void appendPorts(
  std::ostringstream & out, const BT::PortsRemapping & ports, const char * direction,
  bool & first)
{
  // Sorted, so the JSON (and the viewer) list ports in a stable order.
  std::map<std::string, std::string> sorted(ports.begin(), ports.end());
  for (const auto & [key, value] : sorted) {
    if (!first) {
      out << ",";
    }
    first = false;
    out << "{\"name\":\"" << jsonEscape(key) << "\",\"dir\":\"" << direction <<
      "\",\"value\":\"" << jsonEscape(value) << "\"}";
  }
}

void appendNode(std::ostringstream & out, const BT::TreeNode & node)
{
  out << "{\"uid\":" << node.UID() <<
    ",\"name\":\"" << jsonEscape(node.name()) <<
    "\",\"type\":\"" << jsonEscape(node.registrationName()) <<
    "\",\"kind\":\"" << kindName(node.type()) << "\",\"ports\":[";
  bool first = true;
  appendPorts(out, node.config().input_ports, "in", first);
  appendPorts(out, node.config().output_ports, "out", first);
  out << "],\"children\":[";
  std::vector<const BT::TreeNode *> children;
  if (auto control = dynamic_cast<const BT::ControlNode *>(&node)) {
    for (const auto * child : control->children()) {
      children.push_back(child);
    }
  } else if (auto decorator = dynamic_cast<const BT::DecoratorNode *>(&node)) {
    // A SubTree is a decorator whose child is the subtree's root.
    if (decorator->child()) {
      children.push_back(decorator->child());
    }
  }
  for (size_t i = 0; i < children.size(); ++i) {
    if (i) {
      out << ",";
    }
    appendNode(out, *children[i]);
  }
  out << "]}";
}

}  // namespace

std::string statusName(BT::NodeStatus status)
{
  switch (status) {
    case BT::NodeStatus::RUNNING: return "RUNNING";
    case BT::NodeStatus::SUCCESS: return "SUCCESS";
    case BT::NodeStatus::FAILURE: return "FAILURE";
    case BT::NodeStatus::SKIPPED: return "SKIPPED";
    default: return "IDLE";
  }
}

std::string jsonEscape(const std::string & text)
{
  std::string out;
  out.reserve(text.size() + 8);
  for (const unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

std::string treeStructureJson(const BT::Tree & tree, const std::string & scenario)
{
  std::ostringstream out;
  out << "{\"scenario\":\"" << jsonEscape(scenario) << "\",\"root\":";
  if (tree.rootNode()) {
    appendNode(out, *tree.rootNode());
  } else {
    out << "null";
  }
  out << "}";
  return out.str();
}

TreeStatePublisher::TreeStatePublisher(
  const BT::Tree & tree, rclcpp::Node::SharedPtr node, const std::string & scenario)
: BT::StatusChangeLogger(tree.rootNode()), node_(std::move(node))
{
  BT::applyRecursiveVisitor(
    tree.rootNode(), [this](BT::TreeNode * n) {statuses_[n->UID()] = n->status();});

  tree_pub_ = node_->create_publisher<std_msgs::msg::String>(
    "/behavior_controller/tree", rclcpp::QoS(1).transient_local().reliable());
  status_pub_ = node_->create_publisher<std_msgs::msg::String>(
    "/behavior_controller/tree_status", rclcpp::QoS(10).reliable());

  std_msgs::msg::String msg;
  msg.data = treeStructureJson(tree, scenario);
  tree_pub_->publish(msg);

  flush_timer_ = node_->create_wall_timer(std::chrono::milliseconds(100), [this]() {flush();});
  snapshot_timer_ = node_->create_wall_timer(
    std::chrono::seconds(2), [this]() {
      std_msgs::msg::String snapshot;
      snapshot.data = snapshotJson();
      status_pub_->publish(snapshot);
    });
}

TreeStatePublisher::~TreeStatePublisher()
{
  if (flush_timer_) {
    flush_timer_->cancel();
  }
  if (snapshot_timer_) {
    snapshot_timer_->cancel();
  }
}

double TreeStatePublisher::now() const
{
  return std::chrono::duration<double>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}

void TreeStatePublisher::callback(
  BT::Duration /*timestamp*/, const BT::TreeNode & node,
  BT::NodeStatus /*prev_status*/, BT::NodeStatus status)
{
  std::lock_guard<std::mutex> lock(mutex_);
  statuses_[node.UID()] = status;
  pending_.emplace_back(node.UID(), status, now());
}

std::string TreeStatePublisher::takeChangesJson()
{
  std::vector<std::tuple<uint16_t, BT::NodeStatus, double>> changes;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    changes.swap(pending_);
  }
  if (changes.empty()) {
    return "";
  }
  std::ostringstream out;
  out.precision(3);
  out << std::fixed << "{\"t\":" << now() << ",\"changes\":[";
  for (size_t i = 0; i < changes.size(); ++i) {
    const auto & [uid, status, t] = changes[i];
    out << (i ? "," : "") << "[" << uid << ",\"" << statusName(status) << "\"," << t << "]";
  }
  out << "]}";
  return out.str();
}

std::string TreeStatePublisher::snapshotJson()
{
  std::ostringstream out;
  out.precision(3);
  out << std::fixed << "{\"t\":" << now() << ",\"snapshot\":{";
  std::lock_guard<std::mutex> lock(mutex_);
  bool first = true;
  for (const auto & [uid, status] : statuses_) {
    out << (first ? "" : ",") << "\"" << uid << "\":\"" << statusName(status) << "\"";
    first = false;
  }
  out << "}}";
  return out.str();
}

void TreeStatePublisher::flush()
{
  const std::string json = takeChangesJson();
  if (json.empty()) {
    return;
  }
  std_msgs::msg::String msg;
  msg.data = json;
  status_pub_->publish(msg);
}

}  // namespace behavior_controller
