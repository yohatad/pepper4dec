/* behavior_controller_tree_monitor.h
 *
 * TreeStatePublisher: publishes the behavior tree's structure and every node
 * status change on ROS topics, for the Groot2-style live viewer (bt_viewer).
 * Free Groot2 monitors only trees of up to 20 nodes; the tours have 118.
 *
 * Topics (std_msgs/String, JSON):
 *   /behavior_controller/tree (transient local, depth 1)
 *       {"scenario", "root": {"uid", "name", "type", "kind", "ports": {...},
 *        "children": [...]}} -- once per built tree.
 *   /behavior_controller/tree_status
 *       {"t", "changes": [[uid, status, t], ...]} every 100 ms when anything
 *       changed, and {"t", "snapshot": {uid: status}} every 2 s so a viewer
 *       that starts late catches up.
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

#ifndef BEHAVIOR_CONTROLLER__BEHAVIOR_CONTROLLER_TREE_MONITOR_H_
#define BEHAVIOR_CONTROLLER__BEHAVIOR_CONTROLLER_TREE_MONITOR_H_

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/abstract_logger.h>

#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace behavior_controller
{

/// "IDLE", "RUNNING", "SUCCESS", "FAILURE" or "SKIPPED".
std::string statusName(BT::NodeStatus status);

/// The tree as JSON: every node with its UID, instance name, registration
/// name, kind (Action, Condition, Control, Decorator, SubTree), the ports set
/// in the XML (raw, e.g. "{exhibit_speech}") and its children.
std::string treeStructureJson(const BT::Tree & tree, const std::string & scenario);

/// Escape a string for a JSON string literal.
std::string jsonEscape(const std::string & text);

class TreeStatePublisher : public BT::StatusChangeLogger
{
public:
  TreeStatePublisher(
    const BT::Tree & tree, rclcpp::Node::SharedPtr node, const std::string & scenario);
  ~TreeStatePublisher() override;

  void callback(
    BT::Duration timestamp, const BT::TreeNode & node,
    BT::NodeStatus prev_status, BT::NodeStatus status) override;
  void flush() override;

  /// The JSON a flush would publish now (empty when nothing changed); for tests.
  std::string takeChangesJson();
  std::string snapshotJson();

private:
  double now() const;

  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr tree_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr flush_timer_;
  rclcpp::TimerBase::SharedPtr snapshot_timer_;

  std::mutex mutex_;
  std::map<uint16_t, BT::NodeStatus> statuses_;
  std::vector<std::tuple<uint16_t, BT::NodeStatus, double>> pending_;
};

}  // namespace behavior_controller

#endif  // BEHAVIOR_CONTROLLER__BEHAVIOR_CONTROLLER_TREE_MONITOR_H_
