// TreeStatePublisher and the tree JSON the live viewer (bt_viewer.py) draws.

#include <gtest/gtest.h>

#include <behaviortree_cpp/bt_factory.h>

#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

#include "behavior_controller/behavior_controller_tree_monitor.h"

namespace
{

const char * kXml =
  R"(
<root BTCPP_format="4" main_tree_to_execute="Main">
  <BehaviorTree ID="Main">
    <Sequence name="MainSequence">
      <SetBlackboard output_key="said" value="hello &quot;there&quot;"/>
      <SubTree ID="Inner" _autoremap="true"/>
    </Sequence>
  </BehaviorTree>
  <BehaviorTree ID="Inner">
    <Fallback>
      <AlwaysFailure/>
      <AlwaysSuccess name="Fine"/>
    </Fallback>
  </BehaviorTree>
</root>)";

class TreeMonitorTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    node_ = std::make_shared<rclcpp::Node>("tree_monitor_test");
    tree_ = factory_.createTreeFromText(kXml);
  }

  BT::BehaviorTreeFactory factory_;
  BT::Tree tree_;
  rclcpp::Node::SharedPtr node_;
};

}  // namespace

TEST(TreeMonitorJson, EscapesQuotesBackslashesAndControlCharacters)
{
  EXPECT_EQ(behavior_controller::jsonEscape("a\"b\\c\nd\x01"), "a\\\"b\\\\c\\nd\\u0001");
}

TEST_F(TreeMonitorTest, StructureListsEveryNodeWithItsPortsAndSubtrees)
{
  const std::string json = behavior_controller::treeStructureJson(tree_, "demo");
  EXPECT_NE(json.find("\"scenario\":\"demo\""), std::string::npos);
  EXPECT_NE(json.find("\"name\":\"MainSequence\""), std::string::npos);
  EXPECT_NE(json.find("\"kind\":\"SubTree\""), std::string::npos);
  // The subtree's own nodes are inside it, not lost.
  EXPECT_NE(json.find("\"name\":\"Fine\""), std::string::npos);
  EXPECT_NE(json.find("\"type\":\"AlwaysFailure\""), std::string::npos);
  // Ports, with the XML's quotes escaped.
  EXPECT_NE(json.find("\"value\":\"hello \\\"there\\\"\""), std::string::npos);
}

TEST_F(TreeMonitorTest, RecordsTransitionsAndSnapshots)
{
  behavior_controller::TreeStatePublisher monitor(tree_, node_, "demo");
  EXPECT_EQ(monitor.takeChangesJson(), "");   // nothing has run yet
  EXPECT_EQ(tree_.tickWhileRunning(), BT::NodeStatus::SUCCESS);

  const std::string changes = monitor.takeChangesJson();
  EXPECT_NE(changes.find("\"FAILURE\""), std::string::npos);   // AlwaysFailure
  EXPECT_NE(changes.find("\"SUCCESS\""), std::string::npos);
  EXPECT_EQ(monitor.takeChangesJson(), "");   // taken once

  const std::string snapshot = monitor.snapshotJson();
  EXPECT_NE(snapshot.find("\"snapshot\":{"), std::string::npos);
  // After the tree finished, BT.CPP resets every node to IDLE.
  EXPECT_NE(snapshot.find("\"IDLE\""), std::string::npos);
}

TEST_F(TreeMonitorTest, TheMonitorCanGoBeforeTheTree)
{
  {
    behavior_controller::TreeStatePublisher monitor(tree_, node_, "demo");
  }
  // Ticking after the monitor is gone must not reach it.
  EXPECT_EQ(tree_.tickWhileRunning(), BT::NodeStatus::SUCCESS);
}
