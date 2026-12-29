/* behavior_controller_utilities.cpp
 *
 * Implements the singleton ConfigManager and KnowledgeManager (YAML
 * configuration and knowledge-base loading/validation), the
 * Logger/ServiceManager/TopicMonitor/TextUtils helper classes, and the free
 * utility functions (logSystemInfo, fileExists, getPackageDataPath,
 * printNodeInfo, nodeStatusToString, validateEnvironmentKnowledgeBase)
 * used throughout behavior_controller.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: February 9, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include "behavior_controller/behavior_controller_interface.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <regex>
#include <filesystem>

#include <rclcpp/rclcpp.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

//=============================================================================
// ConfigManager - Singleton for configuration management
//=============================================================================

ConfigManager & ConfigManager::instance()
{
  static ConfigManager inst;
  return inst;
}

namespace
{
/// "rw" (Kinyarwanda) or "en": any other value is English, with a warning.
std::string speechLanguage(const std::string & value)
{
  if (value == "rw" || value == "en") {
    return value;
  }
  RCLCPP_WARN(
    rclcpp::get_logger("behavior_controller"),
    "language '%s' is neither \"en\" nor \"rw\": using \"en\"", value.c_str());
  return "en";
}
}  // namespace

bool ConfigManager::loadFromFile(const std::string & configPath)
{
  try {
    auto config = YAML::LoadFile(configPath);
    scenarioSpecification = config["scenario_specification"].as<std::string>("lab_tour");
    cultureKnowledgeBasePath = config["culture_knowledge_base"].as<std::string>(
      "cultureKnowledgeBase.yaml");
    environmentKnowledgeBasePath = config["environment_knowledge_base"].as<std::string>(
      "labEnvironmentKnowledgeBase.yaml");
    verbose = config["verbose_mode"].as<bool>(false);
    visitorCooldown = config["visitor_cooldown"].as<double>(15.0);
    tablet = config["tablet"].as<bool>(true);
    VisitorAdaptation defaults;
    visitorAdaptation.genderedAddress =
      config["gendered_address"].as<bool>(defaults.genderedAddress);
    visitorAdaptation.titleMinConfidence =
      config["title_min_confidence"].as<double>(defaults.titleMinConfidence);
    visitorAdaptation.titleMinEstimates =
      config["title_min_estimates"].as<int>(defaults.titleMinEstimates);
    visitorAdaptation.childMaxAge = config["child_max_age"].as<double>(defaults.childMaxAge);
    visitorAdaptation.olderMinAge = config["older_min_age"].as<double>(defaults.olderMinAge);
    visitorAdaptation.olderVolumeScale =
      config["older_volume_scale"].as<double>(defaults.olderVolumeScale);
    const TourFlow flow;
    tourFlow.greetDistance = config["greet_distance"].as<double>(flow.greetDistance);
    tourFlow.noticeDistance = config["notice_distance"].as<double>(flow.noticeDistance);
    tourFlow.followDistance = config["follow_distance"].as<double>(flow.followDistance);
    tourFlow.visitorWait = config["visitor_wait"].as<double>(flow.visitorWait);
    tourFlow.tourTimeLimit = config["tour_time_limit"].as<double>(flow.tourTimeLimit);
    tourFlow.stopTimeLimit = config["stop_time_limit"].as<double>(flow.stopTimeLimit);
    tourFlow.minBatteryPercent = config["min_battery_percent"].as<int>(flow.minBatteryPercent);
    tourFlow.tourLogDirectory =
      config["tour_log_directory"].as<std::string>(flow.tourLogDirectory);
    const CulturalNorms norms;
    culturalNorms.greetingBow = config["norm_greeting_bow"].as<bool>(norms.greetingBow);
    culturalNorms.gratitudeBow = config["norm_gratitude_bow"].as<bool>(norms.gratitudeBow);
    culturalNorms.respectBow = config["norm_respect_bow"].as<bool>(norms.respectBow);
    culturalNorms.nod = config["norm_nod"].as<bool>(norms.nod);
    culturalNorms.visitorGreetsFirst =
      config["norm_visitor_greets_first"].as<bool>(norms.visitorGreetsFirst);
    culturalNorms.rightHandPointing =
      config["norm_right_hand_pointing"].as<bool>(norms.rightHandPointing);
    culturalNorms.socialPhrases = config["norm_social_phrases"].as<bool>(norms.socialPhrases);
    culturalNorms.formalTitle = config["norm_formal_title"].as<bool>(norms.formalTitle);
    culturalNorms.answerPause = config["norm_answer_pause"].as<bool>(norms.answerPause);
    language = speechLanguage(config["language"].as<std::string>("en"));

    if (verbose) {
      RCLCPP_INFO(
        rclcpp::get_logger("behavior_controller"),
        "Configuration loaded from: %s", configPath.c_str());
    }
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "Failed to load config: %s", e.what());
    return false;
  }
}

void ConfigManager::loadFromParameters(rclcpp_lifecycle::LifecycleNode & node)
{
  scenarioSpecification = node.get_parameter("scenario_specification").as_string();
  cultureKnowledgeBasePath = node.get_parameter("culture_knowledge_base").as_string();
  environmentKnowledgeBasePath = node.get_parameter("environment_knowledge_base").as_string();
  verbose = node.get_parameter("verbose_mode").as_bool();
  visitorCooldown = node.get_parameter("visitor_cooldown").as_double();
  tablet = node.get_parameter("tablet").as_bool();
  visitorAdaptation.genderedAddress = node.get_parameter("gendered_address").as_bool();
  visitorAdaptation.titleMinConfidence = node.get_parameter("title_min_confidence").as_double();
  visitorAdaptation.titleMinEstimates =
    static_cast<int>(node.get_parameter("title_min_estimates").as_int());
  visitorAdaptation.childMaxAge = node.get_parameter("child_max_age").as_double();
  visitorAdaptation.olderMinAge = node.get_parameter("older_min_age").as_double();
  visitorAdaptation.olderVolumeScale = node.get_parameter("older_volume_scale").as_double();
  tourFlow.greetDistance = node.get_parameter("greet_distance").as_double();
  tourFlow.noticeDistance = node.get_parameter("notice_distance").as_double();
  tourFlow.followDistance = node.get_parameter("follow_distance").as_double();
  tourFlow.visitorWait = node.get_parameter("visitor_wait").as_double();
  tourFlow.tourTimeLimit = node.get_parameter("tour_time_limit").as_double();
  tourFlow.stopTimeLimit = node.get_parameter("stop_time_limit").as_double();
  tourFlow.minBatteryPercent =
    static_cast<int>(node.get_parameter("min_battery_percent").as_int());
  tourFlow.tourLogDirectory = node.get_parameter("tour_log_directory").as_string();
  culturalNorms.greetingBow = node.get_parameter("norm_greeting_bow").as_bool();
  culturalNorms.gratitudeBow = node.get_parameter("norm_gratitude_bow").as_bool();
  culturalNorms.respectBow = node.get_parameter("norm_respect_bow").as_bool();
  culturalNorms.nod = node.get_parameter("norm_nod").as_bool();
  culturalNorms.visitorGreetsFirst = node.get_parameter("norm_visitor_greets_first").as_bool();
  culturalNorms.rightHandPointing = node.get_parameter("norm_right_hand_pointing").as_bool();
  culturalNorms.socialPhrases = node.get_parameter("norm_social_phrases").as_bool();
  culturalNorms.formalTitle = node.get_parameter("norm_formal_title").as_bool();
  culturalNorms.answerPause = node.get_parameter("norm_answer_pause").as_bool();
  language = speechLanguage(node.get_parameter("language").as_string());
}

std::string ConfigManager::getScenarioSpecification()           const
{
  return scenarioSpecification;
}
bool ConfigManager::isVerbose()                                 const {return verbose;}
std::string ConfigManager::getCultureKnowledgeBasePath()        const
{
  return cultureKnowledgeBasePath;
}
std::string ConfigManager::getEnvironmentKnowledgeBasePath()    const
{
  return environmentKnowledgeBasePath;
}
double ConfigManager::getVisitorCooldown()                      const
{
  return visitorCooldown;
}

//=============================================================================
// KnowledgeManager - Singleton for knowledge base management
//=============================================================================

void KnowledgeManager::readUtilityPhrases(const YAML::Node & knowledgeBase)
{
  if (knowledgeBase["utility_phrases"] && knowledgeBase["utility_phrases"]["english"]) {
    const auto & phrases = knowledgeBase["utility_phrases"]["english"];
    // An environment's welcome replaces the culture's default; a child
    // variant of the default would then greet children with the wrong text.
    for (const auto & phraseNode : phrases) {
      const std::string id = phraseNode.first.as<std::string>();
      for (const char * group : {"_child", "_adult", "_older", "_group"}) {
        if (!phrases[id + group]) {
          utilityPhrases.erase(id + group);
        }
      }
    }
    for (const auto & phraseNode : phrases) {
      // A list: several wordings, said in turn (nextVariant)
      std::string text;
      if (phraseNode.second.IsSequence()) {
        for (const auto & wording : phraseNode.second) {
          if (!text.empty()) {
            text += std::string(" ") + behavior_controller::kVariantSeparator + " ";
          }
          text += wording.as<std::string>();
        }
      } else {
        text = phraseNode.second.as<std::string>();
      }
      utilityPhrases[phraseNode.first.as<std::string>()] = text;
    }
  }
}

KnowledgeManager & KnowledgeManager::instance()
{
  static KnowledgeManager inst;
  return inst;
}

bool KnowledgeManager::loadFromPackage(const std::string & packagePath)
{
  std::string cultureFilePath = packagePath + "/data/" +
    ConfigManager::instance().getCultureKnowledgeBasePath();
  std::string envFilePath = packagePath + "/data/" +
    ConfigManager::instance().getEnvironmentKnowledgeBasePath();
  auto logger = rclcpp::get_logger("behavior_controller");

  try {
    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(logger, "Loading culture knowledge base from: %s", cultureFilePath.c_str());
    }
    if (!behavior_controller::fileExists(cultureFilePath)) {
      RCLCPP_ERROR(logger, "Culture knowledge base file not found: %s", cultureFilePath.c_str());
      return false;
    }
    // Loading again (another environment) must not keep the last one's data.
    behavior_controller::resetVariants();
    utilityPhrases.clear();
    cultureValues.clear();
    locations.clear();
    tourSpec.reset();
    standbyPose = RobotPose(4.0, 6.8, 90.0);
    greetingPose.reset();
    idleAnimation = true;
    loaded = false;

    YAML::Node cultureConfig = YAML::LoadFile(cultureFilePath);
    readUtilityPhrases(cultureConfig);
    // The norms' values (bow_extent_greeting, pause_duration, ...), for the
    // trees' blackboard.
    for (const auto & entry : cultureConfig) {
      if (entry.second.IsScalar()) {
        cultureValues[entry.first.as<std::string>()] = entry.second.as<std::string>();
      }
    }

    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(logger, "Loading environment knowledge base from: %s", envFilePath.c_str());
    }
    if (!behavior_controller::validateEnvironmentKnowledgeBase(envFilePath)) {
      RCLCPP_ERROR(logger, "Environment knowledge base validation failed: %s", envFilePath.c_str());
      return false;
    }

    YAML::Node envConfig = YAML::LoadFile(envFilePath);
    // The environment's own phrases (its welcome, its tour question) replace
    // the culture knowledge base's defaults.
    readUtilityPhrases(envConfig);

    // locations is required (guaranteed present by validator)
    for (const auto & locationNode : envConfig["locations"]) {
      std::string locationId = locationNode.first.as<std::string>();
      LocationInfo info;
      const auto & location = locationNode.second;

      info.description = location["robot_location_description"].as<std::string>();

      // Robot pose
      info.robotPose.x = location["robot_location_pose"]["x"].as<double>();
      info.robotPose.y = location["robot_location_pose"]["y"].as<double>();
      info.robotPose.theta = location["robot_location_pose"]["theta"].as<double>();

      // Gesture target
      info.gestureTarget.x = location["gesture_target"]["x"].as<double>();
      info.gestureTarget.y = location["gesture_target"]["y"].as<double>();
      info.gestureTarget.z = location["gesture_target"]["z"].as<double>();

      // Gesture message (English)
      info.gestureMessage = location["gesture_message_english"].as<std::string>();

      // Said after pointing, facing the visitor again (optional)
      if (location["closing_message_english"]) {
        info.closingMessage = location["closing_message_english"].as<std::string>();
      }

      // A second part, about the stop's second project, with its own
      // picture on the tablet (optional)
      if (location["second_message_english"]) {
        info.secondMessage = location["second_message_english"].as<std::string>();
      }
      if (location["second_image"]) {
        info.secondImage = location["second_image"].as<std::string>();
      }

      // Said on the way to the stop (optional)
      if (location["bridge_message_english"]) {
        info.bridgeMessage = location["bridge_message_english"].as<std::string>();
      }

      // Whether Pepper turns to the exhibit and points at it (optional)
      if (location["point_at_exhibit"]) {
        info.pointAtExhibit = location["point_at_exhibit"].as<bool>();
      }

      // The messages for a child or an older visitor (optional)
      for (const std::string age : {"child", "older"}) {
        if (location["gesture_message_english_" + age]) {
          info.gestureMessageByAge[age] =
            location["gesture_message_english_" + age].as<std::string>();
        }
        if (location["closing_message_english_" + age]) {
          info.closingMessageByAge[age] =
            location["closing_message_english_" + age].as<std::string>();
        }
        if (location["second_message_english_" + age]) {
          info.secondMessageByAge[age] =
            location["second_message_english_" + age].as<std::string>();
        }
        if (location["bridge_message_english_" + age]) {
          info.bridgeMessageByAge[age] =
            location["bridge_message_english_" + age].as<std::string>();
        }
      }

      // Validated: a non-empty list of keys
      for (const auto & key : location["cultural_knowledge"]) {
        info.culturalKnowledge.push_back(key.as<std::string>());
      }

      // The exhibit's picture on the tablet (optional)
      if (location["image"]) {
        info.image = location["image"].as<std::string>();
      }

      locations[locationId] = info;
    }

    // standby_pose is optional: the DEC's when absent.
    if (envConfig["standby_pose"]) {
      const auto & standby = envConfig["standby_pose"];
      standbyPose = RobotPose(
        standby["x"].as<double>(), standby["y"].as<double>(), standby["theta"].as<double>());
    }

    // greeting_pose is optional: greet at the standby pose when absent.
    if (envConfig["greeting_pose"]) {
      const auto & greeting = envConfig["greeting_pose"];
      greetingPose = RobotPose(
        greeting["x"].as<double>(), greeting["y"].as<double>(), greeting["theta"].as<double>());
    }

    // idle_animation is optional: on when absent.
    if (envConfig["idle_animation"]) {
      idleAnimation = envConfig["idle_animation"].as<bool>();
    }

    // tour_specification is required (guaranteed present by validator)
    TourSpec tour;
    for (const auto & locationId : envConfig["tour_specification"]) {
      tour.locationIds.push_back(locationId.as<std::string>());
    }
    tourSpec = tour;

    loaded = true;
    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(logger, "Knowledge base loaded successfully");
      RCLCPP_INFO(logger, "  - Locations loaded: %zu", locations.size());
      RCLCPP_INFO(logger, "  - Tour stops: %zu", tourSpec ? tourSpec->getLocationCount() : 0u);
      RCLCPP_INFO(logger, "  - Utility phrases loaded: %zu", utilityPhrases.size());
    }
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(logger, "Exception loading knowledge base: %s", e.what());
    return false;
  }
}

std::string KnowledgeManager::getUtilityPhrase(const std::string & phraseId)
{
  if (!loaded) {
    throw std::runtime_error("Knowledge base not loaded");
  }

  auto it = utilityPhrases.find(phraseId);
  if (it != utilityPhrases.end()) {
    return it->second;
  }

  throw std::runtime_error("Utility phrase not found: " + phraseId);
}

const std::unordered_map<std::string, std::string> & KnowledgeManager::getUtilityPhrases()
{
  if (!loaded) {
    throw std::runtime_error("Knowledge base not loaded");
  }
  return utilityPhrases;
}

LocationInfo KnowledgeManager::getLocationInfo(const std::string & locationId)
{
  if (!loaded) {
    throw std::runtime_error("Knowledge base not loaded");
  }

  auto it = locations.find(locationId);
  if (it != locations.end()) {
    return it->second;
  }
  throw std::runtime_error("Location not found: " + locationId);
}

TourSpec KnowledgeManager::getTourSpecification()
{
  if (!loaded) {
    throw std::runtime_error("Knowledge base not loaded");
  }

  if (tourSpec) {
    return *tourSpec;
  }
  throw std::runtime_error("Tour specification not found");
}

//=============================================================================
// Logger - Logging utility with verbose mode support
//=============================================================================

Logger::Logger(std::shared_ptr<rclcpp::Node> node)
: node(node) {}

std::string Logger::formatMessage(const std::string & msg)
{
  return "[" + std::string(node->get_name()) + "]: " + msg;
}

void Logger::info(const std::string & msg)
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(node->get_logger(), "%s", formatMessage(msg).c_str());
  }
}

void Logger::warn(const std::string & msg)
{
  RCLCPP_WARN(node->get_logger(), "%s", formatMessage(msg).c_str());
}

void Logger::error(const std::string & msg)
{
  RCLCPP_ERROR(node->get_logger(), "%s", formatMessage(msg).c_str());
}

void Logger::debug(const std::string & msg)
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_DEBUG(node->get_logger(), "%s", formatMessage(msg).c_str());
  }
}

//=============================================================================
// ServiceManager - Service availability checking and waiting
//=============================================================================

ServiceManager::ServiceManager(std::shared_ptr<rclcpp::Node> node)
: node(node) {}

bool ServiceManager::checkServicesAvailable(const std::vector<std::string> & services)
{
  bool allAvailable = true;
  auto serviceNamesAndTypes = node->get_service_names_and_types();

  for (const auto & serviceName : services) {
    bool found = false;
    for (const auto & serviceInfo : serviceNamesAndTypes) {
      if (serviceInfo.first == serviceName) {
        found = true;
        RCLCPP_DEBUG(node->get_logger(), "✓ Service found: %s", serviceName.c_str());
        break;
      }
    }
    if (!found) {
      RCLCPP_WARN(node->get_logger(), "✗ Service not found: %s", serviceName.c_str());
      allAvailable = false;
    }
  }
  return allAvailable;
}

bool ServiceManager::waitForService(
  const std::string & serviceName,
  std::chrono::seconds timeout)
{
  auto start = std::chrono::steady_clock::now();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(node->get_logger(), "Waiting for service: %s", serviceName.c_str());
  }

  while (rclcpp::ok()) {
    auto serviceNamesAndTypes = node->get_service_names_and_types();
    for (const auto & serviceInfo : serviceNamesAndTypes) {
      if (serviceInfo.first == serviceName) {
        if (ConfigManager::instance().isVerbose()) {
          RCLCPP_INFO(node->get_logger(), "✓ Service available: %s", serviceName.c_str());
        }
        return true;
      }
    }

    auto elapsed = std::chrono::steady_clock::now() - start;
    if (elapsed >= timeout) {
      RCLCPP_ERROR(
        node->get_logger(),
        "✗ Timeout waiting for service: %s", serviceName.c_str());
      return false;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  return false;
}

//=============================================================================
// TopicMonitor - Topic availability checking and monitoring
//=============================================================================

TopicMonitor::TopicMonitor(std::shared_ptr<rclcpp::Node> node)
: node(node) {}

bool TopicMonitor::isTopicAvailable(const std::string & topicName)
{
  auto topicNamesAndTypes = node->get_topic_names_and_types();
  for (const auto & topicInfo : topicNamesAndTypes) {
    if (topicInfo.first == topicName) {
      return true;
    }
  }
  return false;
}

bool TopicMonitor::checkTopicsAvailable(const std::vector<std::string> & topics)
{
  bool allAvailable = true;
  for (const auto & topicName : topics) {
    if (!isTopicAvailable(topicName)) {
      RCLCPP_WARN(node->get_logger(), "✗ Topic not found: %s", topicName.c_str());
      allAvailable = false;
    } else {
      RCLCPP_DEBUG(node->get_logger(), "✓ Topic found: %s", topicName.c_str());
    }
  }
  return allAvailable;
}

bool TopicMonitor::waitForTopic(
  const std::string & topicName,
  std::chrono::seconds timeout)
{
  auto start = std::chrono::steady_clock::now();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(node->get_logger(), "Waiting for topic: %s", topicName.c_str());
  }

  while (rclcpp::ok()) {
    if (isTopicAvailable(topicName)) {
      if (ConfigManager::instance().isVerbose()) {
        RCLCPP_INFO(node->get_logger(), "✓ Topic available: %s", topicName.c_str());
      }
      return true;
    }

    auto elapsed = std::chrono::steady_clock::now() - start;
    if (elapsed >= timeout) {
      RCLCPP_ERROR(
        node->get_logger(),
        "✗ Timeout waiting for topic: %s", topicName.c_str());
      return false;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  return false;
}

//=============================================================================
// TextUtils - Text processing utilities
//=============================================================================

bool TextUtils::containsAnyWord(
  const std::string & text,
  const std::vector<std::string> & words)
{
  std::string lowerText = toLowerCase(text);
  for (const auto & word : words) {
    std::regex wordRegex("\\b" + toLowerCase(word) + "\\b");
    if (std::regex_search(lowerText, wordRegex)) {
      return true;
    }
  }
  return false;
}

std::string TextUtils::toLowerCase(const std::string & text)
{
  std::string result = text;
  std::transform(result.begin(), result.end(), result.begin(), ::tolower);
  return result;
}

std::vector<std::string> TextUtils::split(const std::string & text, char delimiter)
{
  std::vector<std::string> tokens;
  std::stringstream ss(text);
  std::string token;

  while (std::getline(ss, token, delimiter)) {
    if (!token.empty()) {
      tokens.push_back(token);
    }
  }

  return tokens;
}

std::string TextUtils::trim(const std::string & text)
{
  auto start = text.begin();
  while (start != text.end() && std::isspace(static_cast<unsigned char>(*start))) {
    ++start;
  }
  if (start == text.end()) {return "";}

  auto end = text.end();
  do{
    --end;
  } while (end != start && std::isspace(static_cast<unsigned char>(*end)));

  return std::string(start, end + 1);
}

//=============================================================================
// Standalone Utility Functions
//=============================================================================
namespace behavior_controller
{

void logSystemInfo(std::shared_ptr<rclcpp::Node> node)
{
  auto logger = node->get_logger();
  auto & config = ConfigManager::instance();

  if (!config.isVerbose()) {
    return;
  }

  RCLCPP_INFO(logger, "=== System Information ===");

  // Log available services count
  auto services = node->get_service_names_and_types();
  RCLCPP_INFO(logger, "Available services: %zu", services.size());

  // Log available topics count
  auto topics = node->get_topic_names_and_types();
  RCLCPP_INFO(logger, "Available topics: %zu", topics.size());

  // Log configuration
  RCLCPP_INFO(logger, "Active Configuration:");
  RCLCPP_INFO(logger, "  - Verbose mode: %s", config.isVerbose() ? "ON" : "OFF");
  RCLCPP_INFO(logger, "  - Scenario: %s", config.getScenarioSpecification().c_str());

  RCLCPP_INFO(logger, "=========================");
}

bool fileExists(const std::string & filepath)
{
  return std::filesystem::exists(filepath);
}

std::string getPackageDataPath(const std::string & relativePath)
{
  std::string packagePath = ament_index_cpp::get_package_share_directory("behavior_controller");
  return packagePath + "/data/" + relativePath;
}

void printNodeInfo(std::shared_ptr<rclcpp::Node> node)
{
  if (!ConfigManager::instance().isVerbose()) {
    return;
  }

  auto logger = node->get_logger();

  RCLCPP_INFO(logger, "========================================");
  RCLCPP_INFO(logger, "Node Information");
  RCLCPP_INFO(logger, "========================================");
  RCLCPP_INFO(logger, "Name: %s", node->get_name());
  RCLCPP_INFO(logger, "Namespace: %s", node->get_namespace());
  RCLCPP_INFO(logger, "Fully Qualified Name: %s", node->get_fully_qualified_name());
  RCLCPP_INFO(logger, "========================================");
}

std::string nodeStatusToString(BT::NodeStatus status)
{
  switch (status) {
    case BT::NodeStatus::SUCCESS:
      return "SUCCESS";
    case BT::NodeStatus::FAILURE:
      return "FAILURE";
    case BT::NodeStatus::RUNNING:
      return "RUNNING";
    case BT::NodeStatus::IDLE:
      return "IDLE";
    default:
      return "UNKNOWN";
  }
}

//=============================================================================
// Environment Knowledge Base Validator
//=============================================================================

bool validateEnvironmentKnowledgeBase(const std::string & filePath)
{
  auto logger = rclcpp::get_logger("behavior_controller");
  bool valid = true;

  // --- File existence and YAML parse ---
  if (!fileExists(filePath)) {
    RCLCPP_ERROR(logger, "[KB Validation] File not found: %s", filePath.c_str());
    return false;
  }

  YAML::Node root;
  try {
    root = YAML::LoadFile(filePath);
  } catch (const YAML::Exception & e) {
    RCLCPP_ERROR(
      logger, "[KB Validation] YAML parse error in '%s': %s",
      filePath.c_str(), e.what());
    return false;
  }

  // --- tour_specification: required, non-empty sequence ---
  if (!root["tour_specification"] || !root["tour_specification"].IsSequence()) {
    RCLCPP_ERROR(logger, "[KB Validation] Missing or non-sequence 'tour_specification'");
    return false;
  }
  const auto & tourNode = root["tour_specification"];
  if (tourNode.size() == 0) {
    RCLCPP_ERROR(logger, "[KB Validation] 'tour_specification' must not be empty");
    return false;
  }

  // Collect tour IDs as strings (YAML integers are coerced to string)
  std::vector<std::string> tourIds;
  for (std::size_t i = 0; i < tourNode.size(); ++i) {
    try {
      tourIds.push_back(tourNode[i].as<std::string>());
    } catch (const YAML::Exception &) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] 'tour_specification[%zu]' cannot be read as a location ID", i);
      valid = false;
    }
  }

  // --- locations: required, non-empty map ---
  if (!root["locations"] || !root["locations"].IsMap()) {
    RCLCPP_ERROR(logger, "[KB Validation] Missing or non-map 'locations'");
    return false;
  }
  const auto & locsNode = root["locations"];
  if (locsNode.size() == 0) {
    RCLCPP_ERROR(logger, "[KB Validation] 'locations' must not be empty");
    return false;
  }

  // Build set of defined location IDs for cross-reference check
  std::vector<std::string> definedIds;
  for (const auto & locEntry : locsNode) {
    try {
      definedIds.push_back(locEntry.first.as<std::string>());
    } catch (const YAML::Exception &) {
      RCLCPP_ERROR(logger, "[KB Validation] A location key cannot be read as a string");
      valid = false;
    }
  }

  // --- Cross-reference: every tour ID must exist in locations ---
  for (const auto & id : tourIds) {
    bool found = std::find(definedIds.begin(), definedIds.end(), id) != definedIds.end();
    if (!found) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] tour_specification refers to location '%s' "
        "which is not defined in 'locations'",
        id.c_str());
      valid = false;
    }
  }

  // --- standby_pose, greeting_pose: optional maps with x, y (numeric),
  // theta in [0, 360] ---
  for (const char * key : {"standby_pose", "greeting_pose"}) {
    if (!root[key]) {
      continue;
    }
    const auto & pose = root[key];
    if (!pose.IsMap()) {
      RCLCPP_ERROR(logger, "[KB Validation] '%s' must be a map with x, y, theta", key);
      valid = false;
      continue;
    }
    for (const char * field : {"x", "y", "theta"}) {
      try {
        const double value = pose[field].as<double>();
        if (std::string(field) == "theta" && (value < 0.0 || value > 360.0)) {
          RCLCPP_ERROR(
            logger, "[KB Validation] %s.theta=%.2f is outside [0, 360]", key, value);
          valid = false;
        }
      } catch (const YAML::Exception &) {
        RCLCPP_ERROR(
          logger, "[KB Validation] %s.%s is missing or not numeric", key, field);
        valid = false;
      }
    }
  }

  // --- idle_animation: optional boolean ---
  if (root["idle_animation"]) {
    try {
      root["idle_animation"].as<bool>();
    } catch (const YAML::Exception &) {
      RCLCPP_ERROR(logger, "[KB Validation] 'idle_animation' must be true or false");
      valid = false;
    }
  }

  // --- Per-location field validation ---
  for (const auto & locEntry : locsNode) {
    std::string locId;
    try {
      locId = locEntry.first.as<std::string>();
    } catch (const YAML::Exception &) {
      locId = "<unknown>";
    }
    const auto & loc = locEntry.second;

    // robot_location_description: non-empty string
    if (!loc["robot_location_description"] ||
      !loc["robot_location_description"].IsScalar() ||
      loc["robot_location_description"].as<std::string>().empty())
    {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] Location '%s': missing or empty 'robot_location_description'",
        locId.c_str());
      valid = false;
    }

    // robot_location_pose: map with x, y (numeric), theta in [0, 360]
    if (!loc["robot_location_pose"] || !loc["robot_location_pose"].IsMap()) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] Location '%s': missing or non-map 'robot_location_pose'",
        locId.c_str());
      valid = false;
    } else {
      const auto & pose = loc["robot_location_pose"];
      for (const char * field : {"x", "y", "theta"}) {
        if (!pose[field]) {
          RCLCPP_ERROR(
            logger,
            "[KB Validation] Location '%s': robot_location_pose missing field '%s'",
            locId.c_str(), field);
          valid = false;
        } else {
          try {
            pose[field].as<double>();
          } catch (const YAML::Exception &) {
            RCLCPP_ERROR(
              logger,
              "[KB Validation] Location '%s': robot_location_pose.%s is not numeric",
              locId.c_str(), field);
            valid = false;
          }
        }
      }
      // theta range check
      if (pose["theta"]) {
        try {
          double theta = pose["theta"].as<double>();
          if (theta < 0.0 || theta > 360.0) {
            RCLCPP_ERROR(
              logger,
              "[KB Validation] Location '%s': robot_location_pose.theta=%.2f is outside [0, 360]",
              locId.c_str(), theta);
            valid = false;
          }
        } catch (const YAML::Exception &) {        /* already reported above */
        }
      }
    }

    // gesture_target: map with x, y, z (numeric), z in [0, 3] m
    if (!loc["gesture_target"] || !loc["gesture_target"].IsMap()) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] Location '%s': missing or non-map 'gesture_target'",
        locId.c_str());
      valid = false;
    } else {
      const auto & gt = loc["gesture_target"];
      for (const char * field : {"x", "y", "z"}) {
        if (!gt[field]) {
          RCLCPP_ERROR(
            logger,
            "[KB Validation] Location '%s': gesture_target missing field '%s'",
            locId.c_str(), field);
          valid = false;
        } else {
          try {
            gt[field].as<double>();
          } catch (const YAML::Exception &) {
            RCLCPP_ERROR(
              logger,
              "[KB Validation] Location '%s': gesture_target.%s is not numeric",
              locId.c_str(), field);
            valid = false;
          }
        }
      }
      // z is a height in metres: at most 3 m, which catches a heading in
      // degrees typed into it
      if (gt["z"]) {
        try {
          double z = gt["z"].as<double>();
          if (z < 0.0 || z > 3.0) {
            RCLCPP_ERROR(
              logger,
              "[KB Validation] Location '%s': gesture_target.z=%.2f is outside [0, 3] m",
              locId.c_str(), z);
            valid = false;
          }
        } catch (const YAML::Exception &) {        /* already reported above */
        }
      }
    }

    // gesture_message_english: must be present (empty string is allowed)
    if (!loc["gesture_message_english"] || !loc["gesture_message_english"].IsScalar()) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] Location '%s': missing field 'gesture_message_english'",
        locId.c_str());
      valid = false;
    } else {
      try {
        loc["gesture_message_english"].as<std::string>();
      } catch (const YAML::Exception &) {
        RCLCPP_ERROR(
          logger,
          "[KB Validation] Location '%s': 'gesture_message_english' cannot be read as a string",
          locId.c_str());
        valid = false;
      }
    }

    // closing_message_english, second_message_english, second_image,
    // bridge_message_english: optional strings
    for (const char * field :
      {"closing_message_english", "second_message_english", "second_image",
        "bridge_message_english"})
    {
      if (loc[field] && !loc[field].IsScalar()) {
        RCLCPP_ERROR(
          logger, "[KB Validation] Location '%s': '%s' is not a string", locId.c_str(), field);
        valid = false;
      }
    }

    // point_at_exhibit: optional bool
    if (loc["point_at_exhibit"]) {
      try {
        (void)loc["point_at_exhibit"].as<bool>();
      } catch (const YAML::Exception &) {
        RCLCPP_ERROR(
          logger, "[KB Validation] Location '%s': 'point_at_exhibit' is not true or false",
          locId.c_str());
        valid = false;
      }
    }

    // cultural_knowledge: non-empty sequence of non-empty strings
    if (!loc["cultural_knowledge"] || !loc["cultural_knowledge"].IsSequence()) {
      RCLCPP_ERROR(
        logger,
        "[KB Validation] Location '%s': missing or non-sequence 'cultural_knowledge'",
        locId.c_str());
      valid = false;
    } else {
      const auto & ck = loc["cultural_knowledge"];
      if (ck.size() == 0) {
        RCLCPP_ERROR(
          logger,
          "[KB Validation] Location '%s': 'cultural_knowledge' must not be empty",
          locId.c_str());
        valid = false;
      }
      for (std::size_t i = 0; i < ck.size(); ++i) {
        try {
          if (ck[i].as<std::string>().empty()) {
            RCLCPP_ERROR(
              logger,
              "[KB Validation] Location '%s': cultural_knowledge[%zu] is an empty string",
              locId.c_str(), i);
            valid = false;
          }
        } catch (const YAML::Exception &) {
          RCLCPP_ERROR(
            logger,
            "[KB Validation] Location '%s': cultural_knowledge[%zu] cannot be read as a string",
            locId.c_str(), i);
          valid = false;
        }
      }
    }
  }

  if (valid && ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      logger,
      "[KB Validation] '%s' passed all validation checks (%zu locations, %zu tour stops)",
      filePath.c_str(), locsNode.size(), tourNode.size());
  }
  return valid;
}

}  // namespace behavior_controller
