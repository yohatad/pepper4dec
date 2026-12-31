#!/usr/bin/env python3
"""conversation_manager_application.py

Entry point for the ConversationManagerNode lifecycle node: a
Retrieval-Augmented Generation (RAG) action server answering natural-language
questions about the Upanzi Network knowledge base.

On configure it builds its RAG configuration from ROS parameters, initializes
(or builds) a ChromaDB collection from the knowledge-base JSON, and starts the
action server. Each goal runs a vector search followed by a streaming LLM call,
and the result carries the full answer text, classified intent, and confidence
score. Playback belongs solely to the BT SpeechWithFeedback node, which uses
NAOqi ALAnimatedSpeech to interpret embedded prosody tags and drive gestures.

Actions:
    /conversation_manager (dec_interfaces/action/ConversationManager)
        Answer a natural-language prompt using RAG; feedback reports
        "searching" | "generating", result carries success, response,
        intent, and confidence

Parameters (declared as ROS2 parameters in the constructor; populated from
config/conversation_manager_configuration.yaml via the launch file's
parameters=[...], or `ros2 param set` at runtime):
    collection_name (str, default: "upanzi_knowledge")
    verbose_mode (bool, default: False)
    llm_base_url (str, default: "http://localhost:8080/v1")
    llm_model (str, default: "HuggingFaceTB/SmolLM3-3B")
    embedding_model (str, default: "all-MiniLM-L6-v2")
    retrieval_mode (str, default: "rag")
    similarity_threshold (float, default: 0.15)
    top_k (int, default: 10)
    max_history_turns (int, default: 15)
    context_turns (int, default: 10)
    max_response_sentences (int, default: 3)
    answer_sentences (int, default: 1): the answer's sentence limit in the
        prompt; 0 = none, only "keep it short"
    cultural_prompt (bool, default: true): a cultural section in the prompt
        (greet back, acknowledge thanks, be respectful), from the culture
        knowledge base
    culture_knowledge_base (str, default: ""): that knowledge base;
        "" = behavior_controller's data/cultureKnowledgeBase.yaml
    data_default_path (str, default: <package share>/data/upanzi_data.json)
    system_prompt_path (str, default: ""): the system prompt; "" =
        data/system_prompt.txt (the Upanzi Network). The Robotics and AI Lab's
        is data/system_prompt_robotics_lab.txt (launch knowledge:=robotics_lab).

    LLM_API_KEY is never a ROS parameter -- it must be exported as an
    environment variable, since ROS parameters are visible via `ros2 param
    dump`/introspection tools.

Lifecycle:
    configure  -> build the RAG configuration from ROS parameters, initialize
                  (or build) the ChromaDB collection, and create the action
                  server
    activate   -> log that the node is ready to answer queries
    deactivate -> log that the node has stopped answering queries
    cleanup    -> destroy the action server and clear the collection and
                  conversation history
    shutdown   -> log that the node is shutting down

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: February 28, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import rclpy
import rclpy.logging
from pathlib import Path
from typing import List, Dict
from rclpy.action import ActionServer
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.signals import SignalHandlerOptions
from ament_index_python.packages import get_package_share_directory
from dec_interfaces.action import ConversationManager
from .conversation_manager_implementation import (
    ConfigError,
    ConversationManagerConfig,
    DEFAULT_CONTEXT_TURNS,
    DEFAULT_DATA_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_HISTORY_TURNS,
    DEFAULT_MAX_RESPONSE_SENTENCES,
    DEFAULT_ANSWER_SENTENCES,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    DEFAULT_VERBOSE,
    get_config,
    set_config,
    get_collection,
    setup_collection,
    retrieve_documents,
    generate_response_stream,
    extract_answer_from_raw,
    extract_intent_from_raw,
    apply_speech_tags,
)

PACKAGE_PATH = Path(get_package_share_directory('conversation_manager'))


class ConversationManagerNode(LifecycleNode):
    """Lifecycle node that answers conversational queries via RAG and streams responses to TTS."""

    def __init__(self):
        """Declare parameters only; heavy setup is deferred to on_configure().

        Declaring the parameters here (rather than reading a pre-loaded config
        dict) means they survive repeated configure/cleanup cycles and can be
        overridden with `ros2 param set`.
        """
        super().__init__('conversation_manager')

        # Declare parameters — heavy initialisation deferred to on_configure.
        # Defaults here are generic fallbacks; config/conversation_manager_configuration.yaml
        # supplies this deployment's actual values via the launch file's parameters=[...].
        self.declare_parameter('collection_name', 'upanzi_knowledge')
        self.declare_parameter('verbose_mode', DEFAULT_VERBOSE)
        self.declare_parameter('llm_base_url', DEFAULT_LLM_BASE_URL)
        self.declare_parameter('llm_model', DEFAULT_LLM_MODEL)
        self.declare_parameter('embedding_model', DEFAULT_EMBEDDING_MODEL)
        self.declare_parameter('retrieval_mode', DEFAULT_RETRIEVAL_MODE)
        self.declare_parameter('similarity_threshold', DEFAULT_SIMILARITY_THRESHOLD)
        self.declare_parameter('top_k', DEFAULT_TOP_K)
        self.declare_parameter('max_history_turns', DEFAULT_MAX_HISTORY_TURNS)
        self.declare_parameter('context_turns', DEFAULT_CONTEXT_TURNS)
        self.declare_parameter('max_response_sentences', DEFAULT_MAX_RESPONSE_SENTENCES)
        self.declare_parameter('answer_sentences', DEFAULT_ANSWER_SENTENCES)
        self.declare_parameter('cultural_prompt', True)
        self.declare_parameter('culture_knowledge_base', '')
        self.declare_parameter('data_default_path', DEFAULT_DATA_PATH)
        self.declare_parameter('system_prompt_path', '')

    # ── Lifecycle callbacks ─────────────────────────────────────────────────────

    def on_configure(self, _state) -> TransitionCallbackReturn:
        """Build RAG config from ROS params, init the ChromaDB collection, and start the action
        server.
        """
        # LLM_API_KEY is deliberately excluded: ConversationManagerConfig's
        # default_factory pulls it from the environment, never from a ROS parameter.
        config = ConversationManagerConfig(
            llm_base_url=self.get_parameter('llm_base_url').value,
            llm_model=self.get_parameter('llm_model').value,
            embedding_model=self.get_parameter('embedding_model').value,
            retrieval_mode=self.get_parameter('retrieval_mode').value,
            similarity_threshold=self.get_parameter('similarity_threshold').value,
            default_top_k=self.get_parameter('top_k').value,
            max_history_turns=self.get_parameter('max_history_turns').value,
            context_turns=self.get_parameter('context_turns').value,
            max_response_sentences=self.get_parameter('max_response_sentences').value,
            answer_sentences=self.get_parameter('answer_sentences').value,
            cultural_prompt=self.get_parameter('cultural_prompt').value,
            culture_knowledge_base=self.get_parameter('culture_knowledge_base').value,
            data_default_path=self.get_parameter('data_default_path').value,
            system_prompt_path=self.get_parameter('system_prompt_path').value,
            verbose=self.get_parameter('verbose_mode').value,
        )
        try:
            set_config(config)
        except ConfigError as e:
            self.get_logger().error(f"Invalid configuration: {e}")
            return TransitionCallbackReturn.FAILURE

        # Log verbose status
        if config.verbose:
            self.get_logger().info("Verbose mode is ENABLED - detailed logging will be displayed")
        else:
            self.get_logger().info("Verbose mode is DISABLED - only essential logs will be shown")

        # Log configuration (hide API key)
        self.get_logger().info(f"LLM URL: {config.llm_base_url}")
        self.get_logger().info(f"LLM Model: {config.llm_model}")
        masked_key = (
            '***' + config.llm_api_key[-4:] if len(config.llm_api_key) > 4 else '(default)'
        )
        self.get_logger().info(f"LLM API Key: {masked_key}")
        self.get_logger().info(f"Embedding Model: {config.embedding_model}")
        self.get_logger().info(f"Data Default Path: {config.data_default_path}")
        self.get_logger().info(f"Retrieval Mode: {config.retrieval_mode}")

        # State
        self.collection = None
        self.conversation_history: List[Dict] = []

        collection_name = self.get_parameter('collection_name').get_parameter_value().string_value

        if config.retrieval_mode == 'rag':
            # Init ChromaDB collection (only needed for vector search)
            try:
                self.initialize_collection(collection_name)
            except Exception as e:
                self.get_logger().error(f"Failed to initialize collection: {e}")
                return TransitionCallbackReturn.FAILURE
        else:
            self.get_logger().info(
                "Retrieval mode is 'full_context' — skipping ChromaDB/embedding initialization"
            )

        # Action server
        self._action_server = ActionServer(
            self, ConversationManager, '/conversation_manager', self.execute_callback
        )

        if config.retrieval_mode == 'rag':
            status = (
                f"Collection: {collection_name} ({self.collection.count()} docs)"
                if self.collection
                else "Collection: Failed to load"
            )
        else:
            status = "Full-context mode: knowledge base sent directly to LLM"
        self.get_logger().info(f"conversation_manager: configured. {status}")
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, _state) -> TransitionCallbackReturn:
        """Mark the node active; the action server is ready to answer queries."""
        super().on_activate(_state)
        self.get_logger().info("conversation_manager: activated — ready to answer queries")
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, _state) -> TransitionCallbackReturn:
        """Mark the node inactive; queued goals are no longer served."""
        super().on_deactivate(_state)
        self.get_logger().info("conversation_manager: deactivated")
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, _state) -> TransitionCallbackReturn:
        """Destroy the action server, and clear the ChromaDB collection and history."""
        self._action_server.destroy()
        self.collection = None
        self.conversation_history = []
        self.get_logger().info("conversation_manager: cleaned up")
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, _state) -> TransitionCallbackReturn:
        """Log that the node is shutting down."""
        self.get_logger().info("conversation_manager: shutting down")
        return TransitionCallbackReturn.SUCCESS

    # ── Collection initialisation ───────────────────────────────────────────────

    def initialize_collection(self, name: str):
        """Initialize collection from configuration"""
        config = get_config()

        self.log_verbose(f"Initializing collection: {name}")

        # First, try to load existing collection
        try:
            self.collection = get_collection(name)
            if self.collection:
                count = self.collection.count()
                self.get_logger().info(
                    f"Loaded existing collection '{name}' with {count} documents")
                self.log_verbose(f"Collection metadata: {self.collection.metadata}")
                return
        except Exception as e:
            self.log_verbose(f"Could not load existing collection: {e}")

        # If collection doesn't exist, create it from data file
        self.get_logger().info(f"Collection '{name}' not found, creating from data file...")

        data_path = config.data_default_path
        self.log_verbose(f"Using data path from config: {data_path}")

        # Convert to absolute path if relative
        data_path_obj = Path(data_path)
        if not data_path_obj.is_absolute():
            data_path_obj = PACKAGE_PATH / data_path_obj
            self.log_verbose(f"Converted relative path to absolute: {data_path_obj}")

        if not data_path_obj.exists():
            self.get_logger().error(f"Data file not found: {data_path_obj}")
            raise FileNotFoundError(f"Required data file not found: {data_path_obj}")

        self.log_verbose(f"Data file exists: {data_path_obj}")

        try:
            # Create and populate collection
            self.collection = setup_collection(
                name=name,
                json_path=str(data_path_obj),
                description=f"{name} knowledge base"
            )

            if self.collection:
                count = self.collection.count()
                self.get_logger().info(f"Created collection '{name}' with {count} documents")
                self.log_verbose(f"Collection metadata: {self.collection.metadata}")
            else:
                raise RuntimeError("setup_collection returned None")

        except Exception as e:
            self.get_logger().error(f"Failed to create collection: {e}")
            self.log_verbose(f"Detailed error: {str(e)}")
            raise

    # ── Helpers ──────────────────────────────────────────────────────────────────

    @property
    def verbose(self) -> bool:
        """Whether verbose logging is enabled in the active RAG configuration."""
        return get_config().verbose

    def log_verbose(self, message: str) -> None:
        """Log message only if verbose mode is enabled"""
        if self.verbose:
            self.get_logger().info(f"[VERBOSE] {message}")

    # ── Action callback ───────────────────────────────────────────────────────────

    def execute_callback(self, goal_handle):
        """Handle RAG query as an action.

        Flow:
          1. Vector search (fast, ~50-200ms)
          2. Streaming LLM call — sentences are accumulated into the full response.
          3. Action result carries the full answer text; the BT TTS node is the
             sole consumer responsible for playback.
        """
        self.log_verbose(f"Action goal received: prompt=\"{goal_handle.request.prompt}\"")

        result = ConversationManager.Result()

        config = get_config()
        if config.retrieval_mode == 'rag' and self.collection is None:
            self.log_verbose("Collection is None - knowledge base not initialized")
            result.success = False
            result.response = "Knowledge base not initialized. Please restart the node."
            goal_handle.abort()
            return result

        query = goal_handle.request.prompt.strip() if goal_handle.request.prompt else ""
        if not query:
            self.log_verbose("Empty query received")
            result.success = False
            result.response = "I didn't catch that. Could you repeat?"
            goal_handle.abort()
            return result

        self.log_verbose(f"Processing query: '{query}'")

        feedback_msg = ConversationManager.Feedback()

        try:
            # Stage 1: retrieval (vector search in "rag" mode, whole KB in "full_context" mode)
            feedback_msg.status = 'searching'
            goal_handle.publish_feedback(feedback_msg)
            self.log_verbose("Retrieving knowledge base context...")
            search_results = retrieve_documents(self.collection, query)

            # Stage 2: streaming LLM generation
            # Sentences are accumulated; the BT TTS node speaks the full response.
            feedback_msg.status = 'generating'
            goal_handle.publish_feedback(feedback_msg)
            self.log_verbose("Streaming response...")

            raw_out: List[str] = []
            yielded_sentences: List[str] = []

            for sentence in generate_response_stream(
                query, search_results, self.conversation_history, raw_out,
                visitor_count=goal_handle.request.visitor_count,
            ):
                yielded_sentences.append(sentence)
                self.log_verbose(f"Accumulated: '{sentence}'")

            # Derive the canonical answer text, intent, and confidence
            # from the full raw LLM buffer captured during streaming.
            raw = raw_out[0] if raw_out else ""

            response_text = extract_answer_from_raw(raw) if raw else ""
            if not response_text.strip():
                response_text = " ".join(yielded_sentences)

            intent, confidence = extract_intent_from_raw(raw) if raw else ("UNKNOWN", 0.0)
            self.log_verbose(f"Intent: {intent} (confidence={confidence:.2f})")

            # Apply sentence-level speed tag based on intent (e.g. \rspd=85\ for
            # technical answers). Word-level tags (*pau=N*) are already converted
            # inside extract_answer_from_raw().
            response_text = apply_speech_tags(response_text, intent)

            # Update conversation history
            self.conversation_history.append({'query': query, 'response': response_text})
            if len(self.conversation_history) > config.max_history_turns:
                self.log_verbose(f"Truncating history to {config.max_history_turns} turns")
                self.conversation_history = self.conversation_history[-config.max_history_turns:]

            self.log_verbose(f"Response: {response_text[:200]}")

            result.success = True
            result.response = response_text
            result.intent = intent
            result.confidence = confidence
            goal_handle.succeed()

        except Exception as e:
            self.get_logger().error(f"Query error: {e}")
            self.log_verbose(f"Detailed error in execute_callback: {str(e)}")
            result.success = False
            result.response = "Something went wrong. Please try again."
            goal_handle.abort()

        self.log_verbose("Action callback completed")
        return result

    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        self.log_verbose("Conversation history cleared")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    """Entry point for the conversation_manager ROS2 node.

    Initializes rclpy, instantiates the ConversationManagerNode, and spins
    until shutdown. The node starts in the UNCONFIGURED lifecycle state; the
    transition callbacks (driven by a lifecycle manager, not by this entry
    point) read the declared parameters and acquire/release resources as the
    node is brought up and torn down.
    """
    node = None
    try:
        # Ctrl+C raises KeyboardInterrupt here instead of going through rclpy's
        # signal handler, which shuts the context down first: every log line
        # and cleanup step after that failed with "Failed to publish log
        # message to rosout: publisher's context is invalid".
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
        node = ConversationManagerNode()
        # Wake every 0.2 s: Python only sees Ctrl+C between waits.
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        if node is not None:
            node.get_logger().info("Shutdown requested (Ctrl+C)...")
    except Exception as e:
        if node is not None:
            node.get_logger().error(f"Error: {e}")
        else:
            rclpy.logging.get_logger("conversation_manager").error(f"Error: {e}")
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
