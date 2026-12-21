/* identity_gallery.h
 *
 * Gives tracked people an identity that outlives their ByteTrack track.
 *
 * ByteTrack matches detections by box overlap only, and drops a track after
 * track_buffer frames (about 1-3 s), so a person who leaves the camera's view
 * (Pepper drives off, turns to an exhibit, someone walks in front) comes back
 * with a new track ID. IdentityGallery sits on top of the tracker: each track
 * maps to an identity, and a new track whose appearance embedding (a person
 * re-identification network's output, L2-normalised) matches a person seen
 * recently gets that person's identity back instead of a new one.
 *
 * Embeddings are kept in memory only, and an identity not seen for
 * max_lost_sec is forgotten, embeddings and all; clear() forgets everyone (at
 * the end of a tour). Nothing here is written anywhere.
 *
 * Pure logic: no ROS, no model, no camera. Time is passed in (seconds).
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#pragma once

#include <cstddef>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

namespace person_detection
{

/// One tracked person in the current frame.
struct TrackObservation
{
  int track_id = -1;
  /// L2-normalised appearance embedding, when one was computed this frame.
  std::optional<std::vector<float>> embedding;
};

class IdentityGallery
{
public:
  struct Params
  {
    /// Cosine similarity at or above which a new track is the same person.
    float similarity_threshold = 0.80f;
    /// The best match must beat the second best by this much, or the new
    /// track gets a new identity (two similar-looking people: do not guess).
    float margin = 0.10f;
    /// An identity not seen for this long is forgotten (s).
    double max_lost_sec = 120.0;
    /// Embeddings kept per identity (oldest dropped first).
    std::size_t max_embeddings = 10;
    /// Minimum time between two stored embeddings of the same identity (s).
    double store_interval_sec = 1.0;
    /// A track not seen for this long releases its identity mapping (s).
    double track_forget_sec = 10.0;
  };

  IdentityGallery();
  explicit IdentityGallery(const Params & params);

  /**
   * @brief Map this frame's tracks to identities.
   * @param now Current time (s).
   * @param tracks The tracks seen in this frame.
   * @return track ID -> identity ID, for every track in @p tracks.
   */
  std::unordered_map<int, int> update(double now, const std::vector<TrackObservation> & tracks);

  /**
   * @brief Whether an embedding of @p track_id would be used if computed now:
   *        the track is new or still unresolved, or its identity is due for a
   *        fresh stored embedding. Lets the caller skip the network otherwise.
   */
  bool wantsEmbedding(int track_id, double now) const;

  /// Forget every identity and mapping (e.g. at the end of a tour).
  void clear();

  /// Number of identities currently remembered.
  std::size_t size() const {return identities_.size();}

  /// Cosine similarity of two L2-normalised vectors (their dot product).
  static float similarity(const std::vector<float> & a, const std::vector<float> & b);

private:
  struct Identity
  {
    int id = 0;
    std::deque<std::vector<float>> bank;
    double last_seen = 0.0;
    double last_stored = -1e9;
  };

  struct TrackLink
  {
    int identity_id = 0;
    double last_seen = 0.0;
  };

  Identity * find(int identity_id);
  const Identity * find(int identity_id) const;
  void store(Identity & identity, const std::vector<float> & embedding, double now);
  /// The best remembered identity for @p embedding among those not in
  /// @p excluded, if it clears the threshold and the margin.
  std::optional<int> bestMatch(
    const std::vector<float> & embedding, const std::vector<int> & excluded) const;
  void expire(double now);

  Params params_;
  std::vector<Identity> identities_;
  std::unordered_map<int, TrackLink> tracks_;
  int next_identity_id_ = 1;
};

}  // namespace person_detection
