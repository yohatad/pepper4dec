/* identity_gallery.cpp
 *
 * Implements IdentityGallery (see identity_gallery.h): track -> identity
 * mapping, re-identification of new tracks by appearance, and forgetting.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include "person_detection/identity_gallery.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace person_detection
{

IdentityGallery::IdentityGallery()
: IdentityGallery(Params{}) {}

IdentityGallery::IdentityGallery(const Params & params)
: params_(params) {}

float IdentityGallery::similarity(const std::vector<float> & a, const std::vector<float> & b)
{
  const std::size_t n = std::min(a.size(), b.size());
  float dot = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    dot += a[i] * b[i];
  }
  return dot;
}

IdentityGallery::Identity * IdentityGallery::find(int identity_id)
{
  for (auto & identity : identities_) {
    if (identity.id == identity_id) {return &identity;}
  }
  return nullptr;
}

const IdentityGallery::Identity * IdentityGallery::find(int identity_id) const
{
  for (const auto & identity : identities_) {
    if (identity.id == identity_id) {return &identity;}
  }
  return nullptr;
}

void IdentityGallery::store(Identity & identity, const std::vector<float> & embedding, double now)
{
  if (!identity.bank.empty() && now - identity.last_stored < params_.store_interval_sec) {
    return;
  }
  identity.bank.push_back(embedding);
  while (identity.bank.size() > params_.max_embeddings) {
    identity.bank.pop_front();
  }
  identity.last_stored = now;
}

std::optional<int> IdentityGallery::bestMatch(
  const std::vector<float> & embedding, const std::vector<int> & excluded) const
{
  int best_id = 0;
  float best = -std::numeric_limits<float>::infinity();
  float second = -std::numeric_limits<float>::infinity();
  for (const auto & identity : identities_) {
    if (identity.bank.empty() ||
      std::find(excluded.begin(), excluded.end(), identity.id) != excluded.end())
    {
      continue;
    }
    float score = -std::numeric_limits<float>::infinity();
    for (const auto & stored : identity.bank) {
      score = std::max(score, similarity(embedding, stored));
    }
    if (score > best) {
      second = best;
      best = score;
      best_id = identity.id;
    } else if (score > second) {
      second = score;
    }
  }
  if (best < params_.similarity_threshold) {return std::nullopt;}
  if (second > -std::numeric_limits<float>::infinity() && best - second < params_.margin) {
    return std::nullopt;
  }
  return best_id;
}

void IdentityGallery::expire(double now)
{
  identities_.erase(
    std::remove_if(
      identities_.begin(), identities_.end(), [&](const Identity & identity) {
        return now - identity.last_seen > params_.max_lost_sec;
      }),
    identities_.end());
  for (auto it = tracks_.begin(); it != tracks_.end(); ) {
    if (now - it->second.last_seen > params_.track_forget_sec || !find(it->second.identity_id)) {
      it = tracks_.erase(it);
    } else {
      ++it;
    }
  }
}

std::unordered_map<int, int> IdentityGallery::update(
  double now, const std::vector<TrackObservation> & tracks)
{
  expire(now);

  // Identities held by a track in this frame: no other track can be them.
  std::vector<int> present;
  std::vector<const TrackObservation *> fresh;
  for (const auto & track : tracks) {
    auto link = tracks_.find(track.track_id);
    if (link == tracks_.end()) {
      fresh.push_back(&track);
    } else {
      present.push_back(link->second.identity_id);
    }
  }

  // Known tracks. A track whose identity has no embedding yet (it appeared
  // without one) may turn out, at its first embedding, to be someone seen
  // before: it then takes that person's identity, and its own is dropped.
  for (const auto & track : tracks) {
    auto link = tracks_.find(track.track_id);
    if (link == tracks_.end()) {continue;}
    Identity * identity = find(link->second.identity_id);
    if (!identity) {continue;}
    link->second.last_seen = now;
    identity->last_seen = now;
    if (!track.embedding) {continue;}
    if (identity->bank.empty()) {
      const int own = identity->id;
      if (auto match = bestMatch(*track.embedding, present)) {
        Identity * earlier = find(*match);
        earlier->last_seen = now;
        store(*earlier, *track.embedding, now);
        link->second.identity_id = earlier->id;
        std::replace(present.begin(), present.end(), own, earlier->id);
        identities_.erase(
          std::remove_if(
            identities_.begin(), identities_.end(),
            [own](const Identity & i) {return i.id == own;}),
          identities_.end());
        continue;
      }
    }
    store(*identity, *track.embedding, now);
  }

  // New tracks: the most confident match is settled first, so two new
  // tracks cannot both take the same remembered person.
  while (!fresh.empty()) {
    std::size_t pick = 0;
    std::optional<int> pick_match;
    float pick_score = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      if (!fresh[i]->embedding) {continue;}
      auto match = bestMatch(*fresh[i]->embedding, present);
      if (!match) {continue;}
      float score = -std::numeric_limits<float>::infinity();
      for (const auto & stored : find(*match)->bank) {
        score = std::max(score, similarity(*fresh[i]->embedding, stored));
      }
      if (score > pick_score) {
        pick = i;
        pick_match = match;
        pick_score = score;
      }
    }

    const TrackObservation & track = *fresh[pick];
    Identity * identity = nullptr;
    if (pick_match) {
      identity = find(*pick_match);
    } else {
      identities_.push_back(Identity{});
      identity = &identities_.back();
      identity->id = next_identity_id_++;
    }
    identity->last_seen = now;
    if (track.embedding) {
      store(*identity, *track.embedding, now);
    }
    tracks_[track.track_id] = TrackLink{identity->id, now};
    present.push_back(identity->id);
    fresh.erase(fresh.begin() + static_cast<std::ptrdiff_t>(pick));
  }

  std::unordered_map<int, int> result;
  for (const auto & track : tracks) {
    result[track.track_id] = tracks_.at(track.track_id).identity_id;
  }
  return result;
}

bool IdentityGallery::wantsEmbedding(int track_id, double now) const
{
  auto link = tracks_.find(track_id);
  if (link == tracks_.end()) {return true;}
  const Identity * identity = find(link->second.identity_id);
  if (!identity || identity->bank.empty()) {return true;}
  return now - identity->last_stored >= params_.store_interval_sec;
}

void IdentityGallery::clear()
{
  identities_.clear();
  tracks_.clear();
}

}  // namespace person_detection
