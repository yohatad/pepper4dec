/* test_identity_gallery.cpp
 *
 * Unit tests for IdentityGallery, the layer that keeps a person's identity
 * when ByteTrack gives them a new track ID. Embeddings here are small
 * hand-made unit vectors, so every similarity is exact: no model, no camera,
 * no ROS.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "person_detection/identity_gallery.h"

using person_detection::IdentityGallery;
using person_detection::TrackObservation;

namespace
{

// Unit vector at `deg` degrees in a plane: the similarity of two of them is
// cos(difference), e.g. 0 and 20 deg -> 0.94, 0 and 90 deg -> 0.
std::vector<float> look(double deg)
{
  const double r = deg * M_PI / 180.0;
  return {static_cast<float>(std::cos(r)), static_cast<float>(std::sin(r)), 0.0f};
}

TrackObservation seen(int track, std::vector<float> embedding)
{
  return TrackObservation{track, std::move(embedding)};
}

TrackObservation seenNoEmbedding(int track)
{
  return TrackObservation{track, std::nullopt};
}

}  // namespace

TEST(IdentityGallery, ATrackKeepsItsIdentity) {
  IdentityGallery gallery;
  const int id = gallery.update(0.0, {seen(1, look(0))}).at(1);
  EXPECT_EQ(gallery.update(0.1, {seenNoEmbedding(1)}).at(1), id);
  EXPECT_EQ(gallery.update(0.2, {seen(1, look(5))}).at(1), id);
}

TEST(IdentityGallery, DifferentPeopleGetDifferentIdentities) {
  IdentityGallery gallery;
  auto ids = gallery.update(0.0, {seen(1, look(0)), seen(2, look(90))});
  EXPECT_NE(ids.at(1), ids.at(2));
  EXPECT_EQ(gallery.size(), 2u);
}

// The point of it all: out of view, back with a new track ID, same person.
TEST(IdentityGallery, APersonWhoComesBackGetsTheirIdentityBack) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  // Gone for 40 s (Pepper drove to the next exhibit), then a new track.
  EXPECT_EQ(gallery.update(40.0, {seen(7, look(10))}).at(7), visitor);
}

TEST(IdentityGallery, SomeoneElseIsNotTakenForTheVisitor) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  EXPECT_NE(gallery.update(5.0, {seen(2, look(60))}).at(2), visitor);
}

// Two people can never be one identity, however alike they look.
TEST(IdentityGallery, AnIdentityInViewCannotBeTakenByAnotherTrack) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  auto ids = gallery.update(1.0, {seen(1, look(0)), seen(2, look(2))});
  EXPECT_EQ(ids.at(1), visitor);
  EXPECT_NE(ids.at(2), visitor);
}

// Two remembered people who look alike: do not guess between them.
TEST(IdentityGallery, AnAmbiguousMatchGetsANewIdentity) {
  IdentityGallery gallery;
  auto first = gallery.update(0.0, {seen(1, look(0)), seen(2, look(30))});
  // 15 deg is equally close to both (cos 15 = 0.97 each): within the margin.
  const int id = gallery.update(5.0, {seen(3, look(15))}).at(3);
  EXPECT_NE(id, first.at(1));
  EXPECT_NE(id, first.at(2));
}

TEST(IdentityGallery, TwoNewTracksDoNotShareOneRememberedPerson) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  // Both resemble the visitor; the closer one (track 5, 3 deg) is them.
  auto ids = gallery.update(10.0, {seen(4, look(25)), seen(5, look(3))});
  EXPECT_EQ(ids.at(5), visitor);
  EXPECT_NE(ids.at(4), visitor);
}

TEST(IdentityGallery, APersonUnseenTooLongIsForgotten) {
  IdentityGallery::Params params;
  params.max_lost_sec = 60.0;
  IdentityGallery gallery(params);
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  EXPECT_NE(gallery.update(61.0, {seen(9, look(0))}).at(9), visitor);
  EXPECT_EQ(gallery.size(), 1u);  // the old one is gone, not just unmatched
}

TEST(IdentityGallery, ClearForgetsEveryone) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  gallery.clear();
  EXPECT_EQ(gallery.size(), 0u);
  EXPECT_NE(gallery.update(1.0, {seen(1, look(0))}).at(1), visitor);
}

// A track that appears without an embedding (crop too small, or occluded)
// gets a provisional identity; its first embedding can still reunite it with
// the person it really is.
TEST(IdentityGallery, AProvisionalIdentityJoinsTheRightPersonLater) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  const int provisional = gallery.update(30.0, {seenNoEmbedding(8)}).at(8);
  EXPECT_NE(provisional, visitor);
  EXPECT_EQ(gallery.update(30.5, {seen(8, look(4))}).at(8), visitor);
  EXPECT_EQ(gallery.size(), 1u);
}

// A person seen from several sides: each stored view can match.
TEST(IdentityGallery, EveryStoredViewCanMatch) {
  IdentityGallery gallery;
  const int visitor = gallery.update(0.0, {seen(1, look(0))}).at(1);
  gallery.update(2.0, {seen(1, look(40))});  // turned, 2 s later: stored too
  EXPECT_EQ(gallery.update(30.0, {seen(3, look(42))}).at(3), visitor);
}

TEST(IdentityGallery, EmbeddingsAreRequestedOnlyWhenTheyWouldBeUsed) {
  IdentityGallery gallery;  // store_interval_sec 1
  EXPECT_TRUE(gallery.wantsEmbedding(1, 0.0));  // unknown track
  gallery.update(0.0, {seen(1, look(0))});
  EXPECT_FALSE(gallery.wantsEmbedding(1, 0.5));
  EXPECT_TRUE(gallery.wantsEmbedding(1, 1.0));
  gallery.update(2.0, {seenNoEmbedding(2)});
  EXPECT_TRUE(gallery.wantsEmbedding(2, 2.1));  // provisional: always wanted
}
