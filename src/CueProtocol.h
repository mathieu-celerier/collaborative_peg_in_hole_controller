#pragma once

#include <mc_rtc/Configuration.h>
#include <mc_rtc/gui/StateBuilder.h>
#include <mc_rtc/log/Logger.h>

#include <Eigen/Core>

#include <random>
#include <string>
#include <vector>

/** Asymmetric-cue protocol (real data collection, `collection.cues`).
 *
 * Each person reads a screen standing behind their partner. Per episode, the screens tell one
 * partner (or both, or each something different) which of several identical seats to insert
 * into, so that part of the task can only be passed through the plate. See the learning repo's
 * doc/asymmetric-cue-pilot.md for the protocol.
 *
 * The controller owns the cues, not the display, so that what each person was shown is in the
 * session log on the controller's clock, sample by sample. The display (scripts/cue_display.py)
 * only draws what it is sent over UDP: one JSON datagram on every change, and a heartbeat
 * every 0.5 s so a restarted display catches up.
 *
 * The trial order is drawn once, at load, from `seed`: blocks of conditions, each condition
 * repeated `repeats` times, shuffled with no condition more than `max_run` times in a row.
 * Every trial's target seat, switch seat and switch point are drawn with it, so the whole
 * session is known in advance and printed in the controller's log.
 *
 * A seat is a position (an offset from the collection seat, world frame) and a heading: the
 * plate's turn about the vertical from the reference seat's, 0 or 90 deg on the peg grid. The
 * plate carries one pair of holes, so a seat is "these two pegs". `peg_grid` generates the
 * seats of a grid of `rows` rows of two pegs at a square `pitch`: one seat per row at 0 deg, then
 * one per pair of neighbouring rows in each column at 90 deg (3 + 4 on the 3 x 2 fixture).
 *
 * Which seats the trials may use is an operator's choice, `orientations` (config, or the Cues
 * tab between trials): straight (heading 0) only, turned only, or both. The turned seats need
 * the plate's yaw free; the heading is only told and logged here, the controller does not
 * check it. Each trial carries two uniform draws, mapped onto the allowed seats when it starts,
 * so changing the choice mid-session keeps the trial order and the seed's draws.
 *
 * Conditions (the integer is what collab_cue_condition logs):
 *  - 0 "C0":  both see the target (the 12-02 protocol: control).
 *  - 1 "G-A": only A sees the target; B sees "?".
 *  - 2 "G-B": only B sees the target; A sees "?".
 *  - 3 "S-B": as G-B, then B's target changes to another seat once the plate has covered
 *             `switch_progress` of its horizontal way to the first one.
 *  - 4 "X":   A and B see different seats (conflict; pilot only).
 */
class CueProtocol
{
public:
  enum class Condition : int
  {
    Control = 0,
    GoalA = 1,
    GoalB = 2,
    SwitchB = 3,
    Conflict = 4
  };
  /** What a screen shows, besides a seat index: nothing (between episodes), or "?". */
  static constexpr int ShowIdle = -2;
  static constexpr int ShowUnknown = -1;

  enum class Orientations : int
  {
    Straight = 0,
    Turned = 1,
    Both = 2
  };

  struct Trial
  {
    Condition condition = Condition::Control;
    int target = 0; // seat index, resolved from uTarget over the allowed seats
    int other = 0; // S-B: the seat B's target switches to; X: the seat B is shown (from uOther)
    double switchProgress = 0.5; // S-B: fraction of the start->target horizontal distance
    double uTarget = 0.0, uOther = 0.0; // the seed's draws, in [0, 1)
  };

  CueProtocol();
  ~CueProtocol();
  CueProtocol(const CueProtocol &) = delete;
  CueProtocol & operator=(const CueProtocol &) = delete;

  /** Reads `collection.cues`. Disables itself (with an error in the log) on a configuration it
   * cannot run, rather than throwing: the controller must still start for an ordinary session. */
  void load(const mc_rtc::Configuration & config);

  bool enabled() const { return enabled_; }
  void enabled(bool e);

  /** At Start episode: takes the next trial and sets both screens. `tool` and `seat0` are world
   * positions (the collection seat is seat 0; the other seats are offsets from it). */
  void startEpisode(int episodeId, const Eigen::Vector3d & tool, const Eigen::Vector3d & seat0);
  /** At Stop: blanks both screens. */
  void stopEpisode();
  /** Every tick: fires the S-B switch while recording, tracks the nearest seat, sends the
   * heartbeat. `age` is the time since the episode started. */
  void tick(bool recording, const Eigen::Vector3d & tool, const Eigen::Vector3d & seat0, double dt, double age);

  /** Which seats the trials may use. Refused during an episode, or if fewer than two seats
   * would be allowed while the schedule has cue conditions. Returns whether it was applied. */
  bool orientations(Orientations o);
  Orientations orientations() const { return orientations_; }
  static const char * name(Orientations o);
  /** The seats `orientations` allows, in index order. */
  std::vector<int> allowedSeats() const { return allowedSeats(orientations_); }
  std::vector<int> allowedSeats(Orientations o) const;
  /** A trial with its target and other seat mapped onto the allowed seats. */
  Trial resolve(const Trial & t) const;

  /** The next startEpisode() runs the last trial again (a mis-click, an aborted episode). */
  void redoLastTrial();
  /** Each screen shows every seat, numbered, and whose screen it is: to check the placement
   * and the orientation of the map before the session. Cleared by the next episode or blank(). */
  void testPattern();
  void blank();

  void addGui(mc_rtc::gui::StateBuilder & gui, const std::vector<std::string> & category);
  void addLogEntries(mc_rtc::Logger & logger);
  void removeLogEntries(mc_rtc::Logger & logger);

  /** One line for the Episode tab. */
  std::string episodeLabel() const;

  // For tests.
  const std::vector<Trial> & schedule() const { return schedule_; }
  int trialIndex() const { return trialIndex_; }
  int forA() const { return forA_; }
  int forB() const { return forB_; }
  bool switched() const { return switched_; }
  int nearestSeat() const { return nearestSeat_; }
  int sentCount() const { return seq_; }
  const std::vector<Eigen::Vector3d> & seatOffsets() const { return seatOffsets_; }
  const std::vector<double> & seatYaws() const { return seatYaws_; }
  /** "seat 4 (turned)": 1-based, as on the screens. */
  std::string seatName(int i) const;
  /** What a screen shows, in words: "nothing", "?", or the seat's name. */
  std::string show(int s) const;

  static const char * name(Condition c);
  static bool parse(const std::string & s, Condition & c);

private:
  void buildSchedule();
  void send(const std::string & event);
  std::string describe(const Trial & t) const;

  bool enabled_ = false;
  bool loaded_ = false;
  std::vector<Eigen::Vector3d> seatOffsets_ = {Eigen::Vector3d::Zero()};
  std::vector<double> seatYaws_ = {0.0}; // deg, from the reference seat's heading
  /** For the display: the distance between the plate's two holes, and the world direction (deg)
   * from one to the other at heading 0. 0 spacing: the screens draw circles, not peg pairs. */
  double holeSpacing_ = 0.0;
  double holeAxisDeg_ = 0.0;
  bool loadSeats(const mc_rtc::Configuration & config);
  Orientations orientations_ = Orientations::Straight;
  bool needsTwo_ = false; // the schedule has conditions that need two seats
  struct Block
  {
    std::vector<Condition> conditions;
    int repeats = 10;
  };
  std::vector<Block> blocks_;
  int maxRun_ = 2;
  double switchProgressMin_ = 0.3, switchProgressMax_ = 0.6;
  double switchMinAge_ = 1.0; // s
  /** Below this start-to-target distance the progress is meaningless: switch on age instead. */
  double switchMinDistance_ = 0.03; // m
  double nearestSeatRadius_ = 0.015; // m, horizontal
  int seed_ = -1;
  std::vector<Trial> schedule_;

  // This episode.
  int trialIndex_ = -1; // into schedule_; -1 before the first episode
  bool redo_ = false;
  bool inEpisode_ = false;
  bool beyondSchedule_ = false;
  int episodeId_ = 0;
  Trial trial_;
  double startDistance_ = 0.0;
  bool switched_ = false;
  int forA_ = ShowIdle; // the screen A reads (it stands behind B)
  int forB_ = ShowIdle;
  bool testPattern_ = false;
  int nearestSeat_ = -1;

  // UDP to the display.
  std::string host_ = "127.0.0.1";
  int port_ = 5700;
  int socket_ = -1;
  int seq_ = 0;
  double heartbeat_ = 0.0;
  std::string lastEvent_ = "idle";
  std::string sendError_;
};
