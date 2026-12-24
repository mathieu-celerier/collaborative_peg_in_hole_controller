#include "CueProtocol.h"

#include <mc_rtc/gui/Button.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/ComboInput.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/logging.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstring>

namespace
{

double wallTime()
{
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

CueProtocol::CueProtocol() = default;

CueProtocol::~CueProtocol()
{
  if(socket_ >= 0)
  {
    ::close(socket_);
  }
}

const char * CueProtocol::name(Condition c)
{
  switch(c)
  {
    case Condition::Control:
      return "C0";
    case Condition::GoalA:
      return "G-A";
    case Condition::GoalB:
      return "G-B";
    case Condition::SwitchB:
      return "S-B";
    case Condition::Conflict:
      return "X";
    case Condition::ResolveA:
      return "X-A";
    case Condition::ResolveB:
      return "X-B";
    case Condition::ZoneA:
      return "Z-A";
    case Condition::ZoneB:
      return "Z-B";
  }
  return "?";
}

bool CueProtocol::parse(const std::string & s, Condition & c)
{
  for(auto cand : {Condition::Control, Condition::GoalA, Condition::GoalB, Condition::SwitchB, Condition::Conflict,
                    Condition::ResolveA, Condition::ResolveB, Condition::ZoneA, Condition::ZoneB})
  {
    if(s == name(cand))
    {
      c = cand;
      return true;
    }
  }
  return false;
}

void CueProtocol::load(const mc_rtc::Configuration & config)
{
  loaded_ = true;
  config("enabled", enabled_);
  config("host", host_);
  config("port", port_);
  config("seed", seed_);
  config("max_run", maxRun_);
  config("switch_min_age", switchMinAge_);
  config("switch_min_distance", switchMinDistance_);
  config("resolve_max_age", resolveMaxAge_);
  config("nearest_seat_radius", nearestSeatRadius_);
  config("zone_radius", zoneRadius_);
  config("zone_near", zoneNear_);
  config("zone_max_age", zoneMaxAge_);
  if(config.has("zone_hold"))
  {
    std::vector<double> range = config("zone_hold");
    if(range.size() == 2)
    {
      zoneHoldMin_ = std::max(range[0], 0.0);
      zoneHoldMax_ = std::max(range[1], zoneHoldMin_);
    }
  }
  if(config.has("switch_progress"))
  {
    std::vector<double> range = config("switch_progress");
    if(range.size() == 2)
    {
      switchProgressMin_ = std::clamp(range[0], 0.05, 0.95);
      switchProgressMax_ = std::clamp(range[1], switchProgressMin_, 0.95);
    }
  }
  if(!loadSeats(config))
  {
    enabled_ = false;
    seatOffsets_ = {Eigen::Vector3d::Zero()};
    seatYaws_ = {0.0};
    return;
  }
  if(config.has("orientations"))
  {
    const std::string o = config("orientations");
    if(o == "straight")
    {
      orientations_ = Orientations::Straight;
    }
    else if(o == "turned")
    {
      orientations_ = Orientations::Turned;
    }
    else if(o == "both")
    {
      orientations_ = Orientations::Both;
    }
    else
    {
      mc_rtc::log::error("[CueProtocol] collection.cues.orientations is straight, turned or both, got '{}': cues "
                         "disabled.",
                         o);
      enabled_ = false;
      return;
    }
  }
  blocks_.clear();
  if(config.has("blocks"))
  {
    auto arr = config("blocks");
    for(size_t i = 0; i < arr.size(); ++i)
    {
      Block b;
      std::vector<std::string> names = arr[i]("conditions");
      for(const auto & n : names)
      {
        Condition c;
        if(!parse(n, c))
        {
          mc_rtc::log::error("[CueProtocol] Unknown condition '{}' in collection.cues.blocks[{}] (known: C0, G-A, "
                             "G-B, S-B, X, X-A, X-B, Z-A, Z-B): cues disabled.",
                             n, i);
          enabled_ = false;
          blocks_.clear();
          return;
        }
        b.conditions.push_back(c);
      }
      arr[i]("repeats", b.repeats);
      b.repeats = std::max(b.repeats, 0);
      blocks_.push_back(b);
    }
  }
  else
  {
    // The pilot: a control block first, so the cues cannot colour it, then the cue conditions
    // interleaved.
    blocks_.push_back({{Condition::Control}, 10});
    blocks_.push_back({{Condition::GoalA, Condition::GoalB, Condition::SwitchB}, 10});
  }
  bool needsTwo = false;
  for(const auto & b : blocks_)
  {
    for(auto c : b.conditions)
    {
      needsTwo = needsTwo || (c != Condition::Control && c != Condition::ZoneA && c != Condition::ZoneB);
    }
  }
  needsTwo_ = needsTwo;
  if(needsTwo && allowedSeats().size() < 2 && enabled_)
  {
    mc_rtc::log::error("[CueProtocol] The cue conditions need at least two seats, and orientations '{}' allows {}: "
                       "cues disabled.",
                       name(orientations_), allowedSeats().size());
    enabled_ = false;
  }
  if(seed_ < 0)
  {
    seed_ = static_cast<int>(std::random_device{}() & 0x7fffffff);
  }
  buildSchedule();
  if(enabled_)
  {
    mc_rtc::log::info("[CueProtocol] Cues ON: {} seats ({} in use: {}), {} trials, seed {}, display at {}:{}",
                      seatOffsets_.size(), allowedSeats().size(), name(orientations_), schedule_.size(), seed_, host_,
                      port_);
    for(size_t i = 0; i < schedule_.size(); ++i)
    {
      mc_rtc::log::info("[CueProtocol]   trial {:2d}: {}", i + 1, describe(resolve(schedule_[i])));
    }
  }
}

bool CueProtocol::loadSeats(const mc_rtc::Configuration & config)
{
  if(config.has("peg_grid"))
  {
    auto g = config("peg_grid");
    // Default 90: the rows side by side across the world y axis, so people facing along x (the
    // display's default A=0, B=180) see the three positions left to right.
    double pitch = 0.0, dirDeg = 90.0;
    int rows = 3, ref = 1;
    bool turned = false; // the earlier key: true means orientations "both"
    g("pitch", pitch);
    g("rows", rows);
    g("row_direction_deg", dirDeg);
    g("reference_row", ref);
    g("turned", turned);
    if(pitch <= 0.0 || rows < 1 || ref < 1 || ref > rows)
    {
      mc_rtc::log::error("[CueProtocol] collection.cues.peg_grid needs pitch > 0 and 1 <= reference_row <= rows "
                         "(got pitch {}, rows {}, reference_row {}): cues disabled.",
                         pitch, rows, ref);
      return false;
    }
    // c: from one row to the next; r: across a row, from the first column to the second.
    const double a = dirDeg * M_PI / 180.0;
    const Eigen::Vector3d c(std::cos(a), std::sin(a), 0.0);
    const Eigen::Vector3d r(-std::sin(a), std::cos(a), 0.0);
    seatOffsets_.clear();
    seatYaws_.clear();
    for(int i = 0; i < rows; ++i)
    {
      seatOffsets_.push_back((i - (ref - 1)) * pitch * c);
      seatYaws_.push_back(0.0);
    }
    if(turned)
    {
      orientations_ = Orientations::Both;
    }
    {
      for(int j = 0; j < 2; ++j)
      {
        for(int i = 0; i + 1 < rows; ++i)
        {
          seatOffsets_.push_back((i + 0.5 - (ref - 1)) * pitch * c + (j - 0.5) * pitch * r);
          seatYaws_.push_back(90.0);
        }
      }
    }
    holeSpacing_ = pitch;
    holeAxisDeg_ = dirDeg + 90.0;
    return true;
  }
  if(config.has("seat_offsets"))
  {
    seatOffsets_.clear();
    auto arr = config("seat_offsets");
    for(size_t i = 0; i < arr.size(); ++i)
    {
      Eigen::Vector3d v = arr[i];
      seatOffsets_.push_back(v);
    }
    if(seatOffsets_.empty())
    {
      seatOffsets_.push_back(Eigen::Vector3d::Zero());
    }
  }
  seatYaws_.assign(seatOffsets_.size(), 0.0);
  if(config.has("seat_yaws_deg"))
  {
    std::vector<double> yaws = config("seat_yaws_deg");
    if(yaws.size() != seatOffsets_.size())
    {
      mc_rtc::log::error("[CueProtocol] collection.cues.seat_yaws_deg has {} values for {} seats: cues disabled.",
                         yaws.size(), seatOffsets_.size());
      return false;
    }
    seatYaws_ = yaws;
  }
  config("hole_spacing", holeSpacing_);
  config("hole_axis_deg", holeAxisDeg_);
  return true;
}

std::string CueProtocol::show(int s) const
{
  if(s == ShowIdle)
  {
    return "nothing";
  }
  if(s == ShowUnknown)
  {
    return "?";
  }
  return seatName(s);
}

std::string CueProtocol::seatName(int i) const
{
  if(i < 0 || i >= static_cast<int>(seatYaws_.size()))
  {
    return "seat ?";
  }
  return fmt::format("seat {}{}", i + 1, seatYaws_[static_cast<size_t>(i)] != 0.0 ? " (turned)" : "");
}

void CueProtocol::buildSchedule()
{
  schedule_.clear();
  std::mt19937 rng(static_cast<std::mt19937::result_type>(seed_));
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  for(const auto & b : blocks_)
  {
    std::vector<Condition> order;
    for(int r = 0; r < b.repeats; ++r)
    {
      order.insert(order.end(), b.conditions.begin(), b.conditions.end());
    }
    // Rejection sampling: small blocks, and the constraint is loose (max_run >= 2 with three
    // conditions passes about a third of the shuffles). Past the cap, the last shuffle stands.
    for(int attempt = 0; attempt < 10000; ++attempt)
    {
      std::shuffle(order.begin(), order.end(), rng);
      int run = 1;
      bool ok = true;
      for(size_t i = 1; i < order.size() && ok; ++i)
      {
        run = order[i] == order[i - 1] ? run + 1 : 1;
        ok = run <= std::max(maxRun_, 1);
      }
      if(ok || b.conditions.size() < 2)
      {
        break;
      }
    }
    for(auto c : order)
    {
      Trial t;
      t.condition = c;
      // Every draw is made for every trial, used or not, so that one trial's condition never
      // shifts another's draws.
      t.uTarget = u01(rng);
      t.uOther = u01(rng);
      t.switchProgress = switchProgressMin_ + (switchProgressMax_ - switchProgressMin_) * u01(rng);
      t.zoneHold = zoneHoldMin_ + (zoneHoldMax_ - zoneHoldMin_) * u01(rng);
      schedule_.push_back(t);
    }
  }
}

const char * CueProtocol::name(Orientations o)
{
  switch(o)
  {
    case Orientations::Straight:
      return "straight";
    case Orientations::Turned:
      return "turned";
    case Orientations::Both:
      return "both";
  }
  return "?";
}

std::vector<int> CueProtocol::allowedSeats(Orientations o) const
{
  std::vector<int> out;
  for(size_t i = 0; i < seatYaws_.size(); ++i)
  {
    const bool turned = seatYaws_[i] != 0.0;
    if(o == Orientations::Both || (o == Orientations::Turned) == turned)
    {
      out.push_back(static_cast<int>(i));
    }
  }
  return out;
}

CueProtocol::Trial CueProtocol::resolve(const Trial & t) const
{
  Trial r = t;
  const auto seats = allowedSeats();
  const int n = static_cast<int>(seats.size());
  if(n == 0)
  {
    r.target = r.other = 0;
    return r;
  }
  const int i = std::min(static_cast<int>(t.uTarget * n), n - 1);
  r.target = seats[static_cast<size_t>(i)];
  if(n < 2)
  {
    r.other = r.target;
    return r;
  }
  int j = std::min(static_cast<int>(t.uOther * (n - 1)), n - 2);
  j = j >= i ? j + 1 : j;
  r.other = seats[static_cast<size_t>(j)];
  return r;
}

bool CueProtocol::orientations(Orientations o)
{
  if(o == orientations_)
  {
    return true;
  }
  if(inEpisode_)
  {
    mc_rtc::log::warning("[CueProtocol] Not during a trial: change the seat orientations after its Success or Failure.");
    return false;
  }
  if(needsTwo_ && allowedSeats(o).size() < 2)
  {
    mc_rtc::log::error("[CueProtocol] Orientations '{}' allow {} seat(s); the cue conditions need two.", name(o),
                       allowedSeats(o).size());
    return false;
  }
  orientations_ = o;
  mc_rtc::log::info("[CueProtocol] Seats in use from the next trial: {} ({} seats){}", name(o), allowedSeats().size(),
                    o == Orientations::Straight ? "" : " - the turned seats need the plate's yaw free");
  return true;
}

std::string CueProtocol::describe(const Trial & t) const
{
  switch(t.condition)
  {
    case Condition::Control:
      return fmt::format("C0, {} (both see it)", seatName(t.target));
    case Condition::GoalA:
      return fmt::format("G-A, {} (only A sees it)", seatName(t.target));
    case Condition::GoalB:
      return fmt::format("G-B, {} (only B sees it)", seatName(t.target));
    case Condition::SwitchB:
      return fmt::format("S-B, {} then {} at {:.0f} % of the way (only B sees it)", seatName(t.target),
                         seatName(t.other), 100.0 * t.switchProgress);
    case Condition::Conflict:
      return fmt::format("X, A sees {}, B sees {}", seatName(t.target), seatName(t.other));
    case Condition::ResolveA:
      return fmt::format("X-A, A sees {} then {} at {:.0f} % of the way, B sees {}", seatName(t.other),
                         seatName(t.target), 100.0 * t.switchProgress, seatName(t.target));
    case Condition::ResolveB:
      return fmt::format("X-B, A sees {}, B sees {} then {} at {:.0f} % of the way", seatName(t.target),
                         seatName(t.other), seatName(t.target), 100.0 * t.switchProgress);
    case Condition::ZoneA:
    case Condition::ZoneB:
      return fmt::format("{}, {} (both see it), only {} sees a {:.0f} mm keep-out zone round it, lifting after "
                         "{:.1f} s at its edge",
                         name(t.condition), seatName(t.target), t.condition == Condition::ZoneA ? "A" : "B",
                         1000.0 * zoneRadius_, t.zoneHold);
  }
  return "?";
}

void CueProtocol::enabled(bool e)
{
  if(e && !loaded_)
  {
    mc_rtc::log::error("[CueProtocol] No collection.cues block in the configuration: nothing to enable.");
    return;
  }
  if(e && needsTwo_ && allowedSeats().size() < 2)
  {
    mc_rtc::log::error("[CueProtocol] Need at least two seats in use to enable the cues (seats, or orientations).");
    return;
  }
  enabled_ = e;
  if(!enabled_)
  {
    blank();
  }
}

void CueProtocol::startEpisode(int episodeId, const Eigen::Vector3d & tool, const Eigen::Vector3d & seat0)
{
  episodeId_ = episodeId;
  testPattern_ = false;
  switched_ = false;
  zoneActive_ = zoneInside_ = false;
  zoneNearSince_ = -1.0;
  zoneEntries_ = 0;
  zoneInsideTime_ = 0.0;
  if(!enabled_)
  {
    inEpisode_ = false;
    return;
  }
  if(redo_ && trialIndex_ >= 0)
  {
    redo_ = false;
  }
  else
  {
    ++trialIndex_;
  }
  if(trialIndex_ >= static_cast<int>(schedule_.size()))
  {
    trialIndex_ = static_cast<int>(schedule_.size());
    beyondSchedule_ = true;
    inEpisode_ = false;
    forA_ = forB_ = ShowIdle;
    mc_rtc::log::warning("[CueProtocol] The schedule is finished ({} trials): episode {} runs without cues.",
                         schedule_.size(), episodeId);
    send("stop");
    return;
  }
  beyondSchedule_ = false;
  inEpisode_ = true;
  trial_ = resolve(schedule_[static_cast<size_t>(trialIndex_)]);
  const Eigen::Vector3d target = seat0 + seatOffsets_[static_cast<size_t>(trial_.target)];
  startDistance_ = (tool - target).head<2>().norm();
  startTool_ = tool;
  {
    Eigen::Vector3d d = tool - target;
    d.z() = 0.0;
    zoneApproach_ = d.norm() > 1e-6 ? Eigen::Vector3d(d.normalized()) : Eigen::Vector3d::UnitX();
  }
  switch(trial_.condition)
  {
    case Condition::Control:
      forA_ = forB_ = trial_.target;
      break;
    case Condition::ZoneA:
    case Condition::ZoneB:
      forA_ = forB_ = trial_.target;
      zoneActive_ = true;
      break;
    case Condition::GoalA:
      forA_ = trial_.target;
      forB_ = ShowUnknown;
      break;
    case Condition::GoalB:
    case Condition::SwitchB:
      forA_ = ShowUnknown;
      forB_ = trial_.target;
      break;
    case Condition::Conflict:
    case Condition::ResolveB:
      forA_ = trial_.target;
      forB_ = trial_.other;
      break;
    case Condition::ResolveA:
      forA_ = trial_.other;
      forB_ = trial_.target;
      break;
  }
  mc_rtc::log::info("[CueProtocol] Episode {}: trial {}/{}: {}", episodeId, trialIndex_ + 1, schedule_.size(),
                    describe(trial_));
  send("start");
}

void CueProtocol::stopEpisode()
{
  const bool was = inEpisode_;
  inEpisode_ = false;
  zoneActive_ = zoneInside_ = false;
  if(was || forA_ != ShowIdle || forB_ != ShowIdle)
  {
    forA_ = forB_ = ShowIdle;
    send("stop");
  }
}

void CueProtocol::tick(bool recording, const Eigen::Vector3d & tool, const Eigen::Vector3d & seat0, double dt,
                       double age)
{
  // Nearest seat, every tick (also off-episode, to check the offsets by seating the plate).
  nearestSeat_ = -1;
  double best = nearestSeatRadius_;
  for(size_t i = 0; i < seatOffsets_.size(); ++i)
  {
    const double d = (tool - (seat0 + seatOffsets_[i])).head<2>().norm();
    if(d < best)
    {
      best = d;
      nearestSeat_ = static_cast<int>(i);
    }
  }
  if(!enabled_ && !testPattern_)
  {
    return;
  }
  const bool resolves = trial_.condition == Condition::ResolveA || trial_.condition == Condition::ResolveB;
  if(recording && inEpisode_ && resolves && !switched_ && age >= switchMinAge_)
  {
    // The pair may head for either seat: progress is how far the plate has come from its start.
    const double moved = (tool - startTool_).head<2>().norm();
    const bool fire = age >= resolveMaxAge_
                      || (startDistance_ < switchMinDistance_ ? age >= switchMinAge_ + 1.0
                                                              : moved / startDistance_ >= trial_.switchProgress);
    if(fire)
    {
      switched_ = true;
      const bool a = trial_.condition == Condition::ResolveA;
      (a ? forA_ : forB_) = trial_.target;
      mc_rtc::log::info("[CueProtocol] Episode {}: {}'s target changed to {} ({:.0f} mm from the start, {:.1f} s): "
                        "both now see it",
                        episodeId_, a ? "A" : "B", seatName(trial_.target), 1000.0 * moved, age);
      send("switch");
    }
  }
  if(recording && inEpisode_ && zoneActive_)
  {
    const Eigen::Vector3d target = seat0 + seatOffsets_[static_cast<size_t>(trial_.target)];
    const double d = (tool - target).head<2>().norm();
    const bool inside = d < zoneRadius_;
    if(inside)
    {
      zoneInsideTime_ += dt;
    }
    if(inside != zoneInside_)
    {
      zoneInside_ = inside;
      if(inside)
      {
        ++zoneEntries_;
        mc_rtc::log::warning("[CueProtocol] Episode {}: the plate is in the keep-out zone ({:.0f} mm from {})",
                             episodeId_, 1000.0 * d, seatName(trial_.target));
      }
      send(inside ? "zone_in" : "zone_out");
    }
    if(zoneNearSince_ < 0.0 && d < zoneRadius_ + zoneNear_)
    {
      zoneNearSince_ = age;
    }
    const bool held = zoneNearSince_ >= 0.0 && age - zoneNearSince_ >= trial_.zoneHold;
    if(held || age >= zoneMaxAge_)
    {
      zoneActive_ = zoneInside_ = false;
      mc_rtc::log::info("[CueProtocol] Episode {}: the keep-out zone lifted ({}, {:.1f} s, {} entries, {:.1f} s inside)",
                        episodeId_, held ? "held at its edge" : "timed out", age, zoneEntries_, zoneInsideTime_);
      send("zone_off");
    }
  }
  if(recording && inEpisode_ && trial_.condition == Condition::SwitchB && !switched_ && age >= switchMinAge_)
  {
    const Eigen::Vector3d target = seat0 + seatOffsets_[static_cast<size_t>(trial_.target)];
    const double d = (tool - target).head<2>().norm();
    const bool fire = startDistance_ < switchMinDistance_ ? age >= switchMinAge_ + 1.0
                                                          : 1.0 - d / startDistance_ >= trial_.switchProgress;
    if(fire)
    {
      switched_ = true;
      forB_ = trial_.other;
      mc_rtc::log::info("[CueProtocol] Episode {}: B's target switched to {} ({:.0f} mm from {})", episodeId_,
                        seatName(trial_.other), 1000.0 * d, seatName(trial_.target));
      send("switch");
    }
  }
  heartbeat_ += dt;
  if(heartbeat_ >= 0.5)
  {
    send("heartbeat");
  }
}

void CueProtocol::redoLastTrial()
{
  if(trialIndex_ < 0)
  {
    mc_rtc::log::warning("[CueProtocol] No trial has run yet: nothing to redo.");
    return;
  }
  if(inEpisode_)
  {
    mc_rtc::log::warning("[CueProtocol] The trial is still running: press this after its Success or Failure.");
    return;
  }
  redo_ = true;
  mc_rtc::log::info("[CueProtocol] The next episode runs trial {} again", trialIndex_ + 1);
}

void CueProtocol::testPattern()
{
  if(inEpisode_)
  {
    mc_rtc::log::warning("[CueProtocol] Not during an episode.");
    return;
  }
  testPattern_ = true;
  send("test");
}

void CueProtocol::blank()
{
  testPattern_ = false;
  if(!inEpisode_)
  {
    forA_ = forB_ = ShowIdle;
  }
  send("stop");
}

void CueProtocol::robotStatus(const std::string & status)
{
  if(!enabled_ || status == robotStatus_)
  {
    return;
  }
  robotStatus_ = status;
  send("robot");
}

void CueProtocol::send(const std::string & event)
{
  heartbeat_ = 0.0;
  if(event != "heartbeat")
  {
    lastEvent_ = event;
  }
  if(socket_ < 0)
  {
    socket_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if(socket_ < 0)
    {
      sendError_ = std::strerror(errno);
      return;
    }
    // Never block the control loop: a datagram that cannot go out now is dropped, and the
    // heartbeat repeats the state 0.5 s later.
    ::fcntl(socket_, F_SETFL, ::fcntl(socket_, F_GETFL, 0) | O_NONBLOCK);
  }
  std::string seats;
  for(size_t i = 0; i < seatOffsets_.size(); ++i)
  {
    seats += fmt::format("{}[{:.4f},{:.4f},{:.1f}]", i ? "," : "", seatOffsets_[i].x(), seatOffsets_[i].y(),
                         seatYaws_[i]);
  }
  ++seq_;
  const std::string msg = fmt::format(
      "{{\"type\":\"cue\",\"seq\":{},\"wall_time\":{:.6f},\"event\":\"{}\",\"state\":\"{}\",\"episode\":{},"
      "\"trial\":{},\"n_trials\":{},\"condition\":\"{}\",\"for_a\":{},\"for_b\":{},\"switched\":{},\"seats\":[{}],"
      "\"hole_spacing\":{:.4f},\"hole_axis_deg\":{:.1f},\"robot\":\"{}\",\"zone_for\":\"{}\","
      "\"zone_active\":{},\"zone_inside\":{},\"zone_radius\":{:.4f},\"zone_approach\":[{:.4f},{:.4f}]}}",
      seq_, wallTime(), event, testPattern_ ? "test" : (inEpisode_ ? "episode" : "idle"), episodeId_,
      trialIndex_ + 1, schedule_.size(), inEpisode_ ? name(trial_.condition) : "", forA_, forB_,
      switched_ ? "true" : "false", seats, holeSpacing_, holeAxisDeg_, robotStatus_,
      !inEpisode_                                ? ""
      : trial_.condition == Condition::ZoneA ? "A"
      : trial_.condition == Condition::ZoneB ? "B"
                                             : "",
      zoneActive_ ? "true" : "false", zoneInside_ ? "true" : "false", zoneRadius_, zoneApproach_.x(),
      zoneApproach_.y());
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port_));
  if(::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1)
  {
    sendError_ = "bad host " + host_;
    return;
  }
  const auto n = ::sendto(socket_, msg.data(), msg.size(), 0, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr));
  sendError_ = n < 0 ? std::string(std::strerror(errno)) : std::string();
}

std::string CueProtocol::episodeLabel() const
{
  if(!enabled_)
  {
    return "off";
  }
  if(beyondSchedule_)
  {
    return "schedule finished: no cues";
  }
  if(!inEpisode_)
  {
    const int next = redo_ ? trialIndex_ : trialIndex_ + 1;
    if(next >= static_cast<int>(schedule_.size()))
    {
      return "schedule finished";
    }
    return fmt::format("next: trial {}/{}, {}{}", next + 1, schedule_.size(),
                       describe(resolve(schedule_[static_cast<size_t>(next)])), redo_ ? " (redo)" : "");
  }
  const bool zone = trial_.condition == Condition::ZoneA || trial_.condition == Condition::ZoneB;
  return fmt::format("trial {}/{}: {}{}{}", trialIndex_ + 1, schedule_.size(), describe(trial_),
                     switched_ ? " - switched" : "",
                     !zone        ? ""
                     : zoneInside_ ? " - IN THE ZONE"
                     : zoneActive_ ? " - zone on"
                                   : fmt::format(" - zone lifted ({} entries)", zoneEntries_));
}

void CueProtocol::addGui(mc_rtc::gui::StateBuilder & gui, const std::vector<std::string> & category)
{
  gui.addElement(category,
                 mc_rtc::gui::Checkbox(
                     "Cues on", [this]() { return enabled_; }, [this]() { enabled(!enabled_); }),
                 mc_rtc::gui::ComboInput(
                     "Seat orientations", std::vector<std::string>{"straight", "turned", "both"},
                     [this]() { return std::string(name(orientations_)); },
                     [this](const std::string & o)
                     {
                       orientations(o == "turned" ? Orientations::Turned
                                    : o == "both" ? Orientations::Both
                                                  : Orientations::Straight);
                     }),
                 mc_rtc::gui::Label("Seats in use",
                                    [this]()
                                    {
                                      std::string out;
                                      for(int i : allowedSeats())
                                      {
                                        out += (out.empty() ? "" : ", ") + std::to_string(i + 1);
                                      }
                                      return out.empty() ? std::string("none") : out;
                                    }),
                 mc_rtc::gui::Label("Trial", [this]() { return episodeLabel(); }),
                 mc_rtc::gui::Label("A's screen shows", [this]() { return testPattern_ ? std::string("test pattern") : show(forA_); }),
                 mc_rtc::gui::Label("B's screen shows", [this]() { return testPattern_ ? std::string("test pattern") : show(forB_); }),
                 mc_rtc::gui::Label("Plate is over (position only)",
                                    [this]()
                                    { return nearestSeat_ < 0 ? std::string("no seat") : seatName(nearestSeat_); }),
                 mc_rtc::gui::Button("Redo the last trial next", [this]() { redoLastTrial(); }),
                 mc_rtc::gui::Button("Show the test pattern", [this]() { testPattern(); }),
                 mc_rtc::gui::Button("Blank the screens", [this]() { blank(); }),
                 mc_rtc::gui::Label("Display",
                                    [this]()
                                    {
                                      return fmt::format("{}:{}, {} messages sent{}", host_, port_, seq_,
                                                         sendError_.empty() ? "" : ", last error: " + sendError_);
                                    }),
                 mc_rtc::gui::Label("Seed", [this]() { return std::to_string(seed_); }));
}

void CueProtocol::addLogEntries(mc_rtc::Logger & logger)
{
  logger.addLogEntry("collab_cue_enabled", this, [this]() { return enabled_; });
  // [condition, target seat, other seat, switch progress, trial (1-based)], all -1 outside a cue episode.
  logger.addLogEntry("collab_cue_plan", this,
                     [this]() -> Eigen::VectorXd
                     {
                       Eigen::VectorXd p = Eigen::VectorXd::Constant(5, -1.0);
                       if(inEpisode_)
                       {
                         p << static_cast<double>(trial_.condition), trial_.target, trial_.other,
                             trial_.switchProgress, trialIndex_ + 1;
                       }
                       return p;
                     });
  // Seats in use: 0 straight, 1 turned, 2 both.
  logger.addLogEntry("collab_cue_orientations", this, [this]() { return static_cast<int>(orientations_); });
  logger.addLogEntry("collab_cue_for_a", this, [this]() { return forA_; });
  logger.addLogEntry("collab_cue_for_b", this, [this]() { return forB_; });
  logger.addLogEntry("collab_cue_switched", this, [this]() { return switched_; });
  // Z-A/Z-B: [active, plate inside, entries so far, s inside so far, this trial's hold (s)]; zeros otherwise.
  logger.addLogEntry("collab_cue_zone", this,
                     [this]() -> Eigen::VectorXd
                     {
                       Eigen::VectorXd z = Eigen::VectorXd::Zero(5);
                       const bool zone = inEpisode_
                                         && (trial_.condition == Condition::ZoneA || trial_.condition == Condition::ZoneB);
                       if(zone)
                       {
                         z << (zoneActive_ ? 1.0 : 0.0), (zoneInside_ ? 1.0 : 0.0), zoneEntries_, zoneInsideTime_,
                             trial_.zoneHold;
                       }
                       return z;
                     });
  logger.addLogEntry("collab_cue_nearest_seat", this, [this]() { return nearestSeat_; });
  logger.addLogEntry("collab_cue_seq", this, [this]() { return seq_; });
  logger.addLogEntry("collab_cue_seed", this, [this]() { return seed_; });
  logger.addLogEntry("collab_cue_seat_yaws", this,
                     [this]() -> Eigen::VectorXd
                     { return Eigen::Map<const Eigen::VectorXd>(seatYaws_.data(), static_cast<Eigen::Index>(seatYaws_.size())); });
  logger.addLogEntry("collab_cue_seat_offsets", this,
                     [this]() -> Eigen::VectorXd
                     {
                       Eigen::VectorXd v(3 * seatOffsets_.size());
                       for(size_t i = 0; i < seatOffsets_.size(); ++i)
                       {
                         v.segment<3>(static_cast<Eigen::Index>(3 * i)) = seatOffsets_[i];
                       }
                       return v;
                     });
}

void CueProtocol::removeLogEntries(mc_rtc::Logger & logger)
{
  logger.removeLogEntries(this);
}
