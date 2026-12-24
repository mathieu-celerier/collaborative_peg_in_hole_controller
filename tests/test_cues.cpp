// CueProtocol without a controller: the schedule, the screens per condition, the S-B switch,
// and the datagrams a display receives.

#include "CueProtocol.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#define CHECK(cond)                                                     \
  do                                                                    \
  {                                                                     \
    if(!(cond))                                                         \
    {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                     \
    }                                                                   \
  } while(0)

namespace
{

int openReceiver(int & port)
{
  int s = ::socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  CHECK(::bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
  socklen_t len = sizeof(addr);
  CHECK(::getsockname(s, reinterpret_cast<sockaddr *>(&addr), &len) == 0);
  port = ntohs(addr.sin_port);
  timeval tv{0, 200000};
  ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  return s;
}

std::string receiveLast(int s)
{
  std::string last;
  char buf[4096];
  for(;;)
  {
    const auto n = ::recv(s, buf, sizeof(buf), MSG_DONTWAIT);
    if(n <= 0)
    {
      break;
    }
    last.assign(buf, static_cast<size_t>(n));
  }
  return last;
}

mc_rtc::Configuration config(int port, const std::string & blocks)
{
  return mc_rtc::Configuration::fromYAMLData(
      "enabled: true\nhost: 127.0.0.1\nport: " + std::to_string(port)
      + "\nseed: 7\nmax_run: 2\nswitch_progress: [0.4, 0.4]\n"
        "seat_offsets: [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]\n"
      + blocks);
}

} // namespace

int main()
{
  using C = CueProtocol::Condition;
  int port = 0;
  const int rx = openReceiver(port);

  // --- Schedule: the default pilot, 10 C0 first, then 30 interleaved, run length <= 2 ---
  {
    CueProtocol cues;
    cues.load(config(port, ""));
    CHECK(cues.enabled());
    const auto & s = cues.schedule();
    CHECK(s.size() == 40);
    std::map<C, int> count;
    for(size_t i = 0; i < s.size(); ++i)
    {
      ++count[s[i].condition];
      if(i < 10)
      {
        CHECK(s[i].condition == C::Control);
      }
      if(i >= 12)
      {
        CHECK(!(s[i].condition == s[i - 1].condition && s[i].condition == s[i - 2].condition));
      }
      const auto r = cues.resolve(s[i]);
      CHECK(r.target >= 0 && r.target < 3);
      CHECK(r.other >= 0 && r.other < 3 && r.other != r.target);
    }
    CHECK(count[C::Control] == 10 && count[C::GoalA] == 10 && count[C::GoalB] == 10 && count[C::SwitchB] == 10);
    // The same seed gives the same session.
    CueProtocol again;
    again.load(config(port, ""));
    for(size_t i = 0; i < s.size(); ++i)
    {
      CHECK(again.schedule()[i].condition == s[i].condition && again.resolve(again.schedule()[i]).target == cues.resolve(s[i]).target);
    }
  }

  // --- X-A / X-B: a conflict that resolves to one seat ---
  {
    CueProtocol cues;
    cues.load(config(port, "blocks:\n  - {conditions: [X-A], repeats: 1}\n  - {conditions: [X-B], repeats: 1}\n"));
    const Eigen::Vector3d seat0(0.5, 0.0, 0.1);
    const double dt = 0.005;
    for(int k = 0; k < 2; ++k)
    {
      const bool a = k == 0;
      const auto t = cues.resolve(cues.schedule()[static_cast<size_t>(k)]);
      CHECK(t.condition == (a ? CueProtocol::Condition::ResolveA : CueProtocol::Condition::ResolveB));
      const Eigen::Vector3d target = seat0 + cues.seatOffsets()[static_cast<size_t>(t.target)];
      const Eigen::Vector3d start = target + Eigen::Vector3d(0.0, -0.2, 0.1);
      cues.startEpisode(10 + k, start, seat0);
      CHECK(cues.forA() != cues.forB() && cues.forA() >= 0 && cues.forB() >= 0);
      CHECK(cues.taskSeat() == t.target && cues.seatShownToA() == cues.forA());
      CHECK((a ? cues.forB() : cues.forA()) == t.target);
      CHECK((a ? cues.forA() : cues.forB()) == t.other);
      receiveLast(rx);
      // 30 % of the way, moving AWAY from the target: progress counts the distance moved.
      cues.tick(true, start + Eigen::Vector3d(0.0, -0.06, 0.0), seat0, dt, 1.5);
      CHECK(!cues.switched());
      cues.tick(true, start + Eigen::Vector3d(0.0, -0.081, 0.0), seat0, dt, 1.6);
      CHECK(cues.switched() && cues.forA() == t.target && cues.forB() == t.target);
      CHECK(receiveLast(rx).find("\"event\":\"switch\"") != std::string::npos);
      cues.stopEpisode();
      CHECK(cues.taskSeat() == -1 && cues.seatShownToA() == -1);
    }
  }
  // A stalled X-B still resolves after resolve_max_age.
  {
    CueProtocol cues;
    cues.load(config(port, "resolve_max_age: 4.0\nblocks:\n  - {conditions: [X-B], repeats: 1}\n"));
    const Eigen::Vector3d seat0(0.5, 0.0, 0.1);
    const auto t = cues.resolve(cues.schedule()[0]);
    const Eigen::Vector3d start = seat0 + cues.seatOffsets()[static_cast<size_t>(t.target)] + Eigen::Vector3d(0.0, -0.2, 0.1);
    cues.startEpisode(20, start, seat0);
    cues.tick(true, start, seat0, 0.005, 3.9);
    CHECK(!cues.switched());
    cues.tick(true, start, seat0, 0.005, 4.0);
    CHECK(cues.switched() && cues.forB() == t.target && cues.forA() == t.target);
    cues.stopEpisode();
  }

  // --- Z-A / Z-B: a shared target behind a keep-out zone only one of them sees ---
  {
    CueProtocol cues;
    cues.load(config(port, "zone_radius: 0.05\nzone_near: 0.03\nzone_hold: [1.0, 1.0]\nzone_max_age: 8.0\n"
                           "blocks:\n  - {conditions: [Z-A], repeats: 1}\n  - {conditions: [Z-B], repeats: 1}\n"));
    const Eigen::Vector3d seat0(0.5, 0.0, 0.1);
    const double dt = 0.005;
    for(int k = 0; k < 2; ++k)
    {
      const auto t = cues.resolve(cues.schedule()[static_cast<size_t>(k)]);
      CHECK(t.condition == (k == 0 ? C::ZoneA : C::ZoneB));
      const Eigen::Vector3d target = seat0 + cues.seatOffsets()[static_cast<size_t>(t.target)];
      const Eigen::Vector3d start = target + Eigen::Vector3d(-0.3, 0.0, 0.1);
      cues.startEpisode(30 + k, start, seat0);
      // Both see the target; the zone is on.
      CHECK(cues.forA() == t.target && cues.forB() == t.target && cues.zoneActive());
      const std::string msg = receiveLast(rx);
      CHECK(msg.find(std::string("\"zone_for\":\"") + (k == 0 ? "A" : "B") + "\"") != std::string::npos);
      CHECK(msg.find("\"zone_active\":true") != std::string::npos);
      // Far from it: nothing happens.
      cues.tick(true, target + Eigen::Vector3d(-0.2, 0.0, 0.0), seat0, dt, 1.0);
      CHECK(cues.zoneActive() && !cues.zoneInside());
      CHECK(cues.zoneSeat() == t.target && cues.zoneRadius() == 0.05);
      CHECK(cues.zoneShownToA() == (t.condition == C::ZoneA) && cues.seatShownToA() == t.target);
      // Into the zone: counted, and the display is told.
      cues.tick(true, target + Eigen::Vector3d(-0.04, 0.0, 0.0), seat0, dt, 2.0);
      CHECK(cues.zoneInside() && cues.zoneEntries() == 1);
      CHECK(receiveLast(rx).find("\"event\":\"zone_in\"") != std::string::npos);
      // Back to the edge (inside zone_near): held there for the hold time, it lifts.
      cues.tick(true, target + Eigen::Vector3d(-0.06, 0.0, 0.0), seat0, dt, 2.1);
      CHECK(cues.zoneActive() && !cues.zoneInside());
      cues.tick(true, target + Eigen::Vector3d(-0.06, 0.0, 0.0), seat0, dt, 2.9);
      CHECK(cues.zoneActive());
      cues.tick(true, target + Eigen::Vector3d(-0.06, 0.0, 0.0), seat0, dt, 3.0);
      CHECK(!cues.zoneActive() && cues.forA() == t.target && cues.forB() == t.target);
      CHECK(cues.zoneSeat() == -1 && !cues.zoneShownToA());
      CHECK(receiveLast(rx).find("\"event\":\"zone_off\"") != std::string::npos);
      // Lifted: going in is no longer an entry.
      cues.tick(true, target, seat0, dt, 3.5);
      CHECK(!cues.zoneInside() && cues.zoneEntries() == 1);
      cues.stopEpisode();
    }
    // Never brought to the edge: it lifts at zone_max_age.
    CueProtocol late;
    late.load(config(port, "zone_max_age: 5.0\nblocks:\n  - {conditions: [Z-B], repeats: 1}\n"));
    const auto t = late.resolve(late.schedule()[0]);
    const Eigen::Vector3d start = seat0 + late.seatOffsets()[static_cast<size_t>(t.target)] + Eigen::Vector3d(-0.3, 0.0, 0.1);
    late.startEpisode(40, start, seat0);
    late.tick(true, start, seat0, dt, 4.9);
    CHECK(late.zoneActive());
    late.tick(true, start, seat0, dt, 5.0);
    CHECK(!late.zoneActive());
    late.stopEpisode();
  }

  // --- Screens per condition, the switch, redo, end of schedule ---
  {
    CueProtocol cues;
    cues.load(config(port, "blocks:\n  - {conditions: [G-A], repeats: 1}\n  - {conditions: [G-B], repeats: 1}\n"
                           "  - {conditions: [S-B], repeats: 1}\n  - {conditions: [X], repeats: 1}\n"
                           "  - {conditions: [C0], repeats: 1}\n"));
    const Eigen::Vector3d seat0(0.5, 0.0, 0.1);
    receiveLast(rx);

    // G-A
    cues.startEpisode(1, seat0 + Eigen::Vector3d(0.0, -0.2, 0.1), seat0);
    const int tA = cues.resolve(cues.schedule()[0]).target;
    CHECK(cues.forA() == tA && cues.forB() == CueProtocol::ShowUnknown);
    std::string msg = receiveLast(rx);
    CHECK(msg.find("\"event\":\"start\"") != std::string::npos);
    CHECK(msg.find("\"condition\":\"G-A\"") != std::string::npos);
    CHECK(msg.find("\"for_a\":" + std::to_string(tA)) != std::string::npos);
    CHECK(msg.find("\"for_b\":-1") != std::string::npos);
    cues.stopEpisode();
    CHECK(cues.forA() == CueProtocol::ShowIdle && cues.forB() == CueProtocol::ShowIdle);
    CHECK(receiveLast(rx).find("\"event\":\"stop\"") != std::string::npos);

    // Redo: the next episode runs G-A again.
    cues.redoLastTrial();
    cues.startEpisode(2, seat0, seat0);
    CHECK(cues.trialIndex() == 0 && cues.forB() == CueProtocol::ShowUnknown);
    cues.stopEpisode();

    // G-B
    cues.startEpisode(3, seat0, seat0);
    CHECK(cues.forA() == CueProtocol::ShowUnknown && cues.forB() == cues.resolve(cues.schedule()[1]).target);
    cues.stopEpisode();

    // S-B: start 200 mm from the target, switch at 40 % of the way, not before 1 s.
    const auto sb = cues.resolve(cues.schedule()[2]);
    const Eigen::Vector3d target = seat0 + cues.seatOffsets()[static_cast<size_t>(sb.target)];
    const Eigen::Vector3d start = target + Eigen::Vector3d(0.0, -0.2, 0.1);
    cues.startEpisode(4, start, seat0);
    CHECK(cues.forB() == sb.target);
    CHECK(cues.taskSeat() == sb.target && cues.seatShownToA() == -1);
    double age = 0.0;
    const double dt = 0.005;
    // Already 50 % of the way at 0.5 s: too early.
    cues.tick(true, target + Eigen::Vector3d(0.0, -0.1, 0.1), seat0, dt, 0.5);
    CHECK(!cues.switched());
    // 30 % of the way after 1 s: not yet.
    cues.tick(true, target + Eigen::Vector3d(0.0, -0.14, 0.1), seat0, dt, 1.2);
    CHECK(!cues.switched());
    age = 1.3;
    cues.tick(true, target + Eigen::Vector3d(0.0, -0.119, 0.1), seat0, dt, age);
    CHECK(cues.switched() && cues.forB() == sb.other && cues.forA() == CueProtocol::ShowUnknown);
    // The task context follows B's new seat once switched.
    CHECK(cues.taskSeat() == sb.other && cues.seatShownToA() == -1);
    msg = receiveLast(rx);
    CHECK(msg.find("\"event\":\"switch\"") != std::string::npos);
    CHECK(msg.find("\"switched\":true") != std::string::npos);
    cues.stopEpisode();

    // X: each sees a different seat.
    cues.startEpisode(5, seat0, seat0);
    CHECK(cues.forA() == cues.resolve(cues.schedule()[3]).target && cues.forB() == cues.resolve(cues.schedule()[3]).other);
    CHECK(cues.forA() != cues.forB());
    cues.stopEpisode();

    // C0
    cues.startEpisode(6, seat0, seat0);
    CHECK(cues.forA() == cues.forB() && cues.forA() >= 0);
    cues.stopEpisode();

    // Past the schedule: no cues, screens blank.
    cues.startEpisode(7, seat0, seat0);
    CHECK(cues.forA() == CueProtocol::ShowIdle && cues.forB() == CueProtocol::ShowIdle);
    CHECK(cues.episodeLabel().find("finished") != std::string::npos);
    cues.stopEpisode();

    // Nearest seat.
    cues.tick(false, seat0 + Eigen::Vector3d(0.1, 0.005, 0.0), seat0, dt, 0.0);
    CHECK(cues.nearestSeat() == 1);
    cues.tick(false, seat0 + Eigen::Vector3d(0.05, 0.05, 0.0), seat0, dt, 0.0);
    CHECK(cues.nearestSeat() == -1);

    // Heartbeat every 0.5 s.
    receiveLast(rx);
    for(int i = 0; i < 110; ++i)
    {
      cues.tick(false, seat0, seat0, dt, 0.0);
    }
    CHECK(receiveLast(rx).find("\"event\":\"heartbeat\"") != std::string::npos);

    // The arm moving by itself: sent at once, once, and cleared.
    cues.robotStatus("lifting");
    std::string robot = receiveLast(rx);
    CHECK(robot.find("\"event\":\"robot\"") != std::string::npos);
    CHECK(robot.find("\"robot\":\"lifting\"") != std::string::npos);
    cues.robotStatus("lifting");
    CHECK(receiveLast(rx).empty());
    cues.robotStatus("");
    CHECK(receiveLast(rx).find("\"robot\":\"\"") != std::string::npos);
  }

  // --- The 3 x 2 peg grid: 3 straight seats, and 4 turned ones with `turned` ---
  {
    const std::string grid = "enabled: true\nhost: 127.0.0.1\nport: " + std::to_string(port)
                             + "\nseed: 3\npeg_grid: {pitch: 0.05, rows: 3, row_direction_deg: 0, reference_row: 2";
    using O = CueProtocol::Orientations;
    CueProtocol straight;
    straight.load(mc_rtc::Configuration::fromYAMLData(grid + "}\n"));
    CHECK(straight.enabled());
    // The grid always has all 7 seats; the default uses the straight ones only.
    CHECK(straight.seatOffsets().size() == 7);
    CHECK(straight.orientations() == O::Straight);
    CHECK((straight.allowedSeats() == std::vector<int>{0, 1, 2}));
    // Rows run along +x; the reference row (2) is the collection seat.
    CHECK(straight.seatOffsets()[0].isApprox(Eigen::Vector3d(-0.05, 0.0, 0.0)));
    CHECK(straight.seatOffsets()[1].norm() < 1e-12);
    CHECK(straight.seatOffsets()[2].isApprox(Eigen::Vector3d(0.05, 0.0, 0.0)));
    for(const auto & t : straight.schedule())
    {
      const auto r = straight.resolve(t);
      CHECK(r.target >= 0 && r.target < 3 && r.other >= 0 && r.other < 3 && r.other != r.target);
    }
    // Switched to turned between trials: same order, every target now turned.
    std::vector<C> order;
    for(const auto & t : straight.schedule())
    {
      order.push_back(t.condition);
    }
    CHECK(straight.orientations(O::Turned));
    CHECK((straight.allowedSeats() == std::vector<int>{3, 4, 5, 6}));
    for(size_t i = 0; i < straight.schedule().size(); ++i)
    {
      const auto r = straight.resolve(straight.schedule()[i]);
      CHECK(straight.schedule()[i].condition == order[i]);
      CHECK(r.target >= 3 && r.other >= 3 && r.other != r.target);
    }
    // Both: all 7 reachable over a long schedule; refused during a trial.
    CHECK(straight.orientations(O::Both));
    CHECK(straight.allowedSeats().size() == 7);
    straight.startEpisode(1, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    CHECK(!straight.orientations(O::Straight));
    CHECK(straight.orientations() == O::Both);
    straight.stopEpisode();
    CHECK(straight.orientations(O::Straight));

    // From the config.
    CueProtocol fromConfig;
    fromConfig.load(mc_rtc::Configuration::fromYAMLData(grid + "}\norientations: turned\n"));
    CHECK(fromConfig.enabled() && fromConfig.orientations() == O::Turned);
    CueProtocol badName;
    badName.load(mc_rtc::Configuration::fromYAMLData(grid + "}\norientations: sideways\n"));
    CHECK(!badName.enabled());

    CueProtocol turned;
    turned.load(mc_rtc::Configuration::fromYAMLData(grid + ", turned: true}\n"));
    CHECK(turned.seatOffsets().size() == 7);
    CHECK(turned.orientations() == O::Both);
    // Column 1 (y -0.025), rows 1-2: halfway between rows 1 and 2, i.e. x -0.025.
    CHECK(turned.seatOffsets()[3].isApprox(Eigen::Vector3d(-0.025, -0.025, 0.0)));
    CHECK(turned.seatOffsets()[6].isApprox(Eigen::Vector3d(0.025, 0.025, 0.0)));
    CHECK(turned.seatYaws()[2] == 0.0 && turned.seatYaws()[3] == 90.0 && turned.seatYaws()[6] == 90.0);
    CHECK(turned.seatName(4) == "seat 5 (turned)" && turned.seatName(0) == "seat 1");
    // Every turned seat is distinct from every straight one by position, so "plate is over" can tell them apart.
    for(size_t i = 0; i < 3; ++i)
    {
      for(size_t j = 3; j < 7; ++j)
      {
        CHECK((turned.seatOffsets()[i] - turned.seatOffsets()[j]).norm() > 0.03);
      }
    }
    receiveLast(rx);
    turned.testPattern();
    const std::string msg = receiveLast(rx);
    CHECK(msg.find("\"hole_spacing\":0.0500") != std::string::npos);
    CHECK(msg.find("\"hole_axis_deg\":90.0") != std::string::npos);
    CHECK(msg.find("[-0.0250,-0.0250,90.0]") != std::string::npos);

    CueProtocol bad;
    bad.load(mc_rtc::Configuration::fromYAMLData("enabled: true\npeg_grid: {pitch: 0.05, rows: 3, reference_row: 4}\n"));
    CHECK(!bad.enabled());
  }

  // --- A cue condition with one seat disables the cues instead of throwing ---
  {
    CueProtocol cues;
    cues.load(mc_rtc::Configuration::fromYAMLData("enabled: true\nseat_offsets: [[0, 0, 0]]\n"));
    CHECK(!cues.enabled());
  }

  ::close(rx);
  std::printf("test_cues: OK\n");
  return 0;
}
