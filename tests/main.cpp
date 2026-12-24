#include "CollabPegInHoleController.h"

#include <mc_control/mc_global_controller.h>

#include <cmath>

int main(int argc, char * argv[])
{
  if(argc < 2)
  {
    mc_rtc::log::critical("Should provide a configuration file for mc_rtc");
    return 1;
  }
  mc_rtc::log::critical("LOADING {}", argv[1]);
  mc_control::MCGlobalController gc(argv[1]);

  const auto & mb = gc.robot().mb();
  const auto & mbc = gc.robot().mbc();
  const auto & rjo = gc.ref_joint_order();
  std::vector<double> initq;
  for(const auto & jn : rjo)
  {
    for(const auto & qi : mbc.q[static_cast<unsigned int>(mb.jointIndexByName(jn))])
    {
      initq.push_back(qi);
    }
  }

  std::vector<double> qEnc(initq.size(), 0);
  std::vector<double> alphaEnc(initq.size(), 0);
  // Joint torques are a real measurement on hardware and under mc_mujoco (both call
  // setJointTorques); feed them here too, otherwise tauIn stays empty in the log and the
  // ExternalForcesObserver - if its torque_source_type is a measurement - has no input.
  std::vector<double> tauMeas(initq.size(), 0);
  auto simulateSensors = [&]()
  {
    auto & robot = gc.robot();
    for(unsigned i = 0; i < robot.refJointOrder().size(); i++)
    {
      auto jIdx = robot.jointIndexInMBC(i);
      if(jIdx != -1)
      {
        auto jointIndex = static_cast<unsigned>(jIdx);
        qEnc[i] = robot.mbc().q[jointIndex][0];
        alphaEnc[i] = robot.mbc().alpha[jointIndex][0];
        const auto & tau = robot.mbc().jointTorque[jointIndex];
        tauMeas[i] = tau.empty() ? 0.0 : tau[0];
      }
    }
    gc.setEncoderValues(qEnc);
    gc.setEncoderVelocities(alphaEnc);
    gc.setJointTorques(tauMeas);
    if(gc.robot().hasBodySensor("FloatingBase"))
    {
      gc.setSensorPositions({{"FloatingBase", robot.posW().translation()}});
      gc.setSensorOrientations({{"FloatingBase", Eigen::Quaterniond{robot.posW().rotation()}}});
    }
  };

  gc.setEncoderValues(qEnc);
  gc.init(initq, gc.robot().module().default_attitude());
  gc.running = true;

  auto tick = [&](size_t n)
  {
    for(size_t i = 0; i < n; ++i)
    {
      simulateSensors();
      if(!gc.run())
      {
        return false;
      }
    }
    return true;
  };

  if(!tick(10))
  {
    return 1;
  }

  // Exercise the episode-recording path the operator drives from the GUI: two demonstrations
  // with opposite outcomes, plus a double "Start episode" that must close the running one
  // rather than abandon it. The logs it produces feed scripts/extract_episodes.py.
  auto & ctl = static_cast<CollabPegInHoleController &>(gc.controller());
  ctl.startEpisode();
  if(!tick(200))
  {
    return 1;
  }
  ctl.markEpisode("success");
  if(!tick(50))
  {
    return 1;
  }
  ctl.stopEpisode();
  if(!tick(20))
  {
    return 1;
  }
  ctl.startEpisode();
  if(!tick(100))
  {
    return 1;
  }
  ctl.markEpisode("failure");
  if(!tick(5)) // the outcome is sampled per tick: a mark needs at least one tick to reach the log
  {
    return 1;
  }
  ctl.startEpisode(); // double start: closes episode 2, opens episode 3
  if(!tick(150))
  {
    return 1;
  }
  ctl.markEpisode("success");
  ctl.stopEpisode();
  if(!tick(10))
  {
    return 1;
  }
  ctl.stopEpisode(); // no-op: nothing is recording

  // De-insertion: from Compliant, the plate must rise straight up by the configured height
  // (0.08 m by default), stay level, and the controller must home afterwards.
  ctl.requestState("Compliant");
  if(!tick(4000) || ctl.requestedState() != "Compliant")
  {
    mc_rtc::log::critical("Did not reach Compliant");
    return 1;
  }
  const auto & tool = gc.robot().frame("FT_sensor_wrench");
  const sva::PTransformd before = tool.position();
  ctl.requestDeinsert();
  for(int i = 0; i < 4000 && ctl.requestedState() == "Deinsert"; ++i)
  {
    if(!tick(1))
    {
      return 1;
    }
  }
  if(ctl.requestedState() != "Initial")
  {
    mc_rtc::log::critical("De-insert ended in '{}', expected Initial", ctl.requestedState());
    return 1;
  }
  // Read before homing has moved anything: the request for Initial is made on the lift's last tick.
  const sva::PTransformd after = tool.position();
  const Eigen::Vector3d rise = after.translation() - before.translation();
  const double tilt = Eigen::AngleAxisd(after.rotation() * before.rotation().transpose()).angle();
  mc_rtc::log::info("De-insert rise {:.4f} {:.4f} {:.4f} m, rotation {:.4f} rad", rise.x(), rise.y(), rise.z(), tilt);
  if(std::abs(rise.z() - 0.08) > 0.01 || rise.head<2>().norm() > 0.005 || tilt > 0.02)
  {
    mc_rtc::log::critical("De-insert did not lift straight up");
    return 1;
  }
  if(!tick(3000))
  {
    return 1;
  }

  // An abandoned lift returns to Compliant instead of homing.
  ctl.requestState("Compliant");
  if(!tick(4000))
  {
    return 1;
  }
  ctl.deinsertLimits(30.0, 1e-6);
  ctl.requestDeinsert();
  for(int i = 0; i < 4000 && ctl.requestedState() == "Deinsert"; ++i)
  {
    if(!tick(1))
    {
      return 1;
    }
  }
  if(ctl.requestedState() != "Compliant")
  {
    mc_rtc::log::critical("Abandoned de-insert ended in '{}', expected Compliant", ctl.requestedState());
    return 1;
  }
  if(!tick(500))
  {
    return 1;
  }

  // The GUI's "Start episode" also leaves Initial for Compliant (startEpisode() alone does not).
  ctl.requestState("Initial");
  if(!tick(4000) || ctl.requestedState() != "Initial")
  {
    mc_rtc::log::critical("Did not get back to Initial");
    return 1;
  }
  if(!ctl.gui()->handleRequest({"Collab", "Episode"}, "Start episode", mc_rtc::Configuration{}))
  {
    mc_rtc::log::critical("No 'Start episode' button in the GUI");
    return 1;
  }
  if(!tick(4000) || ctl.requestedState() != "Compliant" || !ctl.datastore().get<bool>("Recording"))
  {
    mc_rtc::log::critical("Start episode from Initial ended in '{}', expected a recording in Compliant",
                          ctl.requestedState());
    return 1;
  }
  ctl.stopEpisode();

  // Fixture alignment: from Compliant the plate is carried over the first training seat and
  // held there, level with the seat's orientation, then handed back.
  auto alignUntilSettled = [&]()
  {
    for(int i = 0; i < 30000 && ctl.requestedState() == "Align" && ctl.alignStatus().rfind("moving", 0) == 0; ++i)
    {
      if(!tick(1))
      {
        return false;
      }
    }
    return tick(500);
  };
  ctl.requestAlign();
  if(!tick(5) || ctl.requestedState() != "Align" || !alignUntilSettled())
  {
    mc_rtc::log::critical("Align from Compliant did not run (state '{}', status '{}')", ctl.requestedState(),
                          ctl.alignStatus());
    return 1;
  }
  {
    const sva::PTransformd hover = ctl.alignHoverPose();
    const sva::PTransformd now = tool.position();
    const double posErr = (now.translation() - hover.translation()).norm();
    const double rotErr = Eigen::AngleAxisd(now.rotation() * hover.rotation().transpose()).angle();
    const Eigen::Vector4d offset = ctl.alignOffset();
    mc_rtc::log::info("Align: status '{}', error {:.4f} m / {:.4f} rad, offset {:.4f} {:.4f} {:.4f} m {:.4f} rad",
                      ctl.alignStatus(), posErr, rotErr, offset(0), offset(1), offset(2), offset(3));
    if(posErr > 0.005 || rotErr > 0.02 || offset.head<2>().norm() > 0.005 || std::abs(offset(2) - 0.04) > 0.005
       || std::abs(offset(3)) > 0.02)
    {
      mc_rtc::log::critical("Align did not reach the hover pose");
      return 1;
    }
  }
  // Freeing the vertical over the seat: nothing pushes here, so the plate stays at the hover
  // height and that is the lowest point recorded; locking it again keeps that height.
  ctl.alignVerticalFree(true);
  if(!tick(1000) || !ctl.alignVerticalFree())
  {
    mc_rtc::log::critical("Free vertical did not engage (status '{}')", ctl.alignStatus());
    return 1;
  }
  {
    const double hoverZ = ctl.alignHoverPose().translation().z();
    mc_rtc::log::info("Align free vertical: lowest {:.4f} m, hover {:.4f} m, tool {:.4f} m", ctl.alignLowestZ(), hoverZ,
                      tool.position().translation().z());
    if(std::isnan(ctl.alignLowestZ()) || std::abs(ctl.alignLowestZ() - hoverZ) > 0.005)
    {
      mc_rtc::log::critical("Free vertical did not record the lowest height");
      return 1;
    }
  }
  ctl.alignVerticalFree(false);
  if(!tick(500) || ctl.alignVerticalFree()
     || (tool.position().translation() - ctl.alignHoverPose().translation()).norm() > 0.005)
  {
    mc_rtc::log::critical("Locking the vertical again did not hold the plate");
    return 1;
  }
  ctl.requestState("Compliant");
  if(!tick(500) || ctl.requestedState() != "Compliant" || ctl.alignStatus() != "idle")
  {
    mc_rtc::log::critical("Align did not hand back to Compliant");
    return 1;
  }

  // A blocked move goes back, and stops where it is if going back is blocked too.
  ctl.alignLimits(15.0, 1e-9);
  ctl.requestAlign();
  if(!tick(50) || ctl.alignStatus().rfind("stopped", 0) != 0)
  {
    mc_rtc::log::critical("Blocked align ended with status '{}', expected stopped", ctl.alignStatus());
    return 1;
  }
  ctl.alignLimits(15.0, 0.03);
  ctl.requestState("Compliant");
  if(!tick(500))
  {
    return 1;
  }

  // From Initial it goes through Compliant first.
  ctl.requestState("Initial");
  if(!tick(4000) || ctl.requestedState() != "Initial")
  {
    return 1;
  }
  ctl.requestAlign();
  if(!tick(4000) || ctl.requestedState() != "Align")
  {
    mc_rtc::log::critical("Align from Initial ended in '{}'", ctl.requestedState());
    return 1;
  }
  ctl.requestState("Compliant");
  if(!tick(500))
  {
    return 1;
  }

  // Randomised start: from Initial (homed), the plate is carried to home + the draw, held there,
  // and "Start episode" hands it back in Compliant with the draw still attached.
  ctl.requestState("Initial");
  if(!tick(4000) || ctl.requestedState() != "Initial")
  {
    return 1;
  }
  ctl.requestRandomStart();
  for(int i = 0; i < 30000 && (ctl.requestedState() != "Align" || ctl.alignStatus().rfind("at the random start", 0) != 0);
      ++i)
  {
    if(!tick(1))
    {
      return 1;
    }
  }
  if(!tick(500))
  {
    return 1;
  }
  {
    const Eigen::Vector4d off = ctl.startOffset();
    const Eigen::Vector3d goal = ctl.homeToolPose().translation() + off.tail<3>();
    const double err = (tool.position().translation() - goal).norm();
    mc_rtc::log::info("Random start: status '{}', offset {:.4f} {:.4f} {:.4f} m, error {:.4f} m", ctl.alignStatus(),
                      off(1), off(2), off(3), err);
    if(off(0) < 0.5 || ctl.alignStatus().rfind("at the random start", 0) != 0 || err > 0.005)
    {
      mc_rtc::log::critical("Random start did not reach its target");
      return 1;
    }
  }
  if(!ctl.gui()->handleRequest({"Collab", "Episode"}, "Start episode", mc_rtc::Configuration{}) || !tick(500)
     || ctl.requestedState() != "Compliant" || !ctl.datastore().get<bool>("Recording") || ctl.startOffset()(0) < 0.5)
  {
    mc_rtc::log::critical("Start episode from the random start ended in '{}'", ctl.requestedState());
    return 1;
  }
  // Test pulse, hands-off: the pulse alone frees the plate (it feeds the trigger), moves it
  // sideways, and the plate holds again afterwards.
  {
    // The real arm frees at 1.5 N; the shipped 5 N is above what a 6 N raised cosine reaches
    // through the trigger's low-pass, and a pulse that cannot free the plate does not move it.
    mc_rtc::Configuration thresholds;
    thresholds.add("enter", 1.5);
    thresholds.add("exit", 0.7);
    if(!ctl.gui()->handleRequest({"Collab", "Compliance"}, "Free above (wrench)", thresholds("enter"))
       || !ctl.gui()->handleRequest({"Collab", "Compliance"}, "Hold below (wrench)", thresholds("exit")))
    {
      mc_rtc::log::critical("Could not set the compliance thresholds from the GUI");
      return 1;
    }
    const int before = ctl.pulseCount();
    ctl.testPulse();
    if(!ctl.pulseActive() || ctl.pulseCount() != before + 1)
    {
      mc_rtc::log::critical("Test pulse did not start");
      return 1;
    }
    if(!tick(1500))
    {
      return 1;
    }
    mc_rtc::log::info("Test pulse moved the plate {:.1f} mm", 1000.0 * ctl.pulseLastMove());
    if(ctl.pulseActive() || std::isnan(ctl.pulseLastMove()) || ctl.pulseLastMove() < 0.001)
    {
      mc_rtc::log::critical("Test pulse did not move the plate");
      return 1;
    }
  }
  ctl.markEpisode("failure");
  ctl.stopEpisode();
  if(!tick(100))
  {
    return 1;
  }

  // The Episode tab alone: Go to start pose, Start, Success; with the lift ticked, the success
  // lifts the plate and carries it on to the next random start without another press.
  {
    const mc_rtc::Configuration none;
    ctl.deinsertLimits(30.0, 0.03); // the abort test above left it at 1 um
    auto press = [&](const std::string & name) { return ctl.gui()->handleRequest({"Collab", "Episode"}, name, none); };
    auto waitAtStart = [&]()
    {
      for(int i = 0; i < 30000; ++i)
      {
        if(ctl.requestedState() == "Align" && ctl.episodeStep().rfind("at the random start", 0) == 0)
        {
          return true;
        }
        if(!tick(1))
        {
          return false;
        }
      }
      return false;
    };
    if(!press("Go to start pose (hands off)") || !waitAtStart())
    {
      mc_rtc::log::critical("Episode tab: Go to start pose did not arrive ('{}')", ctl.episodeStep());
      return 1;
    }
    const Eigen::Vector4d first = ctl.startOffset();
    if((!ctl.deinsertOnSuccess() && !press("Lift off the pegs after a success")) || !press("Start episode") || !tick(300)
       || ctl.requestedState() != "Compliant" || !ctl.datastore().get<bool>("Recording"))
    {
      mc_rtc::log::critical("Episode tab: Start episode ended in '{}'", ctl.requestedState());
      return 1;
    }
    if(!press("Success (stop)") || ctl.datastore().get<bool>("Recording") || ctl.requestedState() != "Deinsert")
    {
      mc_rtc::log::critical("Episode tab: Success did not stop and lift ('{}')", ctl.requestedState());
      return 1;
    }
    mc_rtc::log::info("Episode tab after Success: '{}'", ctl.episodeStep());
    if(!waitAtStart() || (ctl.startOffset() - first).norm() < 1e-6)
    {
      mc_rtc::log::critical("Episode tab: no new start after the lift ('{}')", ctl.episodeStep());
      return 1;
    }
    mc_rtc::log::info("Episode tab: next start reached, '{}'", ctl.episodeStep());
    ctl.requestState("Compliant");
    if(!tick(500))
    {
      return 1;
    }
  }

  // Near-peg starts: not without a seat set this session; with one, the plate is held beside it
  // and above the tips, and an episode from there never plans a pulse. From a plate lying at the
  // seat the start is refused.
  {
    auto press = [&](const std::string & name, const mc_rtc::Configuration & c = {})
    { return ctl.gui()->handleRequest({"Collab", "Episode"}, name, c); };
    auto waitAt = [&](const std::string & what)
    {
      for(int i = 0; i < 30000; ++i)
      {
        if(ctl.requestedState() == "Align" && ctl.episodeStep().rfind("at the " + what, 0) == 0) { return true; }
        if(!tick(1)) { return false; }
      }
      return false;
    };
    mc_rtc::Configuration one;
    one.add("v", 1.0);
    const std::string go = "Go to start pose (hands off)";
    ctl.requestState("Initial");
    if(!tick(4000) || !press("Near-peg starts") || !press("Near-peg probability", one("v")) || !press(go)
       || !waitAt("random start") || ctl.nearPegStart())
    {
      mc_rtc::log::critical("Near-peg start without a set seat: '{}'", ctl.episodeStep());
      return 1;
    }
    ctl.requestState("Compliant");
    if(!tick(300)) { return 1; }
    ctl.setCollectionSeat();
    // The plate is at the seat itself: it has to be lifted first.
    if(!press(go) || !tick(50) || ctl.requestedState() != "Compliant")
    {
      mc_rtc::log::critical("Near-peg start accepted with the plate at the seat");
      return 1;
    }
    // The chain the operator uses: a success, the 80 mm lift, then the next (near-peg) start.
    if(!press("Start episode") || !tick(100) || !press("Success (stop)") || !waitAt("near-peg start"))
    {
      mc_rtc::log::critical("Near-peg start after the lift: '{}'", ctl.episodeStep());
      return 1;
    }
    const Eigen::Vector3d rel =
        ctl.realRobot().frame("FT_sensor_wrench").position().translation() - ctl.collectionSeat();
    const double beside = rel.head<2>().norm();
    mc_rtc::log::info("Near-peg start: {:.1f} mm beside, {:.1f} mm above the seat", 1000.0 * beside, 1000.0 * rel.z());
    if(beside < 0.017 || beside > 0.043 || rel.z() < 0.035 || rel.z() > 0.05 || !ctl.nearPegStart())
    {
      mc_rtc::log::critical("Near-peg start is not where it should be");
      return 1;
    }
    // Pulse probability 1, yet none planned for this episode.
    if(!press("Pulse disturbance") || !press("Pulse probability", one("v")) || !press("Start episode") || !tick(300)
       || ctl.pulsePlan()(0) > 0.5)
    {
      mc_rtc::log::critical("A near-peg episode planned a pulse");
      return 1;
    }
    if(!press("Pulse disturbance") || !press("Near-peg starts") || !press("Failure (stop)")) { return 1; }
  }

  // Position control of the compliant states: chosen on the Episode tab, applied at the next
  // entry into Compliant, and the whole Episode-tab flow (start pose, test pulse, success, lift, next start) still working.
  {
    auto press = [&](const std::string & name, const mc_rtc::Configuration & c = {})
    { return ctl.gui()->handleRequest({"Collab", "Episode"}, name, c); };
    mc_rtc::Configuration pos;
    pos.add("v", std::string("Position"));
    if(!press("Control mode", pos("v")) || ctl.compliantControlMode() != "Position"
       || ctl.datastore().get<std::string>("ControlMode") != "Torque")
    {
      mc_rtc::log::critical("Position mode: not selected, or applied before re-entering Compliant");
      return 1;
    }
    ctl.requestState("Initial");
    if(!tick(4000))
    {
      return 1;
    }
    ctl.requestState("Compliant");
    if(!tick(300) || ctl.datastore().get<std::string>("ControlMode") != "Position")
    {
      mc_rtc::log::critical("Position mode: Compliant entered in '{}'", ctl.datastore().get<std::string>("ControlMode"));
      return 1;
    }
    auto waitAtStart = [&]()
    {
      for(int i = 0; i < 30000; ++i)
      {
        if(ctl.requestedState() == "Align" && ctl.episodeStep().rfind("at the random start", 0) == 0) { return true; }
        if(!tick(1)) { return false; }
      }
      return false;
    };
    if(!press("Go to start pose (hands off)") || !waitAtStart() || !press("Start episode") || !tick(300))
    {
      mc_rtc::log::critical("Position mode: start pose / Start episode failed ('{}')", ctl.episodeStep());
      return 1;
    }
    ctl.testPulse();
    if(!tick(1500) || std::isnan(ctl.pulseLastMove()) || ctl.pulseLastMove() < 0.001)
    {
      mc_rtc::log::critical("Position mode: the test pulse did not move the plate");
      return 1;
    }
    mc_rtc::log::info("Position mode: test pulse moved the plate {:.1f} mm", 1000.0 * ctl.pulseLastMove());
    if(!press("Success (stop)") || !waitAtStart() || ctl.datastore().get<std::string>("ControlMode") != "Position")
    {
      mc_rtc::log::critical("Position mode: lift + next start failed ('{}')", ctl.episodeStep());
      return 1;
    }
    mc_rtc::log::info("Position mode: flow done, '{}'", ctl.episodeStep());
    ctl.requestState("Compliant");
    if(!tick(500))
    {
      return 1;
    }
  }

  // A push on the handle (8 N on the F/T sensor for 1.5 s, as person B would) must move the
  // plate in both modes. Headless, the encoders read the commanded joints, so the two modes
  // compute the same motion here; on the arm they differ by the position servo's tracking.
  {
    double moved[2] = {0.0, 0.0};
    const std::string modes[2] = {"Torque", "Position"};
    for(int m = 0; m < 2; ++m)
    {
      ctl.compliantControlMode(modes[m]);
      ctl.requestState("Initial");
      if(!tick(4000))
      {
        return 1;
      }
      ctl.requestState("Compliant");
      if(!tick(500) || ctl.datastore().get<std::string>("ControlMode") != modes[m])
      {
        return 1;
      }
      const Eigen::Vector3d before = ctl.realRobot().frame("FT_sensor_wrench").position().translation();
      for(int i = 0; i < 1500; ++i)
      {
        simulateSensors();
        gc.setWrenches({{"EEForceSensor", sva::ForceVecd(Eigen::Vector3d::Zero(), Eigen::Vector3d(8.0, 0.0, 0.0))}});
        if(!gc.run())
        {
          mc_rtc::log::critical("{} mode: the controller failed under the push", modes[m]);
          return 1;
        }
      }
      gc.setWrenches({{"EEForceSensor", sva::ForceVecd::Zero()}});
      moved[m] = (ctl.realRobot().frame("FT_sensor_wrench").position().translation() - before).norm();
      if(!tick(1000))
      {
        return 1;
      }
    }
    mc_rtc::log::info("8 N push for 1.5 s moved the plate {:.0f} mm in torque, {:.0f} mm in position control",
                      1000.0 * moved[0], 1000.0 * moved[1]);
    if(moved[0] < 0.01 || moved[1] < 0.01)
    {
      mc_rtc::log::critical("A push on the handle did not move the plate in one of the modes");
      return 1;
    }
    ctl.compliantControlMode("Torque");
  }

  // RosForceSensor joins its spinner thread in reset() only, not in its destructor: without this
  // the process aborts on exit.
  gc.reset({{gc.robot().name(), initq}});

  return 0;
}
