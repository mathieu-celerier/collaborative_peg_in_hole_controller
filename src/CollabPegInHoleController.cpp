#include "CollabPegInHoleController.h"

// Only here, not in the header: onnxruntime's C++ API is a large include, and nothing in the
// controller's interface mentions it.
#include "OnnxBackend.h"

#include <mc_rbdyn/ForceSensor.h>
#include <mc_rtc/gui/Button.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/ComboInput.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/gui/NumberInput.h>
#include <mc_rtc/gui/Transform.h>
#include <mc_solver/DynamicsConstraint.h>

#include <RBDyn/FD.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <limits>

namespace
{
// Build a posture-target map {joint_1: [q1], ...} from a flat vector of joint angles.
std::map<std::string, std::vector<double>> makePostureMap(const std::vector<double> & q)
{
  std::map<std::string, std::vector<double>> target;
  for(size_t i = 0; i < q.size(); ++i)
  {
    target["joint_" + std::to_string(i + 1)] = {q[i]};
  }
  return target;
}

// Add a point mass at a body's centre of mass. RBDyn reads the body inertias on every dynamics
// call, so changing them after the robot is loaded reaches the QP and the observer alike.
void addPointMass(mc_rbdyn::Robot & robot, const std::string & body, double mass)
{
  auto & mb = robot.mb();
  const int bi = mb.bodyIndexByName(body);
  const sva::RBInertiad & inertia = mb.body(bi).inertia();
  const Eigen::Vector3d com =
      inertia.mass() > 0.0 ? Eigen::Vector3d(inertia.momentum() / inertia.mass()) : Eigen::Vector3d::Zero();
  const Eigen::Matrix3d comX = sva::vector3ToCrossMatrix(com);
  // A point mass at com, its rotational inertia taken about the body origin like the rest.
  const sva::RBInertiad added(mass, mass * com, -mass * comX * comX);
  mb.body(bi, rbd::Body(inertia + added, mb.body(bi).name()));
}
} // namespace

CollabPegInHoleController::CollabPegInHoleController(mc_rbdyn::RobotModulePtr rm,
                                                     double dt,
                                                     const mc_rtc::Configuration & config)
: mc_control::fsm::Controller(rm, dt, config, Backend::TVM)
{
  config_ = config;

  // Frames / sensor names, overridable per robot module.
  tool_frame = "FT_sensor_wrench";
  ft_sensor = "EEForceSensor";
  insertion_frame = "tool";
  std::vector<double> initial_posture = {0.0, 0.262, 3.14, -2.269, 0.0, 0.96, 1.57};
  if(config.has("compliant_control_mode"))
  {
    compliantControlMode(config("compliant_control_mode"));
  }
  if(config.has(robot().module().name))
  {
    auto rconfig = config(robot().module().name);
    rconfig("tool_frame", tool_frame);
    if(rconfig.has("compliant_control_mode"))
    {
      compliantControlMode(rconfig("compliant_control_mode"));
    }
    rconfig("ft_sensor", ft_sensor);
    rconfig("insertion_frame", insertion_frame);
    rconfig("initial_posture", initial_posture);
    rconfig("dual_force_enter", dualForceEnter_);
    rconfig("dual_force_exit", dualForceExit_);
    rconfig("ee_hold_stiffness", eeHoldStiffness_);
    rconfig("ee_hold_damping", eeHoldDamping_);
    rconfig("ee_free_damping", eeFreeDamping_);
    rconfig("ee_free_orientation_stiffness", eeFreeOrientationStiffness_);
    rconfig("ee_free_orientation_damping", eeFreeOrientationDamping_);
    rconfig("ee_orientation_compliant", eeOrientationCompliant_);
    rconfig("ee_free_yaw", eeFreeYaw_);
    rconfig("ee_up_vector_enabled", eeUpVectorEnabled_);
    rconfig("ee_orientation_weight", eeOrientationWeight_);
    rconfig("ee_up_vector_stiffness", eeUpVectorStiffness_);
    rconfig("ee_up_vector_weight", eeUpVectorWeight_);
    rconfig("ee_task_weight", eeTaskWeight_);
    rconfig("wrench_filter_time", wrenchFilterTime_);
    rconfig("trigger_averaging_window", triggerAveragingWindow_);
    rconfig("gain_transition_time", gainTransitionTime_);
    rconfig("trigger_source", triggerSource_);
    rconfig("residual_gain", residualGain_);
    rconfig("posture_compliant_damping", postureCompliantDamping_);
    rconfig("posture_compliant_stiffness", postureCompliantStiffness_);
    rconfig("initial_posture_stiffness", initialPostureStiffness_);
    rconfig("homing_duration", homingDuration_);
    rconfig("homing_posture_stiffness", homingPostureStiffness_);
    rconfig("vel_damper_m", m_);
    rconfig("vel_damper_lambda", lambda_);
    rconfig("max_external_torque_ratio", extTorqueRatio_);
    rconfig("external_torque_filter_hz", extTorqueFilterHz_);
    if(rconfig.has("joint_torque_correction"))
    {
      auto tconfig = rconfig("joint_torque_correction");
      tconfig("enabled", jointTorqueCorrection_);
      tconfig("scale", jointTorqueScale_);
      tconfig("offset", jointTorqueOffset_);
    }
    rconfig("extra_body_masses", extraBodyMasses_);
    rconfig("wrench_damping", wrenchDamping_);
    if(rconfig.has("residual_rezero"))
    {
      auto zconfig = rconfig("residual_rezero");
      zconfig("enabled", residualRezero_);
      zconfig("time_constant", residualRezeroTime_);
      zconfig("still_time", residualRezeroStillTime_);
      zconfig("still_velocity", residualRezeroStillVelocity_);
    }
    if(rconfig.has("deinsert"))
    {
      auto dconfig = rconfig("deinsert");
      dconfig("on_success", deinsertOnSuccess_);
      dconfig("height", deinsertHeight_);
      dconfig("duration", deinsertDuration_);
      dconfig("max_force", deinsertMaxForce_);
      dconfig("max_error", deinsertMaxError_);
      dconfig("home_after", deinsertHomeAfter_);
      dconfig("orientation_stiffness", deinsertOrientationStiffness_);
      dconfig("backoff_speed", deinsertBackoffSpeed_);
      deinsertDuration_ = std::max(0.5, deinsertDuration_);
    }
    if(rconfig.has("align"))
    {
      auto aconfig = rconfig("align");
      aconfig("hover", alignHover_);
      aconfig("speed", alignSpeed_);
      aconfig("min_duration", alignMinDuration_);
      aconfig("max_force", alignMaxForce_);
      aconfig("max_error", alignMaxError_);
      alignSpeed_ = std::max(0.005, alignSpeed_);
      alignMinDuration_ = std::max(0.5, alignMinDuration_);
      if(aconfig.has("targets"))
      {
        auto targets = aconfig("targets");
        for(size_t i = 0; i < targets.size(); ++i)
        {
          auto t = targets[i];
          AlignTarget target;
          target.name = t("name", fmt::format("target {}", i));
          target.position = t("position");
          const std::vector<double> q = t("orientation");
          if(q.size() != 4)
          {
            mc_rtc::log::error_and_throw("[CollabPegInHoleController] align.targets[{}].orientation needs 4 values "
                                         "(w x y z, as collab_tool_pose logs it), got {}",
                                         i, q.size());
          }
          target.rotation = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
          alignTargets_.push_back(target);
        }
      }
    }
    if(rconfig.has("gamepad"))
    {
      auto gconfig = rconfig("gamepad");
      gconfig("enabled", gamepadEnabled_);
      gconfig("in_sim", gamepadInSim_);
      if(gconfig.has("device"))
      {
        gamepad_.device(static_cast<std::string>(gconfig("device")));
      }
    }
    if(rconfig.has("collection"))
    {
      // Real data collection: the randomised start and the disturbance pulse. See the yaml.
      auto cconfig = rconfig("collection");
      cconfig("start_range", startRange_);
      cconfig("random_start", randomStart_);
      cconfig("next_start_after_lift", nextStartAfterLift_);
      startRange_ = startRange_.cwiseAbs().cwiseMin(0.15);
      if(cconfig.has("near_peg"))
      {
        auto nconfig = cconfig("near_peg");
        nconfig("enabled", nearPegEnabled_);
        nconfig("probability", nearPegProbability_);
        nconfig("trust_config_seat", nearPegTrustConfigSeat_);
        std::vector<double> range;
        auto readRange = [&](const std::string & key, double & lo, double & hi)
        {
          if(nconfig.has(key))
          {
            range = nconfig(key);
            if(range.size() == 2)
            {
              lo = range[0];
              hi = range[1];
            }
          }
        };
        readRange("radius", nearPegRadiusMin_, nearPegRadiusMax_);
        readRange("height", nearPegHeightMin_, nearPegHeightMax_);
      }
      nearPegProbability_ = std::clamp(nearPegProbability_, 0.0, 1.0);
      nearPegRadiusMin_ = std::clamp(nearPegRadiusMin_, 0.0, 0.08);
      nearPegRadiusMax_ = std::clamp(nearPegRadiusMax_, nearPegRadiusMin_, 0.08);
      // Never low enough to reach the peg tips, whatever the file says.
      nearPegHeightMin_ = std::clamp(nearPegHeightMin_, nearPegMinHeight_, 0.15);
      nearPegHeightMax_ = std::clamp(nearPegHeightMax_, nearPegHeightMin_, 0.15);
      if(cconfig.has("seat"))
      {
        collectionSeat_ = cconfig("seat");
        haveCollectionSeat_ = true;
      }
      if(cconfig.has("cues"))
      {
        cues_.load(cconfig("cues"));
      }
      if(cconfig.has("pulse"))
      {
        auto pconfig = cconfig("pulse");
        pconfig("enabled", pulseEnabled_);
        pconfig("probability", pulseProbability_);
        std::vector<double> range;
        if(pconfig.has("force"))
        {
          range = pconfig("force");
          if(range.size() == 2)
          {
            pulseForceMin_ = range[0];
            pulseForceMax_ = range[1];
          }
        }
        if(pconfig.has("duration"))
        {
          range = pconfig("duration");
          if(range.size() == 2)
          {
            pulseDurationMin_ = range[0];
            pulseDurationMax_ = range[1];
          }
        }
        pconfig("spread_deg", pulseSpreadDeg_);
        pconfig("trigger_height", pulseTriggerHeight_);
        pconfig("trigger_radius", pulseTriggerRadius_);
        pconfig("min_age", pulseMinAge_);
        pconfig("seed", pulseSeed_);
      }
      // Hard caps, whatever the file says: this force acts on a plate two people are holding.
      pulseProbability_ = std::clamp(pulseProbability_, 0.0, 1.0);
      pulseForceMin_ = std::clamp(pulseForceMin_, 0.0, 15.0);
      pulseForceMax_ = std::clamp(pulseForceMax_, pulseForceMin_, 15.0);
      pulseDurationMin_ = std::clamp(pulseDurationMin_, 0.05, 1.0);
      pulseDurationMax_ = std::clamp(pulseDurationMax_, pulseDurationMin_, 1.0);
      pulseSpreadDeg_ = std::clamp(pulseSpreadDeg_, 0.0, 180.0);
    }
  }
  residualBias_ = Eigen::VectorXd::Zero(robot().mb().nrDof());
  if(!haveCollectionSeat_ && !alignTargets_.empty())
  {
    // The first align target is the real fixture as last recorded; "Set seat here" refines it.
    collectionSeat_ = alignTargets_.front().position;
    haveCollectionSeat_ = true;
  }
  if(pulseSeed_ < 0)
  {
    pulseSeed_ = static_cast<int>(std::random_device{}() & 0x7fffffff);
  }
  pulseRng_.seed(static_cast<std::mt19937::result_type>(pulseSeed_));
  if(pulseEnabled_)
  {
    mc_rtc::log::info("[CollabPegInHoleController] Collection pulse ON: p {:.2f}, {:.1f}-{:.1f} N, {:.2f}-{:.2f} s, "
                      "below {:.0f} mm within {:.0f} mm of the seat, seed {}",
                      pulseProbability_, pulseForceMin_, pulseForceMax_, pulseDurationMin_, pulseDurationMax_,
                      1000.0 * pulseTriggerHeight_, 1000.0 * pulseTriggerRadius_, pulseSeed_);
  }
  for(const auto & [body, mass] : extraBodyMasses_)
  {
    if(!robot().hasBody(body))
    {
      mc_rtc::log::warning("[CollabPegInHoleController] extra_body_masses: no body '{}' on robot '{}', ignored", body,
                           robot().name());
      continue;
    }
    // All three copies: the QP plans with robot(), the observer computes gravity on realRobot().
    addPointMass(robot(), body, mass);
    addPointMass(realRobot(), body, mass);
    addPointMass(outputRobot(), body, mass);
    mc_rtc::log::info("[CollabPegInHoleController] Added {:.3f} kg to '{}' (now {:.3f} kg)", mass, body,
                      robot().mb().body(robot().bodyIndexByName(body)).inertia().mass());
  }
  const std::size_t nJoints = robot().refJointOrder().size();
  if(jointTorqueScale_.empty())
  {
    jointTorqueScale_.assign(nJoints, 1.0);
  }
  if(jointTorqueOffset_.empty())
  {
    jointTorqueOffset_.assign(nJoints, 0.0);
  }
  if(jointTorqueScale_.size() != nJoints || jointTorqueOffset_.size() != nJoints)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] joint_torque_correction needs {} scales and offsets (got {} and "
                         "{}), disabled",
                         nJoints, jointTorqueScale_.size(), jointTorqueOffset_.size());
    jointTorqueCorrection_ = false;
    jointTorqueScale_.assign(nJoints, 1.0);
    jointTorqueOffset_.assign(nJoints, 0.0);
  }
  else if(jointTorqueCorrection_)
  {
    mc_rtc::log::info("[CollabPegInHoleController] Joint torque correction on: scale {}, offset {}", jointTorqueScale_,
                      jointTorqueOffset_);
  }
  postureHome = makePostureMap(initial_posture);
  mc_rtc::log::info("[CollabPegInHoleController] tool_frame={}, ft_sensor={}, insertion_frame={}", tool_frame,
                    ft_sensor, insertion_frame);

  // Diagnostics: surface configuration / hardware mismatches at load time so a
  // silently non-working dual compliance is easy to spot.
  if(!robot().hasForceSensor(ft_sensor))
  {
    std::string available;
    for(const auto & fs : robot().forceSensors())
    {
      available += " " + fs.name();
    }
    mc_rtc::log::warning("[CollabPegInHoleController] F/T sensor '{}' not found on robot '{}' - dual compliance will "
                         "be disabled. Available force sensors:{}",
                         ft_sensor, robot().name(), available.empty() ? " <none>" : available);
  }
  if(!robot().hasFrame(tool_frame))
  {
    mc_rtc::log::warning("[CollabPegInHoleController] tool_frame '{}' not found on robot '{}'", tool_frame,
                         robot().name());
  }
  if(!robot().hasFrame(insertion_frame))
  {
    mc_rtc::log::warning("[CollabPegInHoleController] insertion_frame '{}' not found on robot '{}'", insertion_frame,
                         robot().name());
  }
  if(triggerSource_ != "external" && triggerSource_ != "ft")
  {
    mc_rtc::log::warning("[CollabPegInHoleController] unknown trigger_source '{}' (expected 'external' or 'ft'), "
                         "falling back to 'external'",
                         triggerSource_);
    triggerSource_ = "external";
  }
  mc_rtc::log::info("[CollabPegInHoleController] dual-compliance trigger_source={}", triggerSource_);

  // Jacobian at the tool frame, used to map the estimator's external joint torques back to a
  // task-space wrench. Built once: the kinematic structure never changes. Needs a body (not
  // just a frame), so guard rather than let RBDyn throw.
  if(robot().hasBody(tool_frame))
  {
    extWrenchJac_ = std::make_unique<rbd::Jacobian>(robot().mb(), tool_frame);
  }
  else
  {
    mc_rtc::log::warning("[CollabPegInHoleController] tool_frame '{}' is not a body: cannot reconstruct the external "
                         "wrench, dual compliance will fall back to the F/T sensor.",
                         tool_frame);
    triggerSource_ = "ft";
  }

  // Per-dof bound used to saturate the estimator's external torque before it reaches the QP
  // (see conditionExternalTorques()). tl()/tu() are indexed by joint, each entry sized by that
  // joint's dof, so walk them in dof order to line the vector up with externalTorques().
  {
    const auto & mb = robot().mb();
    const auto & tl = robot().tl();
    const auto & tu = robot().tu();
    extTorqueLimit_ = Eigen::VectorXd::Constant(mb.nrDof(), std::numeric_limits<double>::infinity());
    int dof = 0;
    for(std::size_t j = 0; j < mb.joints().size(); ++j)
    {
      const int jdof = mb.joint(static_cast<int>(j)).dof();
      for(int k = 0; k < jdof; ++k, ++dof)
      {
        const double lo = (j < tl.size() && static_cast<std::size_t>(k) < tl[j].size())
                              ? std::abs(tl[j][static_cast<std::size_t>(k)])
                              : std::numeric_limits<double>::infinity();
        const double hi = (j < tu.size() && static_cast<std::size_t>(k) < tu[j].size())
                              ? std::abs(tu[j][static_cast<std::size_t>(k)])
                              : std::numeric_limits<double>::infinity();
        extTorqueLimit_(dof) = std::min(lo, hi);
      }
    }
    std::string limits;
    for(int i = 0; i < dof; ++i)
    {
      limits += (i ? ", " : "") + fmt::format("{:.1f}", extTorqueLimit_(i));
    }
    mc_rtc::log::info("[CollabPegInHoleController] External-torque saturation at {:.0f}% of the joint torque limits "
                      "[{}] N.m. Set max_external_torque_ratio <= 0 to disable.",
                      100.0 * extTorqueRatio_, limits);
  }

  // --- Behaviour-cloned partner, off unless configured ---
  if(config.has("policy"))
  {
    auto pconfig = config("policy");
    policyEnabled_ = pconfig("enabled", false);
    pconfig("path", policyPath_);
    pconfig("body", policyBody_);
    pconfig("point", policyPoint_);
    pconfig("decimation", policyDecimation_);
    if(pconfig.has("peg_target"))
    {
      pegTarget_ = pconfig("peg_target");
      havePegTarget_ = true;
    }
    // The intent path's impedance: the gains of the partner being replaced. Read whether or
    // not the policy turns out to need them, so a mismatch is reported below rather than
    // silently producing a zero-stiffness partner, which is not a soft partner but an absent
    // one.
    pconfig("stiffness", policyStiffness_);
    pconfig("damping", policyDamping_);
    pconfig("max_force", policyMaxForce_);
    // Default to the contact itself: a partner aims through the point it pushes, and only a
    // configuration that deliberately separates them says otherwise.
    policyRefBody_ = policyBody_;
    policyRefPoint_ = policyPoint_;
    pconfig("reference_body", policyRefBody_);
    pconfig("reference_point", policyRefPoint_);
    pconfig("velocity_filter", policyVelocityFilter_);
    pconfig("max_intent_speed", policyMaxIntentSpeed_);
    pconfig("intent_filter_tau", policyIntentFilterTau_);
    pconfig("relative_intent", policyRelativeIntent_);
    pconfig("log_observation", logPolicyObservation_);
    pconfig("partner_context", policyPartnerContext_);
    pconfig("own_force_context", policyOwnForceContext_);
    pconfig("probe_context", policyProbeContext_);
    pconfig("task_context", policyTaskContext_);
    pconfig("task_context_view", taskContextView_);
    if(taskContextView_ != "plan" && taskContextView_ != "A")
    {
      mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.task_context_view must be \"plan\" or \"A\", "
                                   "got \"{}\"", taskContextView_);
    }
    pconfig("task_velocity_tau", taskVelocityTau_);
    if(pconfig.has("context_estimator"))
    {
      // Must match the dataset the policy was trained on (replace_partner_context.py writes it
      // into each episode's attributes); check_context_agreement.py --fvar/--tau-fit checks it.
      auto e = pconfig("context_estimator");
      std::string fvar = "lag";
      e("fvar", fvar);
      e("tau_fit", ctxTauFit_);
      if((fvar != "lag" && fvar != "win") || ctxTauFit_ <= 0.0)
      {
        mc_rtc::log::error_and_throw<std::runtime_error>(
            "[CollabPegInHole] policy context_estimator needs fvar lag|win and tau_fit > 0, got {} and {}", fvar,
            ctxTauFit_);
      }
      ctxFVarWindow_ = fvar == "win";
      mc_rtc::log::info("[CollabPegInHole] partner context estimator: f_var {}, fit {:.2f} s", fvar, ctxTauFit_);
    }
    if(pconfig.has("context_override"))
    {
      // A diagnostic, not a feature: from `time` (episode clock) the five estimated channels are
      // replaced by fixed values, so a policy can be handed the answer the estimator would
      // eventually reach and its own response time measured without the estimator's.
      auto o = pconfig("context_override");
      ctxOverrideTime_ = o("time");
      std::vector<double> v = o("values");
      if(v.size() != 5 || ctxOverrideTime_ < 0.0)
      {
        mc_rtc::log::error_and_throw<std::runtime_error>(
            "[CollabPegInHole] policy context_override needs time >= 0 and five values "
            "(f_mean, f_var, v_mean, k, c); age is never overridden.");
      }
      for(int i = 0; i < 5; ++i) { ctxOverride_(i) = v[static_cast<std::size_t>(i)]; }
      mc_rtc::log::warning("[CollabPegInHole] partner context OVERRIDDEN from {:.1f} s: diagnostic run", ctxOverrideTime_);
    }
    if(pconfig.has("initiative"))
    {
      auto in = pconfig("initiative");
      initStallSpeed_ = in("stall_speed");
      initStallTime_ = in("stall_time");
      initHold_ = in("hold");
      in("min_age", initMinAge_);
      if(in.has("release_w"))
      {
        std::vector<double> w = in("release_w");
        if(w.size() != 5) { mc_rtc::log::error_and_throw<std::runtime_error>("[CollabPegInHole] initiative release_w needs five weights"); }
        for(int i = 0; i < 5; ++i) { initReleaseW_(i) = w[static_cast<std::size_t>(i)]; }
        initReleaseB_ = in("release_b");
        in("release_time", initReleaseTime_);
        initRelease_ = true;
      }
      std::vector<double> v = in("values");
      if(v.size() != 5 || initStallSpeed_ <= 0.0 || initStallTime_ <= 0.0 || initHold_ <= 0.0)
      {
        mc_rtc::log::error_and_throw<std::runtime_error>(
            "[CollabPegInHole] policy initiative needs stall_speed, stall_time, hold > 0 and five values "
            "(f_mean, f_var, v_mean, k, c)");
      }
      for(int i = 0; i < 5; ++i) { initValues_(i) = v[static_cast<std::size_t>(i)]; }
      mc_rtc::log::info("[CollabPegInHole] initiative: lead for {:.1f} s after {:.1f} s below {:.1f} mm/s (from {:.1f} s)",
                        initHold_, initStallTime_, 1000.0 * initStallSpeed_, initMinAge_);
      if(initRelease_)
      {
        mc_rtc::log::info("[CollabPegInHole] initiative: ... or until the estimate reads a follower for {:.1f} s",
                          initReleaseTime_);
      }
    }
    if(pconfig.has("probe"))
    {
      auto pr = pconfig("probe");
      probeAmplitude_ = pr("amplitude");
      probeFrequency_ = pr("frequency");
      if(probeAmplitude_ < 0.0 || probeFrequency_ <= 0.0)
      {
        mc_rtc::log::error_and_throw<std::runtime_error>(
            "[CollabPegInHole] policy probe needs amplitude >= 0 and frequency > 0, got {} and {}", probeAmplitude_,
            probeFrequency_);
      }
      mc_rtc::log::info("[CollabPegInHole] probing push: {:.2f} N at {:.2f} Hz, vertical", probeAmplitude_,
                        probeFrequency_);
    }
    pconfig("replay", policyReplayPath_);
    pconfig("remote_host", policyRemoteHost_);
    pconfig("remote_port", policyRemotePort_);
    if(policyEnabled_)
    {
      if(policyDecimation_ < 1)
      {
        mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.decimation must be >= 1, got {}",
                                     policyDecimation_);
      }
      // A replay stands in for the prediction, not for the controller: everything below the
      // intent -- the impedance, the saturation, the Jacobian, the refAccel_ injection -- is
      // the code a policy runs through, unchanged. That is the entire point of it, so it is
      // wired in here rather than given a path of its own.
      if(policyRemotePort_ > 0)
      {
        if(!policyPath_.empty() || !policyReplayPath_.empty())
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.remote_port is set alongside policy.path "
                                       "or policy.replay. Exactly one of the three produces the intent; running two "
                                       "would silently use one and read as the other.");
        }
        remote_ = std::make_unique<collab::RemotePolicy>(policyRemoteHost_, policyRemotePort_);
        // The server knows the rate its policy was fitted at, and this controller is told the
        // rate it will be run at. They have to be the same number: a policy stepped at 100 Hz
        // when it was trained at 33 produces motion and no error anywhere.
        const int expected = remote_->skip() * 10;
        if(expected != policyDecimation_)
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] the server's policy was trained at skip {}, so it "
                                       "must be stepped every {} ticks, but policy.decimation is {}. Regenerate the "
                                       "config, or serve a checkpoint trained at the rate you want.",
                                       remote_->skip(), expected, policyDecimation_);
        }
        policyOutputKind_ = "intent";
      }
      else if(!policyReplayPath_.empty())
      {
        if(!policyPath_.empty())
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.replay and policy.path are both set. A "
                                       "replay substitutes for the prediction, so exactly one of the two produces "
                                       "the intent; running both would silently use one and look like the other.");
        }
        replay_ = std::make_unique<collab::IntentReplay>(policyReplayPath_, timeStep);
        // A replay is a recorded intent by construction. There is no force variant: the
        // recorded force belongs to the episode's own arm states and re-applying it open-loop
        // would not be a partner at all.
        policyOutputKind_ = "intent";
      }
      // The extension decides the backend, and the backend decides what its output means.
      // Neither is configurable: a `policy.output` key that could disagree with the file is a
      // way to run an intent through the force path, which produces motion and no error.
      else if(policyPath_.size() >= 5 && policyPath_.compare(policyPath_.size() - 5, 5, ".onnx") == 0)
      {
        auto backend = std::make_unique<collab::OnnxBackend>(policyPath_);
        policyOutputKind_ = backend->outputKind();
        policy_ = std::move(backend);
      }
      else
      {
        auto backend = std::make_unique<collab::PolicyPartner>();
        backend->load(policyPath_);
        backend->checkFeatureOrder(policyFeatureNames(backend->withPhase()));
        if(backend->withPhase())
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] this policy was trained with the episode clock "
                                       "in its observation, which this controller does not provide: it has no "
                                       "episode phase outside a plugin-driven batch. Retrain without --with-phase.");
        }
        policyOutputKind_ = "force";
        policy_ = std::move(backend);
      }

      if(policyOutputKind_ == "force")
      {
        // Only the force policy observes (peg - hole). An intent policy's observation is the
        // robot's own state, so requiring the peg there would be asking for a number that
        // changes nothing.
        if(!havePegTarget_)
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.enabled is set with a force-predicting "
                                       "policy but policy.peg_target is not. The error that policy closes is "
                                       "(peg - hole), and the controller has no other source for where the peg is.");
        }
        if(policy_->nOut() != 3)
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] a force policy must emit 3 values, this one "
                                       "emits {}",
                                       policy_->nOut());
        }
      }
      else
      {
        // A replay has no forward pass, so nothing to size-check: its file is validated by
        // IntentReplay's own constructor.
        if(policy_ && policy_->nOut() < 3)
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] an intent policy must emit at least 3 values "
                                       "(the translation of a pose), this one emits {}",
                                       policy_->nOut());
        }
        if((policyStiffness_.array() <= 0).any() || (policyDamping_.array() < 0).any() || policyMaxForce_ <= 0)
        {
          mc_rtc::log::error_and_throw(
              "[CollabPegInHoleController] this policy predicts an intent, which only becomes a force through the "
              "impedance of the partner it replaces -- so policy.stiffness, policy.damping and policy.max_force are "
              "required and must be positive. Got kp [{}], kd [{}], max {}.",
              policyStiffness_.transpose(), policyDamping_.transpose(), policyMaxForce_);
        }
        if(!(policyVelocityFilter_ > 0.0 && policyVelocityFilter_ <= 1.0))
        {
          mc_rtc::log::error_and_throw("[CollabPegInHoleController] policy.velocity_filter must be in (0, 1], got {}",
                                       policyVelocityFilter_);
        }
        if(policyMaxIntentSpeed_ < 0.0)
        {
          mc_rtc::log::error_and_throw(
              "[CollabPegInHoleController] policy.max_intent_speed is a speed in m/s and cannot be negative, got {}. "
              "Leave it out, or set it to 0, to run the intent unlimited.",
              policyMaxIntentSpeed_);
        }
      }
      mc_rtc::log::info("[CollabPegInHoleController] policy partner '{}' active ({} output), evaluated every {} "
                        "ticks ({:.0f} Hz)",
                        policy_   ? policy_->partner()
                        : remote_ ? remote_->partner()
                                  : replay_->partner(),
                        policyOutputKind_, policyDecimation_, 1.0 / (timeStep * policyDecimation_));
      if(replay_)
      {
        mc_rtc::log::warning("[CollabPegInHoleController]   REPLAY, not a policy: {} recorded samples are being "
                             "played back by episode tick. This measures the impedance and the refAccel injection, "
                             "NOT a learned partner -- its success rate is not a policy result.",
                             replay_->size());
      }
      if(policyOutputKind_ == "intent")
      {
        mc_rtc::log::info("[CollabPegInHoleController]   impedance kp [{:.1f}] kd [{:.1f}] max {:.1f} N about "
                          "'{}', reference velocity filtered at {:.2f}, intent {}",
                          policyStiffness_.x(), policyDamping_.x(), policyMaxForce_, policyRefBody_,
                          policyVelocityFilter_,
                          policyMaxIntentSpeed_ > 0.0
                              ? fmt::format("limited to {:.3f} m/s", policyMaxIntentSpeed_)
                              : std::string("unlimited"));
        mc_rtc::log::info("[CollabPegInHoleController]   action space: {}",
                          policyRelativeIntent_
                              ? "RELATIVE -- the prediction is a displacement from this policy's own hand"
                              : "absolute -- the prediction is a world point");
      }
    }
  }

  // Safety framework: closed-loop velocity damper on the dynamics + collisions.
  // It's not possible to use the same values as m_ and lambda_ for self-collisions this was taken from the monodzukuri
  // controller on rss2025-noVirtualTorqueSensor
  selfCollisionConstraint->setCollisionsDampers(solver(), {1.1, 9.0});
  dynamicsConstraint = mc_rtc::unique_ptr<mc_solver::DynamicsConstraint>(new mc_solver::DynamicsConstraint(
      robots(), robot().robotIndex(), solver().dt(), std::array<double, 3>{0.1, 0.01, xsiOff_},
      std::array<double, 2>{m_, lambda_}, 0.9, false, true));
  solver().addConstraintSet(dynamicsConstraint);

  // Replace the default posture task with the compliant one, and expose it through the
  // getPostureTask datastore call so anything looking for the posture task finds this one.
  solver().removeTask(getPostureTask(robot().name()));
  compPostureTask = std::make_shared<mc_tasks::CompliantPostureTask>(solver(), robot().robotIndex(), 1, 1);
  compPostureTask->reset();
  compPostureTask->stiffness(initialPostureStiffness_);
  compPostureTask->target(postureHome);
  compPostureTask->makeCompliant(false);
  solver().addTask(compPostureTask);
  datastore().make_call("getPostureTask", [this]() -> mc_tasks::PostureTaskPtr { return compPostureTask; });

  // End-effector compliance task (kept out of the solver until the compliant state).
  compEETask =
      std::make_shared<mc_tasks::CompliantEndEffectorTask>(tool_frame, robots(), robot().robotIndex(), 1.0, 10000.0);

  // Control-mode + episode markers on the datastore.
  datastore().make<std::string>("ControlMode", "Position");
  datastore().make<int>("EpisodeId", episodeId_);
  datastore().make<std::string>("EpisodeLabel", episodeLabel_);
  datastore().make<std::string>("EpisodeOutcome", episodeOutcome_);
  datastore().make<bool>("Recording", recording_);

  addGui();
  addLog();

  mc_rtc::log::success("[CollabPegInHoleController] init done");
}

void CollabPegInHoleController::startHoming()
{
  if(homingDuration_ <= 0.0)
  {
    homing_ = false;
    compPostureTask->stiffness(initialPostureStiffness_);
    compPostureTask->target(postureHome);
    return;
  }
  homingStart_.clear();
  const auto & q = robot().mbc().q;
  for(const auto & [joint, home] : postureHome)
  {
    if(!robot().hasJoint(joint))
    {
      continue;
    }
    const auto & current = q[robot().jointIndexByName(joint)];
    if(current.size() == home.size())
    {
      homingStart_[joint] = current;
    }
  }
  homingTime_ = 0.0;
  homing_ = !homingStart_.empty();
  // A randomised start belongs to the episodes started from it, and no longer once the arm homes.
  startOffset_.setZero();
  compPostureTask->stiffness(homingPostureStiffness_);
  // Start from where the arm is: the whole point is that the reference never steps.
  compPostureTask->target(homingStart_);
  clearHomingRefs();
}

void CollabPegInHoleController::clearHomingRefs()
{
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(robot().mb().nrDof());
  compPostureTask->refVel(zero);
  compPostureTask->refAccel(zero);
}

void CollabPegInHoleController::updateHoming()
{
  if(!homing_)
  {
    return;
  }
  homingTime_ += solver().dt();
  const double u = std::min(homingTime_ / homingDuration_, 1.0);
  // Quintic minimum-jerk: zero velocity and acceleration at both ends, so the posture task
  // never has to invent a velocity the gains would have to bound.
  const double T = homingDuration_;
  const double s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
  const double sd = u * u * (30.0 + u * (-60.0 + 30.0 * u)) / T;
  const double sdd = u * (60.0 + u * (-180.0 + 120.0 * u)) / (T * T);
  std::map<std::string, std::vector<double>> target;
  // The same profile handed to the task as a feed-forward: position alone leaves the tracking
  // error to be paid for by the gain, which is the very trade this homing exists to avoid. With
  // the velocity and acceleration of the reference supplied, the stiffness only has to correct
  // what is left over.
  Eigen::VectorXd refVel = Eigen::VectorXd::Zero(robot().mb().nrDof());
  Eigen::VectorXd refAccel = Eigen::VectorXd::Zero(robot().mb().nrDof());
  for(const auto & [joint, home] : postureHome)
  {
    const auto it = homingStart_.find(joint);
    if(it == homingStart_.end())
    {
      target[joint] = home;
      continue;
    }
    std::vector<double> q(home.size());
    for(std::size_t i = 0; i < home.size(); ++i)
    {
      q[i] = it->second[i] + s * (home[i] - it->second[i]);
    }
    target[joint] = q;
    // refVel/refAccel are indexed by *degree of freedom*, not by joint, and only line up with
    // the q entries one-to-one for the 1-dof joints this arm is made of -- hence the size check
    // rather than an assumption.
    const auto jIndex = robot().jointIndexByName(joint);
    const auto & j = robot().mb().joint(jIndex);
    if(j.dof() != static_cast<int>(home.size()))
    {
      continue;
    }
    const int dofStart = robot().mb().jointPosInDof(static_cast<int>(jIndex));
    for(std::size_t i = 0; i < home.size(); ++i)
    {
      const double delta = home[i] - it->second[i];
      refVel(dofStart + static_cast<int>(i)) = sd * delta;
      refAccel(dofStart + static_cast<int>(i)) = sdd * delta;
    }
  }
  compPostureTask->target(target);
  compPostureTask->refVel(refVel);
  compPostureTask->refAccel(refAccel);
  if(u >= 1.0)
  {
    homing_ = false;
    // Both are zero at u = 1 by construction, but a stale feed-forward left on the task is the
    // kind of thing that only shows up as a drift in some later state.
    clearHomingRefs();
    // The centre of the randomised start: where homing actually put the tool.
    homeToolPose_ = robot().frame(tool_frame).position();
    haveHomeToolPose_ = true;
    mc_rtc::log::info("[CollabPegInHoleController] Homed in {:.2f} s", homingTime_);
  }
}

bool CollabPegInHoleController::runObserverPipelines()
{
  // The EncoderObserver copies robot().jointTorques() into the real robot inside the pipelines,
  // and the external-forces observer reads it from there, so this is the last point where a
  // correction reaches the residual. The sensor data is rewritten in place: tauIn in the log
  // then shows the corrected values, and collab_tau_raw what the arm sent.
  auto & tau = robot().data()->jointTorques;
  jointTorquesRaw_ = tau;
  if(jointTorqueCorrection_ && tau.size() == jointTorqueScale_.size())
  {
    for(std::size_t i = 0; i < tau.size(); ++i)
    {
      tau[i] = jointTorqueScale_[i] * tau[i] + jointTorqueOffset_[i];
    }
  }
  return mc_control::fsm::Controller::runObserverPipelines();
}

bool CollabPegInHoleController::run()
{
  // First, like the GUI's requests (served before the controller runs): a press acts this tick.
  updateGamepad();

  updateHoming();

  // Refresh the reconstructed external wrench every tick, not only from updateDualCompliance()
  // (which runs in the Compliant state only): it is a logged observation of both people and must
  // not carry a stale value into the samples recorded in any other state.
  //
  // Deliberately BEFORE conditionExternalTorques(): this is an observation of what the two people
  // did and belongs in the demonstrations unaltered. The saturation below exists to keep the QP
  // solvable, and must not rewrite the dataset.
  //
  // The residual re-zeroing is the exception, and runs first: it corrects the estimate itself
  // (a sensor bias, not a person), and the trigger reads externalWrench_. Off unless configured.
  updateResidualBias();
  externalWrench_ = computeExternalWrench();

  // Now bound what the solver is told. The dynamics constraint takes tau_ext as a KNOWN term of
  // H qdd + C = tau + tau_ext with |tau| bounded, so an estimate larger than what the motors can
  // oppose makes the constraint set EMPTY -- QLD returns "constraints inconsistent", the QP
  // produces no command at all, and the simulator integrates garbage. The wrist makes this cheap
  // to hit: joints 5-7 are limited to 9 N.m against 39 N.m for joints 1-4, so ~30 N on the plate
  // at ~0.3 m already outruns joint_5.
  conditionExternalTorques();

  // Strictly before updatePolicyPartner(), which is what reads the observation: the context
  // the policy is given must be computed from THIS tick's wrench and pose, not the previous
  // one's. It runs unconditionally so that the logged channel exists for every episode --
  // including the demonstrations, whose logs are what the exporter's version is checked
  // against -- and costs a 2x2 solve.
  updatePartnerContext();
  // Before the policy reads it; the cue state is the one the last tick left (cues_.tick is below).
  updateTaskContext();

  // Ahead of the FSM, so the trigger term this writes is from this tick and not the last
  // one: updateDualCompliance() runs inside the Compliant state, below.
  updatePolicyPartner();

  // After the policy, which rewrites refAccel_ every tick: the pulse is added on top of it.
  updateCollectionPulse();

  // Before the tick counter moves, so the age is the one the logger records with this sample.
  cues_.tick(recording_, measuredToolPose().translation(), collectionSeat_, timeStep,
             std::max(episodeTick_ + 1, 0) * timeStep);
  // The screens' "hands off" banner: whenever the arm moves the plate by itself.
  cues_.robotStatus(deinserting_ ? "lifting" : homing_ ? "homing" : aligning_ ? "moving" : "");

  // After the policy, so the force it just applied -- the value the logger records for this
  // tick -- is what enters slot t of the ring. Unconditional, like the partner context, so the
  // channel is logged in every episode and can be checked against the exporter's.
  updateOwnForceContext();

  if(recording_)
  {
    ++episodeTick_;
  }

  // Feedback type follows the control mode: open-loop in position, closed-loop
  // (real robot integration) in torque so the compliant tasks react to contact.
  auto ctrl_mode = datastore().get<std::string>("ControlMode");
  if(ctrl_mode == "Position")
  {
    return mc_control::fsm::Controller::run(mc_solver::FeedbackType::OpenLoop);
  }
  return mc_control::fsm::Controller::run(mc_solver::FeedbackType::ClosedLoopIntegrateReal);
}

void CollabPegInHoleController::reset(const mc_control::ControllerResetData & reset_data)
{
  mc_control::fsm::Controller::reset(reset_data);
  redirectLog();
  // The same probe as applySimForceSensorCalibration(): only mc_mujoco registers it.
  underSim_ = datastore().has(robot().name() + "::SetPDGains");
  applySimForceSensorCalibration();
  requestState("Initial");
}

void CollabPegInHoleController::redirectLog()
{
  namespace fs = std::filesystem;
  if(logRedirected_ || !config().has("log_directory")) { return; }
  logRedirected_ = true;
  std::string dir = config()("log_directory");
  if(dir.empty()) { return; }
  if(dir[0] == '~')
  {
    const char * home = std::getenv("HOME");
    dir = std::string(home ? home : "") + dir.substr(1);
  }
  const std::string old = logger().path();
  // An empty path: the global configuration has logging off. Leave it off.
  if(old.empty()) { return; }
  const auto t = std::time(nullptr);
  char day[16];
  std::strftime(day, sizeof(day), "%Y-%m-%d", std::localtime(&t));
  const fs::path target = fs::path(dir) / day;
  std::error_code ec;
  fs::create_directories(target, ec);
  if(ec)
  {
    mc_rtc::log::error("[{}] cannot create log folder {} ({}): logging stays in {}", name_, target.string(),
                       ec.message(), old);
    return;
  }
  const std::string policy = config()("log_policy", std::string("threaded"));
  logger().setup(policy == "threaded" ? mc_rtc::Logger::Policy::THREADED : mc_rtc::Logger::Policy::NON_THREADED,
                 target.string(), config()("log_template", std::string("mc-control")));
  // resume: re-announce every entry already added, as MCGlobalController::refreshLog() does.
  logger().start(name_, timeStep, true);
  mc_rtc::log::success("[{}] logging to {} (kept out of {})", name_, logger().path(), fs::path(old).parent_path().string());
  // setup() closed the old file; it holds the header and at most a few ticks.
  if(fs::is_regular_file(old, ec) && fs::file_size(old, ec) < (1u << 20)) { fs::remove(old, ec); }
}

void CollabPegInHoleController::applySimForceSensorCalibration()
{
  namespace fs = std::filesystem;

  // The F/T calibration is not interchangeable between the robot and the simulator, and the
  // robot module cannot tell which one it is in: it is built before any interface exists, and
  // mc_mujoco loads the same non-MuJoCo variant we run on hardware. So decide it here.
  //
  // mc_mujoco registers "<robot>::SetPDGains" from MjSimImpl::makeDatastoreCalls(), which runs
  // before controller->init() and therefore before this reset() -- mc_kortex registers nothing
  // of the sort. That makes it a reliable probe, and an available one by now.
  if(!datastore().has(robot().name() + "::SetPDGains"))
  {
    return; // on hardware: the shipped calibration is the right one, leave it alone
  }
  if(!robot().hasForceSensor(ft_sensor))
  {
    return;
  }

  // mc_kinova lays these out as <...>/calib/<variant> for hardware and <...>/calib/sim/<variant>
  // for simulation, so derive one from the other. If MC_KINOVA_CALIB=sim already selected the
  // simulation one, the parent directory is "sim" and there is nothing to do.
  const fs::path calibDir = robot().module().calib_dir;
  if(calibDir.parent_path().filename() == "sim")
  {
    mc_rtc::log::info("[CollabPegInHoleController] Running under mc_mujoco with the simulation F/T calibration "
                      "already selected ({}).",
                      calibDir.string());
    return;
  }
  const fs::path simFile = calibDir.parent_path() / "sim" / calibDir.filename() / ("calib_data." + ft_sensor);
  if(!fs::exists(simFile))
  {
    mc_rtc::log::warning(
        "[CollabPegInHoleController] Running under mc_mujoco, but no simulation F/T calibration exists at '{}'. The "
        "robot's calibration carries the sensor's force gain and its home-pose tare, neither of which applies in "
        "simulation: the plate's own weight will stay in the wrench, the observer will project it in as a phantom "
        "external force, and entering Compliant will kick the arm with it. Check collab_ft_wrench_norm_nograv.",
        simFile.string());
    return;
  }

  // Both robots: the controller reads the wrench off robot(), while ExternalForcesObserver
  // projects the sensors of realRobot(). Calibrating only one leaves the two disagreeing.
  for(auto * r : {&robot(), &realRobot()})
  {
    r->device<mc_rbdyn::ForceSensor>(ft_sensor).loadCalibrator(simFile.string(), r->mbc().gravity);
  }
  mc_rtc::log::success("[CollabPegInHoleController] mc_mujoco detected: loaded the simulation F/T calibration for '{}' "
                       "from '{}', overriding the robot calibration the module had loaded.",
                       ft_sensor, simFile.string());
}

void CollabPegInHoleController::updateResidualBias()
{
  residualBiasUpdating_ = false;
  const Eigen::Index nrDof = robot().mb().nrDof();
  // Only while the observer is writing the external torques: the subtraction below starts from
  // its fresh estimate, never from what the robots hold, so it cannot pile up tick after tick.
  const bool estimating = estimatorAvailable() && datastore().call<bool>("EF_Estimator::isActive");
  if(!residualRezero_ || !estimating)
  {
    residualBias_.setZero(nrDof);
    residualStillFor_ = 0.0;
    return;
  }
  if(residualBias_.size() != nrDof)
  {
    residualBias_.setZero(nrDof);
  }

  // Still means every joint, not just the end-effector: a holding plate leaves the elbow free to
  // swivel, and a moving arm's residual carries dynamics, not bias.
  double speed = 0.0;
  for(double v : robot().encoderVelocities())
  {
    speed = std::max(speed, std::abs(v));
  }
  const bool holding = eeInSolver_ && !dualFree_;
  residualStillFor_ = (holding && speed < residualRezeroStillVelocity_) ? residualStillFor_ + timeStep : 0.0;
  if(residualStillFor_ >= residualRezeroStillTime_)
  {
    const Eigen::VectorXd residual = datastoreVector("EF_Estimator::getResidualOnly", nrDof);
    const double a = 1.0 - std::exp(-timeStep / std::max(1e-3, residualRezeroTime_));
    residualBias_ += a * (residual - residualBias_);
    residualBiasUpdating_ = true;
  }

  const Eigen::VectorXd corrected = datastoreVector("EF_Estimator::getExternalTorques", nrDof) - residualBias_;
  robot().setExternalTorques(corrected);
  realRobot().setExternalTorques(corrected);
}

void CollabPegInHoleController::conditionExternalTorques()
{
  // --- Low-pass, first. This is the one that keeps the freed end-effector stable. ---
  //
  // tau_ext and the robot's own motion are coupled through the payload: the F/T sensor reads
  // the reaction of everything distal to it, and wrenchWithoutGravity() removes gravity, not
  // inertia. The plate's CoM sits 139 mm off the sensor, so an angular acceleration alpha of
  // the tool shows up as a force m*|alpha x r| ~ 0.095*alpha at the sensor -- 100 rad/s^2 is
  // already ~10 N of pure artefact. The compliant task then turns tau_ext straight back into
  // commanded acceleration (refAccel = J H^-1 tau_ext), so sensor -> estimate -> command ->
  // motion -> sensor closes ALGEBRAICALLY, within one tick. Once the end-effector stiffness
  // ramps down there is nothing left to dissipate it and it rings up.
  //
  // Measured on the 19:30 run: the tool travelled 1.3 mm in the 26 ms it took to die, while the
  // F/T force swung +45 to -77 N. None of that was the operator, who was holding a steady 12 N.
  //
  // A human guiding an arm has a bandwidth of a few Hz; the ring was at ~90 Hz. So filter the
  // estimate the SOLVER sees. This is deliberately not a fix to the estimate itself -- the
  // principled complement is to subtract the payload's dynamic reaction using the commanded
  // acceleration, which needs the distal spatial inertia and is worth doing -- but a model-based
  // compensation is only ever as good as the model, and the loop needs no gain margin to ring.
  //
  // Nothing recorded is filtered: externalWrench_ and the datastore channels are read before
  // this runs. This shapes the control path only.
  if(extTorqueFilterHz_ > 0.0)
  {
    const Eigen::VectorXd & tau = realRobot().externalTorques();
    if(tau.size() != extTorqueFiltered_.size())
    {
      extTorqueFiltered_ = tau; // first tick, or a size change: seed rather than step
    }
    else
    {
      const double a = std::exp(-2.0 * M_PI * extTorqueFilterHz_ * timeStep);
      extTorqueFiltered_ = a * extTorqueFiltered_ + (1.0 - a) * tau;
    }
    robot().setExternalTorques(extTorqueFiltered_);
    realRobot().setExternalTorques(extTorqueFiltered_);
  }

  // --- Then saturate. ---
  extTorqueClampedDofs_ = 0;
  if(extTorqueRatio_ <= 0.0 || extTorqueLimit_.size() == 0)
  {
    return; // saturation disabled
  }
  auto clamp = [this](mc_rbdyn::Robot & r)
  {
    const Eigen::VectorXd & tau = r.externalTorques();
    if(tau.size() != extTorqueLimit_.size())
    {
      return;
    }
    Eigen::VectorXd bounded = tau;
    for(Eigen::Index i = 0; i < bounded.size(); ++i)
    {
      const double bound = extTorqueRatio_ * extTorqueLimit_(i);
      if(!std::isfinite(bound))
      {
        continue;
      }
      if(std::abs(bounded(i)) > bound)
      {
        bounded(i) = std::copysign(bound, bounded(i));
        ++extTorqueClampedDofs_;
      }
    }
    r.setExternalTorques(bounded);
  };
  // Both, and in this order: the solver copies realRobot()'s value onto robot() every tick, but
  // CompliantEndEffectorTask reads robot()'s, and anything running before the next solver pass
  // would otherwise see the unbounded one.
  clamp(realRobot());
  clamp(robot());
  // Halved: each clamped dof is counted once per robot.
  extTorqueClampedDofs_ /= 2;
  if(extTorqueClampedDofs_ > 0 && !warnedExtTorqueClamp_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] External torque estimate saturated on {} joint(s) at {:.0f}% of "
                         "their torque limit. The push exceeds what the arm can oppose - the QP would otherwise have "
                         "no feasible solution. Logged as collab_tau_ext_clamped_dofs (warned once).",
                         extTorqueClampedDofs_, 100.0 * extTorqueRatio_);
    warnedExtTorqueClamp_ = true;
  }
}

void CollabPegInHoleController::switchToInitialState()
{
  setEstimatorActive(false);

  if(eeInSolver_)
  {
    solver().removeTask(compEETask);
    eeInSolver_ = false;
  }
  if(eeUpVectorTask)
  {
    solver().removeTask(eeUpVectorTask);
    eeUpVectorTask.reset();
  }
  if(!compPostureTask->inSolver())
  {
    solver().addTask(compPostureTask);
  }
  compPostureTask->reset();
  compPostureTask->makeCompliant(false);
  startHoming();

  datastore().assign<std::string>("ControlMode", "Position");
  compliantStatesActive_ = false;
  requestState("Initial");
  mc_rtc::log::success("[CollabPegInHoleController] Initial state - position controlled");
}

void CollabPegInHoleController::switchToCompliantState()
{
  if(homing_)
  {
    homing_ = false;
    clearHomingRefs();
  }
  setEstimatorActive(true);

  // Without the residual estimator the compliant tasks get no external-force
  // feedback, so the arm will not move when pushed even once the EE is "freed".
  // (setEstimatorActive already warns once if the observer is missing.)
  if(estimatorAvailable() && !datastore().call<bool>("EF_Estimator::isActive"))
  {
    mc_rtc::log::warning("[CollabPegInHoleController] ExternalForcesObserver is loaded but not active - compliance "
                         "feedback is off.");
  }
  if(!robot().hasForceSensor(ft_sensor))
  {
    mc_rtc::log::warning("[CollabPegInHoleController] F/T sensor '{}' missing - the plate cannot be freed on contact.",
                         ft_sensor);
  }
  else
  {
    // If the resting signal alone already trips the enter threshold the EE will be permanently
    // free (looks like "it doesn't hold"). Flag it -- but against the signal the trigger
    // actually uses, which is never the raw wrench: 'ft' uses the gravity-free one and
    // 'external' the reconstructed external wrench. Comparing the raw norm here used to warn on
    // the plate's own weight every single run, on a threshold that signal never reaches.
    const double restNorm = robot().forceSensor(ft_sensor).wrench().vector().norm();
    const double restNormNoGrav = robot().forceSensor(ft_sensor).wrenchWithoutGravity(robot()).vector().norm();
    const bool useFtTrigger = (triggerSource_ == "ft");
    const double restTrigger = useFtTrigger ? restNormNoGrav : externalWrench_.vector().norm();
    mc_rtc::log::info("[CollabPegInHoleController] Resting F/T wrench norm: raw={:.2f}, gravity-free={:.2f}; trigger "
                      "source '{}' rests at {:.2f} (enter={:.2f}, exit={:.2f})",
                      restNorm, restNormNoGrav, triggerSource_, restTrigger, dualForceEnter_, dualForceExit_);
    if(restNorm >= dualForceEnter_ && restNormNoGrav < dualForceEnter_)
    {
      mc_rtc::log::info("[CollabPegInHoleController] (The raw norm {:.2f} is above dual_force_enter {:.2f}, but that "
                        "is the uncompensated plate weight and no trigger uses it.)",
                        restNorm, dualForceEnter_);
    }
    if(restTrigger >= dualForceEnter_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Resting trigger norm {:.2f} (source '{}') already exceeds "
                           "dual_force_enter {:.2f}: the EE will be permanently free. Raise the threshold, or check "
                           "the F/T gravity compensation.",
                           restTrigger, triggerSource_, dualForceEnter_);
    }
  }

  // Compliant posture so the arm can be reconfigured in the null space
  // (person A, observed through the residual).
  compPostureTask->reset();
  compPostureTask->stiffness(postureCompliantStiffness_);
  compPostureTask->damping(postureCompliantDamping_);
  compPostureTask->weight(1);
  compPostureTask->makeCompliant(postureCompliant_);

  // End-effector starts stiff (holds position). The dual-compliance manager frees
  // it up on contact so person B can move the plate to perform the insertion.
  if(!eeInSolver_)
  {
    solver().addTask(compEETask);
    eeInSolver_ = true;
  }
  // Reset the anti-chatter smoothing state and start from the (stiff) hold gains.
  dualFree_ = false;
  wrenchFilterInit_ = false;
  triggerHistory_.clear();
  triggerSum_ = 0.0;
  currentEEStiffness_ = eeHoldStiffness_;
  currentEEDamping_ = eeHoldDamping_;
  currentEEOrientationStiffness_ = eeHoldStiffness_;
  currentEEYawStiffness_ = eeHoldStiffness_;
  currentEEOrientationDamping_ = eeHoldDamping_;
  holdEndEffector();

  // Keep the plate level, and only that. The vector held is whichever tool-frame direction
  // points up right now, latched here rather than hard-coded, so the task never asks the arm
  // to rotate to some nominal pose it does not happen to be in -- it only asks it to stay
  // where it already is about two of the three angular axes.
  if(eeUpVectorEnabled_)
  {
    // frame.position().rotation() is E_0_f, world to frame, so it maps world vertical into
    // frame coordinates.
    eeUpVectorInTool_ = robot().frame(tool_frame).position().rotation() * Eigen::Vector3d::UnitZ();
    eeUpVectorTask = std::make_shared<mc_tasks::VectorOrientationTask>(robot().frame(tool_frame), eeUpVectorInTool_,
                                                                       eeUpVectorStiffness_, eeUpVectorWeight_);
    eeUpVectorTask->targetVector(Eigen::Vector3d::UnitZ());
    solver().addTask(eeUpVectorTask);
    mc_rtc::log::info("[CollabPegInHoleController] Tool up-vector held ({:.0f} N.m/rad, weight {:.0f}); "
                      "rotation about the vertical stays free",
                      eeUpVectorStiffness_, eeUpVectorWeight_);
  }

  // Position control solves the same tasks open-loop. The compliance still sees the people:
  // the open-loop solve copies nothing from realRobot(), but the ExternalForcesObserver and
  // conditionExternalTorques() write the estimate onto robot() as well, and the TVM backend
  // derives the compliant tasks' disturbance from robot()'s external torques.
  datastore().assign<std::string>("ControlMode", compliantControlMode_);
  compliantStatesActive_ = true;
  requestState("Compliant");
  mc_rtc::log::success("[CollabPegInHoleController] Compliant state - {}, hand-guidable",
                       compliantControlMode_ == "Position" ? "position controlled (admittance)" : "torque controlled");
  if(alignPending_)
  {
    alignPending_ = false;
    enterAlign();
  }
}

void CollabPegInHoleController::requestDeinsert()
{
  if(requestedState_ != "Compliant" || !eeInSolver_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] De-insert requested outside the Compliant state - ignored.");
    return;
  }
  requestState("Deinsert");
}

void CollabPegInHoleController::switchToDeinsertState()
{
  // Stays in torque control with the estimator on, like Compliant: dropping to position control
  // here would step the arm's command at the one moment the plate is still on the pegs.
  if(!eeInSolver_)
  {
    solver().addTask(compEETask);
    eeInSolver_ = true;
  }
  // Latch the target where the plate is now. Only the height is held: the plate floats sideways
  // exactly as when freed (no spring, feed-forward of the disturbance on), so the pegs guide it
  // out. Holding x and y stiff kept the plate's 9.4 N sideways preload on the pegs throughout the
  // first lift on the arm (2026-10-30) and it bound at 19 mm.
  dualFree_ = false;
  compEETask->reset();
  Eigen::Vector6d gamma = Eigen::Vector6d::Zero();
  gamma(3) = gamma(4) = 1.0;
  compEETask->setComplianceVector(gamma);
  deinsertStart_ = compEETask->positionTask->position();
  deinsertLateralStiffness_ = currentEEStiffness_;
  deinsertLateralDamping_ = currentEEDamping_;
  deinsertTime_ = 0.0;
  deinsertOffset_ = 0.0;
  deinsertBackingOff_ = false;
  deinserting_ = true;
  requestState("Deinsert");
  mc_rtc::log::success("[CollabPegInHoleController] De-insert: lifting the plate {:.0f} mm straight up in {:.1f} s",
                       1000.0 * deinsertHeight_, deinsertDuration_);
}

void CollabPegInHoleController::updateDeinsert()
{
  if(!deinserting_)
  {
    return;
  }
  // Same ramp as the dual compliance's layer 4: gains never step, whichever state the plate was in.
  const double ga = std::exp(-timeStep / std::max(1e-3, gainTransitionTime_));
  const double orientationDamping = eeFreeOrientationDamping_ < 0.0 ? eeFreeDamping_ : eeFreeOrientationDamping_;
  currentEEStiffness_ = ga * currentEEStiffness_ + (1.0 - ga) * eeHoldStiffness_;
  currentEEDamping_ = ga * currentEEDamping_ + (1.0 - ga) * eeHoldDamping_;
  deinsertLateralStiffness_ = ga * deinsertLateralStiffness_;
  deinsertLateralDamping_ = ga * deinsertLateralDamping_ + (1.0 - ga) * eeFreeDamping_;
  currentEEOrientationStiffness_ = ga * currentEEOrientationStiffness_ + (1.0 - ga) * deinsertOrientationStiffness_;
  currentEEOrientationDamping_ = ga * currentEEOrientationDamping_ + (1.0 - ga) * orientationDamping;
  compEETask->positionTask->setGains(
      Eigen::Vector3d(deinsertLateralStiffness_, deinsertLateralStiffness_, currentEEStiffness_),
      Eigen::Vector3d(deinsertLateralDamping_, deinsertLateralDamping_, currentEEDamping_));
  compEETask->orientationTask->setGains(currentEEOrientationStiffness_, currentEEOrientationDamping_);
  currentEEYawStiffness_ = currentEEOrientationStiffness_; // these states hold the yaw too

  // Vertical only: a sideways force is what the plate is now free to move away from, and pegs that
  // bind pull straight down on the plate (they are downstream of the sensor).
  const double verticalForce =
      robot().hasForceSensor(ft_sensor) ? robot().forceSensor(ft_sensor).worldWrenchWithoutGravity(robot()).force().z()
                                        : 0.0;
  const Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
  const double height = measuredToolPose().translation().z();

  if(deinsertBackingOff_)
  {
    // Lower the target until the pegs let go, rather than releasing the plate under load: freeing
    // it at 30 N dropped it 11 mm on the arm.
    deinsertOffset_ = std::max(0.0, deinsertOffset_ - deinsertBackoffSpeed_ * solver().dt());
    compEETask->positionTask->position(deinsertStart_ + deinsertOffset_ * up);
    if(std::abs(verticalForce) < dualForceEnter_ || deinsertOffset_ <= 0.0)
    {
      mc_rtc::log::info("[CollabPegInHoleController] De-insert backed off to {:.0f} mm ({:.1f} N), back to Compliant",
                        1000.0 * deinsertOffset_, verticalForce);
      stopDeinsert();
      compEETask->positionTask->reset();
      // The pegs held on: the people sort it out by hand, no move to the next start.
      nextStartPending_ = false;
      alignPending_ = false;
      requestState("Compliant");
    }
    return;
  }

  deinsertTime_ += solver().dt();
  const double T = deinsertDuration_;
  const double u = std::min(deinsertTime_ / T, 1.0);
  // Quintic minimum-jerk, as in updateHoming(), with its velocity and acceleration fed forward.
  const double s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
  const double sd = u * u * (30.0 + u * (-60.0 + 30.0 * u)) / T;
  const double sdd = u * (60.0 + u * (-180.0 + 120.0 * u)) / (T * T);
  deinsertOffset_ = s * deinsertHeight_;
  compEETask->positionTask->position(deinsertStart_ + deinsertOffset_ * up);
  compEETask->positionTask->refVel(sd * deinsertHeight_ * up);
  Eigen::Vector6d accel = Eigen::Vector6d::Zero();
  accel.tail<3>() = sdd * deinsertHeight_ * up;
  compEETask->refAccel(accel);

  const double error = std::abs(deinsertStart_.z() + deinsertOffset_ - height);
  if(std::abs(verticalForce) > deinsertMaxForce_ || error > deinsertMaxError_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] De-insert abandoned at {:.0f} mm (vertical force {:.1f} N, "
                         "height error {:.0f} mm): backing off",
                         1000.0 * deinsertOffset_, verticalForce, 1000.0 * error);
    compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
    compEETask->refAccel(Eigen::Vector6d::Zero());
    deinsertOffset_ = std::max(0.0, height - deinsertStart_.z());
    deinsertBackingOff_ = true;
    return;
  }
  if(deinsertTime_ >= T + 0.2)
  {
    stopDeinsert();
    if(nextStartPending_ || alignPending_)
    {
      // Straight from the lifted pose to the next start: no homing in between (the start is
      // drawn around the pose the last homing recorded).
      mc_rtc::log::success("[CollabPegInHoleController] De-insert done ({:.0f} mm), to the next start",
                           1000.0 * deinsertOffset_);
      nextStartPending_ = false;
      if(!alignPending_)
      {
        requestStartPose();
      }
      alignPending_ = true;
      requestState("Compliant");
      return;
    }
    mc_rtc::log::success("[CollabPegInHoleController] De-insert done ({:.0f} mm), {}", 1000.0 * deinsertOffset_,
                         deinsertHomeAfter_ ? "homing" : "back to Compliant");
    requestState(deinsertHomeAfter_ ? "Initial" : "Compliant");
  }
}

void CollabPegInHoleController::stopDeinsert()
{
  deinserting_ = false;
  deinsertBackingOff_ = false;
  compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
  compEETask->refAccel(Eigen::Vector6d::Zero());
}

sva::PTransformd CollabPegInHoleController::alignHoverPose() const
{
  if(alignTargets_.empty())
  {
    return robot().frame(tool_frame).position();
  }
  const auto & seat = alignTargets_[alignTarget_];
  return {seat.rotation, seat.position + alignHover_ * Eigen::Vector3d::UnitZ()};
}

Eigen::Vector4d CollabPegInHoleController::alignOffset() const
{
  if(alignTargets_.empty() || !robot().hasFrame(tool_frame))
  {
    return Eigen::Vector4d::Zero();
  }
  const auto & seat = alignTargets_[alignTarget_];
  const sva::PTransformd tool = robot().frame(tool_frame).position();
  Eigen::Vector4d offset;
  offset.head<3>() = tool.translation() - seat.position;
  // E is world-to-tool, so E^T is the tool's orientation in the world and E_tool^T E_seat the
  // world-frame rotation taking the seat's orientation to the tool's. Its yaw is the fixture's
  // misalignment about the vertical while the plate sits level on it.
  const Eigen::Matrix3d delta = tool.rotation().transpose() * seat.rotation;
  offset(3) = std::atan2(delta(1, 0), delta(0, 0));
  return offset;
}

void CollabPegInHoleController::requestAlign()
{
  if(alignTargets_.empty())
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Align: no align.targets configured - ignored.");
    return;
  }
  if(recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Align refused while an episode is recording: stop it first.");
    return;
  }
  alignCustom_ = false;
  enterAlign();
}

void CollabPegInHoleController::requestRandomStart()
{
  const bool random = randomStart_;
  randomStart_ = true;
  requestStartPose();
  randomStart_ = random;
}

void CollabPegInHoleController::requestStartPose()
{
  if(recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Start pose refused while an episode is recording: stop it "
                         "first.");
    return;
  }
  if(!haveHomeToolPose_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Start pose: the arm has not homed yet (Go to Initial).");
    return;
  }
  Eigen::Vector3d offset = Eigen::Vector3d::Zero();
  bool nearPeg = false;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  // No draw at all when it is off: the random starts then follow the same stream as before.
  if(nearPegEnabled_ && u01(pulseRng_) < nearPegProbability_)
  {
    if(nearPegSeatOk())
    {
      nearPeg = true;
    }
    else
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Near-peg start skipped: press Set seat here first (plate "
                           "seated on the pegs)");
    }
  }
  if(nearPeg)
  {
    const Eigen::Vector3d rel = measuredToolPose().translation() - collectionSeat_;
    if(requestedState_ != "Deinsert" && rel.z() < nearPegMinHeight_ && rel.head<2>().norm() < 0.15)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Near-peg start refused: the plate is {:.0f} mm above the seat, "
                           "lift it clear of the pegs first",
                           1000.0 * rel.z());
      return;
    }
    const double radius = nearPegRadiusMin_ + (nearPegRadiusMax_ - nearPegRadiusMin_) * u01(pulseRng_);
    const double angle = 2.0 * M_PI * u01(pulseRng_);
    const double height = nearPegHeightMin_ + (nearPegHeightMax_ - nearPegHeightMin_) * u01(pulseRng_);
    offset = collectionSeat_ + Eigen::Vector3d(radius * std::cos(angle), radius * std::sin(angle), height)
             - homeToolPose_.translation();
    mc_rtc::log::info("[CollabPegInHoleController] Near-peg start: {:.0f} mm beside the seat towards {:.0f} deg, {:.0f} "
                      "mm above it",
                      1000.0 * radius, angle * 180.0 / M_PI, 1000.0 * height);
  }
  else if(randomStart_)
  {
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    offset = Eigen::Vector3d(startRange_.x() * unit(pulseRng_), startRange_.y() * unit(pulseRng_),
                             startRange_.z() * unit(pulseRng_));
  }
  alignCustomPose_ = sva::PTransformd(homeToolPose_.rotation(), homeToolPose_.translation() + offset);
  alignCustom_ = true;
  startPoseName_ = nearPeg ? "near-peg start" : randomStart_ ? "random start" : "home start";
  startOffset_ << (nearPeg ? 2.0 : randomStart_ ? 1.0 : 0.0), offset;
  mc_rtc::log::info("[CollabPegInHoleController] {}: home + ({:+.0f}, {:+.0f}, {:+.0f}) mm",
                    startPoseName_, 1000.0 * offset.x(), 1000.0 * offset.y(),
                    1000.0 * offset.z());
  enterAlign();
}

void CollabPegInHoleController::enterAlign()
{
  if(recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Align refused while an episode is recording: stop it first.");
    return;
  }
  if(requestedState_ == "Align")
  {
    // Already holding: go to the (possibly new) goal from where the target is.
    alignRetreating_ = false;
    startAlignSegment(alignGoal());
    alignStatus_ = alignCustom_ ? "moving to the " + startPoseName_ : std::string("moving to hover");
    return;
  }
  if(requestedState_ == "Initial" || requestedState_ == "Deinsert")
  {
    // Compliant sets up torque control, the estimator and the end-effector task; Align then
    // takes the task over. The Initial state only leaves once homing is done, and the lift
    // only once it has finished (updateDeinsert() calls this when it has).
    alignPending_ = true;
    if(requestedState_ == "Initial")
    {
      requestState("Compliant");
    }
    return;
  }
  if(requestedState_ != "Compliant" || !eeInSolver_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Align requested from '{}' - only from Initial or Compliant.",
                         requestedState_);
    return;
  }
  requestState("Align");
}

void CollabPegInHoleController::startAlignSegment(const sva::PTransformd & to)
{
  if(alignVerticalFree_)
  {
    alignVerticalFree(false);
  }
  // From the current target, not the measured pose: the target is where the task already
  // is asked to be, so restarting from it never steps the reference.
  alignFrom_ = sva::PTransformd(compEETask->orientationTask->orientation(), compEETask->positionTask->position());
  alignTo_ = to;
  const double distance = (alignTo_.translation() - alignFrom_.translation()).norm();
  // Minimum-jerk peaks at 1.875x its mean speed: the mean is what `speed` sets.
  alignDuration_ = std::max(alignMinDuration_, distance / alignSpeed_);
  alignTime_ = 0.0;
  aligning_ = true;
  mc_rtc::log::info("[CollabPegInHoleController] Align: moving {:.0f} mm in {:.1f} s{}", 1000.0 * distance,
                    alignDuration_, alignRetreating_ ? " (retreating)" : "");
}

void CollabPegInHoleController::switchToAlignState()
{
  if(!eeInSolver_)
  {
    solver().addTask(compEETask);
    eeInSolver_ = true;
  }
  // The full orientation is driven here; the up-vector task (if any) would hold the tilt it
  // latched instead. Compliant re-creates it on return.
  if(eeUpVectorTask)
  {
    solver().removeTask(eeUpVectorTask);
    eeUpVectorTask.reset();
  }
  // Stiff in all six axes and no feed-forward of the disturbance: a hand on the plate does not
  // move it, and the fixture is positioned against a plate that stays where it is told.
  dualFree_ = false;
  compEETask->reset();
  compEETask->positionTask->reset();
  compEETask->orientationTask->reset();
  compEETask->setComplianceVector(Eigen::Vector6d::Zero());
  alignRetreating_ = false;
  alignVerticalFree_ = false;
  startAlignSegment(alignGoal());
  alignStatus_ = alignCustom_ ? "moving to the " + startPoseName_ : std::string("moving to hover");
  requestState("Align");
  if(alignCustom_ || alignTargets_.empty())
  {
    mc_rtc::log::success("[CollabPegInHoleController] Align: carrying the plate to the {}", startPoseName_);
    return;
  }
  const auto & seat = alignTargets_[alignTarget_];
  mc_rtc::log::success("[CollabPegInHoleController] Align: hovering {:.0f} mm above seat '{}' at ({:.3f}, {:.3f}, "
                       "{:.3f})",
                       1000.0 * alignHover_, seat.name, seat.position.x(), seat.position.y(), seat.position.z());
}

void CollabPegInHoleController::updateAlign()
{
  // Same ramp as everywhere else: entered from a free plate, the gains rise to hold over
  // gain_transition_time rather than in one step.
  const double ga = std::exp(-timeStep / std::max(1e-3, gainTransitionTime_));
  currentEEStiffness_ = ga * currentEEStiffness_ + (1.0 - ga) * eeHoldStiffness_;
  currentEEDamping_ = ga * currentEEDamping_ + (1.0 - ga) * eeHoldDamping_;
  currentEEOrientationStiffness_ = ga * currentEEOrientationStiffness_ + (1.0 - ga) * eeHoldStiffness_;
  currentEEOrientationDamping_ = ga * currentEEOrientationDamping_ + (1.0 - ga) * eeHoldDamping_;
  if(alignVerticalFree_)
  {
    compEETask->positionTask->setGains(Eigen::Vector3d(currentEEStiffness_, currentEEStiffness_, 0.0),
                                       Eigen::Vector3d(currentEEDamping_, currentEEDamping_, eeFreeDamping_));
    const double z = robot().frame(tool_frame).position().translation().z();
    alignLowestZ_ = std::isnan(alignLowestZ_) ? z : std::min(alignLowestZ_, z);
  }
  else
  {
    compEETask->positionTask->setGains(currentEEStiffness_, currentEEDamping_);
  }
  compEETask->orientationTask->setGains(currentEEOrientationStiffness_, currentEEOrientationDamping_);
  currentEEYawStiffness_ = currentEEOrientationStiffness_; // these states hold the yaw too

  if(!aligning_)
  {
    return;
  }
  alignTime_ += solver().dt();
  const double T = alignDuration_;
  const double u = std::min(alignTime_ / T, 1.0);
  const double s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
  const double sd = u * u * (30.0 + u * (-60.0 + 30.0 * u)) / T;
  const double sdd = u * (60.0 + u * (-180.0 + 120.0 * u)) / (T * T);
  const Eigen::Vector3d delta = alignTo_.translation() - alignFrom_.translation();
  compEETask->positionTask->position(alignFrom_.translation() + s * delta);
  compEETask->positionTask->refVel(sd * delta);
  const Eigen::Quaterniond qFrom(alignFrom_.rotation());
  const Eigen::Quaterniond qTo(alignTo_.rotation());
  compEETask->orientationTask->orientation(qFrom.slerp(s, qTo).toRotationMatrix());
  Eigen::Vector6d accel = Eigen::Vector6d::Zero();
  accel.tail<3>() = sdd * delta;
  compEETask->refAccel(accel);

  const double force =
      robot().hasForceSensor(ft_sensor) ? robot().forceSensor(ft_sensor).worldWrenchWithoutGravity(robot()).force().norm()
                                        : 0.0;
  const double error =
      (compEETask->positionTask->position() - measuredToolPose().translation()).norm();
  if(force > alignMaxForce_ || error > alignMaxError_)
  {
    compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
    compEETask->refAccel(Eigen::Vector6d::Zero());
    if(!alignRetreating_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Align blocked (F/T {:.1f} N, error {:.0f} mm): going back",
                           force, 1000.0 * error);
      alignRetreating_ = true;
      // Back along the path it came, which was clear, from where the plate actually is.
      compEETask->positionTask->position(robot().frame(tool_frame).position().translation());
      compEETask->orientationTask->orientation(robot().frame(tool_frame).position().rotation());
      const sva::PTransformd back = alignFrom_;
      startAlignSegment(back);
      alignStatus_ = "blocked, retreating";
    }
    else
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Align retreat blocked too (F/T {:.1f} N, error {:.0f} mm): "
                           "holding where the plate is",
                           force, 1000.0 * error);
      compEETask->positionTask->position(robot().frame(tool_frame).position().translation());
      compEETask->orientationTask->orientation(robot().frame(tool_frame).position().rotation());
      aligning_ = false;
      alignStatus_ = "stopped (blocked): go to Compliant";
    }
    return;
  }
  if(u >= 1.0)
  {
    compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
    compEETask->refAccel(Eigen::Vector6d::Zero());
    aligning_ = false;
    alignStatus_ = alignRetreating_ ? "retreated (was blocked)"
                   : alignCustom_   ? "at the " + startPoseName_ + ": press Start episode"
                                    : fmt::format("holding {:.0f} mm above the seat", 1000.0 * alignHover_);
    mc_rtc::log::info("[CollabPegInHoleController] Align: {}", alignStatus_);
  }
}

void CollabPegInHoleController::alignVerticalFree(bool free)
{
  if(free == alignVerticalFree_)
  {
    return;
  }
  if(free)
  {
    if(requestedState_ != "Align" || aligning_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Free vertical: only once Align holds the plate (status '{}')",
                           alignStatus_);
      return;
    }
    // Feed-forward of the disturbance on linear z only (angular first, then linear): a push
    // down moves the plate down, a push sideways does not.
    Eigen::Vector6d gamma = Eigen::Vector6d::Zero();
    gamma(5) = 1.0;
    compEETask->setComplianceVector(gamma);
    alignLowestZ_ = std::numeric_limits<double>::quiet_NaN();
    alignVerticalFree_ = true;
    alignStatus_ = "vertical free: push the plate down";
    mc_rtc::log::info("[CollabPegInHoleController] Align: vertical free, recording the lowest height");
  }
  else
  {
    // Hold the height the plate is at, so the spring that comes back does not pull it to the
    // old target.
    Eigen::Vector3d target = compEETask->positionTask->position();
    target.z() = robot().frame(tool_frame).position().translation().z();
    compEETask->positionTask->position(target);
    compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
    compEETask->setComplianceVector(Eigen::Vector6d::Zero());
    alignVerticalFree_ = false;
    alignStatus_ = "holding (vertical locked where it was)";
    mc_rtc::log::info("[CollabPegInHoleController] Align: vertical locked at {:.4f} m, lowest reached {:.4f} m",
                      target.z(), alignLowestZ_);
  }
}

void CollabPegInHoleController::stopAlign()
{
  if(alignVerticalFree_)
  {
    compEETask->setComplianceVector(Eigen::Vector6d::Zero());
    alignVerticalFree_ = false;
  }
  aligning_ = false;
  alignRetreating_ = false;
  alignCustom_ = false;
  alignStatus_ = "idle";
  compEETask->positionTask->refVel(Eigen::Vector3d::Zero());
  compEETask->refAccel(Eigen::Vector6d::Zero());
}

void CollabPegInHoleController::holdEndEffector()
{
  compEETask->reset();
  compEETask->positionTask->reset();
  compEETask->positionTask->weight(eeTaskWeight_);
  compEETask->positionTask->setGains(currentEEStiffness_, currentEEDamping_);
  compEETask->orientationTask->reset();
  compEETask->orientationTask->weight(eeUpVectorEnabled_ && eeOrientationWeight_ >= 0.0 ? eeOrientationWeight_
                                                                                        : eeTaskWeight_);
  compEETask->orientationTask->setGains(currentEEOrientationStiffness_, currentEEOrientationDamping_);
  currentEEYawStiffness_ = currentEEOrientationStiffness_; // these states hold the yaw too
  applyEECompliance(false);
}

double CollabPegInHoleController::toolTilt() const
{
  // The angle the held axis has actually drifted from vertical: the one number that says
  // whether the up-vector task is doing its job.
  const Eigen::Vector3d up = robot().frame(tool_frame).position().rotation().transpose() * eeUpVectorInTool_;
  return std::acos(std::clamp(up.z() / std::max(1e-9, up.norm()), -1.0, 1.0));
}

void CollabPegInHoleController::applyEECompliance(bool free)
{
  // Compliance is a 6-vector ordered angular-then-linear, like every other sva motion vector,
  // so the translation can float while the rotation does not.
  //
  // The term it scales is a feed-forward of the disturbance the external-wrench estimator
  // reports: at 1 the task goes along with that disturbance, at 0 it does not. Withholding it
  // from the angular axes is what "the orientation is not compliant" means here -- an external
  // wrench moves the plate without turning it.
  //
  // By default nothing else about the orientation task changes: its gains still ramp down with
  // the translation's, and its target is still re-latched every tick. That matters.
  // ee_free_orientation_stiffness > 0 is the exception: a soft spring on the latched target. Pairing this
  // with gains pinned at 400 on a target left where it was latched diverges inside 10 ms -- a
  // stiff task with no feed-forward chases the estimator's noise, which at Compliant entry
  // swings +/-100 rad/s^2. Damping rotation is achievable; holding an exact orientation
  // against that signal is not.
  Eigen::Vector6d gamma = Eigen::Vector6d::Zero();
  if(free)
  {
    gamma.tail<3>().setOnes();
    if(eeOrientationCompliant_)
    {
      gamma.head<3>().setOnes();
    }
    else if(eeFreeYaw_)
    {
      gamma(2) = 1.0; // world z: the yaw alone
    }
  }
  compEETask->setComplianceVector(gamma);
}

void CollabPegInHoleController::updateSlidingAverage(std::deque<double> & history,
                                                     double & sum,
                                                     double value,
                                                     std::size_t maxSamples)
{
  history.push_back(value);
  sum += value;
  while(history.size() > maxSamples)
  {
    sum -= history.front();
    history.pop_front();
  }
}

sva::ForceVecd CollabPegInHoleController::wrenchFromTorques(const Eigen::VectorXd & tau) const
{
  if(!extWrenchJac_)
  {
    return sva::ForceVecd::Zero();
  }
  const auto nrDof = robot().mb().nrDof();
  if(tau.size() != nrDof)
  {
    if(!warnedExtTorqueSize_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] external torque vector size {} != nrDof {}; cannot reconstruct "
                           "the wrench.",
                           tau.size(), nrDof);
      warnedExtTorqueSize_ = true;
    }
    return sva::ForceVecd::Zero();
  }

  // tau = J^T * w  ->  solve for the 6D wrench w = [couple; force] (least squares), damped when
  // wrench_damping > 0: w = (J J^T + lambda^2 I)^-1 J tau.
  Eigen::MatrixXd fullJ = Eigen::MatrixXd::Zero(6, nrDof);
  extWrenchJac_->fullJacobian(robot().mb(), extWrenchJac_->jacobian(robot().mb(), robot().mbc()), fullJ);
  Eigen::Vector6d w;
  if(wrenchDamping_ > 0.0)
  {
    const Eigen::Matrix6d JJt =
        fullJ * fullJ.transpose() + wrenchDamping_ * wrenchDamping_ * Eigen::Matrix6d::Identity();
    w = JJt.ldlt().solve(fullJ * tau);
  }
  else
  {
    w = fullJ.transpose().completeOrthogonalDecomposition().solve(tau);
  }
  sva::ForceVecd extW(w);
  // Express in world, as the estimator does for its own fused wrench.
  const auto R = robot().bodyPosW(tool_frame).rotation();
  extW.force() = R * extW.force();
  extW.couple() = R * extW.couple();
  return extW;
}

sva::ForceVecd CollabPegInHoleController::computeExternalWrench()
{
  // Full external joint torques written by the ExternalForcesObserver: the momentum-observer
  // residual (sees person A pushing the arm) plus the F/T sensor projection (person B pushing
  // the plate). Already gravity-free. This is the A+B signal, and it is what drives both the
  // free/hold trigger and the compliant task's feed-forward.
  return wrenchFromTorques(robot().externalTorques());
}

sva::ForceVecd CollabPegInHoleController::computeResidualWrench() const
{
  // Person A alone. The observer feeds the F/T torques into its momentum integral as a known
  // input, so what comes back from getResidualOnly is the unexplained remainder - person B is
  // already subtracted. Logged, not acted on: it is the signal that says which of the two
  // people an angular term belongs to.
  return wrenchFromTorques(datastoreVector("EF_Estimator::getResidualOnly", robot().mb().nrDof()));
}

void CollabPegInHoleController::updateDualCompliance()
{
  if(!eeInSolver_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] updateDualCompliance called but the end-effector task is not in "
                         "the solver (not in Compliant state?).");
    return;
  }
  const bool useFtTrigger = (triggerSource_ == "ft");
  const bool hasFt = robot().hasForceSensor(ft_sensor);
  if(useFtTrigger && !hasFt)
  {
    if(!warnedNoFtSensor_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Dual compliance inactive: trigger_source='ft' but F/T sensor "
                           "'{}' was not found on robot '{}'.",
                           ft_sensor, robot().name());
      warnedNoFtSensor_ = true;
    }
    return;
  }

  // The full external wrench is the only signal that sees BOTH people: person A guiding the
  // arm (visible only in the residual) and person B moving the plate (F/T, fused in by the
  // estimator). It is refreshed once per tick in run() - use that value here so the logged and
  // the acted-upon wrench are always the same sample.
  const double ftNorm = hasFt ? robot().forceSensor(ft_sensor).wrenchWithoutGravity(robot()).vector().norm() : 0.0;
  // The policy's own contribution belongs in the trigger even though it is deliberately kept
  // out of externalTorques(). In the demonstrations person A was a real force and fed this
  // same signal; with the policy at the task level the trigger would otherwise see person B
  // alone, re-latch the end-effector earlier, and cost the accuracy that
  // dual_force_exit / combined stiffness buys. Added to the norm, not to the estimate: the
  // observer's channels stay a record of what the world did.
  //
  // With trigger_source 'ft' the policy's term is added too. That is the real-arm setting for a
  // policy run: nobody is person A, so the residual channel holds only the joint torque sensors'
  // 1-2 N of error, and B's F/T plus the policy's own (exactly known) force is the trigger the
  // simulation effectively had -- which is what lets the thresholds come down near its 1.0/0.3 N.
  // The collection pulse likewise: it is a known force of ours, and it must free the plate it pushes.
  currentWrenchNorm_ =
      (useFtTrigger ? ftNorm : externalWrench_.vector().norm()) + policyWrenchNorm_ + pulseWrenchNorm_;

  // A sustained exact zero means the trigger source is not being fed, not a real measurement.
  if(currentWrenchNorm_ == 0.0)
  {
    if(++zeroWrenchTicks_ > 500 && !warnedZeroWrench_)
    {
      if(useFtTrigger)
      {
        mc_rtc::log::warning("[CollabPegInHoleController] F/T sensor '{}' has read exactly zero for >500 ticks - is "
                             "the RosForceSensor plugin loaded and the Bota topic publishing? Dual compliance cannot "
                             "trigger without a wrench.",
                             ft_sensor);
      }
      else
      {
        mc_rtc::log::warning("[CollabPegInHoleController] External wrench has been exactly zero for >500 ticks - is "
                             "the ExternalForcesObserver in the observer pipeline and active? Dual compliance cannot "
                             "trigger without it.");
      }
      warnedZeroWrench_ = true;
    }
  }
  else
  {
    zeroWrenchTicks_ = 0;
  }

  // --- Anti-chatter smoothing of the trigger signal (cf. box controller) ---
  // Layer 1: first-order low-pass on the wrench norm.
  if(!wrenchFilterInit_)
  {
    filteredWrenchNorm_ = currentWrenchNorm_;
    wrenchFilterInit_ = true;
  }
  else
  {
    const double a = std::exp(-timeStep / std::max(1e-3, wrenchFilterTime_));
    filteredWrenchNorm_ = a * filteredWrenchNorm_ + (1.0 - a) * currentWrenchNorm_;
  }
  // Layer 2: moving-average window (window 0 -> 1 sample -> off).
  const std::size_t windowSamples =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(std::max(0.0, triggerAveragingWindow_) / timeStep)));
  updateSlidingAverage(triggerHistory_, triggerSum_, filteredWrenchNorm_, windowSamples);
  triggerWrenchNorm_ = triggerSum_ / static_cast<double>(triggerHistory_.size());

  // Layer 3: two-threshold hysteresis on the smoothed signal, with edge detection.
  if(!dualFree_ && triggerWrenchNorm_ >= dualForceEnter_)
  {
    // Rising edge (hold -> free): enable compliance so the applied force moves the plate.
    dualFree_ = true;
    applyEECompliance(true);
    mc_rtc::log::info("[CollabPegInHoleController] EE freeing (wrench {:.1f})", triggerWrenchNorm_);
  }
  else if(dualFree_ && triggerWrenchNorm_ < dualForceExit_)
  {
    // Falling edge (free -> hold): latch the target at the current pose, then stiffen.
    dualFree_ = false;
    relatchEETarget();
    applyEECompliance(false);
    mc_rtc::log::info("[CollabPegInHoleController] EE holding (wrench {:.1f})", triggerWrenchNorm_);
  }

  // While free, keep the target on the current pose so there is no restoring force
  // pulling the plate back - it floats with the applied force + damping.
  if(dualFree_)
  {
    relatchEETarget();
  }

  // Layer 4: exponentially ramp the gains toward the target selected by dualFree_,
  // so stiffness/damping never jump instantaneously.
  const double targetStiffness = dualFree_ ? 0.0 : eeHoldStiffness_;
  const double targetDamping = dualFree_ ? eeFreeDamping_ : eeHoldDamping_;
  const double freeOrientationDamping = eeFreeOrientationDamping_ < 0.0 ? eeFreeDamping_ : eeFreeOrientationDamping_;
  const double targetOrientationStiffness = dualFree_ ? eeFreeOrientationStiffness_ : eeHoldStiffness_;
  const double targetOrientationDamping = dualFree_ ? freeOrientationDamping : eeHoldDamping_;
  const double ga = std::exp(-timeStep / std::max(1e-3, gainTransitionTime_));
  currentEEStiffness_ = ga * currentEEStiffness_ + (1.0 - ga) * targetStiffness;
  currentEEDamping_ = ga * currentEEDamping_ + (1.0 - ga) * targetDamping;
  currentEEOrientationStiffness_ = ga * currentEEOrientationStiffness_ + (1.0 - ga) * targetOrientationStiffness;
  currentEEOrientationDamping_ = ga * currentEEOrientationDamping_ + (1.0 - ga) * targetOrientationDamping;
  const double targetYawStiffness = dualFree_ && eeFreeYaw_ ? 0.0 : targetOrientationStiffness;
  currentEEYawStiffness_ = ga * currentEEYawStiffness_ + (1.0 - ga) * targetYawStiffness;
  compEETask->positionTask->setGains(currentEEStiffness_, currentEEDamping_);
  setEEOrientationGains();
}

void CollabPegInHoleController::setEEOrientationGains()
{
  if(!eeFreeYaw_ && std::abs(currentEEYawStiffness_ - currentEEOrientationStiffness_) < 1e-9)
  {
    compEETask->orientationTask->setGains(currentEEOrientationStiffness_, currentEEOrientationDamping_);
    return;
  }
  const double k = currentEEOrientationStiffness_;
  compEETask->orientationTask->setGains(Eigen::Vector3d(k, k, currentEEYawStiffness_),
                                        Eigen::Vector3d::Constant(currentEEOrientationDamping_));
}

double CollabPegInHoleController::toolYawDeg() const
{
  // sva rotations map world to body: the tool x axis in the world is the first row.
  const Eigen::Matrix3d E = measuredToolPose().rotation();
  return std::atan2(E(0, 1), E(0, 0)) * 180.0 / M_PI;
}

void CollabPegInHoleController::followYawWithTarget()
{
  const Eigen::Matrix3d target = compEETask->orientationTask->orientation();
  const double targetYaw = std::atan2(target(0, 1), target(0, 0));
  const double yaw = toolYawDeg() * M_PI / 180.0;
  // E_new = E_target * Rz(targetYaw - yaw): the target turned about world z by (yaw - targetYaw).
  compEETask->orientationTask->orientation(target
                                           * Eigen::AngleAxisd(targetYaw - yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix());
}

void CollabPegInHoleController::relatchEETarget()
{
  // With a free-orientation spring, the orientation target stays where Compliant latched it,
  // so the spring has something to pull back to; only the translation follows the hand.
  if(eeFreeOrientationStiffness_ > 0.0)
  {
    compEETask->positionTask->reset();
    if(eeFreeYaw_ && dualFree_)
    {
      followYawWithTarget();
    }
  }
  else
  {
    compEETask->reset();
  }
}

// --- Behaviour-cloned partner ------------------------------------------------------------

std::vector<std::string> CollabPegInHoleController::policyFeatureNames(bool withPhase)
{
  // Mirrors cpih.policy.features.FEATURES. Order is the contract, and PolicyPartner checks
  // this list against the one in the policy file: a policy fed a correctly sized vector in
  // the wrong order emits a plausible wrong force and nothing reports it.
  const std::vector<std::pair<std::string, int>> spec = {
      {"peg_error", 3}, {"hole_velocity", 3}, {"tool_orientation", 4}, {"partner_wrench", 6}, {"q", 7}, {"dq", 7}};
  std::vector<std::string> names;
  for(const auto & [name, width] : spec)
  {
    for(int i = 0; i < width; ++i) { names.push_back(name + "_" + std::to_string(i)); }
  }
  if(withPhase) { names.push_back("phase"); }
  return names;
}

Eigen::VectorXd CollabPegInHoleController::policyFeatures() const
{
  const auto & r = robot();
  const Eigen::Vector3d hole = r.frame(insertion_frame).position().translation();
  const Eigen::Matrix3d toolRotation = r.frame(tool_frame).position().rotation();
  const Eigen::Quaterniond quaternion(toolRotation);

  // Gravity-free and in the world, which is collab_ft_wrench_world -- NOT collab_ft_wrench.
  // The raw sensor reading is dominated by the tool's own 6.5 N, near-constant across every
  // configuration, and a policy trained on it would be reading mostly weight.
  sva::ForceVecd partnerWrench = sva::ForceVecd::Zero();
  if(r.hasForceSensor(ft_sensor)) { partnerWrench = r.forceSensor(ft_sensor).worldWrenchWithoutGravity(r); }

  // The encoder channels, because the dataset's obs/q and obs/dq are qIn and alphaIn.
  const auto & q = r.encoderValues();
  const auto & dq = r.encoderVelocities();

  // 3 + 3 + 4 + 6 + 7 + 7 = 30. Must equal cpih.policy.features.feature_width().
  Eigen::VectorXd x = Eigen::VectorXd::Zero(30);
  x.segment<3>(0) = pegTarget_ - hole;
  x.segment<3>(3) = holeVelocity_;
  x(6) = quaternion.w();
  x(7) = quaternion.x();
  x(8) = quaternion.y();
  x(9) = quaternion.z();
  x.segment<3>(10) = partnerWrench.couple();
  x.segment<3>(13) = partnerWrench.force();
  for(std::size_t i = 0; i < 7 && i < q.size(); ++i) { x(16 + static_cast<Eigen::Index>(i)) = q[i]; }
  for(std::size_t i = 0; i < 7 && i < dq.size(); ++i) { x(23 + static_cast<Eigen::Index>(i)) = dq[i]; }
  return x;
}

namespace
{
// cpih.policy.context's constants, verbatim. Changing one here without changing it there is a
// silent train/serve skew; check_context_agreement.py is what catches it.
constexpr double kCtxTau = 1.0;      // EMA time constant of the running means [s]
// The regression accumulators' time constant is ctxTauFit_ (5 s unless policy.context_estimator
// says otherwise), and f_var's variant ctxFVarWindow_: both name the dataset's export.
constexpr double kCtxRidge = 1e-6;   // holds the fit near zero until the partner has moved the tool
constexpr double kCtxKClip = 2.0;    // kN/m
constexpr double kCtxCClip = 2.0;    // kNs/m
constexpr double kCtxAgeMax = 20.0;  // s
// The rate the episodes are extracted at, and therefore the rate this recursion runs at.
// extract_episodes.py --rate 100 is what every dataset in use was written with.
constexpr double kCtxRate = 0.01;    // s per estimator step
// The extractor's decimation, which this has to reproduce rather than approximate:
//   moving_average(window=10 -> rounded up to 11, zero-phase, reflected edges) then [::10]
// for force, and a plain [::10] stride for the tool pose. So dataset sample i is the mean of
// raw ticks [10i-5, 10i+5] and the position at tick 10i exactly.
constexpr int kCtxStride = 10;       // raw ticks per dataset sample
constexpr int kCtxHalf = 5;          // half the box width
} // namespace

void CollabPegInHoleController::resetPartnerContext()
{
  partnerContext_.setZero();
  ctxPosBar_.setZero();
  ctxForceBar_.setZero();
  ctxPrevPos_.setZero();
  ctxFMagBar_ = ctxFDevBar_ = ctxVMagBar_ = 0.0;
  ctxSxx_ = ctxSxv_ = ctxSvv_ = ctxSxf_ = ctxSvf_ = 0.0;
  ctxSeeded_ = false;
  ctxAge_ = 0.0;
  ctxTick_ = 0;
  ctxFMagWindow_.fill(0.0);
  ctxFMagCount_ = 0;
  ctxForceRing_.fill(Eigen::Vector3d::Zero());
  ctxPosRing_.fill(Eigen::Vector3d::Zero());
  ownForceContext_.setZero();
  ownForceBar_.setZero();
  ownFMagBar_ = 0.0;
  ownSeeded_ = false;
  ownTick_ = 0;
  ownForceRing_.fill(Eigen::Vector3d::Zero());
  probeContext_.setZero();
  initPosRing_.fill(Eigen::Vector3d::Zero());
  initStallClock_ = initHoldLeft_ = initSpeed_ = initActive_ = initAgreeClock_ = initScore_ = 0.0;
  initCount_ = 0;
  prbZBar_ = prbFBar_ = 0.0;
  prbZ1_ = prbZ2_ = prbF1_ = prbF2_ = {};
  prbSeeded_ = false;
}

void CollabPegInHoleController::updateOwnForceContext()
{
  // The same window and schedule as updatePartnerContext()'s force: sample i is the mean of
  // ticks [10i-5, 10i+5] (reflected at the episode start), available at tick 10i+5. A policy
  // query at tick 10k therefore sees samples 0..k-1 -- the one-sample lag the exporter applies.
  const int tick = ownTick_++;
  ownForceRing_[tick % ownForceRing_.size()] = policyForce_;
  if(tick < kCtxHalf || (tick - kCtxHalf) % kCtxStride != 0)
  {
    return;
  }
  const int sample = (tick - kCtxHalf) / kCtxStride;
  Eigen::Vector3d force = Eigen::Vector3d::Zero();
  if(sample == 0)
  {
    force = ownForceRing_[0];
    for(int j = 1; j <= kCtxHalf; ++j)
    {
      force += 2.0 * ownForceRing_[j];
    }
  }
  else
  {
    for(const auto & f : ownForceRing_)
    {
      force += f;
    }
  }
  force /= static_cast<double>(ownForceRing_.size());

  const double a = std::exp(-kCtxRate / kCtxTau);
  if(!ownSeeded_)
  {
    ownForceBar_ = force;
    ownFMagBar_ = force.norm();
    ownSeeded_ = true;
  }
  ownForceBar_ = a * ownForceBar_ + (1.0 - a) * force;
  ownFMagBar_ = a * ownFMagBar_ + (1.0 - a) * force.norm();
  ownForceContext_.head<3>() = ownForceBar_;
  ownForceContext_(3) = ownFMagBar_;
}

namespace
{
// cpih.policy.context's PROBE_* constants, verbatim.
constexpr double kPrbTauHp = 0.25;   // high-pass on both signals [s]
constexpr double kPrbTauLp = 0.3;    // each of the two low-pass stages [s]
constexpr double kPrbZFloor = 1e-5;  // m
constexpr double kPrbKClip = 2.0;    // kN/m
} // namespace

void CollabPegInHoleController::updateProbeContext(double posZ, double forceZ, int sample)
{
  const double aHp = std::exp(-kCtxRate / kPrbTauHp);
  const double aLp = std::exp(-kCtxRate / kPrbTauLp);
  if(!prbSeeded_)
  {
    prbZBar_ = posZ;
    prbFBar_ = forceZ;
    prbSeeded_ = true;
  }
  prbZBar_ = aHp * prbZBar_ + (1.0 - aHp) * posZ;
  prbFBar_ = aHp * prbFBar_ + (1.0 - aHp) * forceZ;
  // The probe's phase at dataset sample `sample` is 2 pi f (0.01 sample): the same clock the
  // probe itself runs on (episodeTick_ + 1 at tick 10 sample).
  const std::complex<double> ph = std::polar(1.0, -2.0 * M_PI * probeFrequency_ * sample * kCtxRate);
  prbZ1_ = aLp * prbZ1_ + (1.0 - aLp) * (posZ - prbZBar_) * ph;
  prbF1_ = aLp * prbF1_ + (1.0 - aLp) * (forceZ - prbFBar_) * ph;
  prbZ2_ = aLp * prbZ2_ + (1.0 - aLp) * prbZ1_;
  prbF2_ = aLp * prbF2_ + (1.0 - aLp) * prbF1_;
  const double kb = -(prbF2_ * std::conj(prbZ2_)).real() / (std::norm(prbZ2_) + kPrbZFloor * kPrbZFloor);
  probeContext_(0) = std::clamp(kb / 1000.0, -kPrbKClip, kPrbKClip);
  probeContext_(1) = 2000.0 * std::abs(prbZ2_);
}

void CollabPegInHoleController::updateTaskContext()
{
  const auto & r = robot();
  if(!r.hasFrame(tool_frame)) { return; }
  // The position sent in measured_eef_pose, so the velocity is that signal's derivative.
  const Eigen::Vector3d p = r.frame(tool_frame).position().translation();
  if(!taskVelSeeded_)
  {
    taskPrevPos_ = p;
    taskVelSeeded_ = true;
  }
  const double dt = timeStep;
  const double a = std::exp(-dt / std::max(taskVelocityTau_, 1e-6));
  taskContext_.head<3>() = a * taskContext_.head<3>() + (1.0 - a) * (p - taskPrevPos_) / dt;
  taskPrevPos_ = p;
  // "plan": what the task requires (the trial's plan); "A": only what A's screen shows.
  const bool viewA = taskContextView_ == "A";
  const int seat = viewA ? cues_.seatShownToA() : cues_.taskSeat();
  if(seat >= 0 && seat < static_cast<int>(cues_.seatOffsets().size()))
  {
    taskContext_.segment<3>(3) = collectionSeat_ + cues_.seatOffsets()[static_cast<size_t>(seat)] - p;
    taskContext_(6) = 1.0;
  }
  else
  {
    taskContext_.segment<3>(3).setZero();
    taskContext_(6) = 0.0;
  }
  const bool zoneOn = viewA ? cues_.zoneShownToA() : cues_.zoneActive();
  taskContext_(7) = zoneOn ? 1.0 : 0.0;
  // Signed horizontal distance from the plate to the keep-out zone's edge, the same test the cue
  // protocol uses for "inside": positive while outside (the room left), negative inside, 0 with no
  // zone (the flag above tells that apart from standing on the edge).
  const int zseat = zoneOn ? cues_.zoneSeat() : -1;
  if(zseat >= 0 && zseat < static_cast<int>(cues_.seatOffsets().size()))
  {
    const Eigen::Vector3d c = collectionSeat_ + cues_.seatOffsets()[static_cast<size_t>(zseat)];
    taskContext_(8) = (c - p).head<2>().norm() - cues_.zoneRadius();
  }
  else
  {
    taskContext_(8) = 0.0;
  }
}

void CollabPegInHoleController::updatePartnerContext()
{
  const auto & r = robot();
  Eigen::Vector3d pos = r.frame(tool_frame).position().translation();  // replaced by the strided sample
  Eigen::Vector3d force = Eigen::Vector3d::Zero();  // reassigned below with the decimated mean
  if(r.hasForceSensor(ft_sensor))
  {
    // The same quantity the dataset's collab_ft_wrench_world carries, and the same one
    // policyObservation() puts in its wrench block -- gravity-free, world frame.
    force = r.forceSensor(ft_sensor).worldWrenchWithoutGravity(r).force();
  }

  // Run FIVE MILLISECONDS BEHIND, which is what makes this exact rather than close.
  //
  // The extractor's box filter is zero-phase -- dataset sample i is the mean of raw ticks
  // [10i-5, 10i+5] -- and a controller has no future samples, so computing the same statistic
  // from a trailing window put the two half a window out of phase. That is not a small effect
  // where it matters: on policy-driven episodes it drove k and c apart by 0.9 and 0.47 against
  // a 0.05 tolerance, worst in the leading regimes and in the first two seconds, because the
  // error scales with how hard the tool is being driven.
  //
  // Waiting until tick 10i+5 gives the window every sample it needs. The context is then 5 ms
  // stale, which is nothing against a 1 s EMA and a 5 s fit -- and it is the same function the
  // training data was built with, rather than a different one that happens to be causal.
  const int tick = ctxTick_++;
  ctxForceRing_[tick % ctxForceRing_.size()] = force;
  ctxPosRing_[tick % ctxPosRing_.size()] = pos;
  if(tick < kCtxHalf || (tick - kCtxHalf) % kCtxStride != 0)
  {
    return;
  }
  const int sample = (tick - kCtxHalf) / kCtxStride;

  // The strided position: tick 10*sample, which is kCtxHalf ticks ago.
  const Eigen::Vector3d sampledPos = ctxPosRing_[(tick - kCtxHalf) % ctxPosRing_.size()];
  Eigen::Vector3d sampledForce = Eigen::Vector3d::Zero();
  if(sample == 0)
  {
    // np.pad(..., mode="reflect") at the start: indices -1..-5 mirror to 1..5, so the first
    // window is x0 plus twice x1..x5, over 11. Reproduced rather than skipped because this
    // sample is what seeds both EMAs.
    sampledForce = ctxForceRing_[0];
    for(int j = 1; j <= kCtxHalf; ++j)
    {
      sampledForce += 2.0 * ctxForceRing_[j];
    }
    sampledForce /= static_cast<double>(ctxForceRing_.size());
  }
  else
  {
    for(const auto & f : ctxForceRing_)
    {
      sampledForce += f;
    }
    sampledForce /= static_cast<double>(ctxForceRing_.size());
  }
  force = sampledForce;
  pos = sampledPos;
  updateProbeContext(pos.z(), force.z(), sample);

  const double dt = kCtxRate;
  const double a = std::exp(-dt / kCtxTau);
  const double aFit = std::exp(-dt / ctxTauFit_);

  if(!ctxSeeded_)
  {
    // Mirrors the exporter's first row: the means start AT the first sample rather than at
    // zero, so the estimate does not spend a second climbing out of the origin.
    ctxPosBar_ = pos;
    ctxForceBar_ = force;
    ctxPrevPos_ = pos;
    ctxSeeded_ = true;
  }

  const Eigen::Vector3d vel = (pos - ctxPrevPos_) / dt;
  ctxPrevPos_ = pos;

  ctxPosBar_ = a * ctxPosBar_ + (1.0 - a) * pos;
  ctxForceBar_ = a * ctxForceBar_ + (1.0 - a) * force;
  const Eigen::Vector3d dx = pos - ctxPosBar_;
  const Eigen::Vector3d df = force - ctxForceBar_;

  const double fMag = force.norm();
  const double vMag = vel.norm();
  ctxFMagBar_ = a * ctxFMagBar_ + (1.0 - a) * fMag;
  ctxFDevBar_ = a * ctxFDevBar_ + (1.0 - a) * std::pow(fMag - ctxFMagBar_, 2);
  ctxVMagBar_ = a * ctxVMagBar_ + (1.0 - a) * vMag;

  // One isotropic (k, c) shared by the three axes: the partner model IS an isotropic
  // spring-damper, so fitting per-axis would divide the same excitation three ways.
  ctxSxx_ = aFit * ctxSxx_ + dx.dot(dx);
  ctxSxv_ = aFit * ctxSxv_ + dx.dot(vel);
  ctxSvv_ = aFit * ctxSvv_ + vel.dot(vel);
  ctxSxf_ = aFit * ctxSxf_ + dx.dot(df);
  ctxSvf_ = aFit * ctxSvf_ + vel.dot(df);

  Eigen::Matrix2d g;
  g << ctxSxx_ + kCtxRidge, ctxSxv_, ctxSxv_, ctxSvv_ + kCtxRidge;
  double k = 0.0, c = 0.0;
  if(g.determinant() > 1e-18)
  {
    const Eigen::Vector2d sol = g.colPivHouseholderQr().solve(Eigen::Vector2d(ctxSxf_, ctxSvf_));
    k = sol(0);
    c = sol(1);
  }

  partnerContext_(0) = ctxFMagBar_;
  // The trailing window is kept whichever variant is served, so switching is a config change.
  ctxFMagWindow_[static_cast<std::size_t>(ctxFMagCount_) % ctxFMagWindow_.size()] = fMag;
  ++ctxFMagCount_;
  if(ctxFVarWindow_)
  {
    // numpy's std over fmag[max(t-99, 0) : t+1]: population, two-pass.
    const int n = std::min(ctxFMagCount_, static_cast<int>(ctxFMagWindow_.size()));
    double mean = 0.0, var = 0.0;
    for(int j = 0; j < n; ++j) { mean += ctxFMagWindow_[static_cast<std::size_t>(j)]; }
    mean /= n;
    for(int j = 0; j < n; ++j) { var += std::pow(ctxFMagWindow_[static_cast<std::size_t>(j)] - mean, 2); }
    partnerContext_(1) = std::sqrt(var / n);
  }
  else
  {
    partnerContext_(1) = std::sqrt(std::max(ctxFDevBar_, 0.0));
  }
  partnerContext_(2) = ctxVMagBar_;
  partnerContext_(3) = std::clamp(k / 1000.0, -kCtxKClip, kCtxKClip);
  partnerContext_(4) = std::clamp(c / 1000.0, -kCtxCClip, kCtxCClip);
  partnerContext_(5) = std::min(ctxAge_, kCtxAgeMax);
  if(ctxOverrideTime_ >= 0.0 && ctxAge_ >= ctxOverrideTime_)
  {
    // The estimator keeps running underneath, so the log of its own state is unaffected.
    partnerContext_.head<5>() = ctxOverride_;
  }
  if(initStallSpeed_ > 0.0)
  {
    // Speed over the last 0.1 s of strided samples: one sample is too noisy to call a stall.
    initPosRing_[static_cast<std::size_t>(sample) % initPosRing_.size()] = pos;
    const int back = std::min(sample, static_cast<int>(initPosRing_.size()) - 1);
    initSpeed_ = back > 0 ? (pos - initPosRing_[static_cast<std::size_t>(sample - back) % initPosRing_.size()]).norm()
                                / (back * dt)
                          : 0.0;
    initActive_ = 0.0;
    // partnerContext_ still holds this tick's estimate here; the override is applied below.
    if(initRelease_) { initScore_ = initReleaseW_.dot(partnerContext_.head<5>()) + initReleaseB_; }
    if(initHoldLeft_ > 0.0)
    {
      initHoldLeft_ -= dt;
      initActive_ = 1.0;
      if(initRelease_)
      {
        initAgreeClock_ = initScore_ >= 0.0 ? initAgreeClock_ + dt : 0.0;
        if(initAgreeClock_ >= initReleaseTime_ - 1e-9) { initHoldLeft_ = 0.0; }
      }
    }
    else if(ctxAge_ >= initMinAge_)
    {
      initStallClock_ = initSpeed_ < initStallSpeed_ ? initStallClock_ + dt : 0.0;
      if(initStallClock_ >= initStallTime_ - 1e-9)
      {
        initHoldLeft_ = initHold_ - dt;
        initStallClock_ = 0.0;
        initAgreeClock_ = 0.0;
        initActive_ = 1.0;
        ++initCount_;
      }
    }
    if(initActive_ > 0.0) { partnerContext_.head<5>() = initValues_; }
  }
  ctxAge_ += dt;  // so the first step reports 0, exactly as the exporter's first row does
}

Eigen::VectorXd CollabPegInHoleController::policyObservation() const
{
  const auto & r = robot();

  const auto & q = r.encoderValues();
  const auto & dq = r.encoderVelocities();

  const sva::PTransformd & X_0_tool = r.frame(tool_frame).position();
  // Rebuilt from the quaternion rather than used directly, so this is the same matrix the
  // training data's quaternion produced when RMB reconstructed it. The two agree, but going
  // through the quaternion is what makes that a fact rather than a hope.
  const Eigen::Matrix3d rotation = Eigen::Quaterniond(X_0_tool.rotation()).toRotationMatrix();

  sva::ForceVecd wrench = sva::ForceVecd::Zero();
  if(r.hasForceSensor(ft_sensor)) { wrench = r.forceSensor(ft_sensor).worldWrenchWithoutGravity(r); }

  // 7 + 7 + 9 + 6 = 29, and the order is RMB's --state_keys order:
  // measured_joint_pos, measured_joint_vel, measured_eef_pose, measured_eef_wrench.
  // With partner context on it is 35, and the extra block goes LAST because --state_keys
  // concatenates in the order given and measured_partner_context is named last there.
  // The own-force block, when on, comes after it: measured_own_force_context is named after
  // measured_partner_context in --state_keys.
  // The task block, when on, is last of all: measured_task_context is named last.
  const Eigen::Index width = 29 + (policyPartnerContext_ ? 6 : 0) + (policyOwnForceContext_ ? 4 : 0)
                             + (policyProbeContext_ ? 2 : 0) + (policyTaskContext_ ? 9 : 0);
  Eigen::VectorXd x = Eigen::VectorXd::Zero(width);
  for(std::size_t i = 0; i < 7 && i < q.size(); ++i) { x(static_cast<Eigen::Index>(i)) = q[i]; }
  for(std::size_t i = 0; i < 7 && i < dq.size(); ++i) { x(7 + static_cast<Eigen::Index>(i)) = dq[i]; }
  x.segment<3>(14) = X_0_tool.translation();
  // ROWS of the rotation matrix, not columns. See the header.
  x.segment<3>(17) = rotation.row(0);
  x.segment<3>(20) = rotation.row(1);
  // Force first, then couple -- the opposite of how ForceVecd stores them.
  x.segment<3>(23) = wrench.force();
  x.segment<3>(26) = wrench.couple();
  if(policyPartnerContext_)
  {
    x.segment<6>(29) = partnerContext_;
  }
  if(policyOwnForceContext_)
  {
    x.segment<4>(29 + (policyPartnerContext_ ? 6 : 0)) = ownForceContext_;
  }
  if(policyProbeContext_)
  {
    x.segment<2>(29 + (policyPartnerContext_ ? 6 : 0) + (policyOwnForceContext_ ? 4 : 0)) = probeContext_;
  }
  if(policyTaskContext_)
  {
    x.tail<9>() = taskContext_;
  }
  return x;
}

void CollabPegInHoleController::aimedPoint(const mc_rbdyn::Robot & robot,
                                           const std::string & body,
                                           const Eigen::Vector3d & point,
                                           Eigen::Vector3d & position,
                                           Eigen::Vector3d & velocity)
{
  const sva::PTransformd & X_0_b = robot.bodyPosW(body);
  // sva stores the rotation as world->body, so the transpose maps a body-frame offset back
  // into the world.
  const Eigen::Vector3d offsetW = X_0_b.rotation().transpose() * point;
  position = X_0_b.translation() + offsetW;
  const sva::MotionVecd & V_0_b = robot.bodyVelW(body);
  velocity = V_0_b.linear() + V_0_b.angular().cross(offsetW);
}

void CollabPegInHoleController::updateIntentReference(const Eigen::Vector3d & predicted)
{
  const double interval = timeStep * policyDecimation_;
  // The rate limit is applied in the policy's OWN action space, before a relative prediction
  // is turned back into a world point. That is not a detail: the limit exists to stop a chunk
  // landing far from the last one, which is a statement about the *prediction*, and in the
  // relative space the reference is also supposed to follow the hand. Limiting the rebuilt
  // point makes those two fight -- at 0.25 m/s and a 10 ms step the budget is 2.5 mm while the
  // hand alone moves up to 1.8 mm, so the limiter spends its allowance on the arm's own motion,
  // the reference falls behind the hand it should be tracking, and `intent - hand` *grows*.
  // Measured before the fix: median 31 mm but a 630 mm maximum, limiter firing on 60 % of
  // ticks. For an absolute policy the two spaces are the same and nothing here changes.
  //
  // This is the policy channel's version of conditionExternalTorques(): the same argument,
  // that a magnitude the arm cannot answer empties the QP's constraint set, applied to the
  // one input that reaches the solver without passing through it. Off by default.
  Eigen::Vector3d command = predicted;
  policyIntentLimited_ = false;
  // `haveLastCommand_` gates it: the first prediction of an episode has nothing to be a step
  // from, and limiting it against a stale anchor would drag the partner back towards where
  // the previous episode ended. That first point can still stretch the spring arbitrarily far
  // -- which is what `max_force` is for. The two bounds cover different halves of the
  // problem, and neither substitutes for the other.
  if(policyMaxIntentSpeed_ > 0.0 && haveLastCommand_)
  {
    const Eigen::Vector3d step = command - lastCommand_;
    const double reach = policyMaxIntentSpeed_ * interval;
    const double asked = step.norm();
    if(asked > reach)
    {
      // The direction is kept and only the distance is spent, so a limited step is still
      // heading where the policy asked -- it just takes more policy steps to arrive.
      command = lastCommand_ + step * (reach / asked);
      policyIntentLimited_ = true;
    }
  }
  lastCommand_ = command;
  haveLastCommand_ = true;

  // Low-pass the displacement before it becomes a reference. AFTER lastCommand_ is stored, so
  // the rate limiter keeps measuring steps between raw predictions: the two bounds answer
  // different questions -- how far a chunk jumped, and how fast the command wobbles -- and
  // chaining them would let the filter hide the jumps the limiter exists to catch.
  //
  // Applied to the displacement rather than to the rebuilt point, for the reason the limiter's
  // own comment gives: in the relative space the reference is supposed to follow the hand, and
  // smoothing the sum would fight that and make `intent - hand` grow.
  if(policyIntentFilterTau_ > 0.0)
  {
    if(!haveFilteredCommand_)
    {
      // Seeded from the episode's first command rather than from zero: starting at the origin
      // would drag the opening reference towards the hand and spend the first second climbing
      // back out, which is the window leader-A-stiff can least afford.
      filteredCommand_ = command;
      haveFilteredCommand_ = true;
    }
    else
    {
      const double a = std::exp(-interval / policyIntentFilterTau_);
      filteredCommand_ = a * filteredCommand_ + (1.0 - a) * command;
    }
    command = filteredCommand_;
  }

  // A relative policy predicts where its hand should go *from where its hand is*. Everything
  // below this line -- the reference velocity, the impedance, the saturation, the refAccel_
  // injection -- then sees the same absolute reference it always did.
  Eigen::Vector3d intent = command;
  if(policyRelativeIntent_)
  {
    Eigen::Vector3d handPos = Eigen::Vector3d::Zero();
    Eigen::Vector3d handVel = Eigen::Vector3d::Zero();
    aimedPoint(robot(), policyRefBody_, policyRefPoint_, handPos, handVel);
    intent += handPos;
  }
  // The derivative of a prediction, so it carries the prediction's error: filtered, and the
  // first step taken as zero rather than as a step from an arbitrary initial value. Taken in
  // world frame in both action spaces, because it is fed to the impedance against the hand's
  // world velocity -- for a relative policy that correctly makes it (hand velocity + rate of
  // change of the displacement), which is what the demonstrator's own vRef is.
  const Eigen::Vector3d raw = haveLastIntent_ ? Eigen::Vector3d((intent - lastIntent_) / interval)
                                              : Eigen::Vector3d(Eigen::Vector3d::Zero());
  policyRefVelocity_ = policyVelocityFilter_ * raw + (1.0 - policyVelocityFilter_) * policyRefVelocity_;
  policyIntent_ = intent;
  lastIntent_ = intent;
  haveLastIntent_ = true;
}

Eigen::Vector3d CollabPegInHoleController::intentForce()
{
  Eigen::Vector3d handPos = Eigen::Vector3d::Zero();
  Eigen::Vector3d handVel = Eigen::Vector3d::Zero();
  aimedPoint(robot(), policyRefBody_, policyRefPoint_, handPos, handVel);

  Eigen::Vector3d force = policyStiffness_.cwiseProduct(policyIntent_ - handPos)
                          + policyDamping_.cwiseProduct(policyRefVelocity_ - handVel);
  const double norm = force.norm();
  // The same saturation the simulated partner applies: a human is not an ideal spring, and
  // without it an initial offset produces a transient no arm could apply.
  policySaturated_ = norm > policyMaxForce_;
  if(policySaturated_ && norm > 1e-9) { force *= policyMaxForce_ / norm; }
  return force;
}

void CollabPegInHoleController::updatePolicyPartner()
{
  // `recording_` is the same gate the partner this policy replaces runs behind
  // (SimHumanPartner::update: `acting = phase == Recording`). Without it the policy starts
  // pushing the instant the end-effector is freed, while the arm is still at its home pose --
  // an observation nothing in the training set resembles. The predicted intent is then far
  // from the hand, person A's 520 N/m spring saturates at its 80 N ceiling immediately, and
  // the QP dies on the first tick of the Compliant state with "QLD fail code = 144".
  if(!policyEnabled_ || (!policy_ && !replay_ && !remote_) || !eeInSolver_ || !recording_)
  {
    // Zero it rather than leaving it: refAccel_ persists across ticks and compEETask->reset()
    // does not clear it, so a stale feed-forward would keep pushing after the episode.
    if(compEETask) { compEETask->refAccel(Eigen::Vector6d::Zero()); }
    policyForce_.setZero();
    probeForce_ = 0.0;
    policyAccel_.setZero();
    policyWrenchNorm_ = 0.0;
    // The intent's derivative must not survive a gap in which the arm kept moving: resuming
    // with a stale reference velocity injects a `kd vRef` term from before the pause.
    policyRefVelocity_.setZero();
    haveLastIntent_ = false;
    haveLastCommand_ = false;
    haveFilteredCommand_ = false;
    policySaturated_ = false;
    policyIntentLimited_ = false;
    // The anchor is per-episode: it is taken again, from wherever the next episode's hand
    // starts, exactly as SimHumanPartner rebases its own plan at each episode start.
    haveReplayAnchor_ = false;
    return;
  }

  auto & r = robot();
  if(!policyJac_)
  {
    policyJac_ = std::make_unique<rbd::Jacobian>(r.mb(), policyBody_, policyPoint_);
  }
  const Eigen::Vector3d hole = r.frame(insertion_frame).position().translation();

  const bool policyStep = policyTick_ % policyDecimation_ == 0;
  if(policyOutputKind_ == "force")
  {
    if(policyStep)
    {
      const double interval = timeStep * policyDecimation_;
      // Not a ternary: the two Eigen expression types have no common type to collapse to.
      if(haveLastHole_) { holeVelocity_ = (hole - lastHole_) / interval; }
      else { holeVelocity_.setZero(); }
      lastHole_ = hole;
      haveLastHole_ = true;
      policyForce_ = policy_->predict(policyFeatures()).head<3>();
    }
  }
  else
  {
    // The *intent* is predicted at the policy rate and held; the *force* is recomputed every
    // tick from it. That asymmetry is the point: an impedance held constant between policy
    // steps is not a spring, it is a constant push, and it would not react to the arm moving
    // under it in the 9 ms between predictions. The demonstrating partner evaluated its own
    // spring every tick against a reference it interpolated -- this is the same shape.
    if(replay_ && !haveReplayAnchor_)
    {
      // Taken at the first recording tick, before anything has moved, because that is the
      // moment the recording's own plan was rebased. Taking it later would fold whatever the
      // dyad had already done into the offset.
      Eigen::Vector3d handPos = Eigen::Vector3d::Zero();
      Eigen::Vector3d handVel = Eigen::Vector3d::Zero();
      aimedPoint(r, policyRefBody_, policyRefPoint_, handPos, handVel);
      replay_->anchor(handPos);
      haveReplayAnchor_ = true;
      mc_rtc::log::info("[CollabPegInHoleController] replay anchored at [{:.4f} {:.4f} {:.4f}], {:.1f} mm from the "
                        "recording's own start",
                        handPos.x(), handPos.y(), handPos.z(), 1000.0 * replay_->offset().norm());
    }
    // One ternary, and everything after it is shared. A replay is worth running only if the
    // code it runs through is bit-for-bit the code a policy runs through; a second branch
    // below this line would make the result unfalsifiable.
    if(remote_)
    {
      // Every tick, not only on policy steps: a chunk that has arrived should be installed as
      // soon as it exists, and a poll that finds nothing is one non-blocking recv returning
      // EAGAIN. Nothing here can block the loop.
      remote_->poll();
      if(policyStep)
      {
        remote_->observe(policyObservation());
        // After observing, so the request carries the freshest history; and while actions
        // remain, so the answer lands before they run out. Waiting for the chunk to empty
        // would starve every tick of one inference.
        if(remote_->needsRefill())
        {
          remote_->request();
        }
      }
      if(!remote_->ready())
      {
        // The first round trip of an episode: asked, not yet answered. The partner has not
        // decided where to go, so it does not push. The alternative is an intent of zero,
        // which is the world origin -- the spring would pull the arm off its home pose with
        // everything it has. Lasts one inference, once per episode.
        if(compEETask)
        {
          compEETask->refAccel(Eigen::Vector6d::Zero());
        }
        policyForce_.setZero();
        probeForce_ = 0.0;
        policyAccel_.setZero();
        policyWrenchNorm_ = 0.0;
        ++policyTick_;
        return;
      }
      if(policyStep)
      {
        updateIntentReference(remote_->next().head<3>());
      }
    }
    else if(policyStep)
    {
      // +1: run() calls this BEFORE incrementing episodeTick_, and startEpisode sets it to
      // -1 so that the first recorded *sample* carries tick 0. So the tick this call will be
      // logged under is one ahead of the member, and indexing on the member directly would
      // play the recording back one control tick early.
      updateIntentReference(replay_ ? replay_->at(episodeTick_ + 1)
                                    : Eigen::Vector3d(policy_->predict(policyObservation()).head<3>()));
    }
    policyForce_ = intentForce();
  }
  if(probeAmplitude_ > 0.0)
  {
    // On the clock of the sample this tick is logged under (episodeTick_ + 1, see the replay
    // above), so sample i of an extracted episode carries A sin(2 pi f 0.01 i) exactly. Every
    // tick rather than per policy step, and after the policy's own force, so neither the
    // decimation nor the force bound reshapes it.
    // The force path holds policyForce_ between policy steps, so last tick's probe is still in it.
    const double held = policyOutputKind_ == "force" && !policyStep ? probeForce_ : 0.0;
    probeForce_ = probeAmplitude_ * std::sin(2.0 * M_PI * probeFrequency_ * (episodeTick_ + 1) * timeStep);
    policyForce_.z() += probeForce_ - held;
  }
  ++policyTick_;

  // f -> joint torques at person A's contact point -> joint acceleration -> task frame.
  // Through joint space on purpose: it is what gives a pure force at an offset point the
  // right angular term at the tool frame.
  const auto nrDof = r.mb().nrDof();
  // rbd::Jacobian::jacobian(mb, mbc) is in the WORLD frame, so the policy's world-frame force
  // maps straight through and the task acceleration comes out world-frame too -- which is what
  // PositionTask::refAccel expects and what CompliantEndEffectorTask feeds it.
  Eigen::MatrixXd contactFull = Eigen::MatrixXd::Zero(6, nrDof);
  policyJac_->fullJacobian(r.mb(), policyJac_->jacobian(r.mb(), r.mbc()), contactFull);
  Eigen::Vector6d wrench6 = Eigen::Vector6d::Zero();
  wrench6.tail<3>() = policyForce_; // pure force, no couple: a point contact adds none
  const Eigen::VectorXd tau = contactFull.transpose() * wrench6;

  rbd::ForwardDynamics fd(r.mb());
  fd.computeH(r.mb(), r.mbc());
  const Eigen::VectorXd accel = fd.H().ldlt().solve(tau);

  Eigen::MatrixXd toolFull = Eigen::MatrixXd::Zero(6, nrDof);
  extWrenchJac_->fullJacobian(r.mb(), extWrenchJac_->jacobian(r.mb(), r.mbc()), toolFull);
  const Eigen::Vector6d taskAccel = toolFull * accel;

  // Gamma by hand: CompliantEndEffectorTask adds refAccel_ OUTSIDE the compliance matrix, so
  // without this the policy would drive axes the operator chose to keep stiff.
  const Eigen::Vector6d gamma = compEETask->getComplianceVector();
  policyAccel_ = gamma.asDiagonal() * taskAccel;
  compEETask->refAccel(policyAccel_);

  // What the trigger sees. The equivalent wrench at the tool frame, matching the units
  // externalWrench_ is in so the two can be added: the force is the same vector, the couple
  // is the moment the offset produces about the tool frame.
  const auto & X_0_b = r.mbc().bodyPosW[static_cast<std::size_t>(r.mb().bodyIndexByName(policyBody_))];
  // policyPoint_ is in BODY coordinates; rotate before adding, or the lever arm is wrong by
  // the body's orientation and the trigger term drifts with the arm's configuration.
  const Eigen::Vector3d contactWorld = X_0_b.rotation().transpose() * policyPoint_ + X_0_b.translation();
  const Eigen::Vector3d lever = contactWorld - r.frame(tool_frame).position().translation();
  const sva::ForceVecd policyWrench(lever.cross(policyForce_), policyForce_);
  policyWrenchNorm_ = policyWrench.vector().norm();
}

// --- Real data collection: the disturbance pulse ------------------------------------------

void CollabPegInHoleController::setCollectionSeat()
{
  collectionSeat_ = measuredToolPose().translation();
  haveCollectionSeat_ = true;
  collectionSeatSetHere_ = true;
  mc_rtc::log::info("[CollabPegInHoleController] Collection seat set to ({:.4f}, {:.4f}, {:.4f})", collectionSeat_.x(),
                    collectionSeat_.y(), collectionSeat_.z());
}

void CollabPegInHoleController::testPulse()
{
  if(requestedState_ != "Compliant" || !eeInSolver_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Test pulse: only in the Compliant state.");
    return;
  }
  if(pulseActive_)
  {
    return;
  }
  // Uniform direction, mean peak and duration: the hands-off test should see a typical pulse.
  startPulse(0.5 * (pulseForceMin_ + pulseForceMax_), 0.5 * (pulseDurationMin_ + pulseDurationMax_),
             std::uniform_real_distribution<double>(-M_PI, M_PI)(pulseRng_), true);
}

void CollabPegInHoleController::startPulse(double peak, double duration, double dirOffset, bool test)
{
  const Eigen::Vector3d tool = measuredToolPose().translation();
  // Away from the seat, horizontally, turned by the drawn offset. Undefined right above the seat
  // (and for a test pulse with no seat): then the offset alone is the direction.
  Eigen::Vector2d away = haveCollectionSeat_ ? Eigen::Vector2d((tool - collectionSeat_).head<2>()) : Eigen::Vector2d::Zero();
  const double base = away.norm() > 0.002 ? std::atan2(away.y(), away.x()) : 0.0;
  const double angle = base + dirOffset;
  pulseDir_ = Eigen::Vector3d(std::cos(angle), std::sin(angle), 0.0);
  pulsePeak_ = peak;
  pulseDuration_ = duration;
  pulseTime_ = 0.0;
  pulseActive_ = true;
  pulseTest_ = test;
  pulseStartPos_ = tool;
  pulseReportLeft_ = duration + 0.5;
  ++pulseCount_;
  mc_rtc::log::info("[CollabPegInHoleController] {} pulse {}: {:.1f} N peak for {:.2f} s towards {:.0f} deg "
                    "({:.0f} mm above, {:.0f} mm beside the seat)",
                    test ? "Test" : "Collection", pulseCount_, peak, duration, angle * 180.0 / M_PI,
                    1000.0 * (tool.z() - collectionSeat_.z()), 1000.0 * away.norm());
}

void CollabPegInHoleController::updateCollectionPulse()
{
  pulseForce_.setZero();
  pulseAccel_.setZero();
  pulseWrenchNorm_ = 0.0;
  const bool compliant = requestedState_ == "Compliant" && eeInSolver_ && compEETask && extWrenchJac_;
  const Eigen::Vector3d tool = measuredToolPose().translation();

  if(pulseReportLeft_ > 0.0)
  {
    pulseReportLeft_ -= timeStep;
    pulseLastMove_ = (tool - pulseStartPos_).head<2>().norm();
  }

  if(!pulseActive_ && pulseEnabled_ && recording_ && pulsePlan_(0) > 0.5 && !pulseFired_ && haveCollectionSeat_
     && compliant && episodeTick_ * timeStep >= pulseMinAge_)
  {
    const double height = tool.z() - collectionSeat_.z();
    const double beside = (tool - collectionSeat_).head<2>().norm();
    if(height < pulseTriggerHeight_ && beside < pulseTriggerRadius_)
    {
      pulseFired_ = true;
      startPulse(pulsePlan_(1), pulsePlan_(2), pulsePlan_(3), false);
    }
  }
  if(!pulseActive_)
  {
    return;
  }
  if(!compliant || (!pulseTest_ && !recording_))
  {
    pulseActive_ = false;
    return;
  }
  pulseTime_ += timeStep;
  const double u = pulseTime_ / pulseDuration_;
  if(u >= 1.0)
  {
    pulseActive_ = false;
    compEETask->refAccel(policyAccel_);
    return;
  }
  // Raised cosine: zero force and zero slope at both ends, so the people feel a push and not a
  // knock. Impulse = peak * duration / 2.
  const double shape = std::sin(M_PI * u);
  pulseForce_ = pulsePeak_ * shape * shape * pulseDir_;

  // Same route as the policy's force (see updatePolicyPartner): J^T at the tool frame, H^-1,
  // back to the tool frame, Gamma by hand so a held axis is not driven.
  auto & r = robot();
  const auto nrDof = r.mb().nrDof();
  Eigen::MatrixXd toolFull = Eigen::MatrixXd::Zero(6, nrDof);
  extWrenchJac_->fullJacobian(r.mb(), extWrenchJac_->jacobian(r.mb(), r.mbc()), toolFull);
  Eigen::Vector6d wrench6 = Eigen::Vector6d::Zero();
  wrench6.tail<3>() = pulseForce_;
  const Eigen::VectorXd tau = toolFull.transpose() * wrench6;
  rbd::ForwardDynamics fd(r.mb());
  fd.computeH(r.mb(), r.mbc());
  const Eigen::VectorXd accel = fd.H().ldlt().solve(tau);
  const Eigen::Vector6d gamma = compEETask->getComplianceVector();
  pulseAccel_ = gamma.asDiagonal() * (toolFull * accel);
  // policyAccel_ is what updatePolicyPartner() set this tick (zero without a policy).
  compEETask->refAccel(policyAccel_ + pulseAccel_);
  // Applied at the tool frame: no couple, the norm is the force's.
  pulseWrenchNorm_ = pulseForce_.norm();
}

void CollabPegInHoleController::requestState(const std::string & state)
{
  requestedState_ = state;
}

const std::string & CollabPegInHoleController::requestedState() const
{
  return requestedState_;
}

void CollabPegInHoleController::postureCompliance(bool compliant)
{
  postureCompliant_ = compliant;
  if(compPostureTask)
  {
    compPostureTask->makeCompliant(compliant);
  }
}

bool CollabPegInHoleController::postureCompliance() const
{
  return postureCompliant_;
}

void CollabPegInHoleController::resumeEpisodesAt(int id)
{
  if(id <= 0)
  {
    return;
  }
  episodeId_ = id;
  datastore().assign<int>("EpisodeId", episodeId_);
  mc_rtc::log::info("[CollabPegInHoleController] Resuming a cell: episodes will be numbered from {}",
                    episodeId_ + 1);
}

void CollabPegInHoleController::startEpisode()
{
  // A double press would otherwise abandon the running episode mid-stream, leaving a recording
  // that never falls back to 0 in the log: close it properly first.
  if(recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Episode {} was still recording - closing it before starting a "
                         "new one (it keeps the outcome '{}').",
                         episodeId_, episodeOutcome_);
    stopEpisode(false);
  }
  ++episodeId_;
  recording_ = true;
  // Per-episode, so every episode's policy steps fall on the same ticks. Left running across
  // episodes, the decimation phase would depend on how long the previous episode happened to
  // be, and the first prediction of an episode could be up to `policyDecimation_` ticks late.
  policyTick_ = 0;
  // Drops the history, the chunk, and any request in flight. The last of those matters most:
  // its answer was computed from the previous episode's observations, and applying it here
  // would be a partner acting on where the arm used to be.
  if(remote_)
  {
    remote_->reset();
  }
  // The estimator is per-episode for the same reason the intent anchor is: the exporter
  // starts each episode's context sequence from that episode's first sample, so carrying
  // state across an episode boundary would put the controller and the training data in
  // different states from tick 0.
  resetPartnerContext();
  // This episode's pulse, drawn now so that the plan is in the log from its first sample.
  pulseFired_ = false;
  pulsePlan_.setZero();
  if(pulseEnabled_)
  {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const bool planned = u01(pulseRng_) < pulseProbability_;
    // Drawn whether or not it is planned, so the stream (and with it every later episode's draw)
    // does not depend on this episode's coin.
    const double peak = pulseForceMin_ + (pulseForceMax_ - pulseForceMin_) * u01(pulseRng_);
    const double duration = pulseDurationMin_ + (pulseDurationMax_ - pulseDurationMin_) * u01(pulseRng_);
    const double offset = (2.0 * u01(pulseRng_) - 1.0) * pulseSpreadDeg_ * M_PI / 180.0;
    // A near-peg start is already inside the pulse's trigger: one disturbance per episode.
    pulsePlan_ << (planned && !nearPegStart() ? 1.0 : 0.0), peak, duration, offset;
  }
  // This episode's cue, on the screens from the first recorded sample.
  cues_.startEpisode(episodeId_, measuredToolPose().translation(), collectionSeat_);
  // run() increments before the logger samples the tick, so -1 here makes the first recorded
  // sample of the episode carry tick 0.
  episodeTick_ = -1;
  episodeLabel_ = "recording";
  episodeOutcome_ = "none";
  datastore().assign<int>("EpisodeId", episodeId_);
  datastore().assign<bool>("Recording", recording_);
  datastore().assign<std::string>("EpisodeLabel", episodeLabel_);
  datastore().assign<std::string>("EpisodeOutcome", episodeOutcome_);
  // NOTE: episodes deliberately stay inside the single session log rather than getting a file
  // each. Both ways of rolling the mc_rtc log over mid-run are unsafe here:
  //  - Logger::open(file, ...) writes no KeyAddedEvent for the already-registered entries, so the
  //    resulting .bin has data rows with no schema and segfaults mc_bin_utils / mc_bin_to_flat;
  //  - Logger::start(name, dt, true) re-declares the entries but names the file from a
  //    second-resolution timestamp, so a stop-then-start inside the same second silently
  //    truncates the episode that just finished.
  // The in-log markers below segment the session log unambiguously; scripts/extract_episodes.py
  // slices on them.
  mc_rtc::log::info("[CollabPegInHoleController] Episode {} started", episodeId_);
}

void CollabPegInHoleController::markEpisode(const std::string & label)
{
  if(!recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] 'Mark {}' pressed while no episode is recording - ignored (start "
                         "an episode first).",
                         label);
    return;
  }
  episodeOutcome_ = label;
  datastore().assign<std::string>("EpisodeOutcome", episodeOutcome_);
  mc_rtc::log::info("[CollabPegInHoleController] Episode {} labelled '{}'", episodeId_, label);
}

void CollabPegInHoleController::stopEpisode(bool deinsertOnSuccess)
{
  if(!recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] 'Stop episode' pressed while nothing is recording - ignored.");
    return;
  }
  if(episodeOutcome_ == "none")
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Episode {} stopped without an outcome - it will be dropped by "
                         "extract_episodes.py --only-success.",
                         episodeId_);
  }
  recording_ = false;
  episodeTick_ = -1;
  episodeLabel_ = "idle";
  if(pulseActive_ && !pulseTest_)
  {
    pulseActive_ = false; // updateCollectionPulse() clears the force on its next tick
  }
  cues_.stopEpisode();
  // episodeOutcome_ is deliberately kept: it must stay valid for the samples of this episode and
  // is only cleared by the next startEpisode().
  datastore().assign<bool>("Recording", recording_);
  datastore().assign<std::string>("EpisodeLabel", episodeLabel_);
  mc_rtc::log::info("[CollabPegInHoleController] Episode {} stopped (outcome '{}')", episodeId_, episodeOutcome_);
  // After the episode is closed, so the lift is never part of a recorded demonstration.
  if(deinsertOnSuccess && deinsertOnSuccess_ && episodeOutcome_ == "success")
  {
    requestDeinsert();
    nextStartPending_ = nextStartAfterLift_ && requestedState_ == "Deinsert";
  }
}

void CollabPegInHoleController::operatorStartEpisode()
{
  startEpisode();
  if(requestedState_ == "Initial")
  {
    requestState("Compliant");
  }
  else if(requestedState_ == "Align")
  {
    // An episode is the people's: the plate is handed back.
    requestState("Compliant");
  }
  else if(requestedState_ == "Deinsert")
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Episode started during "
                         "the de-insert lift: press Go to Compliant after it.");
  }
}

namespace
{
// Logged as collab_gamepad_action on the tick of the press; -1 is a move refused without L1.
enum GamepadAction
{
  GpNone = 0,
  GpStart = 1,
  GpSuccess = 2,
  GpFailure = 3,
  GpStartPose = 4,
  GpDeinsert = 5,
  GpCompliant = 6,
  GpInitial = 7,
  GpAlign = 8,
  GpTestPattern = 9,
  GpBlank = 10,
  GpRedo = 11,
  GpRefused = -1
};

const char * gamepadHelp = "X start  O success  [] failure  |  hold L1: /\\ start pose, up lift, down Compliant, "
                           "left Initial, right Align  |  Options test pattern, Share blank, L1+Share redo trial";
} // namespace

void CollabPegInHoleController::updateGamepad()
{
  gamepadAction_ = GpNone;
  gamepadClock_ += timeStep;
  if(!gamepadActive())
  {
    if(gamepad_.connected())
    {
      gamepad_.close();
    }
    return;
  }
  using B = Gamepad::Button;
  for(const B b : gamepad_.poll(gamepadClock_))
  {
    // Anything that moves the arm on its own needs L1 held, so a bumped pad cannot send it home.
    const bool shift = gamepad_.held(B::L1);
    int action = GpNone;
    const char * what = "";
    switch(b)
    {
      case B::Cross: action = GpStart, what = "Start episode"; break;
      case B::Circle: action = GpSuccess, what = "Success (stop)"; break;
      case B::Square: action = GpFailure, what = "Failure (stop)"; break;
      case B::Triangle: action = shift ? GpStartPose : GpRefused, what = "Go to start pose"; break;
      case B::Up: action = shift ? GpDeinsert : GpRefused, what = "De-insert"; break;
      case B::Down: action = shift ? GpCompliant : GpRefused, what = "Go to Compliant"; break;
      case B::Left: action = shift ? GpInitial : GpRefused, what = "Go to Initial"; break;
      case B::Right: action = shift ? GpAlign : GpRefused, what = "Align"; break;
      case B::Options: action = GpTestPattern, what = "Show the test pattern"; break;
      case B::Share: action = shift ? GpRedo : GpBlank, what = shift ? "Redo the last trial next" : "Blank the screens"; break;
      default: continue;
    }
    switch(action)
    {
      case GpStart: operatorStartEpisode(); break;
      case GpSuccess: finishEpisode("success"); break;
      case GpFailure: finishEpisode("failure"); break;
      case GpStartPose: requestStartPose(); break;
      case GpDeinsert: requestDeinsert(); break;
      case GpCompliant: requestState("Compliant"); break;
      case GpInitial: requestState("Initial"); break;
      case GpAlign: requestAlign(); break;
      case GpTestPattern: cues_.testPattern(); break;
      case GpBlank: cues_.blank(); break;
      case GpRedo: cues_.redoLastTrial(); break;
      default: break;
    }
    gamepadAction_ = action;
    gamepadLast_ = action == GpRefused ? fmt::format("{}: refused, hold L1 ({})", what, Gamepad::name(b))
                                       : fmt::format("{} ({})", what, Gamepad::name(b));
    if(action == GpRefused)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] Game pad: {}", gamepadLast_);
    }
    else
    {
      mc_rtc::log::info("[CollabPegInHoleController] Game pad: {}", gamepadLast_);
    }
  }
}

void CollabPegInHoleController::finishEpisode(const std::string & outcome)
{
  if(!recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] '{}' pressed while no episode is recording - ignored.", outcome);
    return;
  }
  markEpisode(outcome);
  stopEpisode();
}

std::string CollabPegInHoleController::episodeStep() const
{
  if(recording_)
  {
    return fmt::format("episode {} recording ({:.0f} s): press Success or Failure when it ends", episodeId_,
                       episodeTick_ * timeStep);
  }
  if(requestedState_ == "Deinsert")
  {
    return nextStartPending_ ? "lifting off the pegs, then on to the next start: hands off"
                             : "lifting off the pegs: hands off";
  }
  if(requestedState_ == "Align" || alignPending_)
  {
    if(!alignCustom_)
    {
      return "fixture alignment (Align tab): " + alignStatus_;
    }
    // Arrival is read from the move's own status, set when it ends: between the request and
    // the Align state's entry, nothing else says the move has not started yet.
    if(alignStatus_.rfind("at the ", 0) == 0 && !aligning_)
    {
      return "at the " + startPoseName_ + ": take hold, then Start episode";
    }
    if(!aligning_ && (alignRetreating_ || alignStatus_.rfind("stopped", 0) == 0 || alignStatus_.rfind("retreated", 0) == 0))
    {
      return alignStatus_ + "; Go to start pose to try again";
    }
    return alignRetreating_ ? alignStatus_ : "moving to the " + startPoseName_ + ": hands off";
  }
  if(requestedState_ == "Initial")
  {
    return homing_ ? "homing: hands off" : "press Go to start pose (hands off)";
  }
  return "plate free: lift it clear of the pegs, let go, then Go to start pose";
}

bool CollabPegInHoleController::estimatorAvailable() const
{
  return datastore().has("EF_Estimator::isActive");
}

void CollabPegInHoleController::setEstimatorActive(bool active)
{
  if(!estimatorAvailable())
  {
    if(!warnedNoEstimator_)
    {
      mc_rtc::log::warning("[CollabPegInHoleController] ExternalForcesObserver datastore calls unavailable - the "
                           "observer is not in the pipeline; residual-based compliance is disabled.");
      warnedNoEstimator_ = true;
    }
    return;
  }
  if(datastore().call<bool>("EF_Estimator::isActive") != active)
  {
    datastore().call("EF_Estimator::toggleActive");
  }
  if(active)
  {
    // The observer spells this pair differently from the plugin it replaces, but it means the
    // same thing: fold the F/T sensor into the estimate. Here it enters the momentum integral
    // as a known input rather than as a high-passed addition, so it also decides whether
    // EF_Estimator::getResidualOnly is person A alone or both people.
    if(datastore().has("EF_Estimator::isUsingFTSensorMeasurements")
       && !datastore().call<bool>("EF_Estimator::isUsingFTSensorMeasurements"))
    {
      datastore().call("EF_Estimator::toggleFTSensorMeasurements");
    }
    if(datastore().has("EF_Estimator::setGain"))
    {
      datastore().call<void, double>("EF_Estimator::setGain", residualGain_);
    }
  }
}

Eigen::VectorXd CollabPegInHoleController::datastoreVector(const std::string & key, Eigen::Index size) const
{
  // ExternalForcesObserver publishes its torque signals as datastore *calls*, not as stored
  // values the way the ExternalForcesEstimator plugin did - hence call<> rather than get<>.
  if(datastore().has(key))
  {
    return datastore().call<Eigen::VectorXd>(key);
  }
  return Eigen::VectorXd::Zero(size);
}

void CollabPegInHoleController::compliantControlMode(const std::string & mode)
{
  std::string m = mode;
  std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if(m != "torque" && m != "position")
  {
    mc_rtc::log::error("[CollabPegInHoleController] compliant_control_mode '{}': expected torque or position - kept {}",
                       mode, compliantControlMode_);
    return;
  }
  if(recording_)
  {
    mc_rtc::log::warning("[CollabPegInHoleController] Control mode not changed while an episode is recording.");
    return;
  }
  const std::string next = m == "torque" ? "Torque" : "Position";
  if(next != compliantControlMode_)
  {
    compliantControlMode_ = next;
    mc_rtc::log::info("[CollabPegInHoleController] Compliant states will run in {} control (from the next entry into "
                      "Compliant)",
                      m);
  }
}

sva::PTransformd CollabPegInHoleController::measuredToolPose() const
{
  // Torque control is closed loop: robot() is the measured state (and what earlier logs used).
  if(compliantStatesActive_ && datastore().get<std::string>("ControlMode") == "Torque")
  {
    return robot().frame(tool_frame).position();
  }
  if(realRobot().hasFrame(tool_frame))
  {
    return realRobot().frame(tool_frame).position();
  }
  return robot().frame(tool_frame).position();
}

CollabPegInHoleController::~CollabPegInHoleController()
{
  executor_.teardown(*this);
}

void CollabPegInHoleController::addGui()
{
  // Everything a collection session needs, in the order it is used. The other tabs hold the
  // tuning and the one-off tools (Align, test pulse, compliance thresholds).
  gui()->addElement(
      {"Collab", "Episode"},
      mc_rtc::gui::Label("Next step", [this]() { return episodeStep(); }),
      mc_rtc::gui::Button("Go to start pose (hands off)", [this]() { requestStartPose(); }),
      // The operator's start also hands the plate to the people: from Initial it requests
      // Compliant (the Initial state waits for homing to finish first). Only the button does
      // this: SimHumanPartner calls startEpisode() directly and requests its own states, so
      // simulated episodes are unchanged.
      mc_rtc::gui::Button("Start episode", [this]() { operatorStartEpisode(); }),
      mc_rtc::gui::Button("Success (stop)", [this]() { finishEpisode("success"); }),
      mc_rtc::gui::Button("Failure (stop)", [this]() { finishEpisode("failure"); }),
      mc_rtc::gui::Label("Episode id", [this]() { return std::to_string(episodeId_); }),
      mc_rtc::gui::Label("Last outcome", [this]() { return episodeOutcome_; }),
      mc_rtc::gui::ComboInput(
          "Control mode", std::vector<std::string>{"Torque", "Position"}, [this]() { return compliantControlMode_; },
          [this](const std::string & m) { compliantControlMode(m); }),
      mc_rtc::gui::Label("Control mode now",
                         [this]()
                         {
                           const std::string now = datastore().get<std::string>("ControlMode");
                           if(requestedState_ == "Initial")
                           {
                             return now + " (Initial; the episode states will run in " + compliantControlMode_ + ")";
                           }
                           if(now == compliantControlMode_)
                           {
                             return now;
                           }
                           return now + ": " + compliantControlMode_
                                  + " applies at the next entry into Compliant (after a lift, or Go to Initial)";
                         }),
      mc_rtc::gui::Checkbox(
          "Random start pose (else home)", [this]() { return randomStart_; }, [this]() { randomStart_ = !randomStart_; }),
      mc_rtc::gui::Checkbox(
          "Lift off the pegs after a success", [this]() { return deinsertOnSuccess_; },
          [this]() { deinsertOnSuccess_ = !deinsertOnSuccess_; }),
      mc_rtc::gui::Checkbox(
          "... then go to the next start", [this]() { return nextStartAfterLift_; },
          [this]() { nextStartAfterLift_ = !nextStartAfterLift_; }),
      mc_rtc::gui::Checkbox(
          "Near-peg starts", [this]() { return nearPegEnabled_; }, [this]() { nearPegEnabled_ = !nearPegEnabled_; }),
      mc_rtc::gui::NumberInput(
          "Near-peg probability", [this]() { return nearPegProbability_; },
          [this](double v) { nearPegProbability_ = std::clamp(v, 0.0, 1.0); }),
      mc_rtc::gui::Label("This start",
                         [this]()
                         {
                           if(nearPegEnabled_ && !nearPegSeatOk())
                           {
                             return std::string("near-peg starts wait for Set seat here");
                           }
                           return nearPegStart() ? std::string("near-peg") : startOffset_(0) > 0.5 ? std::string("random")
                                                                                                    : std::string("home");
                         }),
      mc_rtc::gui::Checkbox(
          "Pulse disturbance", [this]() { return pulseEnabled_; }, [this]() { pulseEnabled_ = !pulseEnabled_; }),
      mc_rtc::gui::NumberInput(
          "Pulse probability", [this]() { return pulseProbability_; },
          [this](double v) { pulseProbability_ = std::clamp(v, 0.0, 1.0); }),
      mc_rtc::gui::Label("This episode's pulse",
                         [this]()
                         {
                           if(!pulseEnabled_) { return std::string("off"); }
                           if(!recording_) { return std::string("drawn at Start episode"); }
                           if(pulsePlan_(0) < 0.5) { return std::string("none (clean episode)"); }
                           return fmt::format("{:.1f} N, {:.2f} s, {}", pulsePlan_(1), pulsePlan_(2),
                                              pulseFired_ ? "fired" : "armed");
                         }),
      mc_rtc::gui::Label("This episode's cue", [this]() { return cues_.episodeLabel(); }),
      mc_rtc::gui::Button("Set seat here (plate seated on the pegs, once per session)",
                          [this]() { setCollectionSeat(); }),
      mc_rtc::gui::Label("Seat",
                         [this]()
                         {
                           if(!haveCollectionSeat_) { return std::string("none: the pulse cannot fire"); }
                           const Eigen::Vector3d d = measuredToolPose().translation() - collectionSeat_;
                           return fmt::format("{}; tool - seat height {:+.0f} mm, beside {:.0f} mm",
                                              collectionSeatSetHere_ ? "set this session" : "from the config (set it)",
                                              1000.0 * d.z(), 1000.0 * d.head<2>().norm());
                         }),
      // For measuring the fixture: seat the plate on another row and read the pitch (distance) and
      // collection.cues.peg_grid.row_direction_deg (angle) off this line.
      mc_rtc::gui::Label("Tool - seat (to measure the grid)",
                         [this]()
                         {
                           if(!haveCollectionSeat_) { return std::string("no seat yet"); }
                           const Eigen::Vector3d d = measuredToolPose().translation() - collectionSeat_;
                           return fmt::format("dx {:+.1f}, dy {:+.1f} mm: {:.1f} mm at {:+.1f} deg; heading {:+.1f} deg",
                                              1000.0 * d.x(), 1000.0 * d.y(), 1000.0 * d.head<2>().norm(),
                                              std::atan2(d.y(), d.x()) * 180.0 / M_PI, toolYawDeg());
                         }),
      mc_rtc::gui::Label("Start offset from home [mm]",
                         [this]()
                         {
                           return startOffset_(0) > 0.5 ? fmt::format("{:+.0f} {:+.0f} {:+.0f}", 1000.0 * startOffset_(1),
                                                                      1000.0 * startOffset_(2), 1000.0 * startOffset_(3))
                                                        : std::string("- (home)");
                         }));

  gui()->addElement(
      {"Collab", "Mode"},
      mc_rtc::gui::Label("Current mode", [this]() { return datastore().get<std::string>("ControlMode"); }),
      mc_rtc::gui::ComboInput(
          "Compliant control mode", std::vector<std::string>{"Torque", "Position"}, [this]() { return compliantControlMode_; },
          [this](const std::string & m) { compliantControlMode(m); }),
      mc_rtc::gui::Button("Go to Initial", [this]() { requestState("Initial"); }),
      mc_rtc::gui::Button("Go to Compliant", [this]() { requestState("Compliant"); }),
      mc_rtc::gui::Button("De-insert (lift straight up)", [this]() { requestDeinsert(); }),
      mc_rtc::gui::Button("Align (hover over a training seat)", [this]() { requestAlign(); }),
      mc_rtc::gui::Label("De-inserting", [this]() { return deinserting_ ? "yes" : "no"; }));

  gui()->addElement(
      {"Collab", "De-insert"},
      mc_rtc::gui::Checkbox(
          "Lift after a successful stop", [this]() { return deinsertOnSuccess_; },
          [this]() { deinsertOnSuccess_ = !deinsertOnSuccess_; }),
      mc_rtc::gui::NumberInput(
          "Height [m]", [this]() { return deinsertHeight_; },
          [this](double v) { deinsertHeight_ = std::clamp(v, 0.0, 0.25); }),
      mc_rtc::gui::NumberInput(
          "Duration [s]", [this]() { return deinsertDuration_; },
          [this](double v) { deinsertDuration_ = std::max(0.5, v); }),
      mc_rtc::gui::NumberInput(
          "Back off above vertical force [N]", [this]() { return deinsertMaxForce_; },
          [this](double v) { deinsertMaxForce_ = std::max(1.0, v); }),
      mc_rtc::gui::NumberInput(
          "Orientation stiffness", [this]() { return deinsertOrientationStiffness_; },
          [this](double v) { deinsertOrientationStiffness_ = std::max(0.0, v); }),
      mc_rtc::gui::Checkbox(
          "Home afterwards", [this]() { return deinsertHomeAfter_; },
          [this]() { deinsertHomeAfter_ = !deinsertHomeAfter_; }));

  // Fixture alignment. Two ways to use it: (1) Align carries the plate over the chosen training
  // seat and holds it there, the fixture is slid until its pegs are under the holes, and "Hover
  // above seat" lowers the plate to check; (2) in Compliant, seat the plate on the pegs by hand
  // and read how far the fixture is from where it should be.
  std::vector<std::string> seatNames;
  for(const auto & t : alignTargets_)
  {
    seatNames.push_back(t.name);
  }
  gui()->addElement(
      {"Collab", "Align"},
      mc_rtc::gui::Label("Status", [this]() { return alignStatus_; }),
      mc_rtc::gui::ComboInput(
          "Training seat", seatNames,
          [this]() { return alignTargets_.empty() ? std::string{} : alignTargets_[alignTarget_].name; },
          [this](const std::string & name)
          {
            for(std::size_t i = 0; i < alignTargets_.size(); ++i)
            {
              if(alignTargets_[i].name == name && i != alignTarget_)
              {
                alignTarget_ = i;
                if(requestedState_ == "Align")
                {
                  alignCustom_ = false;
                  alignRetreating_ = false;
                  startAlignSegment(alignHoverPose());
                  alignStatus_ = "moving to hover";
                }
              }
            }
          }),
      mc_rtc::gui::NumberInput(
          "Hover above seat [mm]", [this]() { return 1000.0 * alignHover_; },
          [this](double mm)
          {
            // Down to 20 mm below the training seat: the real plate seats ~15 mm lower than the
            // simulated one (2026-11-04 logs), so 0 is not yet on the real pegs.
            alignHover_ = std::clamp(mm / 1000.0, -0.02, 0.20);
            if(requestedState_ == "Align")
            {
              alignCustom_ = false;
              alignRetreating_ = false;
              startAlignSegment(alignHoverPose());
              alignStatus_ = "moving to hover";
            }
          }),
      mc_rtc::gui::Button("Go to the hover pose", [this]() { requestAlign(); }),
      mc_rtc::gui::Checkbox(
          "Free vertical (push the plate down onto the pegs)", [this]() { return alignVerticalFree_; },
          [this]() { alignVerticalFree(!alignVerticalFree_); }),
      mc_rtc::gui::Label("Lowest tool height reached [m]",
                         [this]() { return std::isnan(alignLowestZ_) ? std::string("-") : fmt::format("{:.4f}", alignLowestZ_); }),
      mc_rtc::gui::Label("Lowest - seat height [mm]",
                         [this]()
                         {
                           if(std::isnan(alignLowestZ_) || alignTargets_.empty())
                           {
                             return std::string("-");
                           }
                           // Negative: the plate went lower than the training seat, i.e. the real
                           // pegs (or the fixture) sit that much lower than in simulation.
                           return fmt::format("{:+.1f}", 1000.0 * (alignLowestZ_ - alignTargets_[alignTarget_].position.z()));
                         }),
      mc_rtc::gui::Button("Reset lowest", [this]() { alignLowestZ_ = std::numeric_limits<double>::quiet_NaN(); }),
      mc_rtc::gui::NumberInput(
          "Mean speed [mm/s]", [this]() { return 1000.0 * alignSpeed_; },
          [this](double v) { alignSpeed_ = std::clamp(v / 1000.0, 0.005, 0.15); }),
      mc_rtc::gui::NumberInput(
          "Stop above F/T force [N]", [this]() { return alignMaxForce_; },
          [this](double v) { alignMaxForce_ = std::max(1.0, v); }),
      mc_rtc::gui::Label("Tool - seat, world x y z [mm]",
                         [this]()
                         {
                           const Eigen::Vector4d o = alignOffset();
                           return fmt::format("{:+.1f} {:+.1f} {:+.1f}", 1000.0 * o(0), 1000.0 * o(1),
                                              1000.0 * o(2));
                         }),
      mc_rtc::gui::Label("Tool - seat, yaw [deg]",
                         [this]() { return fmt::format("{:+.2f}", alignOffset()(3) * 180.0 / M_PI); }),
      mc_rtc::gui::Label("Plate seated on the pegs? Move the fixture by",
                         [this]()
                         {
                           const Eigen::Vector4d o = alignOffset();
                           return fmt::format("x {:+.1f} mm, y {:+.1f} mm, turn {:+.2f} deg about the sensor",
                                              -1000.0 * o(0), -1000.0 * o(1), -o(3) * 180.0 / M_PI);
                         }),
      mc_rtc::gui::Transform("Seat (training)",
                             [this]()
                             {
                               return alignTargets_.empty()
                                          ? sva::PTransformd::Identity()
                                          : sva::PTransformd(alignTargets_[alignTarget_].rotation,
                                                             alignTargets_[alignTarget_].position);
                             }),
      mc_rtc::gui::Transform("Hover pose", [this]() { return alignHoverPose(); }));

  gui()->addElement(
      {"Collab", "Compliance"},
      mc_rtc::gui::Checkbox(
          "Free the plate's yaw (turn it by hand while free)", [this]() { return eeFreeYaw_; },
          [this]()
          {
            eeFreeYaw_ = !eeFreeYaw_;
            if(requestedState_ == "Compliant" && eeInSolver_)
            {
              applyEECompliance(dualFree_);
            }
            mc_rtc::log::info("[CollabPegInHoleController] Plate yaw {}", eeFreeYaw_ ? "free while free" : "held");
          }),
      mc_rtc::gui::Label("Plate heading [deg]", [this]() { return fmt::format("{:+.1f}", toolYawDeg()); }),
      mc_rtc::gui::Checkbox(
          "Posture compliant", [this]() { return postureCompliance(); },
          [this]() { postureCompliance(!postureCompliance()); }),
      // Switching it makes a step in the torques the observer integrates: the residual settles
      // within ~0.25 s at residual_gain 20, so flip it with the end-effector holding.
      mc_rtc::gui::Checkbox(
          "Joint torque correction", [this]() { return jointTorqueCorrection_; },
          [this]() { jointTorqueCorrection_ = !jointTorqueCorrection_; }),
      mc_rtc::gui::Checkbox(
          "Re-zero residual while still", [this]() { return residualRezero_; },
          [this]() { residualRezero_ = !residualRezero_; }),
      mc_rtc::gui::Label("Residual re-zeroing now", [this]() { return residualBiasUpdating_ ? "yes" : "no"; }),
      mc_rtc::gui::NumberInput(
          "Wrench damping", [this]() { return wrenchDamping_; },
          [this](double v) { wrenchDamping_ = std::max(0.0, v); }),
      mc_rtc::gui::Label("EE free (dual compliance)", [this]() { return dualFree_ ? "yes" : "no"; }),
      mc_rtc::gui::Label("Trigger source", [this]() { return triggerSource_; }),
      mc_rtc::gui::Label("Trigger norm (raw)", [this]() { return currentWrenchNorm_; }),
      mc_rtc::gui::Label("Trigger norm (smoothed)", [this]() { return triggerWrenchNorm_; }),
      mc_rtc::gui::Label("External wrench norm (A+B)", [this]() { return externalWrench_.vector().norm(); }),
      mc_rtc::gui::Label("Residual wrench norm (A only)", [this]() { return computeResidualWrench().vector().norm(); }),
      mc_rtc::gui::Label("F/T wrench norm (B only)",
                         [this]()
                         {
                           return robot().hasForceSensor(ft_sensor)
                                      ? robot().forceSensor(ft_sensor).wrenchWithoutGravity(robot()).vector().norm()
                                      : 0.0;
                         }),
      mc_rtc::gui::Label("EE stiffness (ramped)", [this]() { return currentEEStiffness_; }),
      mc_rtc::gui::NumberInput(
          "Free above (wrench)", [this]() { return dualForceEnter_; }, [this](double v) { dualForceEnter_ = v; }),
      mc_rtc::gui::NumberInput(
          "Hold below (wrench)", [this]() { return dualForceExit_; }, [this](double v) { dualForceExit_ = v; }),
      mc_rtc::gui::NumberInput(
          "Wrench filter time (s)", [this]() { return wrenchFilterTime_; },
          [this](double v) { wrenchFilterTime_ = v; }),
      mc_rtc::gui::NumberInput(
          "Trigger averaging window (s)", [this]() { return triggerAveragingWindow_; },
          [this](double v) { triggerAveragingWindow_ = v; }),
      mc_rtc::gui::NumberInput(
          "Gain transition time (s)", [this]() { return gainTransitionTime_; },
          [this](double v) { gainTransitionTime_ = v; }));

  // Real data collection tuning: the switches and buttons themselves are on the Episode tab.
  gui()->addElement(
      {"Collab", "Collection"},
      mc_rtc::gui::ArrayInput(
          "Start half-range x y z [mm]", {"x", "y", "z"}, [this]() -> Eigen::Vector3d { return 1000.0 * startRange_; },
          [this](const Eigen::Vector3d & v) { startRange_ = (v / 1000.0).cwiseAbs().cwiseMin(0.15); }),
      mc_rtc::gui::ArrayInput(
          "Pulse peak force min max [N]", {"min", "max"},
          [this]() -> Eigen::Vector2d { return {pulseForceMin_, pulseForceMax_}; },
          [this](const Eigen::Vector2d & v)
          {
            pulseForceMin_ = std::clamp(v(0), 0.0, 15.0);
            pulseForceMax_ = std::clamp(v(1), pulseForceMin_, 15.0);
          }),
      mc_rtc::gui::ArrayInput(
          "Pulse duration min max [s]", {"min", "max"},
          [this]() -> Eigen::Vector2d { return {pulseDurationMin_, pulseDurationMax_}; },
          [this](const Eigen::Vector2d & v)
          {
            pulseDurationMin_ = std::clamp(v(0), 0.05, 1.0);
            pulseDurationMax_ = std::clamp(v(1), pulseDurationMin_, 1.0);
          }),
      mc_rtc::gui::NumberInput(
          "Trigger height above seat [mm]", [this]() { return 1000.0 * pulseTriggerHeight_; },
          [this](double v) { pulseTriggerHeight_ = std::clamp(v / 1000.0, 0.0, 0.2); }),
      mc_rtc::gui::Button("Test pulse now (hands-off check)", [this]() { testPulse(); }),
      mc_rtc::gui::Label("Pulse active", [this]() { return pulseActive_ ? (pulseTest_ ? "yes (test)" : "yes") : "no"; }),
      mc_rtc::gui::Label("Pulses fired", [this]() { return std::to_string(pulseCount_); }),
      mc_rtc::gui::Label("Last pulse moved the plate [mm]",
                         [this]()
                         {
                           return std::isnan(pulseLastMove_) ? std::string("-") : fmt::format("{:.1f}", 1000.0 * pulseLastMove_);
                         }),
      mc_rtc::gui::Label("Seed", [this]() { return std::to_string(pulseSeed_); }));

  // The cue session (see CueProtocol): its own tab, since the Episode tab only needs one line of it.
  cues_.addGui(*gui(), {"Collab", "Cues"});

  gui()->addElement(
      {"Collab", "Game pad"},
      mc_rtc::gui::Checkbox(
          "Use the game pad", [this]() { return gamepadEnabled_; }, [this]() { gamepadEnabled_ = !gamepadEnabled_; }),
      mc_rtc::gui::Label("Status",
                         [this]()
                         {
                           if(!gamepadEnabled_) { return std::string("off"); }
                           if(underSim_ && !gamepadInSim_) { return std::string("off in simulation (gamepad.in_sim)"); }
                           return gamepad_.connected() ? "connected: " + gamepad_.name()
                                                       : "not found at " + gamepad_.device() + " (retrying)";
                         }),
      mc_rtc::gui::Label("Last press", [this]() { return gamepadLast_; }),
      mc_rtc::gui::Label("Buttons", []() { return std::string(gamepadHelp); }));
}

void CollabPegInHoleController::addLog()
{
  const auto nrDof = robot().mb().nrDof();

  // --- Person A channel: joint-torque residual / external torques ---
  logger().addLogEntry("collab_tau_ext", this, [this]() -> Eigen::VectorXd { return robot().externalTorques(); });
  logger().addLogEntry(
      "collab_tau_comp", this, [this, nrDof]() -> Eigen::VectorXd
      { return robot().compensationTorques() ? robot().compensationTorques().value() : Eigen::VectorXd::Zero(nrDof); });
  logger().addLogEntry("collab_alphaD_ext", this, [this]() -> Eigen::VectorXd { return robot().externalTorquesAcc(); });
  logger().addLogEntry("collab_tau_ext_clamped_dofs", this, [this]() -> double { return extTorqueClampedDofs_; });
  // Person A alone. Under the ExternalForcesObserver this is narrower than it was under the
  // ExternalForcesEstimator plugin: the F/T torques go into the momentum integral as a known
  // input, so what is left in the residual is the part the sensor does NOT explain. Under the
  // plugin the same key carried the raw residual, which contained both people. Logs recorded
  // before the migration are not comparable on this entry.
  logger().addLogEntry("collab_residual", this, [this, nrDof]() -> Eigen::VectorXd
                       { return datastoreVector("EF_Estimator::getResidualOnly", nrDof); });
  // Person B alone, in joint space: the observer's own sum(J^T R^T w) over the force sensors.
  logger().addLogEntry("collab_tau_ft", this, [this, nrDof]() -> Eigen::VectorXd
                       { return datastoreVector("EF_Estimator::getFTSensorTorques", nrDof); });

  // --- Person B channel: F/T sensor wrench on the peg piece ---
  logger().addLogEntry("collab_ft_wrench", this,
                       [this]() -> sva::ForceVecd
                       {
                         if(robot().hasForceSensor(ft_sensor))
                         {
                           return robot().forceSensor(ft_sensor).wrench();
                         }
                         return sva::ForceVecd::Zero();
                       });
  logger().addLogEntry("collab_ft_wrench_world", this,
                       [this]() -> sva::ForceVecd
                       {
                         if(robot().hasForceSensor(ft_sensor))
                         {
                           return robot().forceSensor(ft_sensor).worldWrenchWithoutGravity(robot());
                         }
                         return sva::ForceVecd::Zero();
                       });

  // --- Real data collection: randomised start and disturbance pulse ---
  // The PC's clock (Unix time, s) at every tick, so a video recorded on the same PC
  // (learning repo, scripts/record_camera.py) can be put on the log's time line. mc_rtc's own
  // 't' starts at zero with the controller, and the log's file name has whole seconds only.
  logger().addLogEntry("collab_wall_time", this,
                       []()
                       {
                         return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
                             .count();
                       });
  logger().addLogEntry("collab_pulse_force", this, [this]() -> const Eigen::Vector3d & { return pulseForce_; });
  logger().addLogEntry("collab_pulse_active", this, [this]() { return pulseActive_; });
  logger().addLogEntry("collab_pulse_test", this, [this]() { return pulseActive_ && pulseTest_; });
  logger().addLogEntry("collab_pulse_plan", this, [this]() -> Eigen::VectorXd { return Eigen::VectorXd(pulsePlan_); });
  logger().addLogEntry("collab_pulse_count", this, [this]() { return pulseCount_; });
  logger().addLogEntry("collab_pulse_seed", this, [this]() { return pulseSeed_; });
  logger().addLogEntry("collab_collection_seat", this, [this]() -> const Eigen::Vector3d & { return collectionSeat_; });
  logger().addLogEntry("collab_start_offset", this, [this]() -> Eigen::VectorXd { return Eigen::VectorXd(startOffset_); });
  cues_.addLogEntries(logger());
  logger().addLogEntry("collab_gamepad_action", this, [this]() { return gamepadAction_; });
  // --- Fixture alignment ---
  logger().addLogEntry("collab_align_offset", this, [this]() -> Eigen::VectorXd { return Eigen::VectorXd(alignOffset()); });
  logger().addLogEntry("collab_align_target", this, [this]() -> sva::PTransformd { return alignHoverPose(); });
  logger().addLogEntry("collab_aligning", this, [this]() { return aligning_; });
  logger().addLogEntry("collab_align_vertical_free", this, [this]() { return alignVerticalFree_; });
  logger().addLogEntry("collab_align_lowest_z", this, [this]() { return alignLowestZ_; });

  // --- Robot / task state ---
  logger().addLogEntry("collab_tool_pose", this,
                       [this]() -> sva::PTransformd
                       {
                         if(robot().hasFrame(tool_frame))
                         {
                           return robot().frame(tool_frame).position();
                         }
                         return sva::PTransformd::Identity();
                       });
  logger().addLogEntry("collab_insertion_pose", this,
                       [this]() -> sva::PTransformd
                       {
                         if(robot().hasFrame(insertion_frame))
                         {
                           return robot().frame(insertion_frame).position();
                         }
                         return sva::PTransformd::Identity();
                       });

  // --- Episode markers ---
  logger().addLogEntry("collab_episode_id", this, [this]() -> double { return static_cast<double>(episodeId_); });
  logger().addLogEntry("collab_recording", this, [this]() -> bool { return recording_; });
  logger().addLogEntry("collab_episode_label", this, [this]() -> std::string { return episodeLabel_; });
  // Sticky outcome: valid for every sample of the episode, so the extractor can filter on it.
  logger().addLogEntry("collab_episode_outcome", this, [this]() -> std::string { return episodeOutcome_; });
  logger().addLogEntry("collab_episode_tick", this, [this]() -> double { return static_cast<double>(episodeTick_); });
  logger().addLogEntry("collab_posture_compliant", this, [this]() -> bool { return postureCompliant_; });

  // --- Provenance: what the samples were recorded with. The frames/sensor are fixed at load
  // time; the tuning below is editable from the GUI while recording, so it is sampled per tick.
  logger().addLogEntry("collab_meta_tool_frame", this, [this]() -> std::string { return tool_frame; });
  logger().addLogEntry("collab_meta_ft_sensor", this, [this]() -> std::string { return ft_sensor; });
  logger().addLogEntry("collab_meta_insertion_frame", this, [this]() -> std::string { return insertion_frame; });
  logger().addLogEntry("collab_meta_trigger_source", this, [this]() -> std::string { return triggerSource_; });
  // The mode the arm is driven in at this tick ("Position" in Initial, compliant_control_mode in
  // the compliant states): an episode's value says which one its demonstration was made in.
  logger().addLogEntry("collab_meta_control_mode", this,
                       [this]() -> std::string
                       { return datastore().has("ControlMode") ? datastore().get<std::string>("ControlMode") : ""; });
  // In position control robot() -- and so collab_tool_pose -- is the commanded state; this is
  // the encoders' (identical to collab_tool_pose in torque control).
  logger().addLogEntry("collab_tool_pose_measured", this,
                       [this]() -> sva::PTransformd
                       { return robot().hasFrame(tool_frame) ? measuredToolPose() : sva::PTransformd::Identity(); });
  logger().addLogEntry("collab_meta_residual_gain", this, [this]() -> double { return residualGain_; });
  logger().addLogEntry("collab_meta_dual_force_enter", this, [this]() -> double { return dualForceEnter_; });
  logger().addLogEntry("collab_meta_dual_force_exit", this, [this]() -> double { return dualForceExit_; });
  logger().addLogEntry("collab_meta_wrench_filter_time", this, [this]() -> double { return wrenchFilterTime_; });

  // --- Dual-compliance state ---
  // --- Dual-compliance trigger (full external wrench: person A + person B) ---
  // --- Policy partner. Logged whether or not it is enabled, so an episode's record says
  // which of the two produced the demonstration rather than leaving it to the config file.
  logger().addLogEntry("collab_policy_active", this, [this]() -> double { return policyEnabled_ ? 1.0 : 0.0; });
  logger().addLogEntry("collab_policy_force", this, [this]() -> const Eigen::Vector3d & { return policyForce_; });
  logger().addLogEntry("collab_probe_force", this, [this]() { return probeForce_; });
  logger().addLogEntry("collab_initiative_active", this, [this]() { return initActive_; });
  logger().addLogEntry("collab_initiative_speed", this, [this]() { return initSpeed_; });
  logger().addLogEntry("collab_initiative_score", this, [this]() { return initScore_; });
  logger().addLogEntry("collab_probe_context", this, [this]() -> const Eigen::Vector2d & { return probeContext_; });
  logger().addLogEntry("collab_policy_accel", this, [this]() -> const Eigen::Vector6d & { return policyAccel_; });
  logger().addLogEntry("collab_policy_trigger", this, [this]() { return policyWrenchNorm_; });
  // The intent path's own state. Logged even on the force path, where it stays zero: a
  // channel that appears and disappears between runs is one the extractor has to special-case.
  logger().addLogEntry("collab_policy_intent", this, [this]() -> const Eigen::Vector3d & { return policyIntent_; });
  logger().addLogEntry("collab_policy_intent_velocity", this,
                       [this]() -> const Eigen::Vector3d & { return policyRefVelocity_; });
  // Distance from the predicted intent to the point the impedance pulls: the policy's own
  // tracking error, and the thing to read when the dyad moves but does not insert.
  //
  // NaN, not 0, while no prediction has been installed this episode. `policyIntent_` is not
  // cleared between episodes -- and starts at the origin -- so before the first prediction
  // this reads the hand's distance from the world origin, a constant 630 mm that is not a
  // command and that nothing distinguishes from one. It arrived in 15 % of the ticks of a run
  // and went straight into a summary statistic. 0 would be no better: zero stretch is a value
  // the policy can legitimately ask for.
  logger().addLogEntry("collab_policy_intent_error", this,
                       [this]() -> double
                       {
                         if(policyOutputKind_ != "intent" || policyRefBody_.empty() || !haveLastIntent_)
                         {
                           return std::numeric_limits<double>::quiet_NaN();
                         }
                         Eigen::Vector3d position = Eigen::Vector3d::Zero();
                         Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
                         aimedPoint(robot(), policyRefBody_, policyRefPoint_, position, velocity);
                         return (policyIntent_ - position).norm();
                       });
  logger().addLogEntry("collab_policy_saturated", this, [this]() -> double { return policySaturated_ ? 1.0 : 0.0; });
  // The rate limit's own activity. Read it beside `collab_policy_saturated`: a bounded run in
  // which neither ever fires is the unbounded run, whatever the config said.
  logger().addLogEntry("collab_policy_intent_limited", this,
                       [this]() -> double { return policyIntentLimited_ ? 1.0 : 0.0; });
  if(remote_)
  {
    // The number that decides whether a run is a result. A starved tick is one where the
    // server had not answered and the last action was held, so a run with any of them
    // measured the server's latency as much as the policy's predictions.
    logger().addLogEntry("collab_policy_starved", this,
                         [this]() -> double { return remote_ && remote_->starved() ? 1.0 : 0.0; });
    logger().addLogEntry("collab_policy_chunk_left", this,
                         [this]() -> double { return remote_ ? static_cast<double>(remote_->remaining()) : 0.0; });
    logger().addLogEntry("collab_policy_in_flight", this,
                         [this]() -> double { return remote_ && remote_->inFlight() ? 1.0 : 0.0; });
    // Replies that arrived after their episode ended. Should be at most one per episode; more
    // than that means the server is slower than a whole chunk and the run is not usable.
    logger().addLogEntry("collab_policy_discarded", this,
                         [this]() -> double { return remote_ ? static_cast<double>(remote_->discarded()) : 0.0; });
    // Chunks dropped for carrying a non-finite action. Any at all means the server produced a
    // NaN, which is a fault in the checkpoint or the observation, not a hard state.
    logger().addLogEntry("collab_policy_chunk_rejected", this,
                         [this]() -> double { return remote_ ? static_cast<double>(remote_->rejected()) : 0.0; });
  }
  if(!policyReplayPath_.empty())
  {
    // Only when replaying, so a policy log cannot be mistaken for one. The offset says how
    // far this episode started from the recording's own start: near zero means the replay is
    // running in the episode it came from, which is the comparison worth making. `held` marks
    // the ticks past the end of the recording, where the last sample is being held.
    logger().addLogEntry("collab_policy_replay_offset", this,
                         [this]() -> double { return replay_ ? 1000.0 * replay_->offset().norm() : 0.0; });
    logger().addLogEntry("collab_policy_replay_held", this,
                         [this]() -> double { return replay_ && replay_->exhausted(episodeTick_ + 1) ? 1.0 : 0.0; });
  }
  if(logPolicyObservation_)
  {
    // Off by default -- 29 doubles per tick at 1 kHz is real log volume for something no run
    // needs. On, it is the only way to check the observation the controller assembles against
    // the one export_rmb.py wrote from the *same episode*: record a demonstration with this
    // set, and the two vectors must agree frame for frame. That comparison is what proves the
    // pose is rows-not-columns and the wrench force-first, which nothing else would report.
    logger().addLogEntry("collab_policy_observation", this,
                         [this]() -> Eigen::VectorXd { return policyObservation(); });
  }
  // Unconditional, unlike collab_policy_observation above: six doubles is cheap, the estimator
  // runs in every episode anyway, and this channel is how the C++ and Python implementations
  // are held to being the same function. A demonstration is the comparison that matters --
  // it is what the exporter reads -- so gating this on a policy flag would put the check out
  // of reach exactly where it is needed. See scripts/check_context_agreement.py.
  logger().addLogEntry("collab_partner_context", this,
                       [this]() -> Eigen::VectorXd { return partnerContext_; });
  logger().addLogEntry("collab_own_force_context", this,
                       [this]() -> Eigen::VectorXd { return ownForceContext_; });
  logger().addLogEntry("collab_task_context", this, [this]() -> Eigen::VectorXd { return taskContext_; });
  logger().addLogEntry("collab_ext_wrench", this, [this]() -> sva::ForceVecd { return externalWrench_; });
  logger().addLogEntry("collab_ext_wrench_norm", this, [this]() -> double { return externalWrench_.vector().norm(); });
  // The A-only counterpart of collab_ext_wrench, in the same frame and the same units, so the
  // two can be read against each other directly.
  logger().addLogEntry("collab_residual_wrench", this, [this]() -> sva::ForceVecd { return computeResidualWrench(); });
  logger().addLogEntry("collab_residual_wrench_norm", this,
                       [this]() -> double { return computeResidualWrench().vector().norm(); });

  logger().addLogEntry("collab_ee_free", this, [this]() -> bool { return dualFree_; });
  // How far the plate has tilted off level, in degrees. The whole point of the up-vector task,
  // and the number to compare against the 46-53 deg swing that preceded it.
  logger().addLogEntry("collab_ee_tilt_deg", this,
                       [this]() -> double { return eeUpVectorTask ? toolTilt() * 180.0 / M_PI : 0.0; });
  logger().addLogEntry("collab_trigger_norm", this, [this]() -> double { return currentWrenchNorm_; });
  logger().addLogEntry("collab_trigger_norm_filtered", this, [this]() -> double { return filteredWrenchNorm_; });
  logger().addLogEntry("collab_trigger_norm_smoothed", this, [this]() -> double { return triggerWrenchNorm_; });
  logger().addLogEntry("collab_ee_stiffness", this, [this]() -> double { return currentEEStiffness_; });
  logger().addLogEntry("collab_ee_orientation_stiffness", this,
                       [this]() -> double { return currentEEOrientationStiffness_; });
  logger().addLogEntry("collab_ee_orientation_compliant", this, [this]() -> bool { return eeOrientationCompliant_; });
  logger().addLogEntry("collab_ee_free_yaw", this, [this]() -> bool { return eeFreeYaw_; });
  logger().addLogEntry("collab_ee_yaw_stiffness", this, [this]() -> double { return currentEEYawStiffness_; });
  logger().addLogEntry("collab_tool_yaw_deg", this, [this]() -> double { return toolYawDeg(); });
  logger().addLogEntry("collab_tau_correction", this, [this]() -> bool { return jointTorqueCorrection_; });
  logger().addLogEntry("collab_residual_bias", this, [this]() -> const Eigen::VectorXd & { return residualBias_; });
  logger().addLogEntry("collab_residual_bias_updating", this, [this]() -> bool { return residualBiasUpdating_; });
  logger().addLogEntry("collab_deinserting", this, [this]() -> bool { return deinserting_; });
  logger().addLogEntry("collab_deinsert_offset", this, [this]() { return deinsertOffset_; });
  logger().addLogEntry("collab_deinsert_backing_off", this, [this]() -> bool { return deinsertBackingOff_; });
  logger().addLogEntry("collab_wrench_damping", this, [this]() -> double { return wrenchDamping_; });
  logger().addLogEntry("collab_tau_raw", this, [this]() -> const std::vector<double> & { return jointTorquesRaw_; });
  logger().addLogEntry("collab_ft_wrench_norm_nograv", this,
                       [this]() -> double
                       {
                         if(robot().hasForceSensor(ft_sensor))
                         {
                           return robot().forceSensor(ft_sensor).wrenchWithoutGravity(robot()).vector().norm();
                         }
                         return 0.0;
                       });
}
