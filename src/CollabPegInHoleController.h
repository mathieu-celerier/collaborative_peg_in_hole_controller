#pragma once

#include <mc_control/fsm/Controller.h>
#include <mc_tasks/CompliantEndEffectorTask.h>
#include <mc_tasks/CompliantPostureTask.h>
#include <mc_tasks/VectorOrientationTask.h>

#include <RBDyn/Jacobian.h>

#include "CueProtocol.h"
#include "Gamepad.h"
#include "IntentReplay.h"
#include "PolicyPartner.h"
#include "RemotePolicy.h"
#include "api.h"

#include <array>
#include <complex>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

// Residual gains fed to the ExternalForcesObserver. The residual is the
// only observable channel for the person manipulating the arm *behind* the F/T
// sensor (person A); a high gain makes hand-guiding responsive.
#define COLLAB_HIGH_RESIDUAL_GAIN 20.0
#define COLLAB_LOW_RESIDUAL_GAIN 0.5

/** Collaborative peg-in-hole data-collection controller.
 *
 * Two-state FSM built on mc_rtc's explicit compliance & safety framework:
 *  - Initial:   stiff, position-controlled homing / setup (estimator feedback off).
 *  - Compliant: fully compliant torque control so two people can hand-guide the
 *               robot simultaneously for a peg-in-hole insertion demonstration.
 *
 * The controller separates the two human interaction channels so both can be
 * recorded for imitation learning:
 *  - Person A (arm, before the F/T sensor): observed via the joint-torque
 *    residual of the ExternalForcesObserver.
 *  - Person B (peg piece, after the F/T sensor): observed via the F/T sensor
 *    wrench (EEForceSensor).
 */
struct CollabPegInHoleController_DLLAPI CollabPegInHoleController : public mc_control::fsm::Controller
{
  CollabPegInHoleController(mc_rbdyn::RobotModulePtr rm, double dt, const mc_rtc::Configuration & config);
  /** Tears the active state down while this class's members still exist: the base destructor
   * does it too, but only after compEETask and the rest are gone, and the Align and Deinsert
   * teardowns use them (heap corruption on exit in either state). */
  ~CollabPegInHoleController() override;

  bool run() override;

  /** Applies the joint-torque correction (see `jointTorqueCorrection_`), then runs the observers.
   * It has to be here: the pipelines run before run(), and they are what reads the torques. */
  bool runObserverPipelines() override;

  void reset(const mc_control::ControllerResetData & reset_data) override;

  /** Enter the stiff, position-controlled homing state. */
  void switchToInitialState();
  /** Enter the fully-compliant, torque-controlled collaboration state. */
  void switchToCompliantState();
  /** Enter the de-insertion lift: the plate rises straight up by `deinsertHeight_`, stiff in
   * height only. It floats sideways and keeps a spring on its orientation, so the pegs guide it
   * out along their axis before homing moves it sideways.
   * Entered from Compliant only, by a successful "Stop episode" (if enabled) or the GUI. */
  void switchToDeinsertState();
  /** Advance the lift by one control cycle; requests the next state once it is done or aborted. */
  void updateDeinsert();
  /** Drop the lift's feed-forward on leaving the state, however it is left. */
  void stopDeinsert();
  /** Ask for the lift from the Compliant state; warns and does nothing from any other. */
  void requestDeinsert();
  /** Limits above which a lift is abandoned, normally from the configuration. */
  void deinsertLimits(double maxForce, double maxError)
  {
    deinsertMaxForce_ = maxForce;
    deinsertMaxError_ = maxError;
  }

  /** Fixture alignment (real arm): the plate is carried, stiff in all six axes, to
   * `alignHover_` above the tool pose at which a chosen training placement seats (the
   * `align.targets` list), and held there, so the peg fixture can be slid under the plate's
   * holes. Entered from Compliant, or from Initial via Compliant; refused while recording.
   * A move that meets more than `align.max_force` on the F/T or falls `align.max_error` behind
   * retreats to where it started, and stops in place if the retreat is blocked too. */
  void requestAlign();
  void switchToAlignState();
  /** Advance the move by one control cycle; holds the last target once it is reached. */
  void updateAlign();
  /** Drop the move's feed-forward on leaving the state, however it is left. */
  void stopAlign();
  /** Limits above which an alignment move is abandoned, normally from the configuration. */
  void alignLimits(double maxForce, double maxError)
  {
    alignMaxForce_ = maxForce;
    alignMaxError_ = maxError;
  }
  /** The tool frame's offset from the selected training seat: world x, y, z (m) and the yaw
   * about the world vertical (rad). Read with the plate seated on the real pegs, minus this is
   * how far the fixture has to move. */
  Eigen::Vector4d alignOffset() const;
  /** The pose the alignment move is aiming for: the selected seat raised by `alignHover_`. */
  sva::PTransformd alignHoverPose() const;
  const std::string & alignStatus() const
  {
    return alignStatus_;
  }
  /** Free the plate vertically while it is held over the seat: x, y and the orientation stay
   * stiff on the seat, z gets no spring and the disturbance feed-forward, so the plate can be
   * pushed down by hand onto the pegs. It only goes in if the fixture is right in x, y and yaw;
   * the lowest tool height reached is recorded to check the fixture's height. Only once the
   * plate has reached its hover pose; turning it off holds the height it is at. */
  void alignVerticalFree(bool free);
  bool alignVerticalFree() const
  {
    return alignVerticalFree_;
  }
  /** Lowest tool-frame height reached since the vertical axis was last freed (NaN if never). */
  double alignLowestZ() const
  {
    return alignLowestZ_;
  }

  /** Randomised start (real data collection, `collection.start_range`): carry the plate, stiff,
   * with the Align move, to the home tool pose plus a uniform draw in +-start_range (world x, y,
   * z; orientation unchanged), and hold it there for "Start episode". From Initial (after
   * homing) or Compliant; refused while recording. The draw is logged (collab_start_offset)
   * and stays attached to the episodes started from it until the arm homes again. */
  void requestRandomStart();
  /** The Episode tab's "Go to start pose": requestRandomStart() when randomStart_ is on, else
   * the same stiff move to the home tool pose itself (logged as offset [0, 0, 0, 0]). Also
   * accepted during the de-insert lift, which it then follows. */
  void requestStartPose();
  /** The Episode tab's Success / Failure: label and stop in one press (the lift and the move to
   * the next start follow a success when they are ticked). */
  void finishEpisode(const std::string & outcome);
  /** The operator's Start episode (button or game pad): start, and hand the plate to the people. */
  void operatorStartEpisode();
  /** One line telling the operator what to do next, from the state the controller is in. */
  std::string episodeStep() const;

  /** Collection disturbance (real data collection, `collection.pulse`): a short, capped,
   * horizontal force pulse on the plate, near the end of the approach, so the dyad has to
   * recover from a landing off the hole. Decided per episode at startEpisode() (probability,
   * peak, duration, direction), fired once when the tool comes within `trigger_height` above and
   * `trigger_radius` beside the collection seat. Raised-cosine profile, applied at the tool
   * frame through the same joint-space route as the policy's force (refAccel_, Gamma by hand),
   * and added to the free/hold trigger like the policy's force. It never enters
   * externalTorques(), so it is not in either person's channel -- the hands-off test checks
   * that this holds on the real arm. Called every tick from run(), after updatePolicyPartner(). */
  void updateCollectionPulse();
  /** Fire one pulse now (GUI, hands-off leak test): the planned parameters' mean, a random
   * direction. In Compliant only; allowed while recording, and flagged collab_pulse_test. */
  void testPulse();
  /** Latch the current tool position as the seat the pulse trigger is measured against: do it
   * once per session with the plate seated on the pegs. */
  void setCollectionSeat();
  /** For tests and the GUI: the last randomised start ([randomised, dx, dy, dz]), the number of
   * pulses fired, whether one is running, and how far the last one moved the plate sideways. */
  const Eigen::Vector4d & startOffset() const { return startOffset_; }
  const Eigen::Vector3d & collectionSeat() const { return collectionSeat_; }
  const Eigen::Vector4d & pulsePlan() const { return pulsePlan_; }
  bool nearPegStart() const { return startOffset_(0) > 1.5; }
  const CueProtocol & cues() const { return cues_; }
  CueProtocol & cues() { return cues_; }
  int pulseCount() const { return pulseCount_; }
  bool pulseActive() const { return pulseActive_; }
  double pulseLastMove() const { return pulseLastMove_; }
  const sva::PTransformd & homeToolPose() const { return homeToolPose_; }
  bool deinsertOnSuccess() const { return deinsertOnSuccess_; }
  /** Control mode of the compliant states (Compliant, Align, Deinsert): "Torque" (default) or
   * "Position" (`compliant_control_mode`). Position runs the same tasks open-loop and sends the
   * integrated joint positions, so the compliance becomes an admittance: the estimated external
   * torques move the commanded state instead of the motors yielding. Takes effect at the next
   * entry into Compliant. */
  void compliantControlMode(const std::string & mode);
  const std::string & compliantControlMode() const { return compliantControlMode_; }
  /** Whether the compliant states drive the arm, in either control mode. ControlMode alone does not
   * say: in position mode it reads "Position" in Initial and in Compliant alike. */
  bool compliantStatesActive() const { return compliantStatesActive_; }
  bool recording() const { return recording_; }

  /** FSM coordination: which mode the operator has requested. */
  void requestState(const std::string & state);
  const std::string & requestedState() const;

  /** Live posture (null-space) compliance toggle for person A hand-guiding. */
  void postureCompliance(bool compliant);
  bool postureCompliance() const;

  /** Dual-compliance manager: while in the Compliant state, watch the F/T wrench
   * and drop the end-effector stiffness to ~0 when a force is applied (so the
   * plate can be moved freely to perform the insertion), restoring stiffness to
   * hold position once the force is released (hysteresis). Modelled on the
   * monodzukuri / box demo dual-compliance behaviour. */
  void updateDualCompliance();
  /** Reset the end-effector task to its stiff "hold" configuration. */
  void holdEndEffector();
  /** Move the end-effector target onto the current pose: the translation always, the orientation
   * only when there is no free-orientation spring (see `eeFreeOrientationStiffness_`). */
  void relatchEETarget();
  /** Angle between the tool's up axis and world vertical, in radians. */
  double toolTilt() const;
  /** Apply the end-effector compliance for the current free/hold state.
   *
   * Compliance is per-axis, and translation and orientation are not treated alike: see
   * `eeOrientationCompliant_`. */
  void applyEECompliance(bool free);

  /** Episode markers for dataset segmentation.
   *
   * An episode is one recorded demonstration, delimited inside the session log by the
   * `collab_recording` marker. `startEpisode()` opens it, `markEpisode()` attaches a
   * *sticky* outcome that covers the whole episode, `stopEpisode()` closes it. The extractor
   * (`scripts/extract_episodes.py`) segments on the `collab_recording` edges and reads
   * `collab_episode_outcome` to filter successful demonstrations. */
  /** Continue numbering episodes after `id`, for a run that resumes a cell.
   *
   * A solver failure ends the simulator, and with it every episode of that cell that had not
   * run yet -- one process drives all of them. Resuming means launching again for the
   * remainder, and the episodes it records must not reuse the ids the first launch already
   * wrote: `extract_episodes.py` names files from `collab_episode_id`, so a second launch
   * starting at 1 would overwrite the episodes that survived.
   *
   * Called by SimHumanPartner from its `resume_after`, before the first `startEpisode()`.
   */
  void resumeEpisodesAt(int id);

  void startEpisode();
  void markEpisode(const std::string & label);
  /** `deinsertOnSuccess`: with `deinsert.on_success` set, a "success" outcome hands over to the
   * de-insertion lift. False when the stop only closes an episode about to be replaced. */
  void stopEpisode(bool deinsertOnSuccess = true);

  /** Evaluate the behaviour-cloned partner and inject its force at the task level.
   *
   * Called once per tick from run(), ahead of the FSM, so `policyWrenchNorm_` is fresh when
   * updateDualCompliance() reads it in the same tick.
   *
   * The force does NOT act on the robot. It is converted to a task-frame acceleration and
   * handed to compEETask->refAccel(), which is where the demonstrating partner's force
   * arrived from: CompliantEndEffectorTask::update() computes
   *
   *     disturbedAccel_ = refAccel_ + Gamma * (J * H^-1 * tau_ext)
   *
   * so `refAccel_` is the free feed-forward slot beside the estimator's disturbance term.
   * Two consequences that are easy to get wrong and silent when you do:
   *
   * - **Gamma is not applied to refAccel_.** It scales the disturbance term only, so this
   *   applies it by hand. Skip that and the policy drives the angular axes even when
   *   `ee_orientation_compliant` is false, quietly undoing the choice to keep the plate
   *   level while the translation floats.
   * - **The route is through joint space.** J_A^T at person A's contact point, then H^-1,
   *   then the tool Jacobian. That is what makes a pure force at an offset point produce
   *   the right angular term at the tool frame; a direct task-space conversion loses it.
   */
  void updatePolicyPartner();

  /** The observation the policy takes, in cpih.policy.features order.
   *
   * Mirrors `cpih.policy.features.FEATURES` exactly, and `policyFeatureNames()` is checked
   * against the names in the policy file at load time. Note that `q`/`dq` are the *encoder*
   * channels, because the dataset's obs/q and obs/dq are qIn and alphaIn -- feeding the
   * control robot's mbc here would be a different signal wearing the same name.
   */
  Eigen::VectorXd policyFeatures() const;
  static std::vector<std::string> policyFeatureNames(bool withPhase);

  /** The observation a RoboManipBaselines policy takes: 29 values, RMB's own layout.
   *
   * `measured_joint_pos(7) | measured_joint_vel(7) | measured_eef_pose9(9) |
   * measured_eef_wrench(6)`, which is what `scripts/export_rmb.py` wrote into the files it
   * was trained on. Two details carry the whole risk, and neither would raise:
   *
   * - the pose is **translation first**, then the first two **rows** of the rotation matrix
   *   (RMB's `PoseUtils._get_rotation_6d_from_matrix` slices `rot[..., :2, :]`). Columns
   *   instead produce a valid-looking vector that is wrong in six of its entries.
   * - the wrench is **force first**, where mc_rtc's `ForceVecd` is couple first.
   *
   * `scripts/export_onnx.py:pose9_from_pose7` in the learning repo is the tested reference
   * for the first, and it is the same quantity as `collab_ft_wrench_world` for the second.
   */
  Eigen::VectorXd policyObservation() const;

  /** Six numbers describing the partner the policy is currently working with.
   *
   * MUST stay numerically identical to `cpih.policy.context.partner_context` in the learning
   * repo, which computes the same thing at export time; the constants below are that module's,
   * and `scripts/check_context_agreement.py` compares the two on a logged episode. A mismatch
   * here is a silent train/serve skew in the input the policy leans on hardest, and nothing
   * would raise -- the widths would still agree.
   *
   * Why it exists: the six leader x effort regimes differ only in the partners' GAINS, and the
   * 29-value observation names neither leader nor effort. Measured on train9, the leader is
   * recoverable from a 1 s window of wrench and tool motion at 40 %, from 10 s at 83 %, and
   * from this vector at a single instant at up to 90 % -- but `n_obs_steps: 2` is 20 ms of
   * history, so without this the policy cannot tell the regimes apart and learns an average
   * of all six.
   *
   * Layout: f_mean [N] | f_dev [N] | v_mean [m/s] | k [kN/m] | c [kNs/m] | age [s, capped].
   */
  Eigen::Matrix<double, 6, 1> partnerContext() const { return partnerContext_; }
  void updatePartnerContext();
  void resetPartnerContext();
  /** The policy's OWN applied force, as context: 1 s EMA of the force vector and of its
   * magnitude, from the force this controller applied (policyForce_), decimated exactly as the
   * extractor decimates a partner force. cpih.policy.context.own_force_context is the offline
   * twin. Person A acts above the F/T sensor, so the partner context only ever sees B's
   * reaction; this is the push that reaction answers. Called every tick AFTER
   * updatePolicyPartner(), so ring slot t holds the force logged at tick t. */
  void updateOwnForceContext();
  /** Lock-in reading of the probing push: partner B's dynamic stiffness at the probe frequency
   * and the tool's response amplitude, from the same 100 Hz samples as the partner context.
   * cpih.policy.context.probe_context, verbatim; called from updatePartnerContext(). */
  void updateProbeContext(double posZ, double forceZ, int sample);

  /** Position and velocity of a point rigidly attached to a body, world frame.
   *
   * Mirrors `SimHumanPartner::aimedPoint`. The angular cross term is not optional: the hole
   * sits well away from the wrist axis, so the offset point and the body origin have
   * different velocities as soon as the wrist turns.
   */
  static void aimedPoint(const mc_rbdyn::Robot & robot,
                         const std::string & body,
                         const Eigen::Vector3d & point,
                         Eigen::Vector3d & position,
                         Eigen::Vector3d & velocity);

  /** The force an intent-predicting policy produces, through the impedance of the partner it
   * replaces.
   *
   * The policy emits where person A *meant* their hand to be. The force follows from the same
   * spring the simulated partner used -- `f = kp (xRef - x) + kd (vRef - v)`, saturated at
   * that partner's `max_force` -- because reproducing the law is what makes the policy a
   * stand-in for the partner rather than a different actor wearing its name.
   *
   * `vRef` is not predicted: the reference velocity was never an action key. It is a filtered
   * finite difference of the intent instead. Dropping it would leave pure damping, which is a
   * materially different partner during transit, where the demonstrator's `kd vRef` is a
   * large forward term.
   *
   * Split in two because they run at different rates. `updateIntentReference` is called at
   * the policy rate, `intentForce` every control tick: an impedance evaluated only when a new
   * prediction arrives is a constant push between predictions, not a spring, and would not
   * react to the arm moving under it in the 9 ms in between.
   *
   * `policy.max_intent_speed` is applied here, on the way in: what the impedance closes on is
   * the prediction, or the furthest point towards it a hand could have reached in one policy
   * step. See `policyMaxIntentSpeed_`.
   */
  void updateIntentReference(const Eigen::Vector3d & predicted);
  Eigen::Vector3d intentForce();

  // Frames / sensors (configurable per robot module).
  std::string tool_frame;
  std::string ft_sensor;
  std::string insertion_frame;

  // --- Behaviour-cloned partner (replaces person A) ---
  /** Either a `PolicyPartner` reading the YAML the learning repo writes, or an `OnnxBackend`
   * running a RoboManipBaselines checkpoint. Chosen by the file's extension at load time;
   * everything below this line is shared between them. */
  std::unique_ptr<collab::PolicyBackend> policy_;
  /** What the policy's output means: `force` (a world-frame force, applied directly) or
   * `intent` (a point person A's plan aimed at, turned into a force by `intentForce`). Read
   * out of the policy file, never configured -- the two need completely different handling
   * and a config that can disagree with the file will one day disagree with it. */
  std::string policyOutputKind_ = "force";
  bool policyEnabled_ = false;
  std::string policyPath_;
  /** Where the peg is, world frame. Scene knowledge the controller has no other source for.
   * In simulation the plugin knows it and logs it; here it is configured, which is also how
   * it would arrive on the real robot (from calibration or perception). */
  Eigen::Vector3d pegTarget_ = Eigen::Vector3d::Zero();
  bool havePegTarget_ = false;
  /** Person A's contact point: the body they pushed on and where. Must match the partner
   * entry the demonstrations were generated with, or the Jacobian is the wrong one. */
  std::string policyBody_ = "end_effector_link";
  Eigen::Vector3d policyPoint_ = Eigen::Vector3d::Zero();
  /** The policy is trained at the dataset rate (100 Hz), not the control rate. Evaluate it
   * every `policyDecimation_` ticks and hold the force between: it matches the rate the map
   * was fitted at, and costs a tenth of the inference. */
  int policyDecimation_ = 10;
  int policyTick_ = 0;
  Eigen::Vector3d policyForce_ = Eigen::Vector3d::Zero();
  Eigen::Vector6d policyAccel_ = Eigen::Vector6d::Zero();
  /** The policy's contribution to the free/hold trigger. The policy stays out of
   * externalTorques() -- that is the estimate of what the world does, and the policy is not
   * the world -- but the trigger has to see it, or the end-effector re-latches earlier than
   * it did in the demonstrations, where person A's real force fed the same trigger. */
  double policyWrenchNorm_ = 0.0;
  /** Hole position one policy step ago, for the finite difference. The features use a
   * difference over the policy interval, not frame().velocity(): the dataset's velocity is a
   * difference at 100 Hz, and a feed-forward term is not the place to spend that mismatch. */
  Eigen::Vector3d lastHole_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d holeVelocity_ = Eigen::Vector3d::Zero();
  bool haveLastHole_ = false;

  // --- The intent path: policy -> impedance -> force (policyOutputKind_ == "intent") ---
  /** Person A's impedance, copied from the partner this policy replaces. The *nominal* gains,
   * not a per-episode `gain_sigma` draw: there is no person A at evaluation time to draw for,
   * and the demonstrations' perturbations were of the partner, not of the plan. */
  Eigen::Vector3d policyStiffness_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d policyDamping_ = Eigen::Vector3d::Zero();
  double policyMaxForce_ = 0.0;
  /** The point the impedance closes on -- where the replaced partner aimed, which is the
   * point it pushed through. A spring anchored anywhere else is blind to the motion it
   * causes; see SimHumanPartner's Partner docs. */
  /** Whether `measured_partner_context` is appended to the observation, making it 35 wide.
   *
   * Off by default, because every checkpoint trained before this expects exactly 29 and the
   * remote server rejects a mismatched width with rows=0 -- which the controller treats as a
   * dead policy. Turn it on only for a checkpoint trained with the key in --state_keys. */
  bool policyPartnerContext_ = false;
  Eigen::Matrix<double, 6, 1> partnerContext_ = Eigen::Matrix<double, 6, 1>::Zero();
  /** Diagnostic: from this episode time the first five context values are `ctxOverride_`.
   * Negative (the default) never overrides. */
  double ctxOverrideTime_ = -1.0;
  Eigen::Matrix<double, 5, 1> ctxOverride_ = Eigen::Matrix<double, 5, 1>::Zero();
  /** Initiative (`policy.initiative`): when the tool has moved slower than `initStallSpeed_`
   * for `initStallTime_` (after `initMinAge_` into the episode), the first five context values
   * are `initValues_` -- a leading partner's -- for `initHold_` seconds, then the estimate
   * again, and the detector re-arms. A dyad in which both sides wait for the other to lead
   * stands still, and a standstill gives the estimator nothing to revise its belief with; the
   * policy's own leading push is what breaks it, and is itself the test of whether the partner
   * still leads (one who does resists it). Negative stall speed (the default) is inert.
   * With `release_w` (five weights) and `release_b`, `hold` is only a cap: the lead ends once
   * the estimate underneath reads a following partner (release_w . estimate + release_b >= 0)
   * for `initReleaseTime_`. A fixed hold hands back to an estimate that still reads a leader:
   * leading in the pause is a push too small to change it in two seconds. */
  double initStallSpeed_ = -1.0;
  double initStallTime_ = 1.0;
  double initHold_ = 2.0;
  double initMinAge_ = 2.0;
  bool initRelease_ = false;
  Eigen::Matrix<double, 5, 1> initReleaseW_ = Eigen::Matrix<double, 5, 1>::Zero();
  double initReleaseB_ = 0.0;
  double initReleaseTime_ = 1.0;
  double initAgreeClock_ = 0.0;
  /** release_w . estimate + release_b, every step (whether or not a lead is on), for the log. */
  double initScore_ = 0.0;
  Eigen::Matrix<double, 5, 1> initValues_ = Eigen::Matrix<double, 5, 1>::Zero();
  std::array<Eigen::Vector3d, 11> initPosRing_{};
  double initStallClock_ = 0.0;
  double initHoldLeft_ = 0.0;
  double initSpeed_ = 0.0;
  /** 1 while the initiative overrides the context, for the log. */
  double initActive_ = 0.0;
  int initCount_ = 0;
  /** The estimator variant (`policy.context_estimator`), which must be the one the policy's
   * dataset was exported with: cpih.policy.context.partner_context's `fvar` and `tau_fit`.
   * The defaults are the original estimator, which every dataset before 2026-10-14 used.
   * `win` replaces f_var's deviation-from-a-lagging-mean by the std of |F| over the trailing
   * second, which forgets a step in force instead of reading it as variance. */
  bool ctxFVarWindow_ = false;
  double ctxTauFit_ = 5.0;
  /** A probing push (`policy.probe`): a vertical sine of `probeAmplitude_` N at `probeFrequency_`
   * Hz added to whatever the policy applies, phase-locked to the episode clock so the force is a
   * known function of time offline. A stiff partner barely gives way to it and a compliant one
   * does, which is what makes a partner who quietly stops leading observable at all: passively
   * the two look alike (logs/pushscreen/). Zero amplitude (the default) is inert. */
  double probeAmplitude_ = 0.0;
  double probeFrequency_ = 0.0;
  double probeForce_ = 0.0;
  /** Append probeContext_ to the observation (`policy.probe_context`), after the own-force
   * block: measured_probe_context is named last in --state_keys. */
  bool policyProbeContext_ = false;
  Eigen::Vector2d probeContext_ = Eigen::Vector2d::Zero();
  /** Append taskContext_ to the observation (`policy.task_context`), after every other block:
   * measured_task_context is named last in --state_keys. Nine values, for a task-level policy
   * (the two-layer policy's task layer, learning repo scripts/serve_layers.py):
   *   0-2  tool velocity, world, m/s: EMA (`policy.task_velocity_tau`, 0.05 s) of the 1 kHz
   *        finite difference of the tool position sent in measured_eef_pose. The exporter
   *        recomputes it from the 100 Hz episode with the same tau; the two agree to 0.5 mm/s
   *        rms (12-17 log, typical speed 113 mm/s).
   *   3-5  the seat the task currently requires minus the tool position, world, m
   *        (CueProtocol::taskSeat(): the trial's target, S-B's new seat once switched)
   *   6    1 when that seat is known (cues on and an episode running), else 0 and 3-5 zero
   *   7    1 while a Z-A/Z-B keep-out zone is active
   *   8    signed horizontal distance from the tool to that zone's edge, m: positive outside,
   *        negative inside, 0 with no zone (CueProtocol::zoneSeat(), zoneRadius())
   * `policy.task_context_view` picks whose knowledge 3-8 carry: "plan" (default; the trial's plan,
   * as above, what the 12-17 models were trained on) or "A" (only what A's screen shows: the seat
   * from CueProtocol::seatShownToA(), unknown in G-B/S-B, X-A's switch when A's screen changes;
   * the zone only in Z-A). The exporter's --view must match.
   * Updated every tick by updateTaskContext(), whether or not a policy reads it. */
  bool policyTaskContext_ = false;
  std::string taskContextView_ = "plan";
  double taskVelocityTau_ = 0.05;
  Eigen::Matrix<double, 9, 1> taskContext_ = Eigen::Matrix<double, 9, 1>::Zero();
  Eigen::Vector3d taskPrevPos_ = Eigen::Vector3d::Zero();
  bool taskVelSeeded_ = false;
  void updateTaskContext();
  double prbZBar_ = 0.0, prbFBar_ = 0.0;
  std::complex<double> prbZ1_{}, prbZ2_{}, prbF1_{}, prbF2_{};
  bool prbSeeded_ = false;
  /** |F| at the last 100 estimator steps (1 s), for the windowed f_var. */
  std::array<double, 100> ctxFMagWindow_{};
  int ctxFMagCount_ = 0;
  /** Estimator state. Reset at every episode start, exactly as the exporter starts each
   * episode's sequence from its own first sample. */
  Eigen::Vector3d ctxPosBar_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d ctxForceBar_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d ctxPrevPos_ = Eigen::Vector3d::Zero();
  double ctxFMagBar_ = 0.0;
  double ctxFDevBar_ = 0.0;
  double ctxVMagBar_ = 0.0;
  double ctxSxx_ = 0.0, ctxSxv_ = 0.0, ctxSvv_ = 0.0, ctxSxf_ = 0.0, ctxSvf_ = 0.0;
  bool ctxSeeded_ = false;
  double ctxAge_ = 0.0;
  /** The estimator advances at the DATASET's rate (100 Hz), not the controller's (1 kHz).
   *
   * It is a discrete recursion, so its output depends on the step it is iterated at: run at
   * 1 kHz against a 100 Hz training set it produces a different sequence from the same
   * physics, which is a train/serve skew that no width check would catch. Measured before
   * this: f_dev differed by 0.17 N and k by 0.08 kN/m on the same episode.
   *
   * The force is accumulated and averaged over the ticks in between, because that is what the
   * extractor does to it (`decimate(..., smooth=True)` is a moving average, then a stride).
   * The extractor's average is CENTRED and this one cannot be -- a controller has no future
   * samples -- so the two differ by that half-window of lag, and nothing can remove it. That
   * is the residual the agreement check tolerates; it is a 5 ms phase shift on a 1 Hz signal. */
  /** Raw ticks since the episode began. The estimator steps on a schedule derived from it. */
  int ctxTick_ = 0;
  /** The last 11 forces and 6 positions, so that a step can reproduce the extractor's window
   * exactly. 11 is the extractor's box width (it rounds 10 up to odd); 6 is how far back the
   * strided position sample sits when the window closes. */
  std::array<Eigen::Vector3d, 11> ctxForceRing_;
  std::array<Eigen::Vector3d, 6> ctxPosRing_;
  /** Append the own-force context (4 values) after the partner context. Off by default for
   * the same reason partner_context is: the width is part of the checkpoint. */
  bool policyOwnForceContext_ = false;
  Eigen::Vector4d ownForceContext_ = Eigen::Vector4d::Zero();
  Eigen::Vector3d ownForceBar_ = Eigen::Vector3d::Zero();
  double ownFMagBar_ = 0.0;
  bool ownSeeded_ = false;
  int ownTick_ = 0;
  std::array<Eigen::Vector3d, 11> ownForceRing_;
  std::string policyRefBody_;
  Eigen::Vector3d policyRefPoint_ = Eigen::Vector3d::Zero();
  /** First-order filter on the differentiated intent, as a per-policy-step blend factor.
   * 1.0 is the raw difference. The policy's prediction error lands directly in this
   * derivative, so some smoothing is not optional. */
  double policyVelocityFilter_ = 0.2;
  /** Ceiling on how fast the predicted intent point may travel, in m/s. 0 disables it, which
   * is what an unset config gets, so this changes nothing until it is asked for.
   *
   * The demonstrating partner's own intent is a min-jerk plan and moves at most 0.181 m/s
   * (measured over dataset-train8's 540 episodes, p99 0.124). A prediction has no such
   * bound: a chunk that lands far from the last one moves the spring's anchor by that whole
   * distance in one policy step, and the impedance answers with a force whose only limit is
   * `max_force`. Limiting the step keeps the direction the policy asked for and spends more
   * ticks getting there -- which is what the hand it is imitating would have done. */
  double policyMaxIntentSpeed_ = 0.0;
  /** First-order low-pass on the PREDICTION, in seconds. 0 disables it, which is what every
   * configuration before this gets, so it changes nothing until asked for.
   *
   * Aimed at the ~1 Hz oscillation the policy carries into leader A (11.7 mm rms against a
   * 1.5 mm clearance). A first-order filter attenuates by 1/sqrt(1 + (2*pi*f*tau)^2), so
   * tau = 0.25 s cuts 1 Hz to 54 % while leaving the task itself alone: the descent takes ~20 s,
   * three orders of magnitude below the corner.
   *
   * Filtering the PREDICTION and not the rebuilt reference, for the reason the rate limiter's
   * comment gives above: in the relative action space the reference is supposed to track the
   * hand, so smoothing the sum would fight that and make `intent - hand` grow. Smoothing the
   * displacement leaves the hand-following intact and damps only what the policy asked for on
   * top of it.
   *
   * NOT the same thing as policyVelocityFilter_, which smooths the derivative fed to the
   * impedance's damping term; this smooths the position the spring pulls towards. */
  double policyIntentFilterTau_ = 0.0;
  Eigen::Vector3d filteredCommand_ = Eigen::Vector3d::Zero();
  bool haveFilteredCommand_ = false;
  /** Whether the policy predicts a *displacement from its own hand* rather than a world
   * point. False is the absolute action space every policy before this was trained in.
   *
   * The impedance consumes `reference - hand`, never the reference alone, so that difference
   * is what the demonstrations actually contain: in the cells where person A leads -- the ones
   * the policy fails in -- it is 6.2 mm median and 60.9 mm at its largest, where a drifted
   * policy commanded 92.9 mm median and 307 mm, ~50 N against a hand that never exceeded 37.3.
   *
   * The gain is distributional, not a hard bound, and the difference matters: the two `limits`
   * normalisation boxes have near-identical diagonals (415 mm absolute, 408 relative), so
   * `clip_sample` bounds neither more tightly than the other. What changes is what a typical
   * output means -- in this space commanding 300 mm is far out in the policy's own output
   * distribution, where an absolute world point 300 mm from the hand is unremarkable. The
   * reference is rebuilt here as `hand + prediction`. Everything below that -- the rate limit, the
   * impedance, the saturation -- is unchanged, so the two action spaces differ in exactly one
   * line and stay comparable.
   *
   * `max_intent_speed` is applied to the prediction, above the reconstruction, so that it
   * bounds what the policy asked for rather than the arm's own motion -- see
   * updateIntentReference() for what limiting the rebuilt point did instead. */
  bool policyRelativeIntent_ = false;
  Eigen::Vector3d policyIntent_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d lastIntent_ = Eigen::Vector3d::Zero();
  /** The previous prediction, in the policy's own action space -- what `max_intent_speed` is
   * measured against. Equal to `lastIntent_` for an absolute policy; a displacement for a
   * relative one, so the limiter bounds the prediction rather than the arm's own motion. */
  Eigen::Vector3d lastCommand_ = Eigen::Vector3d::Zero();
  bool haveLastCommand_ = false;
  Eigen::Vector3d policyRefVelocity_ = Eigen::Vector3d::Zero();
  bool haveLastIntent_ = false;
  /** Whether the impedance hit `max_force` this tick. Logged: a policy that saturates
   * constantly is aiming somewhere the arm cannot follow, which reads as a control problem
   * and is a prediction problem. */
  bool policySaturated_ = false;
  /** Whether the rate limit above shortened the intent's step this tick. Logged for the same
   * reason as `policySaturated_`: a limiter that never fires explains nothing about a run,
   * and one that fires on every tick has replaced the policy with a ramp. */
  bool policyIntentLimited_ = false;
  /** The recorded intent replayed in place of a prediction, when `policy.replay` is set.
   *
   * Not a `PolicyBackend`: it observes nothing. It substitutes for exactly one thing -- the
   * predicted point -- so that the impedance and the `refAccel_` injection below it can be
   * exercised against a reference already known to have inserted. See IntentReplay.h. */
  std::unique_ptr<collab::IntentReplay> replay_;
  std::string policyReplayPath_;
  /** A chunked policy served by another process, when `policy.remote_port` is set.
   *
   * The third and last way an intent is produced, beside `policy_` (a forward pass here) and
   * `replay_` (a recording). Exactly one of the three is ever non-null. It exists because a
   * diffusion policy costs 22.6 ms per answer and the loop ticks every 1 ms; see
   * RemotePolicy.h. */
  std::unique_ptr<collab::RemotePolicy> remote_;
  std::string policyRemoteHost_ = "127.0.0.1";
  int policyRemotePort_ = 0;
  /** Whether this episode's replay anchor has been taken yet. Taken once, at the first
   * recording tick, because that is the moment SimHumanPartner rebases its own plan. */
  bool haveReplayAnchor_ = false;
  /** Log the 29-value RMB observation every tick. Off by default: it is log volume no run
   * needs, and it exists for one job -- recording a *demonstration* with it set, so the
   * vector the controller assembles can be compared frame for frame against the one
   * `scripts/export_rmb.py` wrote from the same episode. */
  bool logPolicyObservation_ = false;
  /** Jacobian at person A's contact point, built once. Constructing an rbd::Jacobian
   * allocates, and this runs on the control thread. */
  std::unique_ptr<rbd::Jacobian> policyJac_;

  // Explicit-compliance tasks.
  std::shared_ptr<mc_tasks::CompliantPostureTask> compPostureTask;
  std::shared_ptr<mc_tasks::CompliantEndEffectorTask> compEETask;

  /** Keeps the tool pointing up while leaving rotation about the vertical free.
   *
   * A VectorOrientationTask constrains two rotational degrees of freedom, not three: it
   * aligns one frame-fixed vector with a world direction and says nothing about the spin
   * around it. That is exactly the split this task needs -- the plate must stay level for
   * the peg to enter the hole, but which way it faces around the vertical is the dyad's
   * business. Defending the full orientation instead is what made the QP report its
   * constraints inconsistent; see `eeOrientationCompliant_`. Modelled on the up-vector task
   * in box_carying_demo_controller's Compliance state. */
  std::shared_ptr<mc_tasks::VectorOrientationTask> eeUpVectorTask;

  /** Still riding the homing trajectory. The Initial state must not hand over while true:
   * the episode driver asks for Compliant as soon as it can, and leaving mid-ride puts the
   * arm into the compliant state from a configuration that is neither home nor the one the
   * gains were checked at. */
  bool homing() const { return homing_; }

  // Home posture (per-robot, from config).
  std::map<std::string, std::vector<double>> postureHome;

private:
  void addGui();
  void addLog();
  /** Swap in mc_kinova's simulation F/T calibration when running under mc_mujoco.
   *
   * The robot's calibration folds in the Bota's force gain and its home-pose tare; the
   * simulated sensor is exact and untared, so applied there it compensates almost nothing.
   * No-op on hardware. Called from reset(), which is late enough for mc_mujoco's datastore
   * calls to exist. */
  void applySimForceSensorCalibration();

  /** Move this controller's binary log out of mc_rtc's global LogDirectory (by default /tmp,
   * which a reboot empties) into `log_directory`/<YYYY-MM-DD>/, if the configuration sets it.
   * mc_rtc has no per-controller log folder and opens the log before reset(), so this re-opens
   * it once, at the first reset, and deletes the empty file it left behind. */
  void redirectLog();
  bool logRedirected_ = false;

  /** Shape the estimator's external joint torques on the way into the solver: low-pass, then
   * saturate, on both robot() and realRobot(). Logged and recorded signals are read before this
   * runs, so it changes what the QP acts on and nothing else. */
  void conditionExternalTorques();
  /** Re-zero the residual while the arm holds still (see `residualRezero_`): track the residual
   * channel's bias while holding, and remove it from the external torques of robot() and
   * realRobot(). Runs before the wrench is reconstructed, so the trigger sees the result. */
  void updateResidualBias();
  // Toggle the ExternalForcesObserver feedback on/off if the observer is in the pipeline.
  void setEstimatorActive(bool active);
  bool estimatorAvailable() const;
  // Read an Eigen vector from the datastore if present, else a zero vector.
  Eigen::VectorXd datastoreVector(const std::string & key, Eigen::Index size) const;
  // Running-average helper (bounded window), cf. box_carying_demo_controller.
  static void updateSlidingAverage(std::deque<double> & history, double & sum, double value, std::size_t maxSamples);
  /** Task-space wrench at tool_frame corresponding to a vector of external joint torques,
   * by least-squares inversion of tau = J^T w, expressed in world. */
  sva::ForceVecd wrenchFromTorques(const Eigen::VectorXd & tau) const;
  /** Task-space external wrench at tool_frame, from the observer's full external joint
   * torques (residual + F/T projection). This is the only signal that sees BOTH people:
   * person A pushing the arm and person B pushing the plate. It drives the free/hold
   * trigger and the compliant task's feed-forward. */
  sva::ForceVecd computeExternalWrench();
  /** Same conversion applied to the momentum residual alone - person A, with person B already
   * subtracted by the observer's known-input fusion. Logged only: it is what tells you which
   * of the two people an angular term that runs away belongs to. */
  sva::ForceVecd computeResidualWrench() const;

  mc_rtc::Configuration config_;

  std::string requestedState_ = "Initial";

  bool postureCompliant_ = true;
  bool eeInSolver_ = false;

  // Tuning parameters (all overridable from the per-robot config block).
  double residualGain_ = COLLAB_HIGH_RESIDUAL_GAIN; // ExternalForcesObserver residual gain
  double eeTaskWeight_ = 10000.0; // end-effector task weight
  double postureCompliantDamping_ = 2.0; // posture damping in the compliant state
  /** Posture stiffness in the Compliant state. Zero leaves the arm's internal configuration
   * held by damping alone, which is enough while nothing else acts on the rotation but not
   * once a task defends the plate's tilt: two angular objectives on a limp arm is what makes
   * the QP report its constraints inconsistent. box_carying_demo_controller anchors its null
   * space the same way, with posture stiffness 10 against an end-effector task of the same
   * weight as ours. */
  double postureCompliantStiffness_ = 0.0;
  double initialPostureStiffness_ = 0.5; // posture stiffness if homing is disabled

  /** Homing: a joint-space minimum-jerk ride to `postureHome`, not a step target.
   *
   * Homing used to be one step -- set the target to the home posture and let a soft posture
   * task walk there -- and the arm did not arrive: at a stiffness low enough that the step
   * does not fling it, the residual error never closes inside the time the episode driver
   * waits, so episode 2 started 100 mm below where episode 1 did and the dataset recorded the
   * drift as if it were part of the task. Raising the stiffness instead trades that for a
   * lunge, because a step target asks for infinite velocity and only the gain limits it.
   *
   * Interpolating the target removes the choice: the reference itself has bounded velocity
   * and acceleration (zero at both ends), so the stiffness only has to *track* it. That is
   * what lets it be an order of magnitude higher than the step version could afford. */
  double homingDuration_ = 2.5;          // s; <= 0 restores the old step behaviour
  double homingPostureStiffness_ = 10.0; // stiffness while riding the trajectory
  bool homing_ = false;
  double homingTime_ = 0.0;
  std::map<std::string, std::vector<double>> homingStart_;
  /** Latch the current posture and start the ride to `postureHome`. */
  void startHoming();
  /** Advance the ride by one control cycle. No-op unless homing. */
  void updateHoming();
  /** Drop the homing feed-forward, so no state after homing inherits a reference velocity. */
  void clearHomingRefs();

  // De-insertion lift after a successful episode (real arm). Off by default: the simulated
  // partner also marks success and stops episodes, and the datasets must not change.
  bool deinsertOnSuccess_ = false;
  double deinsertHeight_ = 0.08; // m, straight up in the world frame
  double deinsertDuration_ = 3.0; // s, minimum-jerk
  double deinsertMaxForce_ = 30.0; // N, vertical and gravity-free, before the lift is abandoned
  double deinsertMaxError_ = 0.03; // m of height error before the lift is abandoned
  double deinsertOrientationStiffness_ = 30.0; // spring on the latched orientation during the lift
  double deinsertBackoffSpeed_ = 0.02; // m/s, lowering the target after an abandoned lift
  bool deinsertBackingOff_ = false;
  double deinsertLateralStiffness_ = 0.0; // ramps to 0 from whatever the plate had on entry
  double deinsertLateralDamping_ = 0.0; // ramps to ee_free_damping
  bool deinsertHomeAfter_ = true; // home once lifted; otherwise back to Compliant
  bool deinserting_ = false;
  double deinsertTime_ = 0.0;
  double deinsertOffset_ = 0.0; // current commanded rise, logged
  Eigen::Vector3d deinsertStart_ = Eigen::Vector3d::Zero();

  // Fixture alignment (see requestAlign()).
  struct AlignTarget
  {
    std::string name;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    /** World-to-tool rotation, as mc_rtc stores and logs it (collab_tool_pose). */
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  };
  std::vector<AlignTarget> alignTargets_;
  std::size_t alignTarget_ = 0;
  double alignHover_ = 0.04; // m above the seat
  double alignSpeed_ = 0.05; // m/s, average along the straight-line move
  double alignMinDuration_ = 3.0; // s, shortest move
  double alignMaxForce_ = 15.0; // N, gravity-free F/T force norm
  double alignMaxError_ = 0.03; // m, tracking error of the tool position
  bool aligning_ = false;
  bool alignPending_ = false; // requested from Initial: enter once Compliant is reached
  bool alignRetreating_ = false;
  double alignTime_ = 0.0;
  double alignDuration_ = 0.0;
  sva::PTransformd alignFrom_ = sva::PTransformd::Identity();
  sva::PTransformd alignTo_ = sva::PTransformd::Identity();
  std::string alignStatus_ = "idle";
  bool alignVerticalFree_ = false;
  double alignLowestZ_ = std::numeric_limits<double>::quiet_NaN();
  /** Start a minimum-jerk move of the tool target from its current target to `to`. */
  void startAlignSegment(const sva::PTransformd & to);
  /** Where the Align move is going: the hover pose, or the randomised start. */
  sva::PTransformd alignGoal() const
  {
    return alignCustom_ ? alignCustomPose_ : alignHoverPose();
  }
  /** Shared entry of requestAlign() and requestRandomStart(), once alignCustom_ is set. */
  void enterAlign();
  /** The Align move goes to alignCustomPose_ (the randomised start) instead of the hover. */
  bool alignCustom_ = false;
  sva::PTransformd alignCustomPose_ = sva::PTransformd::Identity();

  // Randomised start (see requestRandomStart()).
  Eigen::Vector3d startRange_ = Eigen::Vector3d(0.05, 0.05, 0.02); // m, half-ranges
  /** Tool pose at the end of the last homing, the centre of the draw. */
  sva::PTransformd homeToolPose_ = sva::PTransformd::Identity();
  bool haveHomeToolPose_ = false;
  /** Episode tab: start from a random draw (else from home), and go to the next start by itself
   * after the lift that follows a success (`collection.random_start`, `next_start_after_lift`). */
  bool randomStart_ = true;
  bool nextStartAfterLift_ = true;
  /** Near-peg starts (`collection.near_peg`): with `probability`, "Go to start pose" holds the
   * plate `radius` beside and `height` above the collection seat, orientation as at home, instead
   * of drawing around home. The correction is then in the demonstration by construction. The tips
   * sit 22-27 mm above the seat, so a wrong seat would press the plate onto them: only with a seat
   * set this session (or `trust_config_seat`, simulation), else the usual start is taken. */
  bool nearPegEnabled_ = false;
  double nearPegProbability_ = 0.25;
  double nearPegRadiusMin_ = 0.02, nearPegRadiusMax_ = 0.04; // m
  double nearPegHeightMin_ = 0.040, nearPegHeightMax_ = 0.045; // m above the seat
  bool nearPegTrustConfigSeat_ = false;
  bool nearPegSeatOk() const { return haveCollectionSeat_ && (collectionSeatSetHere_ || nearPegTrustConfigSeat_); }
  /** Below this above the seat the plate may be on the pegs: no sideways move from there. */
  static constexpr double nearPegMinHeight_ = 0.035; // m
  /** Set by stopEpisode() when its lift is to be followed by the move to the next start. */
  bool nextStartPending_ = false;
  std::string compliantControlMode_ = "Torque";
  /** True from the entry into Compliant until Initial, Align and Deinsert included. */
  bool compliantStatesActive_ = false;
  /** The tool frame as measured: realRobot()'s. Equal to robot()'s in torque control (closed
   * loop); in position control robot() is the commanded state. */
  sva::PTransformd measuredToolPose() const;
  /** What the current Align move goes to, for the status lines ("random start", "home start"). */
  std::string startPoseName_ = "random start";
  /** [kind (0 home, 1 random, 2 near-peg), dx, dy, dz from home]: the last draw, cleared when the arm homes. */
  Eigen::Vector4d startOffset_ = Eigen::Vector4d::Zero();

  // Collection pulse (see updateCollectionPulse()). Off by default: simulated datasets unchanged.
  bool pulseEnabled_ = false;
  double pulseProbability_ = 0.5;
  double pulseForceMin_ = 4.0, pulseForceMax_ = 8.0; // N, peak
  double pulseDurationMin_ = 0.3, pulseDurationMax_ = 0.5; // s
  /** Direction: the horizontal "away from the seat" direction at the moment it fires, turned by
   * a uniform draw in +-spread. 180 deg (the default) is uniform over the circle. */
  double pulseSpreadDeg_ = 180.0;
  double pulseTriggerHeight_ = 0.045; // m above the seat (the tips sit ~22-27 mm above it)
  double pulseTriggerRadius_ = 0.10; // m, horizontal distance to the seat
  double pulseMinAge_ = 1.0; // s into the episode
  int pulseSeed_ = -1; // < 0: from std::random_device, logged either way
  std::mt19937 pulseRng_;
  Eigen::Vector3d collectionSeat_ = Eigen::Vector3d::Zero();
  bool haveCollectionSeat_ = false;
  bool collectionSeatSetHere_ = false; // by the button this session, not from the config
  /** This episode's draw: [planned (0/1), peak N, duration s, direction offset rad]. */
  Eigen::Vector4d pulsePlan_ = Eigen::Vector4d::Zero();
  /** Asymmetric cues on the participants' screens (`collection.cues`; off by default). */
  CueProtocol cues_;
  /** The operator's DualShock 4 (`gamepad`): the Episode tab's actions on its buttons, see
   * updateGamepad(). On by default on hardware, off under mc_mujoco unless `gamepad.in_sim`, so a
   * batch of simulations never takes a press meant for the real arm. */
  Gamepad gamepad_;
  bool gamepadEnabled_ = true;
  bool gamepadInSim_ = false; // gamepad.in_sim: also read it under mc_mujoco (rehearsals)
  bool underSim_ = false; // decided in reset()
  double gamepadClock_ = 0.0; // s, paces the reconnection attempts
  int gamepadAction_ = 0; // logged: the action taken this tick (GamepadAction), 0 none
  std::string gamepadLast_ = "none yet";
  bool gamepadActive() const { return gamepadEnabled_ && (!underSim_ || gamepadInSim_); }
  void updateGamepad();
  bool pulseFired_ = false; // this episode's planned pulse has been fired
  bool pulseActive_ = false;
  bool pulseTest_ = false;
  double pulseTime_ = 0.0;
  double pulsePeak_ = 0.0;
  double pulseDuration_ = 0.0;
  Eigen::Vector3d pulseDir_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d pulseForce_ = Eigen::Vector3d::Zero();
  Eigen::Vector6d pulseAccel_ = Eigen::Vector6d::Zero();
  double pulseWrenchNorm_ = 0.0;
  int pulseCount_ = 0;
  /** Horizontal tool displacement over the pulse and 0.5 s after it: the GUI's tuning readout. */
  Eigen::Vector3d pulseStartPos_ = Eigen::Vector3d::Zero();
  double pulseReportLeft_ = 0.0;
  double pulseLastMove_ = std::numeric_limits<double>::quiet_NaN();
  void startPulse(double peak, double duration, double dirOffset, bool test);

  // Dual-compliance (force-triggered EE freeing) parameters and state.
  double dualForceEnter_ = 5.0; // wrench norm (N / Nm) above which the EE frees up
  double dualForceExit_ = 2.0; // wrench norm below which the EE re-stiffens
  double eeHoldStiffness_ = 400.0; // stiffness when holding position
  double eeHoldDamping_ = 40.0; // damping when holding position (ramp target)
  double eeFreeDamping_ = 15.0; // damping when free (stiffness 0)
  /** Orientation gains while the end-effector is free. At 0 stiffness (the default) the rotation
   * follows the translation: no spring, target re-latched every tick, so only damping opposes a
   * twist. Above 0, the orientation keeps the target latched when Compliant started and springs
   * back to it, while the translation still floats. Negative damping means eeFreeDamping_. */
  double eeFreeOrientationStiffness_ = 0.0;
  double eeFreeOrientationDamping_ = -1.0;
  /** Per-joint calibration of the measured joint torques, in refJointOrder: the observers see
   * scale * tau + offset instead of the raw reading. Fitted on still poses, where the residual
   * should vanish, so it absorbs a torque-sensor gain error and a model mass error alike (the two
   * look the same at rest). Off by default: simulated torques need none, and the real arm's
   * values live in the user configuration. Only the controller side sees the corrected values;
   * mc_kortex's torque loop keeps reading the raw sensors. */
  bool jointTorqueCorrection_ = false;
  std::vector<double> jointTorqueScale_;
  std::vector<double> jointTorqueOffset_;
  /** This tick's torques as the sensors gave them, before the correction. */
  std::vector<double> jointTorquesRaw_;
  /** Mass (kg) added at the centre of mass of named bodies, for an arm heavier than its URDF.
   * Unlike `jointTorqueCorrection_`, this keeps the QP, the observer and mc_kortex's torque loop
   * consistent: only the model changes, every torque stays what the sensors read. */
  std::map<std::string, double> extraBodyMasses_;
  /** Damping of the least-squares inversion in wrenchFromTorques(). 0 (the default) is the plain
   * pseudo-inverse. Above 0 it caps the gain along a near-singular direction: with the elbow
   * close to straight the smallest singular value of the 6x7 Jacobian falls to ~0.03 and a
   * 1 N.m error on the shoulder reads as 6 N on the plate. */
  double wrenchDamping_ = 0.0;
  /** Re-zeroing of the residual (person A) channel while the end-effector holds and the arm is
   * still. The joint torque sensors leave a pose-dependent error of a few tenths of a N.m, worth
   * 1.5-3 N on the plate; at each stop the bias moves toward the residual with this time
   * constant. The F/T channel is untouched. Cost: a steady push on the ARM (not the plate) while
   * it holds is zeroed too, then reads as an opposite push once released, until the next stop
   * re-zeroes. Off by default. */
  bool residualRezero_ = false;
  double residualRezeroTime_ = 2.0; // s, time constant of the bias update
  double residualRezeroStillTime_ = 1.0; // s the arm must be still before the bias updates
  double residualRezeroStillVelocity_ = 0.005; // rad/s, joint speed below which the arm is still
  double residualStillFor_ = 0.0;
  bool residualBiasUpdating_ = false;
  Eigen::VectorXd residualBias_;
  /** Whether freeing the end-effector also frees the plate's orientation in the 6d task.
   *
   * The default matches the shipped yaml, which is false. It used to be true, justified by
   * `eeUpVectorTask` holding the tool's up axis vertical so the 6d task could hand the whole
   * rotation to the partners and the plate would still stay level -- but that task is off
   * (`ee_up_vector_enabled: false`, and the measurements behind that are tabulated in
   * etc/CollabPegInHoleController.in.yaml), so the justification no longer applies.
   *
   * False is the setting to run, and it needs conditionExternalTorques()'s low-pass to be
   * stable. Holding the orientation means commanding torque against tau_ext; that torque
   * accelerates the plate; and the plate's inertial reaction is most of what the F/T sensor
   * reports, so the loop closes inside one tick. Measured (19:30 run, 2026-08-24): a steady
   * ~12 N from the operator, flat for seconds, then at the free edge joints 1, 5 and 7 -- the
   * rotations about the vertical, i.e. exactly the defended axes -- ring at ~90 Hz growing ~3x
   * per cycle while the tool travels 1.3 mm and the sensor swings +45 to -77 N; QP infeasible
   * 26 ms later. tauMomentumObserver stayed at ~0.02 N.m throughout, so none of it was person A
   * and none of it was the operator -- which is why this only ever appeared with
   * use_forces_from_ft_sensors: true and looked like the calibration bug.
   *
   * What is settled: defending a pose in the 6d task does not work here either. The full
   * orientation is three constraints, and pinning all three at a posture where joints 1 and 3
   * are nearly parallel makes the QP report its constraints inconsistent. */
  bool eeOrientationCompliant_ = false;
  /** `ee_free_yaw`: while the plate is free, let the people turn it about the vertical (for the
   * cue protocol's turned seats) and keep roll and pitch as they are. The yaw axis gets the
   * disturbance feed-forward the translation has and no stiffness (its damping stays); the
   * roll/pitch spring (ee_free_orientation_stiffness) keeps its target, turned with the plate
   * about world z every tick so it never pulls the yaw back. Holding again holds the new
   * heading. World z is the yaw because the task's angular axes are the world's and the plate
   * is level. Off by default; untried on the arm until 2026-12. */
  bool eeFreeYaw_ = false;
  double currentEEYawStiffness_ = 400.0; // ramped like currentEEOrientationStiffness_
  void setEEOrientationGains();
  /** Turn the orientation target about world z to the plate's measured heading. */
  void followYawWithTarget();
  /** The plate's heading [deg]: the tool x axis projected on the floor, from world x. */
  double toolYawDeg() const;
  // The up-vector task. Off by default: every strength that actually holds the tilt takes the
  // QP with it, on an arm whose end-effector is ramped to zero stiffness while free. The
  // measurements are tabulated in etc/CollabPegInHoleController.in.yaml.
  bool eeUpVectorEnabled_ = false;
  /** Weight of the 6d task's orientation sub-task while the up-vector task is active.
   *
   * Two tasks pulling on the same frame's rotation at comparable weights is not a hierarchy,
   * it is a fight, and the QP loses it. Dropping the 6d task's angular weight leaves the
   * up-vector task as the only angular objective; translation keeps the full weight. */
  double eeOrientationWeight_ = -1.0; // < 0 : keep eeTaskWeight_
  double eeUpVectorStiffness_ = 100.0;
  double eeUpVectorWeight_ = 20000.0;
  Eigen::Vector3d eeUpVectorInTool_ = Eigen::Vector3d::UnitZ(); // latched on entering Compliant
  bool dualFree_ = false; // currently in the free (low-stiffness) mode
  double currentWrenchNorm_ = 0.0; // raw trigger input (norm of the selected source)

  // Trigger source: "external" (full external wrench, both people) or "ft" (F/T sensor only).
  std::string triggerSource_ = "external";
  std::unique_ptr<rbd::Jacobian> extWrenchJac_; // Jacobian at tool_frame, built once
  sva::ForceVecd externalWrench_ = sva::ForceVecd::Zero(); // last reconstructed external wrench
  mutable bool warnedExtTorqueSize_ = false; // set from the const wrenchFromTorques()

  // Anti-chatter smoothing of the free/hold trigger, cf. box_carying_demo_controller.
  double wrenchFilterTime_ = 0.1; // first-order low-pass time constant on the wrench norm
  double triggerAveragingWindow_ = 0.0; // moving-average window (s); 0 -> off
  double gainTransitionTime_ = 0.2; // exponential ramp time constant for stiffness/damping
  double filteredWrenchNorm_ = 0.0; // low-pass filtered wrench norm
  double triggerWrenchNorm_ = 0.0; // moving-averaged (fully smoothed) trigger signal
  bool wrenchFilterInit_ = false; // filter seeded with the first sample
  std::deque<double> triggerHistory_; // moving-average ring buffer
  double triggerSum_ = 0.0; // running sum of triggerHistory_
  double currentEEStiffness_ = 400.0; // ramped end-effector stiffness
  double currentEEDamping_ = 40.0; // ramped end-effector damping
  double currentEEOrientationStiffness_ = 400.0; // ramped orientation stiffness
  double currentEEOrientationDamping_ = 40.0; // ramped orientation damping
  // Warn-once flags so diagnostics don't spam every control tick.
  bool warnedNoFtSensor_ = false;
  bool warnedNoEstimator_ = false;
  bool warnedZeroWrench_ = false;
  int zeroWrenchTicks_ = 0; // consecutive ticks with an exactly-zero wrench

  // Velocity-damper (safety) parameters, cf. monodzukuri_controller.
  // External-torque saturation (see conditionExternalTorques()): the estimate is fed to the QP as a
  // known term of the dynamics equality, so one larger than the motors can oppose empties the
  // constraint set. Bound it to this fraction of each joint's torque limit; <= 0 disables.
  double extTorqueRatio_ = 0.7;
  Eigen::VectorXd extTorqueLimit_; // per-dof min(|tl|, |tu|), built once
  // Cutoff of the first-order low-pass on tau_ext into the solver. The sensor->estimate->
  // command->motion loop closes within one tick through the payload's inertia and rings at
  // ~90 Hz; a human guiding the arm lives below ~5 Hz. <= 0 disables (and brings the ring back).
  double extTorqueFilterHz_ = 10.0;
  Eigen::VectorXd extTorqueFiltered_;
  int extTorqueClampedDofs_ = 0;
  bool warnedExtTorqueClamp_ = false;

  double m_ = 1.8;
  double lambda_ = 70.0;
  double xsiOff_ = 0.0;

  // Episode bookkeeping.
  int episodeId_ = 0;
  std::string episodeLabel_ = "idle"; // live label ("idle" / "recording")
  // Outcome of the current episode ("none" until marked). Sticky: only startEpisode() clears it,
  // so the label covers every sample of the episode and survives stopEpisode().
  std::string episodeOutcome_ = "none";
  bool recording_ = false;
  int episodeTick_ = -1; // samples since the episode started, -1 while idle
};
